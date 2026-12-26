use crate::background::StaticBgLuma;
use crate::matcher::{CONFIDENCE_THRESHOLD, DownscaledBand, match_bands, match_bands_local};
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, ChromeStopReason, CropBand, FrameDims,
    MIN_ACTIVE_BAND_PX, MatchOutcome, ProbePairMetrics, RoiHorizontalLayout, StitchError,
    TrimReason,
};

/// Minimum central-band MAD between consecutive probe frames required to classify
/// a pair as a moving pair (filters out stationary pauses while remaining sensitive
/// to slow scrolling over static photo backgrounds).
pub const PAIR_MOTION_THRESHOLD: f32 = 1.5;

/// Maximum median per-row pixel MAD for opaque static chrome (status bar, solid nav/tab bars).
const OPAQUE_ROW_MAD_THRESHOLD: f32 = 2.5;

/// Maximum per-pixel luma difference (`|a - b| <= 4`) considered unchanged when computing
/// per-row `static_pixel_fraction`.
const OPAQUE_STATIC_PIXEL_DIFF: u8 = 4;

/// Minimum 20th-percentile `static_pixel_fraction` across moving pairs for opaque static chrome
/// (ignores pulsing status-bar recording indicators and ticking clocks without swallowing
/// sparse scrolling chat rows).
const OPAQUE_STATIC_FRACTION_THRESHOLD: f32 = 0.85;

/// Maximum aggregated per-row pixel MAD permitted for a translucent/frosted iOS chrome row
/// whose blurred background tint shifts while foreground text/icons stay pinned.
const FROSTED_MAX_PIXEL_MAD: f32 = 36.0;

/// Full-width frosted chrome thresholds.
const FROSTED_MIN_EDGE_ENERGY: f32 = 4.0;
const FROSTED_MAX_EDGE_MAD: f32 = 3.5;
const FROSTED_PADDING_EDGE_MAD: f32 = 2.0;

/// Auto-trim vertical border fractions and thresholds.
const AUTOTRIM_TOP_BORDER_PCT: u64 = 12;
const AUTOTRIM_BOTTOM_BORDER_PCT: u64 = 15;
const AUTOTRIM_TOP_PILL_PCT: u64 = 6;
const AUTOTRIM_MAX_TRIM_PCT: u128 = 35;
const AUTOTRIM_BORDER_STABLE_MAD: f32 = 6.0;
const AUTOTRIM_MIN_BRIGHT_BORDER_LUMA: f32 = 24.0;
const AUTOTRIM_BRIGHT_GLYPH_LUMA: u8 = 60;
const AUTOTRIM_GLOBAL_DIM_THRESHOLD: f32 = 18.0;
const AUTOTRIM_DARK_REL_MIN_DIFF: f32 = 6.0;
const AUTOTRIM_DARK_REL_DROP_FRAC: f32 = 0.40;
const AUTOTRIM_BOTH_BORDERS_MIN_MAD: f32 = 18.0;
const AUTOTRIM_BOTH_BORDERS_SCALE: f32 = 3.0;
const AUTOTRIM_SINGLE_BORDER_SPIKE_MAD: f32 = 32.0;

/// Opt-in collapsing chrome safe-envelope detector constants.
const COLLAPSE_CORE_TOP_PCT: u64 = 22;
const COLLAPSE_CORE_BOT_PCT: u64 = 80;
const COLLAPSE_MIN_PAIR_DY: u32 = 8;
const COLLAPSE_CROSS_PAIR_REFINE_RADIUS: u32 = 12;
const COLLAPSE_MAX_CORE_MAD: f32 = 16.0;
const COLLAPSE_MIN_ROW_MAD: f32 = 14.0;
const COLLAPSE_CORE_MAD_SCALE: f32 = 3.0;
const MAX_ENVELOPE_EXPAND_PCT: u64 = 15;
const COLLAPSE_PAD_GAP_PCT: u64 = 3;
const COLLAPSE_PAD_GAP_MIN: usize = 4;
const COLLAPSE_PAD_GAP_MAX: usize = 24;
const MIN_ENVELOPE_EXPAND_ROWS: u32 = 6;
const COLLAPSE_MIN_FG_COLS: usize = 4;
const COLLAPSE_BG_FG_DIFF_THRESHOLD: u8 = 10;
const COLLAPSE_FROSTED_PINNED_SCALE: f32 = 1.5;

/// Borrowed `4×`-horizontally-downscaled ROI luma probe frame paired with its presentation timestamp.
#[derive(Debug, Clone, Copy)]
pub struct ProbeLumaFrame<'a> {
    pub timestamp_us: u64,
    pub luma: &'a [u8],
}

/// Result of automatic start/end scene-cut trimming across sparse probe frames.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoTrimResult {
    pub trim_start_us: u64,
    pub trim_end_us: u64,
    pub start_reason: TrimReason,
    pub end_reason: TrimReason,
    pub clean_start_idx: usize,
    pub clean_end_idx: usize,
    pub pairs: Vec<ProbePairMetrics>,
}

/// Result of sparse-probe static chrome detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromeDetection {
    pub crop: CropBand,
    pub moving_pairs: usize,
    pub total_pairs: usize,
    pub top_stop_reason: Option<ChromeStopReason>,
    pub bottom_stop_reason: Option<ChromeStopReason>,
}

/// Per-pair full-width ROI row metrics computed between two consecutive probe frames.
///
/// Enforces the structural invariant `rows.len() == height as usize` at construction.
#[derive(Debug, Clone, PartialEq)]
pub struct ChromePairMetrics {
    height: u32,
    central_mad: f32,
    rows: Vec<RowMetrics>,
}

impl ChromePairMetrics {
    /// Height in pixels of the probe frames represented by this pair.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Mean absolute difference across the central vertical band `[height/4 .. 3*height/4)`
    /// within the horizontal ROI.
    pub const fn central_mad(&self) -> f32 {
        self.central_mad
    }
}

/// Converts a single sRGB pixel `(r, g, b)` to BT.601 integer luma.
#[inline]
pub(crate) fn rgb_pixel_luma(r: u8, g: u8, b: u8) -> u8 {
    ((77u32 * u32::from(r) + 150u32 * u32::from(g) + 29u32 * u32::from(b) + 128) >> 8) as u8
}

/// Downscales one interleaved RGB24 or RGBA32 scanline to `layout.ds_width` BT.601 luma
/// samples using exact `4×` horizontal box averaging over `[roi_start .. roi_start + roi_width)`.
///
/// Shared by probe luma extraction, `StaticBgLuma`, and `DownscaledBand` so pixel coordinates
/// match 1-to-1 across the entire pipeline.
#[inline]
pub(crate) fn downsample_interleaved_row_to_roi_luma(
    src_row: &[u8],
    channels: usize,
    layout: RoiHorizontalLayout,
    dst_row: &mut [u8],
) {
    let roi_start = layout.roi_start() as usize;
    let roi_end = roi_start + (layout.roi_width() as usize);
    let ds_w = layout.ds_width() as usize;
    debug_assert_eq!(dst_row.len(), ds_w);

    for (dx, dst_px) in dst_row.iter_mut().enumerate() {
        let x_begin = roi_start + dx * 4;
        let x_end = if dx + 1 == ds_w {
            roi_end
        } else {
            (x_begin + 4).min(roi_end)
        };
        let mut acc: u32 = 0;
        let count = (x_end - x_begin) as u32;
        for x in x_begin..x_end {
            let base = x * channels;
            acc += u32::from(rgb_pixel_luma(
                src_row[base],
                src_row[base + 1],
                src_row[base + 2],
            ));
        }
        *dst_px = ((acc + count / 2) / count) as u8;
    }
}

/// Converts a full-frame packed RGBA32 buffer (`width * height * 4`) to BT.601 grayscale luma.
pub fn rgba_to_luma(rgba: &[u8], dims: FrameDims) -> Result<Vec<u8>, StitchError> {
    let expected = dims.rgba_frame_bytes();
    let actual = rgba.len() as u64;
    if actual != expected {
        return Err(StitchError::InvalidBufferLength { expected, actual });
    }

    let pixel_count = usize::try_from(dims.pixel_count()).map_err(|_| {
        StitchError::FrameDimensionsUnsupported {
            width: dims.width(),
            height: dims.height(),
            max_pixels: crate::types::MAX_FRAME_PIXELS,
        }
    })?;
    let mut out = Vec::with_capacity(pixel_count);
    for px in rgba.as_chunks::<{ BYTES_PER_RGBA_PIXEL as usize }>().0 {
        out.push(rgb_pixel_luma(px[0], px[1], px[2]));
    }
    Ok(out)
}

/// Converts a full-frame packed RGB24 buffer (`width * height * 3`) to BT.601 grayscale luma.
pub fn rgb_to_luma(rgb: &[u8], dims: FrameDims) -> Result<Vec<u8>, StitchError> {
    let expected = dims.rgb_frame_bytes();
    let actual = rgb.len() as u64;
    if actual != expected {
        return Err(StitchError::InvalidBufferLength { expected, actual });
    }

    let pixel_count = usize::try_from(dims.pixel_count()).map_err(|_| {
        StitchError::FrameDimensionsUnsupported {
            width: dims.width(),
            height: dims.height(),
            max_pixels: crate::types::MAX_FRAME_PIXELS,
        }
    })?;
    let mut out = Vec::with_capacity(pixel_count);
    for px in rgb.as_chunks::<{ BYTES_PER_RGB_PIXEL as usize }>().0 {
        out.push(rgb_pixel_luma(px[0], px[1], px[2]));
    }
    Ok(out)
}

fn interleaved_to_roi_downscaled_luma(
    bytes: &[u8],
    dims: FrameDims,
    channels: usize,
) -> Result<(RoiHorizontalLayout, Vec<u8>), StitchError> {
    let expected = dims.pixel_count() * (channels as u64);
    let actual = bytes.len() as u64;
    if actual != expected {
        return Err(StitchError::InvalidBufferLength { expected, actual });
    }

    let layout = RoiHorizontalLayout::for_width(dims.width())?;
    let ds_w = layout.ds_width() as usize;
    let h = dims.height() as usize;
    let out_len = layout.luma_len(dims.height())?;
    let mut out = vec![0u8; out_len];

    let src_row_bytes = (dims.width() as usize) * channels;
    for y in 0..h {
        let src_row = &bytes[y * src_row_bytes..(y + 1) * src_row_bytes];
        let dst_row = &mut out[y * ds_w..(y + 1) * ds_w];
        downsample_interleaved_row_to_roi_luma(src_row, channels, layout, dst_row);
    }

    Ok((layout, out))
}

/// Converts a full-frame packed RGBA32 buffer (`width * height * 4`) to a full-width ROI
/// BT.601 grayscale luma buffer covering `[roi_start .. roi_start + roi_width)` for every row
/// `0..height`, reusing `out`'s allocation.
///
/// Validates `rgba.len() == dims.rgba_frame_bytes()` and output dimensions before mutating `out`.
pub fn rgba_to_full_roi_luma_into(
    rgba: &[u8],
    dims: FrameDims,
    out: &mut Vec<u8>,
) -> Result<RoiHorizontalLayout, StitchError> {
    let expected = dims.rgba_frame_bytes();
    let actual = rgba.len() as u64;
    if actual != expected {
        return Err(StitchError::InvalidBufferLength { expected, actual });
    }

    let layout = RoiHorizontalLayout::for_width(dims.width())?;
    let out_len_u64 = u64::from(layout.roi_width())
        .checked_mul(u64::from(dims.height()))
        .ok_or(StitchError::InvalidDimension {
            width: layout.roi_width(),
            height: dims.height(),
        })?;
    let out_len = usize::try_from(out_len_u64).map_err(|_| StitchError::InvalidDimension {
        width: layout.roi_width(),
        height: dims.height(),
    })?;

    out.clear();
    out.reserve(out_len);

    let w = dims.width() as usize;
    let h = dims.height() as usize;
    let roi_start = layout.roi_start() as usize;
    let roi_w = layout.roi_width() as usize;
    let src_row_bytes = w * (BYTES_PER_RGBA_PIXEL as usize);
    let roi_byte_start = roi_start * (BYTES_PER_RGBA_PIXEL as usize);
    let roi_byte_end = (roi_start + roi_w) * (BYTES_PER_RGBA_PIXEL as usize);

    for y in 0..h {
        let row_offset = y * src_row_bytes;
        let roi_row = &rgba[row_offset + roi_byte_start..row_offset + roi_byte_end];
        for px in roi_row.as_chunks::<{ BYTES_PER_RGBA_PIXEL as usize }>().0 {
            out.push(rgb_pixel_luma(px[0], px[1], px[2]));
        }
    }

    debug_assert_eq!(out.len(), out_len);
    Ok(layout)
}

/// Converts a full-frame packed RGBA32 buffer (`width * height * 4`) to a `4×`-horizontally-
/// downscaled ROI grayscale luma buffer (`layout.ds_width × height`).
pub fn rgba_to_roi_downscaled_luma(
    rgba: &[u8],
    dims: FrameDims,
) -> Result<(RoiHorizontalLayout, Vec<u8>), StitchError> {
    interleaved_to_roi_downscaled_luma(rgba, dims, BYTES_PER_RGBA_PIXEL as usize)
}

/// Converts a full-frame packed RGB24 buffer (`width * height * 3`) to a `4×`-horizontally-
/// downscaled ROI grayscale luma buffer (`layout.ds_width × height`).
pub fn rgb_to_roi_downscaled_luma(
    rgb: &[u8],
    dims: FrameDims,
) -> Result<(RoiHorizontalLayout, Vec<u8>), StitchError> {
    interleaved_to_roi_downscaled_luma(rgb, dims, BYTES_PER_RGB_PIXEL as usize)
}

#[derive(Debug, Clone, Copy)]
enum RowKind {
    OpaqueStatic,
    FrostedAnchor,
    FrostedBlurPadding,
    Moving,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct RowMetrics {
    pixel_mad: f32,
    static_pixel_fraction: f32,
    edge_mad: f32,
    edge_energy: f32,
}

impl RowMetrics {
    const fn to_stop_reason(self, y: u32) -> ChromeStopReason {
        ChromeStopReason {
            y,
            pixel_mad: self.pixel_mad,
            static_pixel_fraction: self.static_pixel_fraction,
            edge_mad: self.edge_mad,
            edge_energy: self.edge_energy,
        }
    }
}

/// Computes the central-band (`[height/4 .. 3*height/4)`) MAD between two
/// `4×`-horizontally-downscaled ROI grayscale luma frames of layout `layout × height`.
pub fn roi_central_band_mad(
    a: &[u8],
    b: &[u8],
    layout: RoiHorizontalLayout,
    height: u32,
) -> Result<f32, StitchError> {
    if height == 0 {
        return Err(StitchError::InvalidDimension {
            width: layout.ds_width(),
            height: 0,
        });
    }
    let expected = layout.luma_len(height)?;
    if a.len() != expected {
        return Err(StitchError::InvalidBufferLength {
            expected: expected as u64,
            actual: a.len() as u64,
        });
    }
    if b.len() != expected {
        return Err(StitchError::InvalidBufferLength {
            expected: expected as u64,
            actual: b.len() as u64,
        });
    }
    let ds_w = layout.ds_width() as usize;
    Ok(central_band_mad_roi(a, b, ds_w, 0, ds_w, height as usize))
}

fn central_band_mad_roi(
    a: &[u8],
    b: &[u8],
    frame_width: usize,
    x0: usize,
    x1: usize,
    height: usize,
) -> f32 {
    let h_u64 = height as u64;
    let y0 = (h_u64 / 4) as usize;
    let y1 = ((h_u64 * 3) / 4).max((y0 as u64) + 1).min(h_u64) as usize;

    let mut sum_diff: u64 = 0;
    let mut count: u64 = 0;
    for y in y0..y1 {
        let row_start = y * frame_width;
        let ra = &a[row_start + x0..row_start + x1];
        let rb = &b[row_start + x0..row_start + x1];
        for (&pa, &pb) in ra.iter().zip(rb.iter()) {
            sum_diff += u64::from(pa.abs_diff(pb));
        }
        count += (x1 - x0) as u64;
    }

    if count == 0 {
        0.0
    } else {
        (sum_diff as f64 / count as f64) as f32
    }
}

fn median_f32(values: &mut [f32]) -> f32 {
    debug_assert!(!values.is_empty());
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        0.5 * (values[mid - 1] + values[mid])
    }
}

fn percentile_20_f32(values: &mut [f32]) -> f32 {
    debug_assert!(!values.is_empty());
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = (values.len() / 5).min(values.len() - 1);
    values[idx]
}

fn percentile_80_f32(values: &mut [f32]) -> f32 {
    debug_assert!(!values.is_empty());
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = values.len() - 1 - (values.len() / 5).min(values.len() - 1);
    values[idx]
}

fn median_u8(values: &mut [u8]) -> u8 {
    debug_assert!(!values.is_empty());
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len() % 2 == 1 {
        values[mid]
    } else {
        ((u16::from(values[mid - 1]) + u16::from(values[mid])) / 2) as u8
    }
}

fn slice_mad(a: &[u8], b: &[u8]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut sum: u64 = 0;
    for (&pa, &pb) in a[..len].iter().zip(b[..len].iter()) {
        sum += u64::from(pa.abs_diff(pb));
    }
    (sum as f64 / len as f64) as f32
}

fn frame_mean_luma(luma: &[u8]) -> f32 {
    if luma.is_empty() {
        return 0.0;
    }
    let sum: u64 = luma.iter().map(|&v| u64::from(v)).sum();
    (sum as f64 / luma.len() as f64) as f32
}

fn compute_median_region(
    frames: &[ProbeLumaFrame<'_>],
    indices: &[usize],
    byte_start: usize,
    byte_len: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; byte_len];
    let mut samples = Vec::with_capacity(indices.len());
    for (offset, dst) in out.iter_mut().enumerate() {
        samples.clear();
        let idx = byte_start + offset;
        for &fi in indices {
            samples.push(frames[fi].luma[idx]);
        }
        *dst = median_u8(&mut samples);
    }
    out
}

struct StableBorderBand {
    band_start_row: usize,
    band_h: usize,
    row_width: usize,
    ref_bytes: Vec<u8>,
    stable_rows: Vec<usize>,
    stable_ref_mean_luma: f32,
    bright_glyph_offsets: Vec<usize>,
    min_glyph_pixels: usize,
}

impl StableBorderBand {
    fn analyze(
        frames: &[ProbeLumaFrame<'_>],
        mid_indices: &[usize],
        band_start_row: usize,
        band_h: usize,
        row_width: usize,
        frame_height: usize,
    ) -> Self {
        let band_byte_start = band_start_row * row_width;
        let band_bytes = band_h * row_width;
        let ref_bytes = compute_median_region(frames, mid_indices, band_byte_start, band_bytes);
        let min_stable_rows = (frame_height / 100).max(2);
        let min_glyph_pixels = (row_width * min_stable_rows / 50).max(4);

        let mut candidate_rows = Vec::with_capacity(band_h);
        let mut row_mads = Vec::with_capacity(mid_indices.len());
        for r in 0..band_h {
            row_mads.clear();
            let ref_row = &ref_bytes[r * row_width..(r + 1) * row_width];
            let frame_row_start = (band_start_row + r) * row_width;
            for &fi in mid_indices {
                let frame_row = &frames[fi].luma[frame_row_start..frame_row_start + row_width];
                row_mads.push(slice_mad(frame_row, ref_row));
            }
            if percentile_80_f32(&mut row_mads) <= AUTOTRIM_BORDER_STABLE_MAD {
                candidate_rows.push(r);
            }
        }

        // Retain only rows belonging to contiguous runs of `>= min_stable_rows`, preventing
        // scattered whitespace lines between scrolling cards from impersonating a static chrome bar.
        let mut stable_rows = Vec::with_capacity(candidate_rows.len());
        let mut run_start = 0usize;
        while run_start < candidate_rows.len() {
            let mut run_end = run_start + 1;
            while run_end < candidate_rows.len()
                && candidate_rows[run_end] == candidate_rows[run_end - 1] + 1
            {
                run_end += 1;
            }
            if run_end - run_start >= min_stable_rows {
                stable_rows.extend_from_slice(&candidate_rows[run_start..run_end]);
            }
            run_start = run_end;
        }

        // Verify the combined stable-row mask stays within `AUTOTRIM_BORDER_STABLE_MAD` across
        // >= 80% of middle-session frames so `has_stable()` implies `session_eff_mad <= 6.0`.
        if !stable_rows.is_empty() {
            let mut eff_mads = Vec::with_capacity(mid_indices.len());
            let total_cols = (stable_rows.len() * row_width) as u64;
            for &fi in mid_indices {
                let frame_luma = frames[fi].luma;
                let mut sum_diff: u64 = 0;
                for &r in &stable_rows {
                    let ref_off = r * row_width;
                    let frame_off = (band_start_row + r) * row_width;
                    for (&pa, &pb) in frame_luma[frame_off..frame_off + row_width]
                        .iter()
                        .zip(ref_bytes[ref_off..ref_off + row_width].iter())
                    {
                        sum_diff += u64::from(pa.abs_diff(pb));
                    }
                }
                eff_mads.push((sum_diff as f64 / total_cols as f64) as f32);
            }
            if percentile_80_f32(&mut eff_mads) > AUTOTRIM_BORDER_STABLE_MAD {
                stable_rows.clear();
            }
        }

        let mut stable_ref_mean_luma = 0.0f32;
        let mut bright_glyph_offsets = Vec::new();
        if !stable_rows.is_empty() {
            let mut sum: u64 = 0;
            let count = (stable_rows.len() * row_width) as u64;
            for &r in &stable_rows {
                let row = &ref_bytes[r * row_width..(r + 1) * row_width];
                sum += row.iter().map(|&v| u64::from(v)).sum::<u64>();
            }
            stable_ref_mean_luma = (sum as f64 / count as f64) as f32;

            if stable_ref_mean_luma < AUTOTRIM_MIN_BRIGHT_BORDER_LUMA {
                for &r in &stable_rows {
                    let row_offset = r * row_width;
                    for x in 0..row_width {
                        let offset = row_offset + x;
                        if ref_bytes[offset] >= AUTOTRIM_BRIGHT_GLYPH_LUMA {
                            bright_glyph_offsets.push(offset);
                        }
                    }
                }
            }
        }

        Self {
            band_start_row,
            band_h,
            row_width,
            ref_bytes,
            stable_rows,
            stable_ref_mean_luma,
            bright_glyph_offsets,
            min_glyph_pixels,
        }
    }

    const fn has_stable(&self) -> bool {
        !self.stable_rows.is_empty()
    }

    fn band_slice<'a>(&self, frame_luma: &'a [u8]) -> &'a [u8] {
        let start = self.band_start_row * self.row_width;
        let len = self.band_h * self.row_width;
        &frame_luma[start..start + len]
    }

    fn effective_mad_between(&self, a_band: &[u8], b_band: &[u8]) -> f32 {
        if !self.has_stable() {
            return slice_mad(a_band, b_band);
        }
        let mut sum_diff: u64 = 0;
        let mut count: u64 = 0;
        for &r in &self.stable_rows {
            let start = r * self.row_width;
            let end = start + self.row_width;
            for (&pa, &pb) in a_band[start..end].iter().zip(b_band[start..end].iter()) {
                sum_diff += u64::from(pa.abs_diff(pb));
            }
            count += self.row_width as u64;
        }
        if count == 0 {
            0.0
        } else {
            (sum_diff as f64 / count as f64) as f32
        }
    }

    fn effective_mad_against_ref(&self, frame_luma: &[u8]) -> f32 {
        self.effective_mad_between(self.band_slice(frame_luma), &self.ref_bytes)
    }

    fn effective_pair_mad(&self, a_luma: &[u8], b_luma: &[u8]) -> f32 {
        self.effective_mad_between(self.band_slice(a_luma), self.band_slice(b_luma))
    }

    /// Returns `true` when this intact stable border can reliably prove that no global dimming
    /// scrim occurred between `a_band` and `b_band` (either because the stable border itself is
    /// bright enough for a dimming scrim to exceed `AUTOTRIM_BORDER_STABLE_MAD`, or—for OLED
    /// near-black chrome—because enough bright foreground glyphs inside the stable rows stayed
    /// un-dimmed).
    fn proves_no_dimming_between(&self, a_band: &[u8], b_band: &[u8]) -> bool {
        if !self.has_stable() {
            return false;
        }
        if self.stable_ref_mean_luma >= AUTOTRIM_MIN_BRIGHT_BORDER_LUMA {
            return true;
        }
        if self.bright_glyph_offsets.len() < self.min_glyph_pixels {
            return false;
        }
        let mut sum_diff: u64 = 0;
        for &offset in &self.bright_glyph_offsets {
            sum_diff += u64::from(a_band[offset].abs_diff(b_band[offset]));
        }
        let glyph_mad = (sum_diff as f64 / self.bright_glyph_offsets.len() as f64) as f32;
        glyph_mad <= AUTOTRIM_BORDER_STABLE_MAD
    }

    fn proves_no_dimming_against_ref(&self, frame_luma: &[u8]) -> bool {
        self.proves_no_dimming_between(self.band_slice(frame_luma), &self.ref_bytes)
    }

    fn proves_no_dimming_for_pair(&self, a_luma: &[u8], b_luma: &[u8]) -> bool {
        self.proves_no_dimming_between(self.band_slice(a_luma), self.band_slice(b_luma))
    }
}

/// Automatically detects leading/trailing out-of-session scene cuts (e.g. Control Center
/// dismissal, OLED dark-mode dimmed "Stop Recording" sheet, or Dynamic Island Stop expansion)
/// on `4×`-downscaled ROI probe frames.
///
/// - Selects canonical middle-session frames strictly by timestamp fraction `[0.25..0.75]`.
/// - Identifies per-row stable chrome masks inside the top 12% and bottom 15% bands so realistic
///   `< 15%` iPhone chrome heights preserve legitimate light↔dark scrolling content.
/// - Guards against pure-black OLED chrome falsely suppressing dark-mode dimming while still
///   protecting dark-mode scrolling when bright status glyphs stay un-dimmed.
/// - Never trims `> 35%` from either end and always preserves at least `2` clean frames.
pub fn detect_auto_trim(
    layout: RoiHorizontalLayout,
    height: u32,
    frames: &[ProbeLumaFrame<'_>],
    first_ts_us: u64,
    duration_us: u64,
) -> Result<AutoTrimResult, StitchError> {
    if height == 0 {
        return Err(StitchError::InvalidDimension {
            width: layout.ds_width(),
            height,
        });
    }
    if first_ts_us >= duration_us {
        return Err(StitchError::InvalidTrimRange {
            start_us: first_ts_us,
            end_us: duration_us,
            duration_us,
        });
    }
    if frames.len() < 2 {
        return Err(StitchError::InsufficientFramesInTrimRange {
            frame_count: frames.len() as u32,
        });
    }
    if frames.windows(2).any(|w| w[0].timestamp_us > w[1].timestamp_us) {
        return Err(StitchError::InvalidConfig(
            "probe frame timestamps must be monotonically non-decreasing".to_owned(),
        ));
    }

    let expected_len = layout.luma_len(height)?;
    for frame in frames {
        if frame.luma.len() != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len as u64,
                actual: frame.luma.len() as u64,
            });
        }
    }

    let w = layout.ds_width() as usize;
    let h = height as usize;
    let h_u64 = u64::from(height);
    let top_h = ((h_u64 * AUTOTRIM_TOP_BORDER_PCT) / 100).max(1).min(h_u64) as usize;
    let bottom_h = ((h_u64 * AUTOTRIM_BOTTOM_BORDER_PCT) / 100)
        .max(1)
        .min(h_u64) as usize;
    let top_pill_h = ((h_u64 * AUTOTRIM_TOP_PILL_PCT) / 100)
        .max(1)
        .min(top_h as u64) as usize;
    let top_pill_bytes = top_pill_h * w;
    let central_y0 = (h_u64 / 4) as usize;
    let central_y1 = ((h_u64 * 3) / 4)
        .max((central_y0 as u64) + 1)
        .min(h_u64) as usize;
    let central_start = central_y0 * w;
    let central_end = central_y1 * w;

    // 1. Select canonical middle-session frames strictly by timestamp fraction [0.25..0.75].
    let span_us = duration_us - first_ts_us;
    let mid_start_us = first_ts_us + span_us / 4;
    let mid_end_us = first_ts_us + ((u128::from(span_us) * 3) / 4) as u64;

    let mut mid_indices: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter_map(|(idx, f)| {
            if f.timestamp_us >= mid_start_us && f.timestamp_us <= mid_end_us {
                Some(idx)
            } else {
                None
            }
        })
        .collect();
    if mid_indices.len() < 2 {
        let mid_us = first_ts_us + span_us / 2;
        let mut by_dist: Vec<(u64, usize)> = frames
            .iter()
            .enumerate()
            .map(|(idx, f)| (f.timestamp_us.abs_diff(mid_us), idx))
            .collect();
        by_dist.sort_by_key(|&(dist, idx)| (dist, idx));
        mid_indices.clear();
        mid_indices.push(by_dist[0].1);
        mid_indices.push(by_dist[1].1);
        mid_indices.sort_unstable();
    }

    // 2. Compute per-frame mean luma, per-row stable border masks, and canonical references.
    let mean_lumas: Vec<f32> = frames.iter().map(|f| frame_mean_luma(f.luma)).collect();
    let mut mid_lumas: Vec<f32> = mid_indices.iter().map(|&i| mean_lumas[i]).collect();
    let session_luma = median_f32(&mut mid_lumas);
    let mut mid_luma_devs: Vec<f32> = mid_indices
        .iter()
        .map(|&i| (mean_lumas[i] - session_luma).abs())
        .collect();
    let session_luma_mad = median_f32(&mut mid_luma_devs);

    let top_band = StableBorderBand::analyze(frames, &mid_indices, 0, top_h, w, h);
    let bottom_band = StableBorderBand::analyze(frames, &mid_indices, h - bottom_h, bottom_h, w, h);

    let mut mid_eff_top_mads: Vec<f32> = mid_indices
        .iter()
        .map(|&i| top_band.effective_mad_against_ref(frames[i].luma))
        .collect();
    let session_eff_top_mad = percentile_80_f32(&mut mid_eff_top_mads);

    let mut mid_eff_bottom_mads: Vec<f32> = mid_indices
        .iter()
        .map(|&i| bottom_band.effective_mad_against_ref(frames[i].luma))
        .collect();
    let session_eff_bottom_mad = percentile_80_f32(&mut mid_eff_bottom_mads);

    let session_top_pill_mad = if !top_band.has_stable() {
        let mut mid_pill_mads: Vec<f32> = mid_indices
            .iter()
            .map(|&i| {
                slice_mad(
                    &frames[i].luma[..top_pill_bytes],
                    &top_band.ref_bytes[..top_pill_bytes],
                )
            })
            .collect();
        median_f32(&mut mid_pill_mads)
    } else {
        0.0
    };

    let dim_threshold = AUTOTRIM_GLOBAL_DIM_THRESHOLD.max(2.5 * session_luma_mad);
    let top_both_threshold =
        AUTOTRIM_BOTH_BORDERS_MIN_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_eff_top_mad);
    let bottom_both_threshold =
        AUTOTRIM_BOTH_BORDERS_MIN_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_eff_bottom_mad);
    let top_single_threshold =
        AUTOTRIM_SINGLE_BORDER_SPIKE_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_eff_top_mad);
    let bottom_single_threshold =
        AUTOTRIM_SINGLE_BORDER_SPIKE_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_eff_bottom_mad);

    // 3. Classify each frame against the canonical session.
    let max_trim_us = ((u128::from(span_us) * AUTOTRIM_MAX_TRIM_PCT) / 100) as u64;
    let max_lead_ts_us = first_ts_us.saturating_add(max_trim_us);
    let min_trail_ts_us = duration_us.saturating_sub(max_trim_us);

    let has_any_stable_border = top_band.has_stable() || bottom_band.has_stable();
    let mut frame_reasons = vec![TrimReason::None; frames.len()];
    for (k, frame) in frames.iter().enumerate() {
        let in_boundary_window =
            frame.timestamp_us <= max_lead_ts_us || frame.timestamp_us >= min_trail_ts_us;
        if !in_boundary_window {
            continue;
        }

        let eff_top_mad = top_band.effective_mad_against_ref(frame.luma);
        let eff_bottom_mad = bottom_band.effective_mad_against_ref(frame.luma);

        let top_intact = top_band.has_stable() && eff_top_mad <= AUTOTRIM_BORDER_STABLE_MAD;
        let bottom_intact =
            bottom_band.has_stable() && eff_bottom_mad <= AUTOTRIM_BORDER_STABLE_MAD;
        let all_stable_intact = has_any_stable_border
            && (!top_band.has_stable() || top_intact)
            && (!bottom_band.has_stable() || bottom_intact);

        let is_darkening = mean_lumas[k] < session_luma;
        let brightness_proof_ok = if is_darkening {
            (top_intact && top_band.proves_no_dimming_against_ref(frame.luma))
                || (bottom_intact && bottom_band.proves_no_dimming_against_ref(frame.luma))
        } else {
            true
        };
        // Scoped light<->dark content guard: suppresses ONLY global dimming (`is_dimmed`),
        // never short-circuiting `both_borders` or `single_border` (e.g. Dynamic Island pill
        // expansion on a frosted top bar when the bottom bar is opaque).
        let dimming_guard_holds = all_stable_intact && brightness_proof_ok;

        let luma_diff = (mean_lumas[k] - session_luma).abs();
        let is_abs_dimmed = luma_diff > dim_threshold;
        let is_dark_rel_dimmed = is_darkening
            && luma_diff >= AUTOTRIM_DARK_REL_MIN_DIFF
            && luma_diff >= 2.5 * session_luma_mad
            && (luma_diff / session_luma.max(1.0)) >= AUTOTRIM_DARK_REL_DROP_FRAC;
        let is_dimmed = !dimming_guard_holds && (is_abs_dimmed || is_dark_rel_dimmed);

        let both_borders =
            eff_top_mad > top_both_threshold && eff_bottom_mad > bottom_both_threshold;

        let frosted_top_pill_spike = if !top_band.has_stable() {
            let top_pill_mad = slice_mad(
                &frame.luma[..top_pill_bytes],
                &top_band.ref_bytes[..top_pill_bytes],
            );
            top_pill_mad > AUTOTRIM_SINGLE_BORDER_SPIKE_MAD
                && top_pill_mad > AUTOTRIM_BOTH_BORDERS_SCALE * session_top_pill_mad
        } else {
            false
        };
        let single_border = (top_band.has_stable() && eff_top_mad > top_single_threshold)
            || (bottom_band.has_stable() && eff_bottom_mad > bottom_single_threshold)
            || frosted_top_pill_spike;

        frame_reasons[k] = if is_dimmed {
            TrimReason::GlobalDimming
        } else if both_borders {
            TrimReason::BothBordersChanged
        } else if single_border {
            TrimReason::BorderChange
        } else {
            TrimReason::None
        };
    }

    // 4. Compute consecutive pair metrics for diagnostics using the exact same stable border masks
    //    and OLED brightness/glyph proof as Step 3.
    let mut pairs = Vec::with_capacity(frames.len() - 1);
    for i in 0..(frames.len() - 1) {
        let a = frames[i].luma;
        let b = frames[i + 1].luma;
        let central_mad = slice_mad(&a[central_start..central_end], &b[central_start..central_end]);
        let top_mad = top_band.effective_pair_mad(a, b);
        let bottom_mad = bottom_band.effective_pair_mad(a, b);
        let luma_shift = mean_lumas[i + 1] - mean_lumas[i];

        let transition_in_out =
            (frame_reasons[i] != TrimReason::None) != (frame_reasons[i + 1] != TrimReason::None);
        let top_intact_pair = top_band.has_stable() && top_mad <= AUTOTRIM_BORDER_STABLE_MAD;
        let bottom_intact_pair =
            bottom_band.has_stable() && bottom_mad <= AUTOTRIM_BORDER_STABLE_MAD;
        let all_stable_intact_pair = has_any_stable_border
            && (!top_band.has_stable() || top_intact_pair)
            && (!bottom_band.has_stable() || bottom_intact_pair);
        let pair_brightness_proof_ok = if luma_shift < 0.0 {
            (top_intact_pair && top_band.proves_no_dimming_for_pair(a, b))
                || (bottom_intact_pair && bottom_band.proves_no_dimming_for_pair(a, b))
        } else {
            true
        };
        let borders_intact_pair = all_stable_intact_pair && pair_brightness_proof_ok;

        let pair_luma_diff = luma_shift.abs();
        let is_pair_abs_dim = pair_luma_diff > dim_threshold;
        let is_pair_dark_rel_dim = luma_shift < 0.0
            && pair_luma_diff >= AUTOTRIM_DARK_REL_MIN_DIFF
            && pair_luma_diff >= 2.5 * session_luma_mad
            && (pair_luma_diff / mean_lumas[i].max(1.0)) >= AUTOTRIM_DARK_REL_DROP_FRAC;
        let sharp_pair_cut = (!borders_intact_pair && (is_pair_abs_dim || is_pair_dark_rel_dim))
            || (top_mad > top_both_threshold && bottom_mad > bottom_both_threshold);

        pairs.push(ProbePairMetrics {
            t0_us: frames[i].timestamp_us,
            t1_us: frames[i + 1].timestamp_us,
            central_mad,
            top_mad,
            bottom_mad,
            luma_shift,
            is_scene_cut: transition_in_out || sharp_pair_cut,
        });
    }

    // 5. Walk inward from start and end, strictly enforcing <= 35% trim and >= 2 clean frames.
    let mut clean_start_idx = 0usize;
    let mut leading_trimmed = false;
    let mut start_reason = TrimReason::None;
    for (k, &reason) in frame_reasons.iter().enumerate() {
        if reason == TrimReason::None {
            break;
        }
        if frames[k].timestamp_us > max_lead_ts_us {
            break;
        }
        if frames.len() - (k + 1) < 2 {
            break;
        }
        if !leading_trimmed {
            start_reason = reason;
        }
        leading_trimmed = true;
        clean_start_idx = k + 1;
    }

    let mut clean_end_idx = frames.len();
    let mut trailing_trimmed = false;
    let mut end_reason = TrimReason::None;
    for k in (0..frames.len()).rev() {
        let reason = frame_reasons[k];
        if reason == TrimReason::None {
            break;
        }
        if frames[k].timestamp_us < min_trail_ts_us {
            break;
        }
        if k < clean_start_idx + 2 {
            break;
        }
        if !trailing_trimmed {
            end_reason = reason;
        }
        trailing_trimmed = true;
        clean_end_idx = k;
    }

    // Advance/back off by 1 extra safety margin frame when trimmed and still within limits.
    if leading_trimmed
        && clean_end_idx - clean_start_idx > 2
        && frame_reasons[clean_start_idx + 1] == TrimReason::None
        && frames[clean_start_idx + 1].timestamp_us <= max_lead_ts_us
    {
        clean_start_idx += 1;
    }
    if trailing_trimmed
        && clean_end_idx - clean_start_idx > 2
        && frame_reasons[clean_end_idx - 2] == TrimReason::None
        && frames[clean_end_idx - 2].timestamp_us >= min_trail_ts_us
    {
        clean_end_idx -= 1;
    }

    let trim_start_us = if leading_trimmed {
        frames[clean_start_idx]
            .timestamp_us
            .clamp(first_ts_us, max_lead_ts_us)
    } else {
        first_ts_us
    };
    let trim_end_us = if trailing_trimmed {
        frames[clean_end_idx - 1]
            .timestamp_us
            .clamp(min_trail_ts_us, duration_us)
    } else {
        duration_us
    };

    debug_assert!(trim_start_us < trim_end_us);

    Ok(AutoTrimResult {
        trim_start_us,
        trim_end_us,
        start_reason,
        end_reason,
        clean_start_idx,
        clean_end_idx,
        pairs,
    })
}

fn classify_row(m: RowMetrics) -> RowKind {
    if m.pixel_mad <= OPAQUE_ROW_MAD_THRESHOLD
        || m.static_pixel_fraction >= OPAQUE_STATIC_FRACTION_THRESHOLD
    {
        return RowKind::OpaqueStatic;
    }

    if m.pixel_mad <= FROSTED_MAX_PIXEL_MAD {
        if m.edge_energy >= FROSTED_MIN_EDGE_ENERGY
            && m.edge_mad <= (m.edge_energy * 0.25).min(FROSTED_MAX_EDGE_MAD)
        {
            return RowKind::FrostedAnchor;
        }
        if m.edge_energy < FROSTED_MIN_EDGE_ENERGY && m.edge_mad <= FROSTED_PADDING_EDGE_MAD {
            return RowKind::FrostedBlurPadding;
        }
    }

    RowKind::Moving
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScanExtent {
    confirmed: usize,
    stop_offset: usize,
}

/// Scans inward along an iterator of `RowKind`s from either top or bottom edge.
///
/// Consumes opaque static rows and frosted-chrome rows. Unanchored `FrostedBlurPadding` rows
/// remain pending (leaving `confirmed` unchanged) until confirmed by a subsequent `FrostedAnchor`
/// or `OpaqueStatic` row before hitting `Moving`. `OpaqueStatic` confirms leading pending blur
/// (e.g., frosted iOS top margin above Dynamic Island / opaque status bar, or opaque status bar +
/// frosted nav bar + solid hairline) without setting `saw_frosted_anchor`, so trailing unanchored
/// blur (`OpaqueStatic -> FrostedBlurPadding -> Moving`) still stops strictly at `OpaqueStatic`.
fn scan_chrome_extent(kinds: impl Iterator<Item = RowKind>, max_rows: usize) -> ScanExtent {
    let mut confirmed = 0usize;
    let mut saw_frosted_anchor = false;
    let mut stop_offset: Option<usize> = None;

    for (idx, kind) in kinds.enumerate() {
        if idx >= max_rows {
            break;
        }
        match kind {
            RowKind::OpaqueStatic => {
                confirmed = idx + 1;
            }
            RowKind::FrostedAnchor => {
                saw_frosted_anchor = true;
                confirmed = idx + 1;
            }
            RowKind::FrostedBlurPadding => {
                if saw_frosted_anchor {
                    confirmed = idx + 1;
                }
            }
            RowKind::Moving => {
                stop_offset = Some(idx);
                break;
            }
        }
    }

    ScanExtent {
        confirmed,
        stop_offset: stop_offset.unwrap_or(confirmed),
    }
}

fn compute_pair_metrics_strided(
    prev: &[u8],
    curr: &[u8],
    frame_width: usize,
    x0: usize,
    x1: usize,
    height_u32: u32,
) -> ChromePairMetrics {
    debug_assert!(frame_width > 0 && x0 < x1 && x1 <= frame_width && height_u32 > 0);

    let height = height_u32 as usize;
    let roi_w = x1 - x0;
    let edge_w = roi_w.saturating_sub(1);

    let h_u64 = u64::from(height_u32);
    let central_y0 = (h_u64 / 4) as usize;
    let central_y1 = ((h_u64 * 3) / 4)
        .max((central_y0 as u64) + 1)
        .min(h_u64) as usize;

    let mut central_sum_diff: u64 = 0;
    let mut central_count: u64 = 0;
    let mut rows = Vec::with_capacity(height);

    for y in 0..height {
        let row_start = y * frame_width;
        let ra = &prev[row_start + x0..row_start + x1];
        let rb = &curr[row_start + x0..row_start + x1];

        let mut pix_diff_sum: u64 = 0;
        let mut static_cols: u64 = 0;
        for (&pa, &pb) in ra.iter().zip(rb.iter()) {
            let d = pa.abs_diff(pb);
            pix_diff_sum += u64::from(d);
            if d <= OPAQUE_STATIC_PIXEL_DIFF {
                static_cols += 1;
            }
        }

        if y >= central_y0 && y < central_y1 {
            central_sum_diff += pix_diff_sum;
            central_count += roi_w as u64;
        }

        let pixel_mad = (pix_diff_sum as f64 / roi_w as f64) as f32;
        let static_pixel_fraction = (static_cols as f64 / roi_w as f64) as f32;

        let (edge_mad, edge_energy) = if edge_w > 0 {
            let mut edge_diff_sum: u64 = 0;
            let mut edge_energy_sum: u64 = 0;
            for x in 0..edge_w {
                let ga = i32::from(ra[x + 1]) - i32::from(ra[x]);
                let gb = i32::from(rb[x + 1]) - i32::from(rb[x]);
                edge_diff_sum += u64::from(ga.abs_diff(gb));
                edge_energy_sum += u64::from(ga.unsigned_abs()) + u64::from(gb.unsigned_abs());
            }
            (
                (edge_diff_sum as f64 / edge_w as f64) as f32,
                (edge_energy_sum as f64 / (2.0 * edge_w as f64)) as f32,
            )
        } else {
            (0.0, 0.0)
        };

        rows.push(RowMetrics {
            pixel_mad,
            static_pixel_fraction,
            edge_mad,
            edge_energy,
        });
    }

    let central_mad = if central_count == 0 {
        0.0
    } else {
        (central_sum_diff as f64 / central_count as f64) as f32
    };

    debug_assert_eq!(rows.len(), height);
    ChromePairMetrics {
        height: height_u32,
        central_mad,
        rows,
    }
}

/// Computes exact full-width central-band MAD and per-row chrome metrics between two consecutive
/// packed ROI luma frames (`roi_width × height`).
pub fn compute_chrome_pair_metrics(
    prev_roi_luma: &[u8],
    curr_roi_luma: &[u8],
    roi_width: u32,
    height: u32,
) -> Result<ChromePairMetrics, StitchError> {
    if roi_width == 0 || height == 0 {
        return Err(StitchError::InvalidDimension {
            width: roi_width,
            height,
        });
    }

    let expected = u64::from(roi_width)
        .checked_mul(u64::from(height))
        .ok_or(StitchError::InvalidDimension {
            width: roi_width,
            height,
        })?;
    let prev_actual = prev_roi_luma.len() as u64;
    if prev_actual != expected {
        return Err(StitchError::InvalidBufferLength {
            expected,
            actual: prev_actual,
        });
    }
    let curr_actual = curr_roi_luma.len() as u64;
    if curr_actual != expected {
        return Err(StitchError::InvalidBufferLength {
            expected,
            actual: curr_actual,
        });
    }

    let roi_w = roi_width as usize;
    Ok(compute_pair_metrics_strided(
        prev_roi_luma,
        curr_roi_luma,
        roi_w,
        0,
        roi_w,
        height,
    ))
}

/// Detects static top and bottom UI chrome from precomputed full-width consecutive
/// [`ChromePairMetrics`].
pub fn detect_chrome_from_pairs(
    height_u32: u32,
    pairs: &[ChromePairMetrics],
) -> Result<ChromeDetection, StitchError> {
    if height_u32 < MIN_ACTIVE_BAND_PX {
        return Err(StitchError::InvalidCropBand {
            top: 0,
            bottom: height_u32,
            frame_height: height_u32,
            min_active_band_px: MIN_ACTIVE_BAND_PX,
        });
    }

    if pairs.is_empty() {
        return Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 });
    }

    for (idx, pair) in pairs.iter().enumerate() {
        if pair.height != height_u32 {
            return Err(StitchError::InvalidConfig(format!(
                "chrome pair {idx} height ({}) does not match expected frame height ({height_u32})",
                pair.height
            )));
        }
        debug_assert_eq!(pair.rows.len(), height_u32 as usize);
    }

    let total_pairs = pairs.len();
    let mut moving_pair_indices = Vec::with_capacity(total_pairs);
    for (i, pair) in pairs.iter().enumerate() {
        if pair.central_mad >= PAIR_MOTION_THRESHOLD {
            moving_pair_indices.push(i);
        }
    }

    let moving_pairs = moving_pair_indices.len();
    if moving_pairs == 0 {
        return Ok(ChromeDetection {
            crop: CropBand::full_frame(height_u32)?,
            moving_pairs: 0,
            total_pairs,
            top_stop_reason: None,
            bottom_stop_reason: None,
        });
    }

    let height = height_u32 as usize;
    let mut pair_pix_mads = Vec::with_capacity(moving_pairs);
    let mut pair_static_fracs = Vec::with_capacity(moving_pairs);
    let mut pair_edge_mads = Vec::with_capacity(moving_pairs);
    let mut pair_edge_energies = Vec::with_capacity(moving_pairs);
    let mut row_metrics = Vec::with_capacity(height);
    let mut row_kinds = Vec::with_capacity(height);

    #[allow(clippy::needless_range_loop)]
    for y in 0..height {
        pair_pix_mads.clear();
        pair_static_fracs.clear();
        pair_edge_mads.clear();
        pair_edge_energies.clear();

        for &pair_idx in &moving_pair_indices {
            let row = pairs[pair_idx].rows[y];
            pair_pix_mads.push(row.pixel_mad);
            pair_static_fracs.push(row.static_pixel_fraction);
            pair_edge_mads.push(row.edge_mad);
            pair_edge_energies.push(row.edge_energy);
        }

        let metrics = RowMetrics {
            pixel_mad: percentile_80_f32(&mut pair_pix_mads),
            static_pixel_fraction: percentile_20_f32(&mut pair_static_fracs),
            edge_mad: percentile_80_f32(&mut pair_edge_mads),
            edge_energy: median_f32(&mut pair_edge_energies),
        };
        row_kinds.push(classify_row(metrics));
        row_metrics.push(metrics);
    }

    let max_one_side = height - (MIN_ACTIVE_BAND_PX as usize);
    let top_scan = scan_chrome_extent(row_kinds.iter().copied(), max_one_side);
    let bottom_scan = scan_chrome_extent(row_kinds.iter().rev().copied(), max_one_side);
    let raw_top = top_scan.confirmed as u32;
    let raw_bottom_chrome = bottom_scan.confirmed as u32;
    let raw_bottom = height_u32.saturating_sub(raw_bottom_chrome);

    let top_stop_y = (top_scan.stop_offset as u32).min(height_u32 - 1);
    let bottom_stop_y = height_u32.saturating_sub(1 + bottom_scan.stop_offset as u32);
    let top_stop_reason = Some(row_metrics[top_stop_y as usize].to_stop_reason(top_stop_y));
    let bottom_stop_reason =
        Some(row_metrics[bottom_stop_y as usize].to_stop_reason(bottom_stop_y));

    let (top, bottom) = if raw_bottom <= raw_top || (raw_bottom - raw_top) < MIN_ACTIVE_BAND_PX {
        let total_chrome = raw_top.saturating_add(raw_bottom_chrome);
        let max_total_chrome = height_u32 - MIN_ACTIVE_BAND_PX;
        let clamped_top = if total_chrome == 0 {
            0
        } else {
            ((u64::from(raw_top) * u64::from(max_total_chrome)) / u64::from(total_chrome)) as u32
        };
        (clamped_top, clamped_top + MIN_ACTIVE_BAND_PX)
    } else {
        (raw_top, raw_bottom)
    };

    let crop = CropBand::new(top, bottom, height_u32)?;
    Ok(ChromeDetection {
        crop,
        moving_pairs,
        total_pairs,
        top_stop_reason,
        bottom_stop_reason,
    })
}

/// Detects static top and bottom UI chrome from a sequence of sparse probe full-width grayscale frames.
///
/// - Filters consecutive pairs to **moving pairs** so stationary pauses never dilute scrolling rows.
/// - Uses 80th-percentile row `pixel_mad`/`edge_mad` and 20th-percentile `static_pixel_fraction`
///   to ignore pulsing indicators and clock ticks without swallowing sparse scrolling chat rows
///   over static photo wallpapers.
/// - Handles both opaque chrome and translucent/frosted iOS nav/tab bars.
/// - Allows `top == 0` and/or `bottom == height` (0-px chrome) and guarantees
///   `bottom - top >= MIN_ACTIVE_BAND_PX`.
pub fn detect_chrome(dims: FrameDims, frames: &[&[u8]]) -> Result<ChromeDetection, StitchError> {
    let height_u32 = dims.height();
    if height_u32 < MIN_ACTIVE_BAND_PX {
        return Err(StitchError::InvalidCropBand {
            top: 0,
            bottom: height_u32,
            frame_height: height_u32,
            min_active_band_px: MIN_ACTIVE_BAND_PX,
        });
    }

    if frames.len() < 2 {
        return Err(StitchError::InsufficientFramesInTrimRange {
            frame_count: frames.len() as u32,
        });
    }

    let frame_width = dims.width() as usize;
    let expected_len = dims.pixel_count();
    for frame in frames {
        let actual = frame.len() as u64;
        if actual != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len,
                actual,
            });
        }
    }

    let layout = RoiHorizontalLayout::for_width(dims.width())?;
    let x0 = layout.roi_start() as usize;
    let x1 = x0 + (layout.roi_width() as usize);

    let mut pairs = Vec::with_capacity(frames.len() - 1);
    for w in frames.windows(2) {
        pairs.push(compute_pair_metrics_strided(
            w[0],
            w[1],
            frame_width,
            x0,
            x1,
            height_u32,
        ));
    }

    detect_chrome_from_pairs(height_u32, &pairs)
}

/// Result of opt-in collapsing top header and auto-hiding bottom toolbar safe-envelope detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollapsingEnvelopeResult {
    pub base_crop: CropBand,
    pub crop: CropBand,
    pub top_expanded_px: u32,
    pub bottom_expanded_px: u32,
}

impl CollapsingEnvelopeResult {
    /// Returns `true` if either the top or bottom boundary expanded beyond `base_crop`.
    pub const fn expanded(&self) -> bool {
        self.top_expanded_px > 0 || self.bottom_expanded_px > 0
    }
}

#[derive(Clone, Copy)]
struct StaticBgMaskRef<'a> {
    bg_luma: &'a [u8],
    inlier_mask: &'a [u8],
}

/// Computes `(mad, evaluated_cols)` between `frame_a[ya]` and `frame_b[yb]` across `0..ds_w`.
///
/// When `static_bg` is `Some`, skips static-background inlier columns (`inlier_mask != 0` at
/// either `ya` or `yb`) and inter-bubble wallpaper gaps where both frames agree with `bg_luma`
/// within [`COLLAPSE_BG_FG_DIFF_THRESHOLD`], returning `None` if fewer than `min_cols` foreground
/// columns remain.
fn aligned_row_mad(
    frame_a: &[u8],
    ya: usize,
    frame_b: &[u8],
    yb: usize,
    ds_w: usize,
    static_bg: Option<StaticBgMaskRef<'_>>,
    min_cols: usize,
) -> Option<(f32, u64)> {
    let off_a = ya * ds_w;
    let off_b = yb * ds_w;
    let ra = &frame_a[off_a..off_a + ds_w];
    let rb = &frame_b[off_b..off_b + ds_w];

    let mut diff_sum: u64 = 0;
    let mut cols: u64 = 0;

    match static_bg {
        None => {
            for (&pa, &pb) in ra.iter().zip(rb.iter()) {
                diff_sum += u64::from(pa.abs_diff(pb));
            }
            cols = ds_w as u64;
        }
        Some(bg) => {
            let ma = &bg.inlier_mask[off_a..off_a + ds_w];
            let mb = &bg.inlier_mask[off_b..off_b + ds_w];
            let bga = &bg.bg_luma[off_a..off_a + ds_w];
            let bgb = &bg.bg_luma[off_b..off_b + ds_w];
            for x in 0..ds_w {
                if ma[x] != 0 || mb[x] != 0 {
                    continue;
                }
                let pa = ra[x];
                let pb = rb[x];
                if pa.abs_diff(bga[x]) <= COLLAPSE_BG_FG_DIFF_THRESHOLD
                    && pb.abs_diff(bgb[x]) <= COLLAPSE_BG_FG_DIFF_THRESHOLD
                {
                    continue;
                }
                diff_sum += u64::from(pa.abs_diff(pb));
                cols += 1;
            }
        }
    }

    if (cols as usize) < min_cols || cols == 0 {
        None
    } else {
        Some(((diff_sum as f64 / cols as f64) as f32, cols))
    }
}

/// Walks outward from index `0` (immediately adjacent to `base_crop`), allowing gaps of
/// `<= max_pad_gap` `false` padding rows before or between mismatched sub-blocks (e.g., bar
/// padding -> icons -> padding -> bottom hairline), stopping as soon as a `false` gap exceeds
/// `max_pad_gap`.
///
/// Returns the farthest end offset (`last_true_end`) **only** when at least one contiguous
/// `true` block has length `>= MIN_ENVELOPE_EXPAND_ROWS (6)` rows.
fn measure_boundary_mismatch_depth(mismatched_flags: &[bool], max_pad_gap: usize) -> u32 {
    let mut cur_true_run = 0usize;
    let mut max_true_run = 0usize;
    let mut cur_false_gap = 0usize;
    let mut last_true_end = 0usize;

    for (idx, &is_mismatched) in mismatched_flags.iter().enumerate() {
        if is_mismatched {
            cur_false_gap = 0;
            cur_true_run += 1;
            max_true_run = max_true_run.max(cur_true_run);
            last_true_end = idx + 1;
        } else {
            cur_true_run = 0;
            cur_false_gap += 1;
            if cur_false_gap > max_pad_gap {
                break;
            }
        }
    }

    if max_true_run >= MIN_ENVELOPE_EXPAND_ROWS as usize {
        last_true_end as u32
    } else {
        0
    }
}

/// Normalizes a verified match `(a, b, dy)` (`|dy| > 0`) into `(p_idx, q_idx, delta)` such that
/// `Q` scrolled down by `delta > 0` relative to `P` (so `Q[y]` aligns with `P[y + delta]`).
#[inline]
fn normalize_scroll_pair(a: usize, b: usize, dy: i32) -> (usize, usize, usize) {
    debug_assert_ne!(dy, 0);
    if dy > 0 {
        (a, b, dy as usize)
    } else {
        (b, a, dy.unsigned_abs() as usize)
    }
}

/// Lazily verifies and caches direct core-band offsets `dy(a -> b)` within a connected component
/// so multi-frame disambiguation never suffers cumulative drift or redundant matching work.
struct PairDyCache<'a> {
    n: usize,
    core_bands: &'a [DownscaledBand],
    rel_y: &'a [i64],
    entries: Vec<Option<Option<i32>>>,
}

impl<'a> PairDyCache<'a> {
    fn new(core_bands: &'a [DownscaledBand], rel_y: &'a [i64]) -> Self {
        let n = core_bands.len();
        Self {
            n,
            core_bands,
            rel_y,
            entries: vec![None; n * n],
        }
    }

    fn record(&mut self, a: usize, b: usize, dy: Option<i32>) {
        self.entries[a * self.n + b] = Some(dy);
        self.entries[b * self.n + a] = Some(dy.and_then(i32::checked_neg));
    }

    fn verified_dy(&mut self, a: usize, b: usize) -> Result<Option<i32>, StitchError> {
        if a == b {
            return Ok(Some(0));
        }
        if let Some(cached) = self.entries[a * self.n + b] {
            return Ok(cached);
        }
        let est = self.rel_y[b].saturating_sub(self.rel_y[a]);
        let core_h = self.core_bands[a].height();
        let max_shift = core_h.saturating_sub(crate::types::MIN_OVERLAP_PX);
        if est.unsigned_abs() > u64::from(max_shift) {
            self.record(a, b, None);
            return Ok(None);
        }
        let outcome = match_bands_local(
            &self.core_bands[a],
            &self.core_bands[b],
            est as i32,
            COLLAPSE_CROSS_PAIR_REFINE_RADIUS,
        )?;
        let verified = match outcome {
            MatchOutcome::Static => Some(0),
            MatchOutcome::Matched { dy, confidence, .. } if confidence >= CONFIDENCE_THRESHOLD => {
                Some(dy)
            }
            _ => None,
        };
        self.record(a, b, verified);
        Ok(verified)
    }
}

/// Returns `true` when the unshifted row `y` stayed pinned/similar between `frame_p` and
/// `frame_q` relative to `shifted_mad`, indicating that row `y` belongs to the opposite frame's
/// own partially-collapsed bar (already counted once by Direction 1 / Direction 3) and must not
/// be double-counted with `+delta` by Direction 2 / Direction 4.
#[allow(clippy::too_many_arguments)]
fn is_unshifted_row_pinned(
    frame_p: &[u8],
    frame_q: &[u8],
    y: usize,
    ds_w: usize,
    bg_mask_ref: Option<StaticBgMaskRef<'_>>,
    row_min_cols: usize,
    row_thresh: f32,
    shifted_mad: f32,
) -> bool {
    aligned_row_mad(frame_p, y, frame_q, y, ds_w, bg_mask_ref, row_min_cols).is_some_and(
        |(umad, _)| {
            umad <= row_thresh
                || (umad <= FROSTED_MAX_PIXEL_MAD
                    && umad * COLLAPSE_FROSTED_PINNED_SCALE < shifted_mad)
        },
    )
}

/// Checks whether row `y` of `frame_idx` is proven to be clean scrolling content by agreeing
/// (`mad <= row_thresh`) with at least one other directly verified frame `r` (`r != frame_idx`,
/// `r != exclude_idx`) in the same connected component at a *different* vertical screen coordinate
/// `y_r = y - dy(frame_idx -> r)` within `[y_min .. y_max)`.
#[allow(clippy::too_many_arguments)]
fn is_row_proven_clean(
    frames: &[&[u8]],
    frame_idx: usize,
    y: usize,
    exclude_idx: usize,
    comp_range: (usize, usize),
    y_min: usize,
    y_max: usize,
    ds_w: usize,
    bg_mask_ref: Option<StaticBgMaskRef<'_>>,
    row_min_cols: usize,
    row_thresh: f32,
    dy_cache: &mut PairDyCache<'_>,
) -> Result<bool, StitchError> {
    let (c_start, c_end) = comp_range;
    for r in c_start..c_end {
        if r == frame_idx || r == exclude_idx {
            continue;
        }
        let Some(dy_fr) = dy_cache.verified_dy(frame_idx, r)? else {
            continue;
        };
        if dy_fr.unsigned_abs() < COLLAPSE_MIN_PAIR_DY {
            continue;
        }
        let y_r_i64 = (y as i64) - i64::from(dy_fr);
        if y_r_i64 < (y_min as i64) || y_r_i64 >= (y_max as i64) {
            continue;
        }
        let y_r = y_r_i64 as usize;
        if aligned_row_mad(
            frames[frame_idx],
            y,
            frames[r],
            y_r,
            ds_w,
            bg_mask_ref,
            row_min_cols,
        )
        .is_some_and(|(mad, _)| mad <= row_thresh)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Composable opt-in post-pass on top of [`detect_chrome_from_pairs`] that expands `base_crop`
/// to a safe envelope covering collapsing top headers (Safari shrink/slide, iOS
/// `prefersLargeTitles`, X/Reddit scroll-linked slide-hide) and auto-hiding bottom toolbars.
///
/// Operates on `4×`-horizontally-downscaled ROI luma probe frames inside the trim window,
/// verifies all cross-pairs directly on a safe inner core band `[22%..80%)`, masks detected
/// static photo backgrounds, disambiguates `+delta` scans via multi-frame clean-row verification,
/// caps per-side expansion at `15%` of frame height, and guarantees the resulting active band
/// retains at least `max(height / 2, MIN_ACTIVE_BAND_PX)` rows (and never shrinks below
/// `base_crop` if `base_crop` is already tighter).
pub fn expand_collapsing_chrome_envelope(
    layout: RoiHorizontalLayout,
    height: u32,
    frames: &[&[u8]],
    base_crop: CropBand,
    static_bg: Option<&StaticBgLuma>,
) -> Result<CollapsingEnvelopeResult, StitchError> {
    if height < MIN_ACTIVE_BAND_PX {
        return Err(StitchError::InvalidCropBand {
            top: 0,
            bottom: height,
            frame_height: height,
            min_active_band_px: MIN_ACTIVE_BAND_PX,
        });
    }
    if base_crop.frame_height() != height {
        return Err(StitchError::InvalidCropBand {
            top: base_crop.top(),
            bottom: base_crop.bottom(),
            frame_height: height,
            min_active_band_px: MIN_ACTIVE_BAND_PX,
        });
    }
    if frames.len() < 2 {
        return Err(StitchError::InsufficientFramesInTrimRange {
            frame_count: frames.len() as u32,
        });
    }

    let expected_len = layout.luma_len(height)?;
    for frame in frames {
        if frame.len() != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len as u64,
                actual: frame.len() as u64,
            });
        }
    }

    if let Some(bg) = static_bg
        && (bg.layout() != layout || bg.height() != height)
    {
        return Err(StitchError::InvalidConfig(format!(
            "static background layout/height ({}x{}) does not match probe frames ({}x{height})",
            bg.layout().source_width(),
            bg.height(),
            layout.source_width(),
        )));
    }

    // 1. Evaluate static-background detection strictly on `base_crop`.
    let base_static_bg_detected = static_bg
        .map(|bg| bg.analyze_crop_band(base_crop).map(|s| s.detected))
        .transpose()?
        .unwrap_or(false);
    let bg_mask_ref = if base_static_bg_detected {
        static_bg.map(|bg| StaticBgMaskRef {
            bg_luma: bg.bg_luma(),
            inlier_mask: bg.inlier_mask(),
        })
    } else {
        None
    };

    // 2. Build safe inner core band `[max(base_top, 22%) .. min(base_bot, 80%))` using `u64` math.
    let pct_top = ((u64::from(height) * COLLAPSE_CORE_TOP_PCT) / 100) as u32;
    let pct_bot = ((u64::from(height) * COLLAPSE_CORE_BOT_PCT) / 100) as u32;
    let core_top = base_crop.top().max(pct_top);
    let core_bot = base_crop.bottom().min(pct_bot);
    let core_crop = if core_bot >= core_top.saturating_add(MIN_ACTIVE_BAND_PX) {
        CropBand::new(core_top, core_bot, height)?
    } else {
        base_crop
    };

    let core_bg_band = if base_static_bg_detected {
        static_bg.map(|bg| bg.slice_crop_band(core_crop)).transpose()?
    } else {
        None
    };

    let ds_w = layout.ds_width() as usize;
    let core_byte_start = (core_crop.top() as usize) * ds_w;
    let core_byte_end = (core_crop.bottom() as usize) * ds_w;
    let mut core_bands = Vec::with_capacity(frames.len());
    for frame in frames {
        core_bands.push(DownscaledBand::from_roi_downscaled_luma_with_bg(
            &frame[core_byte_start..core_byte_end],
            layout,
            core_crop.active_height(),
            core_bg_band.as_ref(),
        )?);
    }

    // 3. Consecutive core matching & connected-component relative `scroll_y` tracking.
    let n = frames.len();
    let mut comp_id = vec![0usize; n];
    let mut rel_y = vec![0i64; n];
    let mut cur_comp = 0usize;
    let mut comp_ranges: Vec<(usize, usize)> = Vec::new();
    let mut comp_start = 0usize;
    let mut upward_anchors: Vec<usize> = Vec::new();

    // Deduplicated pair keys `(min(a,b), max(a,b))` already inspected.
    let mut seen_pairs: Vec<(usize, usize)> = Vec::new();
    let mut verified_pairs: Vec<(usize, usize, usize)> = Vec::new();
    let mut consecutive_dys: Vec<(usize, usize, Option<i32>)> = Vec::with_capacity(n - 1);

    for i in 0..(n - 1) {
        match match_bands(&core_bands[i], &core_bands[i + 1])? {
            MatchOutcome::Static => {
                comp_id[i + 1] = cur_comp;
                rel_y[i + 1] = rel_y[i];
                consecutive_dys.push((i, i + 1, Some(0)));
            }
            MatchOutcome::Matched { dy, confidence, .. } if confidence >= CONFIDENCE_THRESHOLD => {
                comp_id[i + 1] = cur_comp;
                rel_y[i + 1] = rel_y[i].saturating_add(i64::from(dy));
                consecutive_dys.push((i, i + 1, Some(dy)));
                if dy < 0 {
                    upward_anchors.push(i + 1);
                }
                if dy.unsigned_abs() >= COLLAPSE_MIN_PAIR_DY {
                    seen_pairs.push((i, i + 1));
                    verified_pairs.push(normalize_scroll_pair(i, i + 1, dy));
                }
            }
            MatchOutcome::Matched { .. } | MatchOutcome::LowConfidenceGap { .. } => {
                consecutive_dys.push((i, i + 1, None));
                comp_ranges.push((comp_start, i + 1));
                cur_comp += 1;
                comp_start = i + 1;
                comp_id[i + 1] = cur_comp;
                rel_y[i + 1] = 0;
            }
        }
    }
    comp_ranges.push((comp_start, n));

    let mut dy_cache = PairDyCache::new(&core_bands, &rel_y);
    for (a, b, dy_opt) in consecutive_dys {
        dy_cache.record(a, b, dy_opt);
    }

    // 4. Directly verify up to 3 key cross-pairs per component anchor (component start + upward
    //    reversal frames) to eliminate cumulative drift and capture expanded-vs-collapsed frames.
    let max_pair_delta = core_crop.active_height() / 2;
    if max_pair_delta >= COLLAPSE_MIN_PAIR_DY {
        for &(c_start, c_end) in &comp_ranges {
            if c_end - c_start < 2 {
                continue;
            }
            let mut anchors = Vec::new();
            anchors.push(c_start);
            for &u in &upward_anchors {
                if u >= c_start && u < c_end && !anchors.contains(&u) {
                    anchors.push(u);
                }
            }

            for p in anchors {
                // Gather candidates `q` in the same component with `|est_dy| ∈ [8 ..= max_pair_delta]`.
                let mut candidates: Vec<(usize, i32, u32)> = Vec::new();
                for q in c_start..c_end {
                    if q == p {
                        continue;
                    }
                    let key = (p.min(q), p.max(q));
                    if seen_pairs.contains(&key) {
                        continue;
                    }
                    let est_dy_i64 = rel_y[q].saturating_sub(rel_y[p]);
                    let abs_dy = est_dy_i64.unsigned_abs();
                    if abs_dy >= u64::from(COLLAPSE_MIN_PAIR_DY)
                        && abs_dy <= u64::from(max_pair_delta)
                    {
                        candidates.push((q, est_dy_i64 as i32, abs_dy as u32));
                    }
                }
                if candidates.is_empty() {
                    continue;
                }

                // Select up to 3 representative targets: nearest (small delta for Top-of-P /
                // Bottom-of-Q), mid-stride, and farthest (full transition delta).
                let mut picked: Vec<(usize, i32)> = Vec::with_capacity(3);
                if let Some(&(q, est, _)) = candidates.iter().min_by_key(|c| c.2) {
                    picked.push((q, est));
                }
                let mid_target = max_pair_delta / 2;
                if let Some(&(q, est, _)) = candidates
                    .iter()
                    .min_by_key(|c| c.2.abs_diff(mid_target))
                    && !picked.iter().any(|&(pq, _)| pq == q)
                {
                    picked.push((q, est));
                }
                if let Some(&(q, est, _)) = candidates.iter().max_by_key(|c| c.2)
                    && !picked.iter().any(|&(pq, _)| pq == q)
                {
                    picked.push((q, est));
                }

                for (q, est_dy) in picked {
                    let key = (p.min(q), p.max(q));
                    if seen_pairs.contains(&key) {
                        continue;
                    }
                    seen_pairs.push(key);

                    let local_res = match_bands_local(
                        &core_bands[p],
                        &core_bands[q],
                        est_dy,
                        COLLAPSE_CROSS_PAIR_REFINE_RADIUS,
                    )?;
                    let verified = match local_res {
                        MatchOutcome::Matched { dy, confidence, .. }
                            if confidence >= CONFIDENCE_THRESHOLD
                                && dy.unsigned_abs() >= COLLAPSE_MIN_PAIR_DY =>
                        {
                            Some(dy)
                        }
                        _ => match match_bands(&core_bands[p], &core_bands[q])? {
                            MatchOutcome::Matched { dy, confidence, .. }
                                if confidence >= CONFIDENCE_THRESHOLD
                                    && dy.unsigned_abs() >= COLLAPSE_MIN_PAIR_DY =>
                            {
                                Some(dy)
                            }
                            _ => None,
                        },
                    };

                    if let Some(dy) = verified {
                        dy_cache.record(p, q, Some(dy));
                        verified_pairs.push(normalize_scroll_pair(p, q, dy));
                    }
                }
            }
        }
    }

    // 5. Padding-tolerant 4-directional boundary residual scan (decoupled from core_top/core_bot).
    let max_expand = ((u64::from(height) * MAX_ENVELOPE_EXPAND_PCT) / 100).max(1) as u32;
    let top_limit = base_crop
        .top()
        .saturating_add(max_expand)
        .min(base_crop.bottom().saturating_sub(MIN_ACTIVE_BAND_PX));
    let bot_limit = base_crop
        .bottom()
        .saturating_sub(max_expand)
        .max(base_crop.top().saturating_add(MIN_ACTIVE_BAND_PX));
    let max_pad_gap = ((u64::from(height) * COLLAPSE_PAD_GAP_PCT) / 100)
        .clamp(COLLAPSE_PAD_GAP_MIN as u64, COLLAPSE_PAD_GAP_MAX as u64)
        as usize;

    let base_top = base_crop.top() as usize;
    let base_bot = base_crop.bottom() as usize;
    let top_lim = top_limit as usize;
    let bot_lim = bot_limit as usize;
    let core_top_u = core_crop.top() as usize;
    let core_bot_u = core_crop.bottom() as usize;
    let row_min_cols = if base_static_bg_detected {
        COLLAPSE_MIN_FG_COLS
    } else {
        1
    };

    let mut max_top_expand = 0u32;
    let mut max_bot_expand = 0u32;
    let mut flags: Vec<bool> = Vec::with_capacity(max_expand as usize);

    for (p_idx, q_idx, delta) in verified_pairs {
        if delta == 0 || delta >= core_bot_u.saturating_sub(core_top_u) {
            continue;
        }
        let frame_p = frames[p_idx];
        let frame_q = frames[q_idx];
        let pair_comp_range = comp_ranges[comp_id[p_idx]];
        let pair_comp_size = pair_comp_range.1 - pair_comp_range.0;

        // Compute `core_aligned_mad` over `[core_top .. core_bot - delta)` (Q[y] vs P[y + delta]).
        let mut core_weighted_sum = 0.0f64;
        let mut core_cols_total = 0u64;
        for y in core_top_u..(core_bot_u - delta) {
            if let Some((mad, cols)) =
                aligned_row_mad(frame_q, y, frame_p, y + delta, ds_w, bg_mask_ref, 1)
            {
                core_weighted_sum += f64::from(mad) * (cols as f64);
                core_cols_total += cols;
            }
        }
        if core_cols_total < COLLAPSE_MIN_FG_COLS as u64 {
            continue;
        }
        let core_aligned_mad = (core_weighted_sum / (core_cols_total as f64)) as f32;
        if core_aligned_mad > COLLAPSE_MAX_CORE_MAD {
            continue;
        }
        let row_thresh = COLLAPSE_MIN_ROW_MAD.max(COLLAPSE_CORE_MAD_SCALE * core_aligned_mad);

        // Direction 1 — Top of Q: y ∈ [base_top .. min(top_lim, bot_lim - delta)), Q[y] vs P[y + delta].
        let q_top_end = top_lim.min(bot_lim.saturating_sub(delta));
        if q_top_end > base_top {
            flags.clear();
            for y in base_top..q_top_end {
                let mismatched = aligned_row_mad(
                    frame_q,
                    y,
                    frame_p,
                    y + delta,
                    ds_w,
                    bg_mask_ref,
                    row_min_cols,
                )
                .is_some_and(|(mad, _)| mad > row_thresh);
                flags.push(mismatched);
            }
            let d1 = measure_boundary_mismatch_depth(&flags, max_pad_gap);
            max_top_expand = max_top_expand.max(d1);
        }

        // Direction 2 — Top of P (gated on `pair_comp_size >= 3` and `delta < top_lim - base_top`):
        // y_p ∈ [base_top + delta .. top_lim), P[y_p] vs Q[y_p - delta], rejecting any row `y_p`
        // where `Q[y_q]` stayed pinned/similar to `P[y_q]` (meaning `y_q` is `Q`'s own partially-
        // collapsed bar, already counted by Direction 1) OR `P[y_p]` is proven clean scrolling
        // content by another component-aligned frame `R`.
        if pair_comp_size >= 3 && delta < top_lim.saturating_sub(base_top) {
            flags.clear();
            for y_p in (base_top + delta)..top_lim {
                let y_q = y_p - delta;
                let shifted_mad = aligned_row_mad(
                    frame_p,
                    y_p,
                    frame_q,
                    y_q,
                    ds_w,
                    bg_mask_ref,
                    row_min_cols,
                )
                .map(|(mad, _)| mad);
                let mismatched = if let Some(smad) = shifted_mad
                    && smad > row_thresh
                {
                    let q_bar_pinned = is_unshifted_row_pinned(
                        frame_p,
                        frame_q,
                        y_q,
                        ds_w,
                        bg_mask_ref,
                        row_min_cols,
                        row_thresh,
                        smad,
                    );
                    if q_bar_pinned {
                        false
                    } else {
                        !is_row_proven_clean(
                            frames,
                            p_idx,
                            y_p,
                            q_idx,
                            pair_comp_range,
                            base_top,
                            bot_lim,
                            ds_w,
                            bg_mask_ref,
                            row_min_cols,
                            row_thresh,
                            &mut dy_cache,
                        )?
                    }
                } else {
                    false
                };
                flags.push(mismatched);
            }
            let d2 = measure_boundary_mismatch_depth(&flags, max_pad_gap);
            if d2 > 0 {
                let total = (delta as u32)
                    .saturating_add(d2)
                    .min(top_limit - base_crop.top());
                max_top_expand = max_top_expand.max(total);
            }
        }

        // Direction 3 — Bottom of P: y downward from base_bot - 1 down to max(bot_lim, top_lim + delta),
        // P[y] vs Q[y - delta].
        let p_bot_min = bot_lim.max(top_lim.saturating_add(delta));
        if base_bot > p_bot_min {
            flags.clear();
            for y in (p_bot_min..base_bot).rev() {
                let mismatched = aligned_row_mad(
                    frame_p,
                    y,
                    frame_q,
                    y - delta,
                    ds_w,
                    bg_mask_ref,
                    row_min_cols,
                )
                .is_some_and(|(mad, _)| mad > row_thresh);
                flags.push(mismatched);
            }
            let d3 = measure_boundary_mismatch_depth(&flags, max_pad_gap);
            max_bot_expand = max_bot_expand.max(d3);
        }

        // Direction 4 — Bottom of Q (gated on `pair_comp_size >= 3` and `delta < base_bot - bot_lim`):
        // y_q downward from base_bot - 1 - delta down to bot_lim, Q[y_q] vs P[y_q + delta],
        // rejecting any row `y_q` where `P[y_p]` stayed pinned/similar to `Q[y_p]` (meaning `y_p`
        // is `P`'s own bottom bar, already counted by Direction 3) OR `Q[y_q]` is proven clean
        // scrolling content by another frame `R`.
        if pair_comp_size >= 3 && delta < base_bot.saturating_sub(bot_lim) {
            let q_bot_end = base_bot - delta;
            flags.clear();
            for y_q in (bot_lim..q_bot_end).rev() {
                let y_p = y_q + delta;
                let shifted_mad = aligned_row_mad(
                    frame_q,
                    y_q,
                    frame_p,
                    y_p,
                    ds_w,
                    bg_mask_ref,
                    row_min_cols,
                )
                .map(|(mad, _)| mad);
                let mismatched = if let Some(smad) = shifted_mad
                    && smad > row_thresh
                {
                    let p_bar_pinned = is_unshifted_row_pinned(
                        frame_p,
                        frame_q,
                        y_p,
                        ds_w,
                        bg_mask_ref,
                        row_min_cols,
                        row_thresh,
                        smad,
                    );
                    if p_bar_pinned {
                        false
                    } else {
                        !is_row_proven_clean(
                            frames,
                            q_idx,
                            y_q,
                            p_idx,
                            pair_comp_range,
                            top_lim,
                            base_bot,
                            ds_w,
                            bg_mask_ref,
                            row_min_cols,
                            row_thresh,
                            &mut dy_cache,
                        )?
                    }
                } else {
                    false
                };
                flags.push(mismatched);
            }
            let d4 = measure_boundary_mismatch_depth(&flags, max_pad_gap);
            if d4 > 0 {
                let total = (delta as u32)
                    .saturating_add(d4)
                    .min(base_crop.bottom() - bot_limit);
                max_bot_expand = max_bot_expand.max(total);
            }
        }
    }

    // 6. Proportionally clamp `(max_top_expand, max_bot_expand)` so active band stays
    //    `>= max(height / 2, MIN_ACTIVE_BAND_PX)` and monotonically inside `base_crop`.
    let min_active = (height / 2).max(MIN_ACTIVE_BAND_PX);
    let max_total_expand = base_crop.active_height().saturating_sub(min_active);
    let (top_expanded_px, bottom_expanded_px) =
        if max_top_expand.saturating_add(max_bot_expand) > max_total_expand {
            let sum = u64::from(max_top_expand) + u64::from(max_bot_expand);
            if sum == 0 || max_total_expand == 0 {
                (0, 0)
            } else {
                let t = ((u64::from(max_top_expand) * u64::from(max_total_expand)) / sum) as u32;
                let b = max_total_expand.saturating_sub(t).min(max_bot_expand);
                (t.min(max_top_expand), b)
            }
        } else {
            (max_top_expand, max_bot_expand)
        };

    let new_top = base_crop.top() + top_expanded_px;
    let new_bot = base_crop.bottom() - bottom_expanded_px;
    let crop = CropBand::new(new_top, new_bot, height)?;

    Ok(CollapsingEnvelopeResult {
        base_crop,
        crop,
        top_expanded_px,
        bottom_expanded_px,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a deterministic textured page (varying in both X and Y, simulating rich text/cards).
    fn make_textured_page(width: usize, page_height: usize) -> Vec<u8> {
        let mut page = vec![245u8; width * page_height];
        for y in 0..page_height {
            let block = y / 18;
            let in_line = (y % 18) < 10;
            for x in 0..width {
                let hash = ((x as u32)
                    .wrapping_mul(37)
                    .wrapping_add((y as u32).wrapping_mul(17))
                    ^ ((block as u32).wrapping_mul(97)))
                    & 0xff;
                if in_line && ((x + (block * 13)) % 9 < 5) {
                    page[y * width + x] = 30 + (hash as u8 % 90);
                } else {
                    page[y * width + x] = 200 + (hash as u8 % 45);
                }
            }
        }
        page
    }

    fn render_frame_with_opaque_chrome(
        page: &[u8],
        width: usize,
        height: usize,
        scroll_y: usize,
        top_chrome: usize,
        bottom_chrome: usize,
    ) -> Vec<u8> {
        let mut frame = vec![0u8; width * height];
        for y in 0..height {
            let dst = &mut frame[y * width..(y + 1) * width];
            if y < top_chrome {
                // Static solid header with crisp text-like pattern.
                for (x, px) in dst.iter_mut().enumerate() {
                    *px = if (y % 12 < 6) && (x % 7 < 3) { 20 } else { 240 };
                }
            } else if y >= height - bottom_chrome {
                // Static bottom tab bar.
                for (x, px) in dst.iter_mut().enumerate() {
                    *px = if (x % 20) < 6 { 40 } else { 230 };
                }
            } else {
                let src_y = scroll_y + (y - top_chrome);
                dst.copy_from_slice(&page[src_y * width..(src_y + 1) * width]);
            }
        }
        frame
    }

    #[test]
    fn detects_opaque_top_and_bottom_chrome() {
        let dims = FrameDims::new(160, 240).unwrap();
        let page = make_textured_page(160, 1200);
        let offsets = [0usize, 40, 80, 120, 160, 200];
        let owned: Vec<Vec<u8>> = offsets
            .iter()
            .map(|&sy| render_frame_with_opaque_chrome(&page, 160, 240, sy, 36, 28))
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let result = detect_chrome(dims, &refs).expect("detect_chrome should succeed");
        assert_eq!(result.total_pairs, 5);
        assert_eq!(result.moving_pairs, 5);
        assert_eq!(result.crop.top(), 36);
        assert_eq!(result.crop.bottom(), 240 - 28);
    }

    #[test]
    fn stationary_pause_frames_do_not_dilute_active_band() {
        let dims = FrameDims::new(160, 240).unwrap();
        let page = make_textured_page(160, 1200);
        // 8 stationary frames at start + 4 moving frames (3 moving pairs out of 11 total).
        let offsets = [0usize, 0, 0, 0, 0, 0, 0, 0, 50, 100, 150, 200];
        let owned: Vec<Vec<u8>> = offsets
            .iter()
            .map(|&sy| render_frame_with_opaque_chrome(&page, 160, 240, sy, 32, 24))
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let result = detect_chrome(dims, &refs).expect("detect_chrome should succeed");
        assert_eq!(result.total_pairs, 11);
        assert_eq!(result.moving_pairs, 4);
        assert_eq!(result.crop.top(), 32);
        assert_eq!(result.crop.bottom(), 240 - 24);
    }

    #[test]
    fn detects_translucent_frosted_header_with_shifting_tint() {
        let dims = FrameDims::new(160, 240).unwrap();
        let page = make_textured_page(160, 1200);
        let top_chrome = 48usize;
        let offsets = [0usize, 45, 90, 135, 180, 225];
        let tints: [u8; 6] = [180, 205, 190, 215, 185, 210];

        let owned: Vec<Vec<u8>> = offsets
            .iter()
            .zip(tints.iter())
            .map(|(&sy, &tint)| {
                let mut frame = vec![0u8; 160 * 240];
                for y in 0..240 {
                    let dst = &mut frame[y * 160..(y + 1) * 160];
                    if y < top_chrome {
                        // Frosted glass: uniform shifting tint on padding rows (0..12, 36..48),
                        // pinned high-contrast title/status glyphs on rows 12..36.
                        for (x, px) in dst.iter_mut().enumerate() {
                            if (12..36).contains(&y) && (x % 8 < 4) {
                                *px = tint.saturating_sub(110);
                            } else {
                                *px = tint;
                            }
                        }
                    } else {
                        let src_y = sy + (y - top_chrome);
                        dst.copy_from_slice(&page[src_y * 160..(src_y + 1) * 160]);
                    }
                }
                frame
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let result = detect_chrome(dims, &refs).expect("frosted detection should succeed");
        assert_eq!(result.moving_pairs, 5);
        assert_eq!(result.crop.top(), top_chrome as u32);
        assert_eq!(result.crop.bottom(), 240);
    }

    #[test]
    fn zero_px_chrome_fullscreen_scrolling_and_horizontal_stripes() {
        let dims = FrameDims::new(160, 200).unwrap();
        let page = make_textured_page(160, 1000);
        let offsets = [0usize, 35, 70, 105, 140];
        let owned: Vec<Vec<u8>> = offsets
            .iter()
            .map(|&sy| render_frame_with_opaque_chrome(&page, 160, 200, sy, 0, 0))
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let result = detect_chrome(dims, &refs).expect("fullscreen scrolling valid");
        assert_eq!(result.crop.top(), 0);
        assert_eq!(result.crop.bottom(), 200);

        // Scrolling horizontal stripes (zero X-gradient everywhere) must NOT be misclassified
        // as frosted chrome.
        let mut stripe_page = vec![0u8; 160 * 1000];
        for y in 0..1000 {
            let v = if (y / 12) % 2 == 0 { 160u8 } else { 190u8 };
            stripe_page[y * 160..(y + 1) * 160].fill(v);
        }
        let stripe_frames: Vec<Vec<u8>> = [0usize, 6, 12, 18, 24]
            .iter()
            .map(|&sy| stripe_page[sy * 160..(sy + 200) * 160].to_vec())
            .collect();
        let stripe_refs: Vec<&[u8]> = stripe_frames.iter().map(Vec::as_slice).collect();

        let stripe_res = detect_chrome(dims, &stripe_refs).expect("stripe detection valid");
        assert_eq!(stripe_res.crop.top(), 0);
        assert_eq!(stripe_res.crop.bottom(), 200);
    }

    #[test]
    fn clamps_when_static_regions_leave_less_than_min_active_band() {
        // Height 100: top 35 static + bottom 35 static would leave only 30px (< 64px MIN_ACTIVE_BAND_PX).
        let dims = FrameDims::new(120, 100).unwrap();
        let page = make_textured_page(120, 600);
        let owned: Vec<Vec<u8>> = [0usize, 30, 60, 90]
            .iter()
            .map(|&sy| render_frame_with_opaque_chrome(&page, 120, 100, sy, 35, 35))
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let result = detect_chrome(dims, &refs).expect("clamped detection should succeed");
        assert_eq!(result.crop.active_height(), MIN_ACTIVE_BAND_PX);
        assert_eq!(result.crop.top(), 18);
        assert_eq!(result.crop.bottom(), 82);
    }

    #[test]
    fn purely_static_probe_reports_zero_moving_pairs() {
        let dims = FrameDims::new(120, 128).unwrap();
        let frame = vec![128u8; 120 * 128];
        let refs = [frame.as_slice(), frame.as_slice(), frame.as_slice()];

        let result = detect_chrome(dims, &refs).expect("static probe returns clean result");
        assert_eq!(result.moving_pairs, 0);
        assert_eq!(result.total_pairs, 2);
        assert_eq!(result.crop.top(), 0);
        assert_eq!(result.crop.bottom(), 128);
    }

    #[test]
    fn invalid_inputs_fail_fast() {
        let dims = FrameDims::new(120, 128).unwrap();
        let valid = vec![0u8; 120 * 128];

        // Fewer than 2 frames.
        assert_eq!(
            detect_chrome(dims, &[]),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 0 })
        );
        assert_eq!(
            detect_chrome(dims, &[valid.as_slice()]),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 })
        );

        // Mismatched buffer length.
        let short = vec![0u8; 100];
        assert_eq!(
            detect_chrome(dims, &[valid.as_slice(), short.as_slice()]),
            Err(StitchError::InvalidBufferLength {
                expected: 120 * 128,
                actual: 100,
            })
        );

        // Frame height < MIN_ACTIVE_BAND_PX.
        let tiny_dims = FrameDims::new(120, MIN_ACTIVE_BAND_PX - 1).unwrap();
        let tiny_frame = vec![0u8; 120 * (MIN_ACTIVE_BAND_PX as usize - 1)];
        assert!(matches!(
            detect_chrome(tiny_dims, &[tiny_frame.as_slice(), tiny_frame.as_slice()]),
            Err(StitchError::InvalidCropBand { .. })
        ));
    }

    #[test]
    fn rgb_and_rgba_luma_conversion_checks_buffer_length() {
        let dims = FrameDims::new(2, 2).unwrap();
        let rgba = [255, 255, 255, 255, 0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
        let luma = rgba_to_luma(&rgba, dims).unwrap();
        assert_eq!(luma, vec![255, 0, 77, 149]);

        let rgb = [255, 255, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0];
        assert_eq!(rgb_to_luma(&rgb, dims).unwrap(), luma);

        assert!(matches!(
            rgba_to_luma(&rgba[..10], dims),
            Err(StitchError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            rgb_to_luma(&rgb[..10], dims),
            Err(StitchError::InvalidBufferLength { .. })
        ));
    }

    #[test]
    fn scan_chrome_extent_confirms_leading_blur_with_opaque_static_without_enabling_trailing_blur() {
        // 1. Leading pending blur followed by OpaqueStatic confirms leading blur + opaque bar
        //    (e.g., frosted iOS top margin above Dynamic Island / opaque status bar).
        let seq1 = [
            RowKind::FrostedBlurPadding,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(
            scan_chrome_extent(seq1.into_iter(), 10),
            ScanExtent {
                confirmed: 3,
                stop_offset: 3,
            }
        );

        // 2. OpaqueStatic -> FrostedBlurPadding -> OpaqueStatic confirms all 3
        //    (e.g., opaque status bar + frosted nav bar + solid hairline divider).
        let seq2 = [
            RowKind::OpaqueStatic,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(
            scan_chrome_extent(seq2.into_iter(), 10),
            ScanExtent {
                confirmed: 3,
                stop_offset: 3,
            }
        );

        // 3. Trailing-blur guardrail: OpaqueStatic does NOT set saw_frosted_anchor, so
        //    OpaqueStatic -> FrostedBlurPadding -> Moving stops strictly at OpaqueStatic
        //    while reporting the real Moving break row as stop_offset.
        let trailing_blur = [
            RowKind::OpaqueStatic,
            RowKind::FrostedBlurPadding,
            RowKind::Moving,
        ];
        assert_eq!(
            scan_chrome_extent(trailing_blur.into_iter(), 10),
            ScanExtent {
                confirmed: 1,
                stop_offset: 2,
            }
        );

        // 4. Unconfirmed leading blur followed directly by Moving yields confirmed = 0
        //    and reports the actual Moving break row (stop_offset = 2), not 0.
        let unconfirmed_blur = [
            RowKind::FrostedBlurPadding,
            RowKind::FrostedBlurPadding,
            RowKind::Moving,
        ];
        assert_eq!(
            scan_chrome_extent(unconfirmed_blur.into_iter(), 10),
            ScanExtent {
                confirmed: 0,
                stop_offset: 2,
            }
        );

        // 5. Blur anchored by a FrostedAnchor still bridges both before and after cleanly.
        let seq3 = [
            RowKind::FrostedBlurPadding,
            RowKind::FrostedAnchor,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(
            scan_chrome_extent(seq3.into_iter(), 10),
            ScanExtent {
                confirmed: 4,
                stop_offset: 4,
            }
        );

        // 6. Loop completion without hitting Moving sets stop_offset = confirmed.
        let capped = [
            RowKind::OpaqueStatic,
            RowKind::OpaqueStatic,
            RowKind::OpaqueStatic,
        ];
        assert_eq!(
            scan_chrome_extent(capped.into_iter(), 2),
            ScanExtent {
                confirmed: 2,
                stop_offset: 2,
            }
        );
    }

    #[test]
    fn detects_bottom_frosted_chrome_and_handles_width_one() {
        // Bottom frosted translucent tab bar (exercises reverse scan_chrome_extent).
        let dims = FrameDims::new(160, 240).unwrap();
        let page = make_textured_page(160, 1200);
        let bottom_chrome = 44usize;
        let offsets = [0usize, 40, 80, 120, 160, 200];
        let tints: [u8; 6] = [195, 220, 185, 210, 190, 215];

        let owned: Vec<Vec<u8>> = offsets
            .iter()
            .zip(tints.iter())
            .map(|(&sy, &tint)| {
                let mut frame = vec![0u8; 160 * 240];
                for y in 0..240 {
                    let dst = &mut frame[y * 160..(y + 1) * 160];
                    if y >= 240 - bottom_chrome {
                        let rel = y - (240 - bottom_chrome);
                        for (x, px) in dst.iter_mut().enumerate() {
                            if (10..30).contains(&rel) && (x % 10 < 5) {
                                *px = tint.saturating_sub(115);
                            } else {
                                *px = tint;
                            }
                        }
                    } else {
                        let src_y = sy + y;
                        dst.copy_from_slice(&page[src_y * 160..(src_y + 1) * 160]);
                    }
                }
                frame
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let res = detect_chrome(dims, &refs).expect("bottom frosted chrome detection valid");
        assert_eq!(res.crop.top(), 0);
        assert_eq!(res.crop.bottom(), (240 - bottom_chrome) as u32);

        // Width = 1 (edge_w == 0) must not divide by zero or panic.
        let narrow_dims = FrameDims::new(1, 100).unwrap();
        let mut f0 = vec![200u8; 100];
        let mut f1 = vec![200u8; 100];
        // Top 15 and bottom 15 static; middle 70 varies between frames.
        for y in 15..85 {
            f0[y] = ((y * 7) % 251) as u8;
            f1[y] = (((y + 20) * 7) % 251) as u8;
        }
        let narrow_res =
            detect_chrome(narrow_dims, &[f0.as_slice(), f1.as_slice()]).expect("width=1 valid");
        assert_eq!(narrow_res.moving_pairs, 1);
        assert_eq!(narrow_res.crop.top(), 15);
        assert_eq!(narrow_res.crop.bottom(), 85);
        assert_eq!(narrow_res.top_stop_reason.unwrap().y, 15);
        assert_eq!(narrow_res.bottom_stop_reason.unwrap().y, 84);
    }

    #[test]
    fn roi_downscaled_luma_matches_downscaled_band_bit_for_bit() {
        for &w in &[1u32, 3, 39, 40, 160, 203] {
            let h = 16u32;
            let dims = FrameDims::new(w, h).unwrap();
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            let mut rgba = Vec::with_capacity((w * h * 4) as usize);
            for y in 0..h {
                for x in 0..w {
                    let r = ((x * 17 + y * 31) & 0xff) as u8;
                    let g = ((x * 53 + y * 13) & 0xff) as u8;
                    let b = ((x * 97 + y * 7) & 0xff) as u8;
                    rgb.extend_from_slice(&[r, g, b]);
                    rgba.extend_from_slice(&[r, g, b, 255]);
                }
            }

            let (layout_rgb, luma_rgb) = rgb_to_roi_downscaled_luma(&rgb, dims).unwrap();
            let (layout_rgba, luma_rgba) = rgba_to_roi_downscaled_luma(&rgba, dims).unwrap();
            let band_rgb = crate::matcher::DownscaledBand::from_rgb24(&rgb, w, h).unwrap();
            let band_rgba = crate::matcher::DownscaledBand::from_rgba32(&rgba, w, h).unwrap();

            assert_eq!(layout_rgb, layout_rgba);
            assert_eq!(layout_rgb.ds_width(), band_rgb.width());
            assert_eq!(luma_rgb, luma_rgba);
            assert_eq!(luma_rgb.as_slice(), band_rgb.luma());
            assert_eq!(luma_rgba.as_slice(), band_rgba.luma());
        }

        let dims = FrameDims::new(40, 8).unwrap();
        assert!(matches!(
            rgba_to_roi_downscaled_luma(&[0u8; 10], dims),
            Err(StitchError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            rgb_to_roi_downscaled_luma(&[0u8; 10], dims),
            Err(StitchError::InvalidBufferLength { .. })
        ));
    }

    fn make_dimmed_stop_sheet(frame: &[u8], w: usize, h: usize) -> Vec<u8> {
        let mut out = frame.to_vec();
        // Dim entire screen by 55% and paint a dark bottom "Stop Recording" action sheet.
        for px in &mut out {
            *px = (*px as u16 * 45 / 100) as u8;
        }
        let sheet_top = (h * 75) / 100;
        for y in sheet_top..h {
            let row = &mut out[y * w..(y + 1) * w];
            row.fill(28);
        }
        out
    }

    #[test]
    fn auto_trim_trims_trailing_dimmed_stop_recording_sheet() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let page = make_textured_page(w, 1600);

        let timestamps_us: [u64; 12] = [
            0, 800_000, 1_600_000, 2_500_000, 3_500_000, 4_500_000, 5_500_000, 6_500_000,
            7_500_000, 8_200_000, 9_000_000, 9_800_000,
        ];
        let mut owned = Vec::new();
        for (i, _) in timestamps_us.iter().enumerate() {
            let base = render_frame_with_opaque_chrome(&page, w, h, i * 40, 28, 32);
            if i >= 10 {
                owned.push(make_dimmed_stop_sheet(&base, w, h));
            } else {
                owned.push(base);
            }
        }
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, 10_000_000).unwrap();
        assert_eq!(res.start_reason, TrimReason::None);
        assert_eq!(res.trim_start_us, 0);
        assert_eq!(res.clean_start_idx, 0);

        assert_eq!(res.end_reason, TrimReason::GlobalDimming);
        assert!(
            res.trim_end_us < timestamps_us[10],
            "expected trim_end_us ({}) strictly before stop sheet ({})",
            res.trim_end_us,
            timestamps_us[10]
        );
        // Backed off 1 safety margin frame from idx 10 -> clean_end_idx == 9 (last clean frame idx 8 at 7.5s).
        assert_eq!(res.clean_end_idx, 9);
        assert_eq!(res.trim_end_us, 7_500_000);
        assert_eq!(res.pairs.len(), 11);
        assert!(res.pairs[9].is_scene_cut);
        assert!(!res.pairs[3].is_scene_cut);
    }

    #[test]
    fn auto_trim_detects_border_change_and_both_borders_changed() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let page = make_textured_page(w, 1600);
        let timestamps_us: [u64; 10] = [
            0, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000,
            8_000_000, 9_500_000,
        ];

        // Case 1: Single-border non-dimmed bottom overlay spike on last frame (high contrast
        // pattern with nearly unchanged global mean luma so BorderChange fires rather than GlobalDimming).
        let mut owned_single: Vec<Vec<u8>> = (0..10)
            .map(|i| render_frame_with_opaque_chrome(&page, w, h, i * 40, 28, 32))
            .collect();
        let bottom_start = (h - 32) * w;
        for (idx, px) in owned_single[9][bottom_start..].iter_mut().enumerate() {
            // Invert bright/dark pattern relative to original bottom bar: |diff| > 100 while mean stays ~185.
            *px = if (idx % 20) < 6 { 235 } else { 145 };
        }
        let probe_single: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_single.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_single =
            detect_auto_trim(layout, h as u32, &probe_single, 0, 10_000_000).unwrap();
        assert_eq!(res_single.end_reason, TrimReason::BorderChange);
        assert!(res_single.trim_end_us < timestamps_us[9]);

        // Case 2: Both top and bottom borders change moderately (MAD ~25 each) without global dim.
        let mut owned_both: Vec<Vec<u8>> = (0..10)
            .map(|i| render_frame_with_opaque_chrome(&page, w, h, i * 40, 28, 32))
            .collect();
        for px in &mut owned_both[9][..28 * w] {
            *px = px.saturating_sub(25);
        }
        for px in &mut owned_both[9][bottom_start..] {
            *px = px.saturating_sub(25);
        }
        let probe_both: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_both.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_both = detect_auto_trim(layout, h as u32, &probe_both, 0, 10_000_000).unwrap();
        assert_eq!(res_both.end_reason, TrimReason::BothBordersChanged);
        assert!(res_both.trim_end_us < timestamps_us[9]);
    }

    #[test]
    fn auto_trim_trims_leading_control_center_dismissal() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let page = make_textured_page(w, 1600);

        let timestamps_us: [u64; 12] = [
            0, 300_000, 600_000, 1_000_000, 1_500_000, 2_800_000, 4_000_000, 5_200_000, 6_400_000,
            7_600_000, 8_800_000, 9_800_000,
        ];
        let owned: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let base = render_frame_with_opaque_chrome(&page, w, h, i * 40, 28, 32);
                if i < 3 {
                    // Dimmed Control Center overlay covering the full screen.
                    base.into_iter().map(|v| (v as u16 * 35 / 100) as u8).collect()
                } else {
                    base
                }
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, 10_000_000).unwrap();
        assert_eq!(res.start_reason, TrimReason::GlobalDimming);
        // First clean is idx 3 (1.0s), plus 1 safety margin frame -> idx 4 (1.5s <= 3.5s).
        assert_eq!(res.clean_start_idx, 4);
        assert_eq!(res.trim_start_us, 1_500_000);
        assert_eq!(res.end_reason, TrimReason::None);
        assert_eq!(res.clean_end_idx, 12);
        assert_eq!(res.trim_end_us, 10_000_000);
        assert!(res.pairs[2].is_scene_cut);
    }

    #[test]
    fn auto_trim_light_dark_guard_does_not_falsely_trim_intact_static_borders() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let timestamps_us: [u64; 10] = [
            100_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000,
            8_000_000, 9_500_000,
        ];

        // Static top (28px) & bottom (32px) chrome stay 100% intact across all frames, while the
        // scrolling content transitions dramatically between light (245) and dark (20) sections!
        let owned: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let mut frame = vec![0u8; w * h];
                let content_luma = if (3..=6).contains(&i) { 20u8 } else { 245u8 };
                for y in 0..h {
                    let row = &mut frame[y * w..(y + 1) * w];
                    if y < 28 {
                        row.fill(235);
                    } else if y >= h - 32 {
                        row.fill(225);
                    } else {
                        for (x, px) in row.iter_mut().enumerate() {
                            *px = content_luma.saturating_sub(((x + y + i * 7) % 12) as u8);
                        }
                    }
                }
                frame
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 100_000, 10_000_000).unwrap();
        assert_eq!(res.trim_start_us, 100_000);
        assert_eq!(res.trim_end_us, 10_000_000);
        assert_eq!(res.start_reason, TrimReason::None);
        assert_eq!(res.end_reason, TrimReason::None);
        assert_eq!(res.clean_start_idx, 0);
        assert_eq!(res.clean_end_idx, 10);
        assert!(res.pairs.iter().all(|p| !p.is_scene_cut));
    }

    #[test]
    fn auto_trim_clean_video_returns_exact_first_to_duration() {
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 180usize;
        let page = make_textured_page(w, 1200);
        let first_ts_us = 250_000u64;
        let duration_us = 8_500_000u64;

        let timestamps_us = [
            250_000, 1_200_000, 2_400_000, 3_600_000, 4_800_000, 6_000_000, 7_200_000, 8_400_000,
        ];
        let owned: Vec<Vec<u8>> = (0..timestamps_us.len())
            .map(|i| render_frame_with_opaque_chrome(&page, w, h, i * 35, 24, 24))
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, first_ts_us, duration_us).unwrap();
        assert_eq!(res.trim_start_us, first_ts_us);
        assert_eq!(res.trim_end_us, duration_us);
        assert_eq!(res.start_reason, TrimReason::None);
        assert_eq!(res.end_reason, TrimReason::None);
        assert_eq!(res.clean_start_idx, 0);
        assert_eq!(res.clean_end_idx, timestamps_us.len());
    }

    #[test]
    fn auto_trim_adversarial_respects_35_percent_cap_and_min_clean_frames() {
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 160usize;
        let duration_us = 10_000_000u64;
        let max_trim_us = 3_500_000u64;

        // Case A: First 45% (t = 0..4.5s) are completely black, rest are bright clean frames.
        let ts_a: Vec<u64> = (0..20).map(|i| i as u64 * 500_000).collect();
        let owned_a: Vec<Vec<u8>> = (0..20)
            .map(|i| {
                if i < 9 {
                    vec![10u8; w * h]
                } else {
                    vec![220u8; w * h]
                }
            })
            .collect();
        let probe_a: Vec<ProbeLumaFrame<'_>> = ts_a
            .iter()
            .zip(owned_a.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_a = detect_auto_trim(layout, h as u32, &probe_a, 0, duration_us).unwrap();
        assert!(res_a.trim_start_us <= max_trim_us);
        assert_eq!(res_a.trim_end_us, duration_us);
        assert!(res_a.clean_end_idx - res_a.clean_start_idx >= 2);

        // Case B: Chaotic all-changing video where every frame has a different uniform brightness
        // and different border pattern.
        let owned_b: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let v = if i % 2 == 0 {
                    (i as u8) * 15
                } else {
                    255 - (i as u8) * 15
                };
                vec![v; w * h]
            })
            .collect();
        let ts_b: Vec<u64> = (0..12).map(|i| i as u64 * 850_000).collect();
        let probe_b: Vec<ProbeLumaFrame<'_>> = ts_b
            .iter()
            .zip(owned_b.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_b = detect_auto_trim(layout, h as u32, &probe_b, 0, duration_us).unwrap();
        assert!(res_b.trim_start_us <= max_trim_us);
        assert!(duration_us - res_b.trim_end_us <= max_trim_us);
        assert!(res_b.clean_end_idx - res_b.clean_start_idx >= 2);
        assert!(res_b.trim_start_us < res_b.trim_end_us);

        // Case C: Minimal 2-frame fallback (neither frame inside [0.25..0.75]).
        let f0 = vec![20u8; w * h];
        let f1 = vec![220u8; w * h];
        let probe_c = [
            ProbeLumaFrame {
                timestamp_us: 0,
                luma: &f0,
            },
            ProbeLumaFrame {
                timestamp_us: 9_900_000,
                luma: &f1,
            },
        ];
        let res_c = detect_auto_trim(layout, h as u32, &probe_c, 0, duration_us).unwrap();
        assert_eq!(res_c.clean_end_idx - res_c.clean_start_idx, 2);
        assert_eq!(res_c.trim_start_us, 0);
        assert_eq!(res_c.trim_end_us, duration_us);

        // Case D: Invalid inputs fail fast.
        assert!(matches!(
            detect_auto_trim(layout, 0, &probe_c, 0, duration_us),
            Err(StitchError::InvalidDimension { .. })
        ));
        assert!(matches!(
            detect_auto_trim(layout, h as u32, &probe_c, duration_us, duration_us),
            Err(StitchError::InvalidTrimRange { .. })
        ));
        assert!(matches!(
            detect_auto_trim(layout, h as u32, &probe_c[..1], 0, duration_us),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 })
        ));
        let bad_frame = [
            ProbeLumaFrame {
                timestamp_us: 0,
                luma: &f0[..10],
            },
            ProbeLumaFrame {
                timestamp_us: 5_000_000,
                luma: &f1,
            },
        ];
        assert!(matches!(
            detect_auto_trim(layout, h as u32, &bad_frame, 0, duration_us),
            Err(StitchError::InvalidBufferLength { .. })
        ));
    }

    #[test]
    fn detect_chrome_ignores_pulsing_recording_dot_and_ticking_clock() {
        let dims = FrameDims::new(400, 300).unwrap();
        let layout = RoiHorizontalLayout::for_width(dims.width()).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let roi_x0 = layout.roi_start() as usize;
        let roi_w = layout.roi_width() as usize;
        let page = make_textured_page(w, 1800);
        let top_chrome = 42usize;
        let bottom_chrome = 30usize;

        let owned: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let mut frame =
                    render_frame_with_opaque_chrome(&page, w, h, i * 45, top_chrome, bottom_chrome);
                // Pulsing red recording indicator covering 10% of ROI width,
                // oscillating violently between 20 and 240 on every single frame!
                let dot_luma = if i % 2 == 0 { 20u8 } else { 240u8 };
                let dot_w = roi_w / 10;
                for y in 4..20 {
                    for x in (roi_x0 + 8)..(roi_x0 + 8 + dot_w) {
                        frame[y * w + x] = dot_luma;
                    }
                }
                // Ticking status-bar clock digit changing across 3% of ROI width on frames 5..10.
                if i >= 5 {
                    let clock_w = (roi_w * 3 / 100).max(2);
                    let clock_end = roi_x0 + roi_w - 10;
                    for y in 6..18 {
                        for x in (clock_end - clock_w)..clock_end {
                            frame[y * w + x] = 15;
                        }
                    }
                }
                frame
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let res = detect_chrome(dims, &refs).unwrap();
        assert_eq!(res.moving_pairs, 9);
        assert_eq!(res.crop.top(), top_chrome as u32);
        assert_eq!(res.crop.bottom(), (h - bottom_chrome) as u32);

        let top_stop = res.top_stop_reason.expect("top_stop_reason populated");
        assert_eq!(top_stop.y, top_chrome as u32);
        assert!(top_stop.pixel_mad > OPAQUE_ROW_MAD_THRESHOLD);
        assert!(top_stop.static_pixel_fraction < OPAQUE_STATIC_FRACTION_THRESHOLD);

        let bottom_stop = res.bottom_stop_reason.expect("bottom_stop_reason populated");
        assert_eq!(bottom_stop.y, (h - bottom_chrome - 1) as u32);
        assert!(bottom_stop.pixel_mad > OPAQUE_ROW_MAD_THRESHOLD);
    }

    #[test]
    fn detect_chrome_does_not_swallow_sparse_scrolling_chat_rows() {
        let dims = FrameDims::new(400, 260).unwrap();
        let layout = RoiHorizontalLayout::for_width(dims.width()).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let roi_x0 = layout.roi_start() as usize;
        let roi_w = layout.roi_width() as usize;
        let top_chrome = 32usize;
        let bottom_chrome = 24usize;

        // Build a tall chat page with white background (250) and sparse dark message bubbles:
        // bubbles alternate widths (12%..18% of ROI) and horizontal positions as they scroll vertically,
        // so individual pairs have static_pixel_fraction in [0.76..0.88] with median > 0.85 if
        // mis-aggregated, whereas 20th-percentile static_pixel_fraction catches the scrolling motion!
        let page_h = 1800usize;
        let mut page = vec![250u8; w * page_h];
        for y in 0..page_h {
            let block = y / 16;
            let row_slice = &mut page[y * w..(y + 1) * w];
            let bubble_w = if block % 3 == 0 {
                (roi_w * 18) / 100
            } else {
                (roi_w * 12) / 100
            };
            let bubble_x = if block % 2 == 0 {
                roi_x0 + 8
            } else {
                roi_x0 + roi_w - 8 - bubble_w
            };
            for px in &mut row_slice[bubble_x..bubble_x + bubble_w] {
                *px = 35;
            }
        }

        let owned: Vec<Vec<u8>> = (0..11)
            .map(|i| {
                render_frame_with_opaque_chrome(&page, w, h, i * 24, top_chrome, bottom_chrome)
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let res = detect_chrome(dims, &refs).unwrap();
        assert_eq!(res.moving_pairs, 10);
        assert_eq!(res.crop.top(), top_chrome as u32);
        assert_eq!(res.crop.bottom(), (h - bottom_chrome) as u32);

        let top_stop = res.top_stop_reason.expect("top_stop_reason populated");
        assert_eq!(top_stop.y, top_chrome as u32);
        assert!(
            top_stop.static_pixel_fraction < OPAQUE_STATIC_FRACTION_THRESHOLD,
            "expected sparse chat row static_pixel_fraction < 0.85, got {}",
            top_stop.static_pixel_fraction
        );
    }

    #[test]
    fn detect_chrome_from_pairs_detects_frosted_header_and_slow_scroll() {
        let dims = FrameDims::new(320, 240).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let page = make_textured_page(w, 1200);
        let top_chrome = 44usize;
        let tints: [u8; 6] = [180, 205, 190, 215, 185, 210];

        let mut prev_roi = Vec::new();
        let mut curr_roi = Vec::new();
        let mut pairs = Vec::new();
        let mut roi_w = 0u32;
        for (idx, &tint) in tints.iter().enumerate() {
            let sy = idx * 40;
            let mut rgba = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let v = if y < top_chrome {
                        // Frosted glass with thin 3px-wide pinned title strokes (full-width ROI).
                        if (10..34).contains(&y) && ((x / 3) % 2 == 0) {
                            tint.saturating_sub(95)
                        } else {
                            tint
                        }
                    } else {
                        page[(sy + (y - top_chrome)) * w + x]
                    };
                    let base = (y * w + x) * 4;
                    rgba[base] = v;
                    rgba[base + 1] = v;
                    rgba[base + 2] = v;
                    rgba[base + 3] = 255;
                }
            }
            let layout = rgba_to_full_roi_luma_into(&rgba, dims, &mut curr_roi).unwrap();
            roi_w = layout.roi_width();
            if idx > 0 {
                pairs.push(
                    compute_chrome_pair_metrics(&prev_roi, &curr_roi, roi_w, dims.height())
                        .unwrap(),
                );
            }
            std::mem::swap(&mut prev_roi, &mut curr_roi);
        }

        let res = detect_chrome_from_pairs(dims.height(), &pairs).unwrap();
        assert_eq!(res.moving_pairs, 5);
        assert_eq!(res.crop.top(), top_chrome as u32);
        assert_eq!(res.crop.bottom(), dims.height());
        assert_eq!(res.top_stop_reason.unwrap().y, top_chrome as u32);
        assert_eq!(res.bottom_stop_reason.unwrap().y, dims.height() - 1);

        // Verify PAIR_MOTION_THRESHOLD = 1.5 detects slow scrolling over mostly static background
        // (central MAD ~2.0, which v1's 2.5 threshold would have dropped as stationary).
        let roi_wu = roi_w as usize;
        let mut slow0 = vec![200u8; roi_wu * h];
        let mut slow1 = vec![200u8; roi_wu * h];
        // Active band boundary rows (y = 20..26 and y = h-26..h-20) plus 12 rows inside the
        // central band (10% of central height 120) have a 20%-wide moving textured card:
        // row MAD ~ 20.0 (> 2.5), static_pixel_fraction = 0.80 (< 0.85), edge_mad > 3.5,
        // and central MAD ~ 2.0 (>= 1.5, < 2.5).
        let moving_rows = (20..26).chain(80..92).chain((h - 26)..(h - 20));
        for y in moving_rows {
            for x in 0..(roi_wu / 5) {
                slow0[y * roi_wu + x] = if (x + y) % 2 == 0 { 80 } else { 120 };
                slow1[y * roi_wu + x] = 200;
            }
        }
        let slow_pair = compute_chrome_pair_metrics(&slow0, &slow1, roi_w, dims.height()).unwrap();
        let slow_res = detect_chrome_from_pairs(dims.height(), &[slow_pair]).unwrap();
        assert_eq!(slow_res.moving_pairs, 1);
        assert_eq!(slow_res.crop.top(), 20);
        assert_eq!(slow_res.crop.bottom(), (h - 20) as u32);
    }

    #[test]
    fn auto_trim_rejects_out_of_order_timestamps_and_allows_equal() {
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 160usize;
        let f = vec![180u8; w * h];

        // Out-of-order timestamps fail fast with InvalidConfig.
        let unsorted = [
            ProbeLumaFrame {
                timestamp_us: 1_000_000,
                luma: &f,
            },
            ProbeLumaFrame {
                timestamp_us: 5_000_000,
                luma: &f,
            },
            ProbeLumaFrame {
                timestamp_us: 4_999_999,
                luma: &f,
            },
        ];
        let err = detect_auto_trim(layout, h as u32, &unsorted, 0, 10_000_000)
            .expect_err("non-monotonic timestamps must fail fast");
        assert!(matches!(err, StitchError::InvalidConfig(_)));
        assert_eq!(err.error_code(), "INVALID_CONFIG");

        // Equal adjacent timestamps (<=) are accepted.
        let equal_ts = [
            ProbeLumaFrame {
                timestamp_us: 1_000_000,
                luma: &f,
            },
            ProbeLumaFrame {
                timestamp_us: 1_000_000,
                luma: &f,
            },
            ProbeLumaFrame {
                timestamp_us: 5_000_000,
                luma: &f,
            },
        ];
        let res = detect_auto_trim(layout, h as u32, &equal_ts, 0, 10_000_000).unwrap();
        assert_eq!(res.trim_start_us, 0);
        assert_eq!(res.trim_end_us, 10_000_000);
    }

    #[test]
    fn auto_trim_sparse_middle_uses_timestamp_distance_under_front_loaded_samples() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let page = make_textured_page(w, 1600);

        // Front-loaded distribution: 6 dimmed leading Control Center frames (0.0s..1.0s),
        // only 1 clean frame inside [2.5s..7.5s] (at 5.0s), and 2 clean trailing frames (8.0s, 9.0s).
        // Index-based fallback would pick indices [3, 4] (both Control Center at 0.6s, 0.8s!),
        // whereas timestamp-distance fallback picks indices [6, 7] (5.0s and 8.0s, both clean!).
        let timestamps_us: [u64; 9] = [
            0, 200_000, 400_000, 600_000, 800_000, 1_000_000, 5_000_000, 8_000_000, 9_000_000,
        ];
        let owned: Vec<Vec<u8>> = (0..9)
            .map(|i| {
                let base = render_frame_with_opaque_chrome(&page, w, h, i * 40, 28, 32);
                if i < 6 {
                    base.into_iter().map(|v| (v as u16 * 35 / 100) as u8).collect()
                } else {
                    base
                }
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, 10_000_000).unwrap();
        assert_eq!(res.start_reason, TrimReason::GlobalDimming);
        assert_eq!(res.end_reason, TrimReason::None);
        // All 6 leading Control Center frames excluded; clean frames [6, 7, 8] preserved.
        assert_eq!(res.clean_start_idx, 6);
        assert_eq!(res.clean_end_idx, 9);
        assert_eq!(res.trim_start_us, 3_500_000); // clamped to 35% cap
        assert_eq!(res.trim_end_us, 10_000_000);
    }

    #[test]
    fn auto_trim_simultaneous_ends_safety_margin_preserves_two_clean_frames() {
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 160usize;
        let page = make_textured_page(w, 1200);

        // 5 frames: [0.0s bad, 1.0s clean, 3.0s clean, 7.0s clean, 9.5s bad].
        // Leading walk -> clean_start=1; trailing walk -> clean_end=4 (3 clean frames).
        // Leading safety margin advances clean_start 1->2 (3.0s <= 3.5s), leaving exactly 2
        // clean frames [2, 3], so trailing safety margin MUST NOT fire.
        let timestamps_us: [u64; 5] = [0, 1_000_000, 3_000_000, 7_000_000, 9_500_000];
        let owned: Vec<Vec<u8>> = (0..5)
            .map(|i| {
                let base = render_frame_with_opaque_chrome(&page, w, h, i * 40, 24, 24);
                if i == 0 || i == 4 {
                    make_dimmed_stop_sheet(&base, w, h)
                } else {
                    base
                }
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, 10_000_000).unwrap();
        assert_eq!(res.start_reason, TrimReason::GlobalDimming);
        assert_eq!(res.end_reason, TrimReason::GlobalDimming);
        assert_eq!(res.clean_start_idx, 2);
        assert_eq!(res.clean_end_idx, 4);
        assert_eq!(res.clean_end_idx - res.clean_start_idx, 2);
        assert_eq!(res.trim_start_us, 3_000_000);
        assert_eq!(res.trim_end_us, 7_000_000);
    }

    #[test]
    fn auto_trim_exact_35_percent_boundary_suppresses_safety_margin() {
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 160usize;
        let page = make_textured_page(w, 1600);

        // Leading: first clean frame at exact 35% (3.5s), +1 safety frame at 3.6s (> 35%).
        // Trailing: last clean frame at exact 65% (6.5s), -1 safety frame at 6.4s (< 65%).
        let timestamps_us: [u64; 10] = [
            0, 1_500_000, 3_500_000, 3_600_000, 4_500_000, 5_500_000, 6_400_000, 6_500_000,
            8_000_000, 9_500_000,
        ];
        let owned: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let base = render_frame_with_opaque_chrome(&page, w, h, i * 40, 24, 24);
                if !(2..8).contains(&i) {
                    make_dimmed_stop_sheet(&base, w, h)
                } else {
                    base
                }
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, 10_000_000).unwrap();
        assert_eq!(res.start_reason, TrimReason::GlobalDimming);
        assert_eq!(res.end_reason, TrimReason::GlobalDimming);
        // Safety margins suppressed at both ends because 3.6s > 3.5s and 6.4s < 6.5s!
        assert_eq!(res.clean_start_idx, 2);
        assert_eq!(res.trim_start_us, 3_500_000);
        assert_eq!(res.clean_end_idx, 8);
        assert_eq!(res.trim_end_us, 6_500_000);
    }

    #[test]
    fn detect_chrome_20th_percentile_tolerates_two_glitches_and_rejects_three_of_ten() {
        let dims = FrameDims::new(400, 260).unwrap();
        let layout = RoiHorizontalLayout::for_width(dims.width()).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let roi_x0 = layout.roi_start() as usize;
        let roi_w = layout.roi_width() as usize;
        let page = make_textured_page(w, 1800);
        let top_chrome = 32usize;
        let bottom_chrome = 24usize;

        // Build 11 frames -> 10 moving pairs. Rows 28..32 carry a pulsing indicator (10% of ROI
        // width changes by 200 every frame -> pair pixel_mad = 20.0 > 2.5, static_pixel_fraction = 0.90).
        // Inject a 40%-wide transient glitch on selected frames so affected pairs drop to
        // static_pixel_fraction = 0.50 (< 0.85).
        let build_frames = |glitch_frames: &[usize]| -> Vec<Vec<u8>> {
            (0..11)
                .map(|i| {
                    let mut frame = render_frame_with_opaque_chrome(
                        &page,
                        w,
                        h,
                        i * 40,
                        top_chrome,
                        bottom_chrome,
                    );
                    let dot_w = roi_w / 10;
                    for y in 28..top_chrome {
                        for x in roi_x0..(roi_x0 + dot_w) {
                            // High-contrast alternating stroke pattern (still 10% of ROI width so
                            // unglitched static_pixel_fraction == 0.90 >= 0.85, while edge_mad > 3.5
                            // ensures the row is tested strictly against OPAQUE_STATIC_FRACTION_THRESHOLD).
                            frame[y * w + x] = if (x + i) % 2 == 0 { 20 } else { 220 };
                        }
                        if glitch_frames.contains(&i) {
                            for x in (roi_x0 + dot_w)..(roi_x0 + dot_w + (roi_w * 40) / 100) {
                                frame[y * w + x] = if x % 2 == 0 { 10 } else { 180 };
                            }
                        }
                    }
                    frame
                })
                .collect()
        };

        // 1 glitched interior frame (frame 5) affects 2 of 10 moving pairs (20%) -> tolerated!
        let owned_two = build_frames(&[5]);
        let refs_two: Vec<&[u8]> = owned_two.iter().map(Vec::as_slice).collect();
        let res_two = detect_chrome(dims, &refs_two).unwrap();
        assert_eq!(res_two.moving_pairs, 10);
        assert_eq!(res_two.crop.top(), top_chrome as u32);

        // Glitched frames 5 (pairs 4,5) and 10 (pair 9) affect 3 of 10 moving pairs (30% > 20%) -> rejected!
        let owned_three = build_frames(&[5, 10]);
        let refs_three: Vec<&[u8]> = owned_three.iter().map(Vec::as_slice).collect();
        let res_three = detect_chrome(dims, &refs_three).unwrap();
        assert_eq!(res_three.moving_pairs, 10);
        assert_eq!(res_three.crop.top(), 28);
        let stop = res_three.top_stop_reason.expect("top_stop_reason populated");
        assert_eq!(stop.y, 28);
        assert!(stop.static_pixel_fraction < OPAQUE_STATIC_FRACTION_THRESHOLD);
    }

    #[test]
    fn chrome_stop_reason_covers_zero_motion_unanchored_blur_and_clamping() {
        // 1. moving_pairs == 0 -> both stop reasons are None.
        let dims = FrameDims::new(120, 128).unwrap();
        let flat = vec![128u8; 120 * 128];
        let static_res = detect_chrome(dims, &[flat.as_slice(), flat.as_slice()]).unwrap();
        assert_eq!(static_res.moving_pairs, 0);
        assert_eq!(static_res.top_stop_reason, None);
        assert_eq!(static_res.bottom_stop_reason, None);

        // 2a. Leading pending_blur (0..6) followed by OpaqueStatic (6..16) confirms 0..16
        //     and reports break row y = 16.
        let full_dims = FrameDims::new(240, 160).unwrap();
        let w = full_dims.width() as usize;
        let h = full_dims.height() as usize;
        let page = make_textured_page(w, 1200);
        let tints = [180u8, 205, 190, 215];
        let hybrid_frames: Vec<Vec<u8>> = tints
            .iter()
            .enumerate()
            .map(|(i, &tint)| {
                let mut f = render_frame_with_opaque_chrome(&page, w, h, i * 35, 16, 0);
                for y in 0..6 {
                    f[y * w..(y + 1) * w].fill(tint);
                }
                f
            })
            .collect();
        let hybrid_refs: Vec<&[u8]> = hybrid_frames.iter().map(Vec::as_slice).collect();
        let hybrid_res = detect_chrome(full_dims, &hybrid_refs).unwrap();
        assert_eq!(hybrid_res.crop.top(), 16);
        let hybrid_stop = hybrid_res.top_stop_reason.expect("top_stop_reason populated");
        assert_eq!(hybrid_stop.y, 16);
        assert!(hybrid_stop.pixel_mad > OPAQUE_ROW_MAD_THRESHOLD);

        // 2b. Unconfirmed leading pending_blur (0..6) followed directly by Moving (6..)
        //     yields crop.top() == 0 AND reports the actual Moving break row y = 6 (not y = 0!).
        let unconfirmed_frames: Vec<Vec<u8>> = tints
            .iter()
            .enumerate()
            .map(|(i, &tint)| {
                let mut f = render_frame_with_opaque_chrome(&page, w, h, i * 35, 0, 0);
                for y in 0..6 {
                    f[y * w..(y + 1) * w].fill(tint);
                }
                f
            })
            .collect();
        let unconfirmed_refs: Vec<&[u8]> = unconfirmed_frames.iter().map(Vec::as_slice).collect();
        let unconfirmed_res = detect_chrome(full_dims, &unconfirmed_refs).unwrap();
        assert_eq!(unconfirmed_res.crop.top(), 0);
        let unconfirmed_stop = unconfirmed_res
            .top_stop_reason
            .expect("top_stop_reason populated");
        assert_eq!(unconfirmed_stop.y, 6);
        assert!(unconfirmed_stop.pixel_mad > OPAQUE_ROW_MAD_THRESHOLD);

        // 2c. Same break-row diagnostic on the bottom reverse scan: unconfirmed trailing blur
        //     on bottom 6 rows (h-6..h) followed inward by Moving at h-7 reports y = h - 7!
        let bot_unconfirmed_frames: Vec<Vec<u8>> = tints
            .iter()
            .enumerate()
            .map(|(i, &tint)| {
                let mut f = render_frame_with_opaque_chrome(&page, w, h, i * 35, 0, 0);
                for y in (h - 6)..h {
                    f[y * w..(y + 1) * w].fill(tint);
                }
                f
            })
            .collect();
        let bot_unconfirmed_refs: Vec<&[u8]> =
            bot_unconfirmed_frames.iter().map(Vec::as_slice).collect();
        let bot_res = detect_chrome(full_dims, &bot_unconfirmed_refs).unwrap();
        assert_eq!(bot_res.crop.bottom(), h as u32);
        let bot_stop = bot_res
            .bottom_stop_reason
            .expect("bottom_stop_reason populated");
        assert_eq!(bot_stop.y, (h - 7) as u32);

        // 3. Proportional clamping (height 100, top 35 static + bottom 35 static -> clamped 18..82)
        // still reports exact scan stop rows y = 35 and y = 64.
        let clamp_dims = FrameDims::new(240, 100).unwrap();
        let clamp_h = clamp_dims.height() as usize;
        let clamp_frames: Vec<Vec<u8>> = (0..4)
            .map(|i| render_frame_with_opaque_chrome(&page, w, clamp_h, i * 25, 35, 35))
            .collect();
        let clamp_refs: Vec<&[u8]> = clamp_frames.iter().map(Vec::as_slice).collect();
        let clamp_res = detect_chrome(clamp_dims, &clamp_refs).unwrap();
        assert_eq!(clamp_res.crop.top(), 18);
        assert_eq!(clamp_res.crop.bottom(), 82);
        assert_eq!(clamp_res.top_stop_reason.unwrap().y, 35);
        assert_eq!(clamp_res.bottom_stop_reason.unwrap().y, 64);

        // 4. max_one_side saturation (height 100, top 45 static -> max_one_side = 36).
        let max_side_frames: Vec<Vec<u8>> = (0..4)
            .map(|i| render_frame_with_opaque_chrome(&page, w, clamp_h, i * 25, 45, 0))
            .collect();
        let max_side_refs: Vec<&[u8]> = max_side_frames.iter().map(Vec::as_slice).collect();
        let max_side_res = detect_chrome(clamp_dims, &max_side_refs).unwrap();
        assert_eq!(max_side_res.crop.top(), 36);
        assert_eq!(max_side_res.crop.bottom(), 100);
        assert_eq!(max_side_res.top_stop_reason.unwrap().y, 36);
        assert_eq!(max_side_res.bottom_stop_reason.unwrap().y, 99);
    }

    fn assert_stop_reason_bit_exact(
        actual: Option<ChromeStopReason>,
        expected: Option<ChromeStopReason>,
        label: &str,
    ) {
        match (actual, expected) {
            (None, None) => {}
            (Some(a), Some(b)) => {
                assert_eq!(a.y, b.y, "{label}: stop y mismatch");
                assert_eq!(
                    a.pixel_mad.to_bits(),
                    b.pixel_mad.to_bits(),
                    "{label}: pixel_mad bits mismatch"
                );
                assert_eq!(
                    a.static_pixel_fraction.to_bits(),
                    b.static_pixel_fraction.to_bits(),
                    "{label}: static_pixel_fraction bits mismatch"
                );
                assert_eq!(
                    a.edge_mad.to_bits(),
                    b.edge_mad.to_bits(),
                    "{label}: edge_mad bits mismatch"
                );
                assert_eq!(
                    a.edge_energy.to_bits(),
                    b.edge_energy.to_bits(),
                    "{label}: edge_energy bits mismatch"
                );
            }
            (a, b) => panic!("{label}: stop reason mismatch: actual={a:?}, expected={b:?}"),
        }
    }

    fn luma_frame_to_colored_rgba(luma: &[u8], width: usize, height: usize) -> Vec<u8> {
        let mut rgba = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let v = luma[y * width + x];
                // Vary R/G/B around v deterministically to exercise full BT.601 integer math
                // while keeping static rows static across frames.
                let delta = (((x * 3 + y * 5) % 17) as i16) - 8;
                let r = (i16::from(v) + delta).clamp(0, 255) as u8;
                let g = v;
                let b = (i16::from(v) - delta).clamp(0, 255) as u8;
                rgba.extend_from_slice(&[r, g, b, 255]);
            }
        }
        rgba
    }

    fn run_streaming_and_assert_parity(
        dims: FrameDims,
        rgba_frames: &[Vec<u8>],
        scenario: &str,
    ) -> (ChromeDetection, Vec<ChromePairMetrics>) {
        // Batch reference path: rgba_to_luma -> detect_chrome.
        let batch_lumas: Vec<Vec<u8>> = rgba_frames
            .iter()
            .map(|f| rgba_to_luma(f, dims).expect("rgba_to_luma valid"))
            .collect();
        let batch_refs: Vec<&[u8]> = batch_lumas.iter().map(Vec::as_slice).collect();
        let batch_det = detect_chrome(dims, &batch_refs).expect("batch detect_chrome valid");

        // Streaming path: rgba_to_full_roi_luma_into (reusing buffers) ->
        // compute_chrome_pair_metrics -> detect_chrome_from_pairs.
        let mut prev_roi = Vec::new();
        let mut curr_roi = Vec::new();
        let mut pairs = Vec::with_capacity(rgba_frames.len().saturating_sub(1));
        let mut prev_ptr_after_alloc: Option<*const u8> = None;
        let mut curr_ptr_after_alloc: Option<*const u8> = None;

        for (idx, rgba) in rgba_frames.iter().enumerate() {
            let layout = rgba_to_full_roi_luma_into(rgba, dims, &mut curr_roi)
                .expect("rgba_to_full_roi_luma_into valid");
            assert_eq!(
                curr_roi.len(),
                (layout.roi_width() as usize) * (dims.height() as usize),
                "{scenario}: ROI luma length mismatch"
            );

            if idx == 0 {
                curr_ptr_after_alloc = Some(curr_roi.as_ptr());
            } else if idx == 1 {
                prev_ptr_after_alloc = Some(prev_roi.as_ptr());
                // After idx == 0 swap, curr_roi was empty and just allocated on idx == 1.
                assert_eq!(prev_ptr_after_alloc, curr_ptr_after_alloc);
                curr_ptr_after_alloc = Some(curr_roi.as_ptr());
            } else {
                // Once both buffers have been populated, subsequent frames must reuse
                // their existing heap allocations without reallocating.
                let expected_ptr = if idx % 2 == 0 {
                    prev_ptr_after_alloc
                } else {
                    curr_ptr_after_alloc
                };
                assert_eq!(
                    Some(curr_roi.as_ptr()),
                    expected_ptr,
                    "{scenario}: expected allocation reuse on frame {idx}"
                );
            }

            if idx > 0 {
                let pair = compute_chrome_pair_metrics(
                    &prev_roi,
                    &curr_roi,
                    layout.roi_width(),
                    dims.height(),
                )
                .expect("compute_chrome_pair_metrics valid");
                assert_eq!(pair.height(), dims.height());
                pairs.push(pair);
            }
            std::mem::swap(&mut prev_roi, &mut curr_roi);
        }

        let stream_det =
            detect_chrome_from_pairs(dims.height(), &pairs).expect("detect_chrome_from_pairs valid");

        assert_eq!(stream_det.crop, batch_det.crop, "{scenario}: crop mismatch");
        assert_eq!(
            stream_det.moving_pairs, batch_det.moving_pairs,
            "{scenario}: moving_pairs mismatch"
        );
        assert_eq!(
            stream_det.total_pairs, batch_det.total_pairs,
            "{scenario}: total_pairs mismatch"
        );
        assert_stop_reason_bit_exact(
            stream_det.top_stop_reason,
            batch_det.top_stop_reason,
            &format!("{scenario} top_stop_reason"),
        );
        assert_stop_reason_bit_exact(
            stream_det.bottom_stop_reason,
            batch_det.bottom_stop_reason,
            &format!("{scenario} bottom_stop_reason"),
        );

        (stream_det, pairs)
    }

    #[test]
    fn streaming_chrome_pair_metrics_matches_detect_chrome_bit_for_bit_across_widths() {
        // Test widths including 402 (roi_width = 362, % 4 == 2), 1206 (roi_width = 1086, % 4 == 2),
        // 160 (roi_width = 144, % 4 == 0), and 1 (roi_width = 1, edge_w == 0).
        let configs: [(u32, u32, usize, usize); 4] = [
            (402, 240, 36, 28),
            (1206, 200, 32, 24),
            (160, 240, 36, 28),
            (1, 128, 16, 14),
        ];

        for (w, h, top_c, bot_c) in configs {
            let dims = FrameDims::new(w, h).unwrap();
            let layout = RoiHorizontalLayout::for_width(w).unwrap();
            if w == 402 {
                assert_eq!(layout.roi_width(), 362);
                assert_eq!(layout.roi_width() % 4, 2);
            }
            let wu = w as usize;
            let hu = h as usize;
            let page = make_textured_page(wu, hu + 400);

            // 1. Opaque top + bottom bars with interleaved stationary pauses.
            let pause_offsets = [0usize, 0, 0, 35, 70, 70, 105, 140];
            let opaque_rgba: Vec<Vec<u8>> = pause_offsets
                .iter()
                .map(|&sy| {
                    let luma = render_frame_with_opaque_chrome(&page, wu, hu, sy, top_c, bot_c);
                    luma_frame_to_colored_rgba(&luma, wu, hu)
                })
                .collect();
            let (det, pairs) = run_streaming_and_assert_parity(
                dims,
                &opaque_rgba,
                &format!("opaque+pauses {w}x{h}"),
            );
            assert_eq!(det.total_pairs, pause_offsets.len() - 1);
            assert_eq!(det.moving_pairs, 4);
            assert_eq!(det.crop.top(), top_c as u32);
            assert_eq!(det.crop.bottom(), (hu - bot_c) as u32);
            // Stationary pairs have central_mad == 0.0; moving pairs exceed threshold.
            assert_eq!(pairs[0].central_mad(), 0.0);
            assert_eq!(pairs[1].central_mad(), 0.0);
            assert!(pairs[2].central_mad() >= PAIR_MOTION_THRESHOLD);
            assert_eq!(pairs[4].central_mad(), 0.0);

            // 2. 0-px chrome (fullscreen scrolling).
            let full_rgba: Vec<Vec<u8>> = [0usize, 30, 60, 90, 120]
                .iter()
                .map(|&sy| {
                    let luma = render_frame_with_opaque_chrome(&page, wu, hu, sy, 0, 0);
                    luma_frame_to_colored_rgba(&luma, wu, hu)
                })
                .collect();
            let (full_det, _) = run_streaming_and_assert_parity(
                dims,
                &full_rgba,
                &format!("zero-chrome {w}x{h}"),
            );
            assert_eq!(full_det.crop.top(), 0);
            assert_eq!(full_det.crop.bottom(), h);

            // 3. Purely static recording (moving_pairs == 0 -> None stop reasons).
            let static_frame = luma_frame_to_colored_rgba(
                &render_frame_with_opaque_chrome(&page, wu, hu, 0, top_c, bot_c),
                wu,
                hu,
            );
            let static_rgba = vec![static_frame.clone(), static_frame.clone(), static_frame];
            let (static_det, static_pairs) = run_streaming_and_assert_parity(
                dims,
                &static_rgba,
                &format!("all-static {w}x{h}"),
            );
            assert_eq!(static_det.moving_pairs, 0);
            assert_eq!(static_det.top_stop_reason, None);
            assert_eq!(static_det.bottom_stop_reason, None);
            assert!(static_pairs.iter().all(|p| p.central_mad() == 0.0));

            // 4. Frosted top and bottom bars (for widths with horizontal edges).
            if w > 1 {
                let tints: [u8; 6] = [180, 205, 190, 215, 185, 210];
                let frosted_rgba: Vec<Vec<u8>> = tints
                    .iter()
                    .enumerate()
                    .map(|(i, &tint)| {
                        let sy = i * 40;
                        let mut luma = vec![0u8; wu * hu];
                        for y in 0..hu {
                            let dst = &mut luma[y * wu..(y + 1) * wu];
                            if y < top_c {
                                for (x, px) in dst.iter_mut().enumerate() {
                                    if (8..(top_c - 6)).contains(&y) && (x % 8 < 4) {
                                        *px = tint.saturating_sub(110);
                                    } else {
                                        *px = tint;
                                    }
                                }
                            } else if y >= hu - bot_c {
                                let rel = y - (hu - bot_c);
                                for (x, px) in dst.iter_mut().enumerate() {
                                    if (6..(bot_c - 6)).contains(&rel) && (x % 10 < 5) {
                                        *px = tint.saturating_sub(110);
                                    } else {
                                        *px = tint;
                                    }
                                }
                            } else {
                                let src_y = sy + (y - top_c);
                                dst.copy_from_slice(&page[src_y * wu..(src_y + 1) * wu]);
                            }
                        }
                        luma_frame_to_colored_rgba(&luma, wu, hu)
                    })
                    .collect();
                let (frosted_det, _) = run_streaming_and_assert_parity(
                    dims,
                    &frosted_rgba,
                    &format!("frosted {w}x{h}"),
                );
                assert_eq!(frosted_det.moving_pairs, 5);
                assert_eq!(frosted_det.crop.top(), top_c as u32);
                assert_eq!(frosted_det.crop.bottom(), (hu - bot_c) as u32);
            }
        }
    }

    #[test]
    fn streaming_chrome_helpers_fail_fast_without_corrupting_output_buffer() {
        // 1. rgba_to_full_roi_luma_into validates input length BEFORE mutating `out`.
        let dims = FrameDims::new(40, 10).unwrap();
        let expected_bytes = dims.rgba_frame_bytes();
        let sentinel = vec![0xA5u8, 0x5A, 0x11, 0x22, 0x33];
        let mut out = sentinel.clone();

        // Too short.
        let err_short = rgba_to_full_roi_luma_into(&[0u8; 12], dims, &mut out)
            .expect_err("short rgba buffer must fail fast");
        assert_eq!(
            err_short,
            StitchError::InvalidBufferLength {
                expected: expected_bytes,
                actual: 12,
            }
        );
        assert_eq!(out, sentinel, "out buffer must remain untouched on error");

        // Too long.
        let too_long = vec![0u8; expected_bytes as usize + 4];
        let err_long = rgba_to_full_roi_luma_into(&too_long, dims, &mut out)
            .expect_err("oversized rgba buffer must fail fast");
        assert_eq!(
            err_long,
            StitchError::InvalidBufferLength {
                expected: expected_bytes,
                actual: expected_bytes + 4,
            }
        );
        assert_eq!(out, sentinel, "out buffer must remain untouched on error");

        // 2. compute_chrome_pair_metrics rejects zero dimensions and mismatched lengths.
        assert_eq!(
            compute_chrome_pair_metrics(&[], &[], 0, 64),
            Err(StitchError::InvalidDimension {
                width: 0,
                height: 64
            })
        );
        assert_eq!(
            compute_chrome_pair_metrics(&[], &[], 32, 0),
            Err(StitchError::InvalidDimension {
                width: 32,
                height: 0
            })
        );
        assert_eq!(
            compute_chrome_pair_metrics(&[], &[], 0, 0),
            Err(StitchError::InvalidDimension {
                width: 0,
                height: 0
            })
        );

        let valid_roi = vec![128u8; 32 * 64];
        let short_roi = vec![128u8; 32 * 64 - 1];
        let long_roi = vec![128u8; 32 * 64 + 1];
        assert_eq!(
            compute_chrome_pair_metrics(&short_roi, &valid_roi, 32, 64),
            Err(StitchError::InvalidBufferLength {
                expected: 32 * 64,
                actual: 32 * 64 - 1,
            })
        );
        assert_eq!(
            compute_chrome_pair_metrics(&valid_roi, &long_roi, 32, 64),
            Err(StitchError::InvalidBufferLength {
                expected: 32 * 64,
                actual: 32 * 64 + 1,
            })
        );

        // 3. detect_chrome_from_pairs rejects height < MIN_ACTIVE_BAND_PX, empty pairs,
        //    and mismatched pair heights.
        assert_eq!(
            detect_chrome_from_pairs(0, &[]),
            Err(StitchError::InvalidCropBand {
                top: 0,
                bottom: 0,
                frame_height: 0,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            })
        );
        assert_eq!(
            detect_chrome_from_pairs(MIN_ACTIVE_BAND_PX - 1, &[]),
            Err(StitchError::InvalidCropBand {
                top: 0,
                bottom: MIN_ACTIVE_BAND_PX - 1,
                frame_height: MIN_ACTIVE_BAND_PX - 1,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            })
        );
        assert_eq!(
            detect_chrome_from_pairs(MIN_ACTIVE_BAND_PX, &[]),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 })
        );

        let pair_h64 = compute_chrome_pair_metrics(&valid_roi, &valid_roi, 32, 64).unwrap();
        let pair_h80_buf = vec![128u8; 32 * 80];
        let pair_h80 = compute_chrome_pair_metrics(&pair_h80_buf, &pair_h80_buf, 32, 80).unwrap();

        // Single mismatched pair.
        let err_mismatch_first = detect_chrome_from_pairs(80, std::slice::from_ref(&pair_h64))
            .expect_err("mismatched pair height must fail fast");
        assert!(matches!(err_mismatch_first, StitchError::InvalidConfig(_)));
        assert_eq!(err_mismatch_first.error_code(), "INVALID_CONFIG");

        // Second pair mismatches expected height.
        let err_mismatch_second = detect_chrome_from_pairs(64, &[pair_h64, pair_h80])
            .expect_err("later mismatched pair height must fail fast");
        assert!(matches!(err_mismatch_second, StitchError::InvalidConfig(_)));
        assert_eq!(err_mismatch_second.error_code(), "INVALID_CONFIG");
    }

    /// Generates a realistic `402 px`-wide mobile feed page with alternating rich cards,
    /// photo banners, dark/light sections, and crisp 2-3px text strokes.
    fn make_realistic_ios_feed_page(width: usize, page_height: usize) -> Vec<u8> {
        let mut page = vec![244u8; width * page_height];
        for y in 0..page_height {
            let card_id = y / 120;
            let cy = y % 120;
            let dark_banner = card_id % 3 == 1;
            let row = &mut page[y * width..(y + 1) * width];

            if dark_banner && (12..106).contains(&cy) {
                // Dark media/hero card with spatially varying photo gradients.
                for (x, px) in row.iter_mut().enumerate() {
                    if x >= 18 && x < width - 18 {
                        let base = 36 + (((x * 3 + cy * 5 + card_id * 41) % 60) as u8);
                        *px = base;
                    }
                }
            } else if (10..110).contains(&cy) {
                // Light card with crisp 2-3px Retina text glyphs across the width.
                for (x, px) in row.iter_mut().enumerate() {
                    if x >= 20 && x < width - 20 {
                        let line_y = cy % 14;
                        if (2..9).contains(&line_y) {
                            let h = ((x / 3) * 19 + card_id * 53 + (cy / 14) * 31) % 7;
                            *px = if h < 3 { 24 } else { 248 };
                        } else {
                            *px = 248;
                        }
                    }
                }
            }
        }
        page
    }

    /// Renders a spatially blurred translucent frosted glass band (`y_range`) over the
    /// underlying scrolling page using a separable 2D box blur (`radius = 18 px`) blended with
    /// `material_tint` (80% iOS `systemChromeMaterial` tint + 20% spatially blurred scrolling content).
    fn apply_spatially_blurred_frosted_band(
        frame: &mut [u8],
        page: &[u8],
        width: usize,
        scroll_y: usize,
        y_range: std::ops::Range<usize>,
        material_tint: u8,
    ) {
        let radius = 18usize;
        let page_height = page.len() / width;
        let y_start = y_range.start;
        let y_end = y_range.end;
        let band_h = y_end - y_start;
        // Pass 1: horizontal box blur for rows covering [y_start - radius .. y_end + radius].
        let src_y0 = (scroll_y + y_start).saturating_sub(radius);
        let src_y1 = (scroll_y + y_end + radius).min(page_height);
        let h_rows = src_y1 - src_y0;
        let mut h_blur = vec![0u16; h_rows * width];
        let mut prefix = vec![0u32; width + 1];

        for ry in 0..h_rows {
            let src_row = &page[(src_y0 + ry) * width..(src_y0 + ry + 1) * width];
            prefix[0] = 0;
            for x in 0..width {
                prefix[x + 1] = prefix[x] + u32::from(src_row[x]);
            }
            for x in 0..width {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius + 1).min(width);
                let avg = (prefix[x1] - prefix[x0]) / ((x1 - x0) as u32);
                h_blur[ry * width + x] = avg as u16;
            }
        }

        // Pass 2: vertical box blur + 80/20 iOS systemChromeMaterial composite.
        for by in 0..band_h {
            let abs_y = scroll_y + y_start + by;
            let vy0 = abs_y.saturating_sub(radius).saturating_sub(src_y0);
            let vy1 = (abs_y + radius + 1).min(src_y1) - src_y0;
            let count = (vy1 - vy0) as u32;
            let dst_row = &mut frame[(y_start + by) * width..(y_start + by + 1) * width];
            for (x, px) in dst_row.iter_mut().enumerate() {
                let mut sum = 0u32;
                for ry in vy0..vy1 {
                    sum += u32::from(h_blur[ry * width + x]);
                }
                let blurred = (sum / count) as u16;
                *px = ((u16::from(material_tint) * 80 + blurred * 20 + 50) / 100) as u8;
            }
        }
    }

    /// Paints thin 2-3px Retina glyphs (e.g. status clock, icons, sparse nav title) onto `frame`.
    fn paint_thin_strokes(
        frame: &mut [u8],
        width: usize,
        y_range: std::ops::Range<usize>,
        stroke_xs: &[usize],
        stroke_w: usize,
        luma: u8,
    ) {
        for y in y_range {
            let row = &mut frame[y * width..(y + 1) * width];
            for &sx in stroke_xs {
                let end = (sx + stroke_w).min(width);
                if sx < end {
                    row[sx..end].fill(luma);
                }
            }
        }
    }

    /// Paints realistic iPhone 16 Pro (1/3 scale, 402 px wide) status bar elements:
    /// Dynamic Island pill (~31% width), left `9:41` thin strokes, right signal/wifi/battery,
    /// plus optional live ticking timer inside Dynamic Island and clock minute rollover.
    fn paint_ios_status_bar(
        frame: &mut [u8],
        width: usize,
        frame_idx: usize,
        timer_tick: Option<usize>,
        clock_rollover: bool,
    ) {
        // Dynamic Island pill: centered ~31% width (124 px of 402 px), rows 5..17, solid black.
        let pill_w = (width * 31) / 100;
        let pill_x0 = (width - pill_w) / 2;
        for y in 5..17 {
            let inset = if y == 5 || y == 16 { 4 } else { 0 };
            for x in (pill_x0 + inset)..(pill_x0 + pill_w - inset) {
                frame[y * width + x] = 4;
            }
        }

        // Optional ticking live timer inside Dynamic Island: pinned red dot + "0:0" prefix
        // with a realistic trailing seconds digit (~5 px wide) advancing on `timer_tick`.
        if let Some(tick) = timer_tick {
            let dot_x0 = pill_x0 + 10;
            for y in 9..13 {
                frame[y * width + dot_x0..y * width + dot_x0 + 4].fill(140);
            }
            let prefix_x = pill_x0 + pill_w - 30;
            paint_thin_strokes(frame, width, 8..14, &[prefix_x, prefix_x + 6, prefix_x + 12], 2, 220);
            let digit_x = pill_x0 + pill_w - 14 + (tick % 3);
            paint_thin_strokes(frame, width, 8..14, &[digit_x], 2, 220);
        }

        // Left clock ("9:41" -> optionally rolls to "9:42" on frames >= 4), thin 2-3px strokes.
        let left_strokes = if clock_rollover && frame_idx >= 4 {
            [36usize, 43, 49, 55, 61, 68, 75]
        } else {
            [36usize, 43, 49, 55, 61, 68, 74]
        };
        paint_thin_strokes(frame, width, 7..15, &left_strokes, 2, 16);

        // Right status icons (signal bars, Wi-Fi arc, battery outline), thin 2-3px strokes.
        let right_strokes = [
            306usize, 311, 316, 321, 330, 336, 342, 350, 358, 366, 372,
        ];
        paint_thin_strokes(frame, width, 7..15, &right_strokes, 2, 16);
    }

    #[test]
    fn realistic_ios_frosted_and_hybrid_chrome_matrix() {
        let dims = FrameDims::new(402, 874).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let page = make_realistic_ios_feed_page(w, 2600);
        let scroll_offsets = [0usize, 75, 155, 240, 330, 420, 515, 610];

        // Case 1: Full realistic iPhone 16 Pro frosted top bar (52 px) + frosted bottom tab bar
        //         with Home Indicator pill (56 px), spatially varying blurred scrolling backdrop,
        //         leading frosted margin above Dynamic Island, thin 2-3px Retina status/nav glyphs,
        //         frosted gap, and sparse centered nav title + `<` chevron.
        let top_h = 52usize;
        let bot_h = 56usize;
        let frosted_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .enumerate()
            .map(|(i, &sy)| {
                let mut frame = vec![0u8; w * h];
                for y in 0..h {
                    let src = &page[(sy + y) * w..(sy + y + 1) * w];
                    frame[y * w..(y + 1) * w].copy_from_slice(src);
                }
                apply_spatially_blurred_frosted_band(&mut frame, &page, w, sy, 0..top_h, 232);
                paint_ios_status_bar(&mut frame, w, i, None, false);
                // Sparse nav bar (rows 27..45): `<` back chevron + centered title + right icon.
                paint_thin_strokes(
                    &mut frame,
                    w,
                    29..43,
                    &[
                        28, 34, // `<` chevron
                        166, 173, 180, 188, 196, 204, 212, 220, 228, 235, // sparse title
                        356, 364, // right action icon
                    ],
                    2,
                    18,
                );

                // Bottom frosted tab/composer bar (rows h-56..h) + Home Indicator pill.
                apply_spatially_blurred_frosted_band(
                    &mut frame,
                    &page,
                    w,
                    sy,
                    (h - bot_h)..h,
                    232,
                );
                // 4 tab icons + thin labels (rows h-48..h-18).
                paint_thin_strokes(
                    &mut frame,
                    w,
                    (h - 48)..(h - 18),
                    &[
                        52, 60, 68, 76, // tab 1
                        144, 152, 160, 168, // tab 2
                        236, 244, 252, 260, // tab 3
                        326, 334, 342, 350, // tab 4
                    ],
                    2,
                    22,
                );
                // Home Indicator pill (~36% width, rows h-10..h-6).
                let hi_w = (w * 36) / 100;
                let hi_x0 = (w - hi_w) / 2;
                for y in (h - 10)..(h - 6) {
                    frame[y * w + hi_x0..y * w + hi_x0 + hi_w].fill(18);
                }
                frame
            })
            .collect();
        let frosted_refs: Vec<&[u8]> = frosted_frames.iter().map(Vec::as_slice).collect();
        let frosted_res = detect_chrome(dims, &frosted_refs).unwrap();
        assert_eq!(frosted_res.moving_pairs, scroll_offsets.len() - 1);
        assert_eq!(
            frosted_res.crop.top(),
            top_h as u32,
            "frosted top stop={:?}, bottom={:?} stop={:?}",
            frosted_res.top_stop_reason,
            frosted_res.crop.bottom(),
            frosted_res.bottom_stop_reason
        );
        assert_eq!(frosted_res.crop.bottom(), (h - bot_h) as u32);
        assert_eq!(frosted_res.top_stop_reason.unwrap().y, top_h as u32);
        assert_eq!(frosted_res.bottom_stop_reason.unwrap().y, (h - bot_h - 1) as u32);

        // Case 2: Hybrid frosted status margin (0..18, leading blur + Dynamic Island) over
        //         opaque solid nav bar (18..52).
        let hybrid_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .enumerate()
            .map(|(i, &sy)| {
                let mut frame = vec![0u8; w * h];
                for y in 0..h {
                    let src = &page[(sy + y) * w..(sy + y + 1) * w];
                    frame[y * w..(y + 1) * w].copy_from_slice(src);
                }
                // Leading pure frosted margin (0..18) above solid opaque nav bar (18..52).
                apply_spatially_blurred_frosted_band(&mut frame, &page, w, sy, 0..18, 228);
                // Only Dynamic Island pill (opaque black) on 5..17 without wide glyphs, plus solid bar 18..52.
                let pill_w = (w * 31) / 100;
                let pill_x0 = (w - pill_w) / 2;
                for y in 5..17 {
                    frame[y * w + pill_x0..y * w + pill_x0 + pill_w].fill(4);
                }
                for y in 18..top_h {
                    frame[y * w..(y + 1) * w].fill(246);
                }
                paint_thin_strokes(&mut frame, w, 26..42, &[30, 180, 190, 200, 210], 3, 20);
                let _ = i;
                frame
            })
            .collect();
        let hybrid_refs: Vec<&[u8]> = hybrid_frames.iter().map(Vec::as_slice).collect();
        let hybrid_res = detect_chrome(dims, &hybrid_refs).unwrap();
        assert_eq!(hybrid_res.crop.top(), top_h as u32);
        assert_eq!(hybrid_res.crop.bottom(), h as u32);

        // Case 3: Ticking Dynamic Island live timer + clock minute rollover on BOTH frosted
        //         (realistic 1 Hz timer + clock minute rollover across 16 probe frames / 15 pairs)
        //         and opaque (every-frame tick) status bars.
        let ticking_offsets: Vec<usize> = (0..16).map(|i| i * 50).collect();
        for is_frosted in [true, false] {
            let ticking_frames: Vec<Vec<u8>> = ticking_offsets
                .iter()
                .enumerate()
                .map(|(i, &sy)| {
                    let mut frame = vec![0u8; w * h];
                    for y in 0..h {
                        let src = &page[(sy + y) * w..(sy + y + 1) * w];
                        frame[y * w..(y + 1) * w].copy_from_slice(src);
                    }
                    if is_frosted {
                        apply_spatially_blurred_frosted_band(
                            &mut frame, &page, w, sy, 0..top_h, 230,
                        );
                    } else {
                        for y in 0..top_h {
                            frame[y * w..(y + 1) * w].fill(244);
                        }
                    }
                    // 16 frames across ~2.6s (~6 fps probe): 1 Hz timer ticks at frames 6 and 12
                    // (2/15 pairs) and clock rolls over at frame 4 (1/15 pairs) -> 3/15 = 20%.
                    let tick = if is_frosted { i / 6 } else { i };
                    paint_ios_status_bar(&mut frame, w, i, Some(tick), true);
                    paint_thin_strokes(
                        &mut frame,
                        w,
                        29..43,
                        &[28, 34, 166, 173, 180, 188, 196, 204, 212, 220, 356, 364],
                        2,
                        18,
                    );
                    frame
                })
                .collect();
            let ticking_refs: Vec<&[u8]> = ticking_frames.iter().map(Vec::as_slice).collect();
            let ticking_res = detect_chrome(dims, &ticking_refs).unwrap();
            assert_eq!(
                ticking_res.crop.top(),
                top_h as u32,
                "ticking timer + clock rollover failed (frosted={is_frosted}, stop={:?})",
                ticking_res.top_stop_reason
            );
            assert_eq!(ticking_res.crop.bottom(), h as u32);
        }

        // Case 4: Trailing-blur guardrail at full 402x874 scale — opaque header (0..32) followed
        //         by unanchored spatially-blurred padding (32..40) then scrolling content (40..)
        //         must stop strictly at 32 while reporting real break row y = 40.
        let trailing_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .map(|&sy| {
                let mut frame = vec![0u8; w * h];
                for y in 0..h {
                    let src = &page[(sy + y) * w..(sy + y + 1) * w];
                    frame[y * w..(y + 1) * w].copy_from_slice(src);
                }
                for y in 0..32 {
                    frame[y * w..(y + 1) * w].fill(244);
                }
                paint_thin_strokes(&mut frame, w, 10..24, &[32, 180, 190, 200, 210], 3, 20);
                apply_spatially_blurred_frosted_band(&mut frame, &page, w, sy, 32..40, 230);
                frame
            })
            .collect();
        let trailing_refs: Vec<&[u8]> = trailing_frames.iter().map(Vec::as_slice).collect();
        let trailing_res = detect_chrome(dims, &trailing_refs).unwrap();
        assert_eq!(trailing_res.crop.top(), 32);
        assert_eq!(trailing_res.top_stop_reason.unwrap().y, 40);
        assert_eq!(trailing_res.crop.bottom(), h as u32);
    }

    #[test]
    fn negative_zero_px_chrome_guardrails_matrix() {
        let dims = FrameDims::new(402, 874).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let page = make_realistic_ios_feed_page(w, 2600);
        let scroll_offsets = [0usize, 80, 160, 240, 320, 400];

        // 1. Fullscreen scrolling rich text / feed cards -> 0 px top & bottom chrome.
        let rich_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .map(|&sy| page[sy * w..(sy + h) * w].to_vec())
            .collect();
        let rich_refs: Vec<&[u8]> = rich_frames.iter().map(Vec::as_slice).collect();
        let rich_res = detect_chrome(dims, &rich_refs).unwrap();
        assert_eq!(rich_res.crop.top(), 0);
        assert_eq!(rich_res.crop.bottom(), h as u32);

        // 2. Fullscreen scrolling cards over a textured static photo wallpaper -> 0 px chrome.
        let mut wallpaper = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let grad = (y * 120) / h;
                let tex = ((x * 13 + y * 7) % 44) as isize - 22;
                wallpaper[y * w + x] = (70 + grad as isize + tex).clamp(20, 210) as u8;
            }
        }
        let photo_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .map(|&sy| {
                let mut frame = wallpaper.clone();
                // Full-height scrolling foreground cards covering 35% of row width at alternating X
                // positions on every row band so no edge row stays >= 85% static.
                for y in 0..h {
                    let doc_y = sy + y;
                    let card_id = doc_y / 48;
                    let card_w = (w * 38) / 100;
                    let card_x0 = if card_id % 2 == 0 { 28 } else { w - 28 - card_w };
                    let row = &mut frame[y * w..(y + 1) * w];
                    for (x, px) in row[card_x0..card_x0 + card_w].iter_mut().enumerate() {
                        *px = if ((x / 3 + (doc_y / 6) * 5 + card_id * 11) % 5) < 2 {
                            18
                        } else {
                            248
                        };
                    }
                }
                frame
            })
            .collect();
        let photo_refs: Vec<&[u8]> = photo_frames.iter().map(Vec::as_slice).collect();
        let photo_res = detect_chrome(dims, &photo_refs).unwrap();
        assert_eq!(photo_res.crop.top(), 0);
        assert_eq!(photo_res.crop.bottom(), h as u32);

        // 3. Fullscreen scrolling horizontal stripes (spatially smooth low-gradient bands) -> 0 px.
        let mut stripe_page = vec![0u8; w * 2600];
        for y in 0..2600 {
            // Smooth sinusoidal horizontal gradient bands (zero X-gradient, varying vertically).
            let phase = (y % 48) as f32 / 48.0 * std::f32::consts::TAU;
            let v = (180.0 + 18.0 * phase.sin()).round() as u8;
            stripe_page[y * w..(y + 1) * w].fill(v);
        }
        let stripe_frames: Vec<Vec<u8>> = [0usize, 15, 31, 47, 62, 78]
            .iter()
            .map(|&sy| stripe_page[sy * w..(sy + h) * w].to_vec())
            .collect();
        let stripe_refs: Vec<&[u8]> = stripe_frames.iter().map(Vec::as_slice).collect();
        let stripe_res = detect_chrome(dims, &stripe_refs).unwrap();
        assert_eq!(stripe_res.crop.top(), 0);
        assert_eq!(stripe_res.crop.bottom(), h as u32);

        // 4. Home-Indicator-only page (no bottom tab bar — scrolling page extends to bottom edge
        //    behind a centered ~36%-wide Home Indicator pill at rows h-10..h-6) -> 0 px bottom.
        let hi_w = (w * 36) / 100;
        let hi_x0 = (w - hi_w) / 2;
        let hi_frames: Vec<Vec<u8>> = scroll_offsets
            .iter()
            .map(|&sy| {
                let mut frame = page[sy * w..(sy + h) * w].to_vec();
                for y in (h - 10)..(h - 6) {
                    frame[y * w + hi_x0..y * w + hi_x0 + hi_w].fill(18);
                }
                frame
            })
            .collect();
        let hi_refs: Vec<&[u8]> = hi_frames.iter().map(Vec::as_slice).collect();
        let hi_res = detect_chrome(dims, &hi_refs).unwrap();
        assert_eq!(hi_res.crop.top(), 0);
        assert_eq!(hi_res.crop.bottom(), h as u32);

        // 5. Half-period scrolling horizontal stripes across an odd number of pairs (3/5 pairs
        //    have 0 diff on alternating rows) must still yield 0 px chrome under p80 aggregation.
        let mut half_stripe_page = vec![0u8; w * 2600];
        for y in 0..2600 {
            let v = if (y / 24) % 2 == 0 { 165u8 } else { 195u8 };
            half_stripe_page[y * w..(y + 1) * w].fill(v);
        }
        let half_stripe_frames: Vec<Vec<u8>> = [0usize, 12, 24, 36, 48, 60]
            .iter()
            .map(|&sy| half_stripe_page[sy * w..(sy + h) * w].to_vec())
            .collect();
        let half_stripe_refs: Vec<&[u8]> = half_stripe_frames.iter().map(Vec::as_slice).collect();
        let half_stripe_res = detect_chrome(dims, &half_stripe_refs).unwrap();
        assert_eq!(half_stripe_res.crop.top(), 0);
        assert_eq!(half_stripe_res.crop.bottom(), h as u32);
    }

    #[test]
    fn sparse_chat_cards_over_textured_static_photo_wallpaper_no_false_overcrop() {
        // Regression test: sparse scrolling chat bubbles (cardPitch = 110, cardH = 38 -> 65%
        // static textured wallpaper gaps between cards) over a high-texture static photo
        // wallpaper produce boundary rows right next to chrome where >50% of moving pairs are
        // wallpaper->wallpaper (0 diff) or untextured card-top padding. Under symmetric p80
        // pixel_mad/edge_mad aggregation, none of those active rows are falsely over-cropped.
        let dims = FrameDims::new(200, 280).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let top_h = 32usize;
        let bot_h = 28usize;
        let band_h = h - top_h - bot_h; // 220

        let mut wallpaper = vec![0u8; w * band_h];
        for y in 0..band_h {
            for x in 0..w {
                let grad = (y * 130) / band_h;
                let wave = ((x * 11 + y * 5) % 52) as isize - 26;
                wallpaper[y * w + x] = (70 + grad as isize + wave).clamp(15, 215) as u8;
            }
        }

        let card_pitch = 110usize;
        let card_h = 38usize;
        let owned: Vec<Vec<u8>> = (0..9)
            .map(|i| {
                let scroll_y = i * 45;
                let mut frame = vec![0u8; w * h];
                for y in 0..top_h {
                    frame[y * w..(y + 1) * w].fill(238);
                }
                for y in 0..band_h {
                    let dst = &mut frame[(top_h + y) * w..(top_h + y + 1) * w];
                    dst.copy_from_slice(&wallpaper[y * w..(y + 1) * w]);
                    let doc_y = scroll_y + y;
                    let card_id = doc_y / card_pitch;
                    let local_y = doc_y % card_pitch;
                    if local_y >= card_h {
                        continue;
                    }
                    let card_w = (w * (42 + ((card_id * 37) % 20))) / 100;
                    let x0 = (w * 12) / 100
                        + ((card_id * 29) % (w - card_w - (w * 24) / 100).max(1));
                    let x1 = (x0 + card_w).min(w - 12);
                    for (x, px) in dst[x0..x1].iter_mut().enumerate() {
                        let abs_x = x0 + x;
                        let is_text = (10..=28).contains(&local_y)
                            && ((((abs_x / 4) * 17) ^ (card_id * 53)) & 3) < 2;
                        *px = if is_text { 20 } else { 248 };
                    }
                }
                for y in (h - bot_h)..h {
                    frame[y * w..(y + 1) * w].fill(232);
                }
                frame
            })
            .collect();

        // Confirm the exact adversarial precondition: on boundary row frame_y = 245 (band y = 213),
        // strictly more than 50% (5 of 8) of consecutive pairs are pure wallpaper->wallpaper (0 diff)!
        let layout = RoiHorizontalLayout::for_width(dims.width()).unwrap();
        let x0 = layout.roi_start() as usize;
        let x1 = x0 + (layout.roi_width() as usize);
        let zero_diff_pairs_at_245 = owned
            .windows(2)
            .filter(|pair| pair[0][245 * w + x0..245 * w + x1] == pair[1][245 * w + x0..245 * w + x1])
            .count();
        assert!(
            zero_diff_pairs_at_245 > (owned.len() - 1) / 2,
            "expected >50% zero-diff pairs on boundary row 245, got {zero_diff_pairs_at_245}/{}",
            owned.len() - 1
        );

        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let res = detect_chrome(dims, &refs).unwrap();
        assert_eq!(res.moving_pairs, 8);
        assert_eq!(res.crop.top(), top_h as u32);
        assert_eq!(res.crop.bottom(), (top_h + band_h) as u32);
        assert_eq!(res.top_stop_reason.unwrap().y, top_h as u32);
        assert_eq!(res.bottom_stop_reason.unwrap().y, (top_h + band_h - 1) as u32);
    }

    #[test]
    fn auto_trim_sub_15pct_iphone_chrome_preserves_light_dark_scrolling() {
        // Realistic 402x874 (1/3 iPhone 16 Pro) proportions:
        // top 12% = 104 px, bottom 15% = 131 px, min_stable_rows = 8.
        let layout = RoiHorizontalLayout::for_width(402).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 874usize;
        let timestamps_us: Vec<u64> = (0..12).map(|i| i as u64 * 800_000).collect();
        let duration_us = 9_600_000u64;

        // Subtest A: 9.5% opaque bottom tab bar (83 px < 131 px bottom 15% band) + 7% opaque
        // top bar (61 px < 104 px top 12% band), with real scrolling textured content and dramatic
        // dark hero (frames 0..2) / dark footer (frames 10..11) transitions (luma ~210 <-> ~20).
        let top_bar_h = 61usize;
        let tab_bar_h = 83usize; // 9.5% of 874
        let light_page = make_textured_page(w, h + 1200);
        let owned_tab: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut frame = vec![0u8; w * h];
                let sy = i * 45;
                let is_dark = i <= 1 || i >= 10;
                for y in 0..h {
                    let row = &mut frame[y * w..(y + 1) * w];
                    if y < top_bar_h {
                        row.fill(236);
                    } else if y >= h - tab_bar_h {
                        row.fill(232);
                    } else if is_dark {
                        for (x, px) in row.iter_mut().enumerate() {
                            *px = if ((x + y + sy) % 9) < 3 { 40 } else { 14 };
                        }
                    } else {
                        row.copy_from_slice(&light_page[(sy + y) * w..(sy + y + 1) * w]);
                    }
                }
                frame
            })
            .collect();
        let probe_tab: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_tab.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_tab = detect_auto_trim(layout, h as u32, &probe_tab, 0, duration_us).unwrap();
        assert_eq!(res_tab.start_reason, TrimReason::None);
        assert_eq!(res_tab.end_reason, TrimReason::None);
        assert_eq!(res_tab.trim_start_us, 0);
        assert_eq!(res_tab.trim_end_us, duration_us);
        assert_eq!(res_tab.clean_start_idx, 0);
        assert_eq!(res_tab.clean_end_idx, 12);
        assert!(res_tab.pairs.iter().all(|p| !p.is_scene_cut));

        // Subtest B: 3.9% Home Indicator safe-area bar (34 px < 131 px bottom 15% band) +
        // realistic frosted top status bar (80/20 translucent glass varying continuously across
        // scrolling cards so `!has_stable_top`), with dark hero/footer transitions -> bottom
        // stable rows (34 >= min_stable_rows 8) still protect legitimate light<->dark scrolling!
        let hi_bar_h = 34usize; // 3.9% of 874
        let frosted_top_h = 48usize;
        let pill_w = (w * 31) / 100;
        let pill_x0 = (w - pill_w) / 2;
        // Spread across [196..244] in mid_indices (i=3..=9 -> median 220, dev >= 18 on 6/7 frames)
        // so even Dynamic Island rows have row_median_mad ~15.2 > 6.0 (`!has_stable_top`).
        let frosted_glass_luma: [u8; 12] = [196, 196, 224, 196, 242, 202, 220, 244, 198, 238, 196, 196];
        let owned_hi: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut frame = vec![0u8; w * h];
                let sy = i * 45;
                let is_dark = i <= 1 || i >= 10;
                let glass_luma = frosted_glass_luma[i];
                for y in 0..h {
                    let row = &mut frame[y * w..(y + 1) * w];
                    if y < frosted_top_h {
                        row.fill(glass_luma);
                        if (6..24).contains(&y) {
                            row[pill_x0..pill_x0 + pill_w].fill(6);
                        }
                    } else if y >= h - hi_bar_h {
                        row.fill(234);
                    } else if is_dark {
                        for (x, px) in row.iter_mut().enumerate() {
                            *px = if ((x + y + sy) % 9) < 3 { 42 } else { 16 };
                        }
                    } else {
                        row.copy_from_slice(&light_page[(sy + y) * w..(sy + y + 1) * w]);
                    }
                }
                frame
            })
            .collect();
        let probe_hi: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_hi.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let mid_indices_hi: Vec<usize> = (3..=9).collect();
        let top_band_hi = StableBorderBand::analyze(
            &probe_hi,
            &mid_indices_hi,
            0,
            ((h as u64 * AUTOTRIM_TOP_BORDER_PCT) / 100) as usize,
            w,
            h,
        );
        let bottom_band_h_hi = ((h as u64 * AUTOTRIM_BOTTOM_BORDER_PCT) / 100) as usize;
        let bottom_band_hi = StableBorderBand::analyze(
            &probe_hi,
            &mid_indices_hi,
            h - bottom_band_h_hi,
            bottom_band_h_hi,
            w,
            h,
        );
        assert!(
            !top_band_hi.has_stable(),
            "frosted top bar in Subtest B must exercise !has_stable_top"
        );
        assert!(
            bottom_band_hi.has_stable(),
            "3.9% Home Indicator bar must produce stable bottom rows"
        );
        let res_hi = detect_auto_trim(layout, h as u32, &probe_hi, 0, duration_us).unwrap();
        assert_eq!(res_hi.start_reason, TrimReason::None);
        assert_eq!(res_hi.end_reason, TrimReason::None);
        assert_eq!(res_hi.trim_start_us, 0);
        assert_eq!(res_hi.trim_end_us, duration_us);
        assert!(res_hi.pairs.iter().all(|p| !p.is_scene_cut));
    }

    #[test]
    fn auto_trim_oled_dark_mode_dimming_and_bright_glyph_guard() {
        let layout = RoiHorizontalLayout::for_width(402).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 400usize;
        let top_h = 36usize;
        let bot_h = 36usize;
        let timestamps_us: Vec<u64> = (0..12).map(|i| i as u64 * 800_000).collect();
        let duration_us = 9_600_000u64;

        let light_page = make_textured_page(w, h + 1200);
        let build_oled_frame = |frame_idx: usize,
                                dark_content_base: Option<u8>,
                                paint_glyphs: bool,
                                glyph_luma: u8|
         -> Vec<u8> {
            let mut frame = vec![0u8; w * h];
            let sy = frame_idx * 45;
            // OLED pure-black top & bottom bars (luma = 0), optional 80 bright status-glyph pixels
            // (10 rows x 8 cols >= min_glyph_pixels = 7) so even when dimmed by 55% the overall
            // border MAD stays ~3.26 <= 6.0 (`top_intact == true`) while `glyph_mad = 132 > 6.0`.
            if paint_glyphs {
                for y in 10..20 {
                    for x in 8..12 {
                        frame[y * w + x] = glyph_luma;
                    }
                    for x in (w - 12)..(w - 8) {
                        frame[y * w + x] = glyph_luma;
                    }
                }
            }
            for y in top_h..(h - bot_h) {
                let row = &mut frame[y * w..(y + 1) * w];
                if let Some(base) = dark_content_base {
                    // Realistic dark-mode scrolling cards/text (varying between base and base + 36
                    // so scrolling content rows inside the 12%/15% window have row MAD > 6.0).
                    let doc_y = sy + y;
                    let in_text = (doc_y % 18) < 9;
                    for (x, px) in row.iter_mut().enumerate() {
                        *px = if in_text && (((x + (doc_y / 18) * 13) % 7) < 3) {
                            base.saturating_add(36)
                        } else {
                            base
                        };
                    }
                } else {
                    row.copy_from_slice(&light_page[(sy + y) * w..(sy + y + 1) * w]);
                }
            }
            frame
        };

        // Case A: Pure-black OLED chrome (0 bright glyphs), dark-mode app (mean_luma ~26).
        // Trailing Stop Recording scrim dims by 55% (luma_diff ~14 < 18, relative drop 55% >= 40%).
        // Pure-black bar MUST NOT falsely veto dark-mode dimming!
        let owned_pure_black: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let base = build_oled_frame(i, Some(22), false, 0);
                if i >= 10 {
                    base.into_iter().map(|v| (u16::from(v) * 45 / 100) as u8).collect()
                } else {
                    base
                }
            })
            .collect();
        let probe_a: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_pure_black.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_a = detect_auto_trim(layout, h as u32, &probe_a, 0, duration_us).unwrap();
        assert_eq!(res_a.start_reason, TrimReason::None);
        assert_eq!(res_a.end_reason, TrimReason::GlobalDimming);
        assert!(res_a.trim_end_us < timestamps_us[10]);
        assert!(res_a.pairs[9].is_scene_cut);
        assert!(!res_a.pairs[4].is_scene_cut);

        // Case B: OLED near-black chrome WITH bright status-bar glyphs (luma = 240, row mean < 24)
        // that ALSO dim under the Stop Recording scrim (240 -> 108, glyph_mad = 132 > 6.0).
        // Must trim cleanly as GlobalDimming!
        let owned_dimmed_glyphs: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let base = build_oled_frame(i, Some(22), true, 240);
                if i >= 10 {
                    base.into_iter().map(|v| (u16::from(v) * 45 / 100) as u8).collect()
                } else {
                    base
                }
            })
            .collect();
        let probe_b: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_dimmed_glyphs.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let mid_indices_oled: Vec<usize> = (3..=9).collect();
        let top_band_b = StableBorderBand::analyze(
            &probe_b,
            &mid_indices_oled,
            0,
            ((h as u64 * AUTOTRIM_TOP_BORDER_PCT) / 100) as usize,
            w,
            h,
        );
        assert!(top_band_b.has_stable());
        assert!(
            top_band_b.effective_mad_against_ref(probe_b[10].luma) <= AUTOTRIM_BORDER_STABLE_MAD,
            "overall OLED border MAD must stay <= 6.0 so bright-glyph proof is the sole discriminator"
        );
        assert!(
            !top_band_b.proves_no_dimming_against_ref(probe_b[10].luma),
            "dimmed bright glyphs must reject the no-dimming proof"
        );
        let res_b = detect_auto_trim(layout, h as u32, &probe_b, 0, duration_us).unwrap();
        assert_eq!(res_b.end_reason, TrimReason::GlobalDimming);
        assert!(res_b.trim_end_us < timestamps_us[10]);
        assert!(res_b.pairs[9].is_scene_cut);

        // Case C: OLED dark-mode light<->dark scrolling negative guardrail!
        // Near-black chrome with bright status glyphs (luma = 240) staying UN-DIMMED while
        // scrolling content shifts from a bright textured card (~185) to a pitch-black card (~10).
        // Bright glyphs prove no dimming scrim occurred -> MUST NOT falsely trim!
        let owned_guard: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                if i >= 10 {
                    build_oled_frame(i, Some(4), true, 240)
                } else {
                    build_oled_frame(i, None, true, 240)
                }
            })
            .collect();
        let probe_c: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_guard.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let top_band_c = StableBorderBand::analyze(
            &probe_c,
            &mid_indices_oled,
            0,
            ((h as u64 * AUTOTRIM_TOP_BORDER_PCT) / 100) as usize,
            w,
            h,
        );
        assert!(top_band_c.has_stable());
        assert!(
            top_band_c.proves_no_dimming_against_ref(probe_c[10].luma),
            "un-dimmed bright glyphs must satisfy the OLED no-dimming proof"
        );
        let res_c = detect_auto_trim(layout, h as u32, &probe_c, 0, duration_us).unwrap();
        assert_eq!(res_c.start_reason, TrimReason::None);
        assert_eq!(res_c.end_reason, TrimReason::None);
        assert_eq!(res_c.trim_start_us, 0);
        assert_eq!(res_c.trim_end_us, duration_us);
        assert!(res_c.pairs.iter().all(|p| !p.is_scene_cut));
    }

    #[test]
    fn auto_trim_short_video_animated_dark_mode_stop_recording_ramp() {
        // Short ~3.0 s OLED dark-mode recording sampled at 150 ms intervals (20 frames).
        // Clean dark-mode scrolling through t = 2.25 s, then a 0.5 s animated Stop Recording
        // fade + bottom sheet ramp starting at t = 2.35 s (frames 16..19 at 2.40s..2.85s).
        let layout = RoiHorizontalLayout::for_width(402).unwrap();
        let w = layout.ds_width() as usize;
        let h = 400usize;
        let top_h = 36usize;
        let bot_h = 36usize;
        let duration_us = 3_000_000u64;
        let anim_start_us = 2_350_000u64;
        let timestamps_us: Vec<u64> = (0..20).map(|i| i as u64 * 150_000).collect();

        let owned: Vec<Vec<u8>> = timestamps_us
            .iter()
            .enumerate()
            .map(|(i, &ts)| {
                let mut frame = vec![0u8; w * h];
                // Near-black OLED top/bottom bars with crisp white glyphs (luma = 230).
                for y in 8..22 {
                    for x in 8..14 {
                        frame[y * w + x] = 230;
                    }
                    for x in (w - 14)..(w - 8) {
                        frame[y * w + x] = 230;
                    }
                }
                for y in top_h..(h - bot_h) {
                    let row = &mut frame[y * w..(y + 1) * w];
                    for (x, px) in row.iter_mut().enumerate() {
                        *px = 30 + (((x + y + i * 11) % 8) as u8);
                    }
                }

                if ts >= anim_start_us {
                    // Realistic iOS ease-out / spring 0.5 s Stop Recording fade + sheet ramp:
                    // progress = 1 - (1 - t_frac)^3 reaches ~78% by t_frac = 0.40 (2.55s).
                    let t_frac = ((ts - anim_start_us) as f32 / 500_000.0).clamp(0.0, 1.0);
                    let eased = 1.0 - (1.0 - t_frac).powi(3);
                    let dim_factor = 1.0 - 0.62 * eased;
                    for px in &mut frame {
                        *px = (f32::from(*px) * dim_factor).round() as u8;
                    }
                    // Sliding dark-mode "Stop Recording" modal sheet rises from the bottom edge.
                    let sheet_h = ((h as f32 * 0.22) * eased).round() as usize;
                    for y in (h - sheet_h)..h {
                        frame[y * w..(y + 1) * w].fill(10);
                    }
                }
                frame
            })
            .collect();
        let probe: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let res = detect_auto_trim(layout, h as u32, &probe, 0, duration_us).unwrap();
        assert_eq!(res.start_reason, TrimReason::None);
        assert_eq!(res.trim_start_us, 0);
        assert_eq!(res.end_reason, TrimReason::GlobalDimming);
        assert!(
            res.trim_end_us < anim_start_us,
            "expected trim_end_us ({}) strictly before 0.5s animation start ({anim_start_us})",
            res.trim_end_us
        );
    }

    #[test]
    fn auto_trim_dynamic_island_stop_expansion_light_and_hybrid_frosted_top() {
        let layout = RoiHorizontalLayout::for_width(402).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 400usize;
        let top_h = 40usize;
        let bot_h = 40usize;
        let pill_h = ((h as u64 * AUTOTRIM_TOP_PILL_PCT) / 100) as usize; // 24 px
        let timestamps_us: Vec<u64> = (0..12).map(|i| i as u64 * 800_000).collect();
        let duration_us = 9_600_000u64;
        let page = make_textured_page(w, 2400);

        // Subtest A: Light opaque top header + opaque bottom tab bar, NO full-screen dimming.
        // Trailing frames 10..11 expand the black Dynamic Island Stop pill across the top header.
        let owned_light: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut frame = render_frame_with_opaque_chrome(&page, w, h, i * 45, top_h, bot_h);
                for y in 0..top_h {
                    frame[y * w..(y + 1) * w].fill(238);
                }
                for y in (h - bot_h)..h {
                    frame[y * w..(y + 1) * w].fill(232);
                }
                if i >= 10 {
                    // Expanded black Dynamic Island Stop pill covering ~60% of top header.
                    for y in 2..(top_h - 4) {
                        for x in (w / 5)..(w * 4 / 5) {
                            frame[y * w + x] = 8;
                        }
                    }
                }
                frame
            })
            .collect();
        let probe_light: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_light.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let res_light = detect_auto_trim(layout, h as u32, &probe_light, 0, duration_us).unwrap();
        assert_eq!(res_light.start_reason, TrimReason::None);
        assert_eq!(res_light.end_reason, TrimReason::BorderChange);
        assert!(res_light.trim_end_us < timestamps_us[10]);
        assert!(res_light.pairs[9].is_scene_cut);

        // Subtest B: Frosted shifting top header (!has_stable_top) paired with an OPAQUE
        // static bottom tab bar (has_stable_bottom), NO full-screen dimming!
        // Explicitly verifies that `dimming_guard_holds` from the intact opaque bottom bar
        // does NOT short-circuit `top_pill_mad` Dynamic Island Stop expansion!
        // mid_indices (i=3..=9): [210, 234, 212, 222, 236, 210, 232] -> median 222, median MAD 12.0 > 6.0.
        let frosted_tints: [u8; 12] = [210, 232, 212, 210, 234, 212, 222, 236, 210, 232, 218, 220];
        let owned_hybrid: Vec<Vec<u8>> = (0..12)
            .map(|i| {
                let mut frame = render_frame_with_opaque_chrome(&page, w, h, i * 45, top_h, bot_h);
                // Shifting frosted top bar (row median MAD = 12.0 > 6.0 -> !has_stable_top, while
                // session_top_pill_mad = 12.0 so expanded pill MAD ~132 > 32 and > 3 * 12.0).
                for y in 0..top_h {
                    frame[y * w..(y + 1) * w].fill(frosted_tints[i]);
                }
                // Intact opaque light bottom tab bar (has_stable_bottom == true!).
                for y in (h - bot_h)..h {
                    frame[y * w..(y + 1) * w].fill(232);
                }
                if i >= 10 {
                    // Expanded black Dynamic Island Stop pill in top 6% band (0..pill_h).
                    for y in 2..pill_h {
                        for x in (w / 6)..(w * 5 / 6) {
                            frame[y * w + x] = 6;
                        }
                    }
                }
                frame
            })
            .collect();
        let probe_hybrid: Vec<ProbeLumaFrame<'_>> = timestamps_us
            .iter()
            .zip(owned_hybrid.iter())
            .map(|(&ts, buf)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let mid_indices_hybrid: Vec<usize> = (3..=9).collect();
        let top_band_h = ((h as u64 * AUTOTRIM_TOP_BORDER_PCT) / 100) as usize;
        let bot_band_h = ((h as u64 * AUTOTRIM_BOTTOM_BORDER_PCT) / 100) as usize;
        let top_band_hybrid =
            StableBorderBand::analyze(&probe_hybrid, &mid_indices_hybrid, 0, top_band_h, w, h);
        let bottom_band_hybrid = StableBorderBand::analyze(
            &probe_hybrid,
            &mid_indices_hybrid,
            h - bot_band_h,
            bot_band_h,
            w,
            h,
        );
        assert!(
            !top_band_hybrid.has_stable(),
            "frosted top bar must exercise !has_stable_top so frosted_top_pill_spike is tested"
        );
        assert!(
            bottom_band_hybrid.has_stable(),
            "opaque bottom tab bar must be stable so dimming_guard_holds is active"
        );
        let res_hybrid = detect_auto_trim(layout, h as u32, &probe_hybrid, 0, duration_us).unwrap();
        assert_eq!(res_hybrid.start_reason, TrimReason::None);
        assert_eq!(res_hybrid.end_reason, TrimReason::BorderChange);
        assert!(res_hybrid.trim_end_us < timestamps_us[10]);
        assert!(res_hybrid.pairs[9].is_scene_cut);
    }

    #[test]
    fn auto_trim_handles_1x1_extreme_dimensions_without_panic() {
        let layout = RoiHorizontalLayout::for_width(1).unwrap();
        assert_eq!(layout.ds_width(), 1);

        let bright = [200u8];
        let dark = [30u8];
        let clean_probe = [
            ProbeLumaFrame {
                timestamp_us: 0,
                luma: &bright,
            },
            ProbeLumaFrame {
                timestamp_us: 1_000_000,
                luma: &bright,
            },
        ];
        let clean_res = detect_auto_trim(layout, 1, &clean_probe, 0, 2_000_000).unwrap();
        assert_eq!(clean_res.trim_start_us, 0);
        assert_eq!(clean_res.trim_end_us, 2_000_000);
        assert_eq!(clean_res.start_reason, TrimReason::None);
        assert_eq!(clean_res.end_reason, TrimReason::None);

        let dimmed_probe = [
            ProbeLumaFrame {
                timestamp_us: 0,
                luma: &bright,
            },
            ProbeLumaFrame {
                timestamp_us: 1_200_000,
                luma: &bright,
            },
            ProbeLumaFrame {
                timestamp_us: 2_400_000,
                luma: &bright,
            },
            ProbeLumaFrame {
                timestamp_us: 3_800_000,
                luma: &dark,
            },
        ];
        let dimmed_res = detect_auto_trim(layout, 1, &dimmed_probe, 0, 4_000_000).unwrap();
        assert_eq!(dimmed_res.end_reason, TrimReason::GlobalDimming);
        assert!(dimmed_res.trim_end_us < 3_800_000);
        assert!(dimmed_res.clean_end_idx - dimmed_res.clean_start_idx >= 2);
    }

    // -------------------------------------------------------------------------
    // Wave 2 Commit 2: Opt-in collapsing chrome envelope unit tests
    // -------------------------------------------------------------------------

    /// Builds a deterministic non-repeating 4x-downscaled ROI luma page (`ds_w × page_h`) with
    /// varied card & text texture so core matching locks cleanly at exact `dy`.
    fn make_ds_luma_page(ds_w: usize, page_h: usize, mut rng: u64) -> Vec<u8> {
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut page = vec![242u8; ds_w * page_h];
        let tile_h = 8usize;
        let tile_w = 4usize;
        for ty in 0..page_h.div_ceil(tile_h) {
            let y0 = ty * tile_h;
            let y1 = (y0 + tile_h).min(page_h);
            for tx in 0..ds_w.div_ceil(tile_w) {
                let x0 = tx * tile_w;
                let x1 = (x0 + tile_w).min(ds_w);
                let v = 30 + ((next() % 185) as u8);
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        page[yy * ds_w + xx] = v;
                    }
                }
            }
        }
        page
    }

    /// Renders a `402×874` downscaled ROI luma frame from `page` at `scroll_y`.
    fn slice_ds_frame(page: &[u8], ds_w: usize, scroll_y: usize, height: usize) -> Vec<u8> {
        page[scroll_y * ds_w..(scroll_y + height) * ds_w].to_vec()
    }

    /// Overlays a semi-opaque/frosted bar row range with optional plain padding and high-contrast
    /// icons/pill/hairline onto a downscaled ROI luma frame.
    fn overlay_bar_band(
        frame: &mut [u8],
        ds_w: usize,
        y0: usize,
        y1: usize,
        base_luma: u8,
        alpha: f32,
        with_glyphs: bool,
    ) {
        let a = alpha.clamp(0.0, 1.0);
        let inv = 1.0 - a;
        for y in y0..y1 {
            for x in 0..ds_w {
                let mut bar_v = base_luma;
                if with_glyphs {
                    let is_hairline = y + 1 == y1 || y == y0;
                    let is_pill = (y > y0 + 2 && y + 2 < y1) && (x >= 10 && x + 10 < ds_w);
                    let is_glyph = is_pill && (y % 5 < 2) && (x % 4 < 2);
                    if is_hairline {
                        bar_v = 120;
                    } else if is_glyph {
                        bar_v = 32;
                    } else if is_pill {
                        bar_v = 215;
                    }
                }
                let idx = y * ds_w + x;
                let blended = (f32::from(frame[idx]) * inv + f32::from(bar_v) * a).round();
                frame[idx] = blended.clamp(0.0, 255.0) as u8;
            }
        }
    }

    #[test]
    fn collapsing_envelope_detects_all_three_realistic_ios_patterns_at_402x874() {
        let width = 402u32;
        let height = 874u32;
        let h = height as usize;
        let layout = RoiHorizontalLayout::for_width(width).unwrap();
        let ds_w = layout.ds_width() as usize;

        // ---------------------------------------------------------------------
        // Pattern 1: Safari shrink/slide + mid-scroll upward re-expand
        //   Fixed collapsed top: 0..56; expanded top: 0..104 (with 10 px plain padding 56..66 + URL bar 66..104)
        //   Auto-hiding bottom toolbar: 790..874 (with 10 px plain padding 864..874 + icons 790..864)
        // ---------------------------------------------------------------------
        {
            let page = make_ds_luma_page(ds_w, 2200, 0x5AFA_8101);
            // (scroll_y, bar_progress): dense leading samples during initial collapse + mid-scroll upward re-expand!
            let timeline: [(usize, f32); 12] = [
                (0, 1.0),
                (14, 0.7),
                (32, 0.3),
                (64, 0.0),
                (116, 0.0),
                (176, 0.0),
                (236, 0.0),
                (296, 0.0),
                (264, 1.0), // mid-scroll upward nudge (dy = -32) -> bars re-expand to 1.0!
                (314, 0.4),
                (370, 0.0),
                (430, 0.0),
            ];
            let mut frames = Vec::with_capacity(timeline.len());
            for &(sy, prog) in &timeline {
                let mut f = slice_ds_frame(&page, ds_w, sy, h);
                // Always-present compact top bar 0..56.
                overlay_bar_band(&mut f, ds_w, 0, 56, 240, 1.0, true);
                // Collapsing extra top bar: 10 px plain frosted padding + 38 px URL pill/divider.
                let extra_top = (48.0 * prog).round() as usize;
                if extra_top > 0 {
                    let pad_end = (56 + extra_top).min(66);
                    overlay_bar_band(&mut f, ds_w, 56, pad_end, 242, 0.92, false);
                    if 56 + extra_top > 66 {
                        overlay_bar_band(&mut f, ds_w, 66, 56 + extra_top, 236, 0.95, true);
                    }
                }
                // Auto-hiding bottom toolbar: 84 px total with 10 px plain padding at very bottom.
                let bot_h = (84.0 * prog).round() as usize;
                if bot_h > 0 {
                    let bot_y0 = h - bot_h;
                    let pad_y0 = h - bot_h.min(10);
                    if bot_y0 < pad_y0 {
                        overlay_bar_band(&mut f, ds_w, bot_y0, pad_y0, 236, 0.95, true);
                    }
                    overlay_bar_band(&mut f, ds_w, pad_y0, h, 242, 0.92, false);
                }
                frames.push(f);
            }
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base_crop = CropBand::new(56, height, height).unwrap();
            let env =
                expand_collapsing_chrome_envelope(layout, height, &refs, base_crop, None).unwrap();
            assert!(env.expanded(), "Safari collapsing bars must expand envelope");
            assert_eq!(env.base_crop, base_crop);
            assert!(
                (100..=106).contains(&env.crop.top()),
                "Safari top envelope should cover ~104 px, got {}",
                env.crop.top()
            );
            assert!(
                (788..=794).contains(&env.crop.bottom()),
                "Safari bottom envelope should cover ~790 px, got {}",
                env.crop.bottom()
            );
        }

        // ---------------------------------------------------------------------
        // Pattern 2: iOS prefersLargeTitles (fixed compact bar 0..58 + fading/morphing
        //   large title band 58..106 over early dense frames, steady scroll afterwards)
        // ---------------------------------------------------------------------
        {
            let page = make_ds_luma_page(ds_w, 2000, 0x1A86_7171);
            // Front-loaded early frames capture the cross-fade/morph over delta ∈ [12..24].
            let timeline: [(usize, f32); 10] = [
                (0, 1.0),
                (12, 0.65),
                (26, 0.25),
                (44, 0.0),
                (86, 0.0),
                (140, 0.0),
                (200, 0.0),
                (260, 0.0),
                (320, 0.0),
                (380, 0.0),
            ];
            let mut frames = Vec::with_capacity(timeline.len());
            for &(sy, title_alpha) in &timeline {
                let mut f = slice_ds_frame(&page, ds_w, sy, h);
                overlay_bar_band(&mut f, ds_w, 0, 58, 246, 1.0, true);
                if title_alpha > 0.0 {
                    // Bold left-aligned large title band 58..106 fading/morphing into compact title.
                    overlay_bar_band(&mut f, ds_w, 58, 106, 248, title_alpha, true);
                }
                frames.push(f);
            }
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base_crop = CropBand::new(58, height, height).unwrap();
            let env =
                expand_collapsing_chrome_envelope(layout, height, &refs, base_crop, None).unwrap();
            assert!(env.expanded(), "prefersLargeTitles must expand top envelope");
            assert!(
                (102..=108).contains(&env.crop.top()),
                "prefersLargeTitles top envelope should cover ~106 px, got {}",
                env.crop.top()
            );
            assert_eq!(env.crop.bottom(), height);
            assert_eq!(env.bottom_expanded_px, 0);
        }

        // ---------------------------------------------------------------------
        // Pattern 3: X / Reddit scroll-linked slide-hide
        //   Fixed status bar 0..44 + secondary nav/tabs strip 44..96 sliding out 1:1 on
        //   downward scroll and sliding back down on mid-scroll upward nudge!
        // ---------------------------------------------------------------------
        {
            let page = make_ds_luma_page(ds_w, 2200, 0x511D_E41D);
            let mut nav_strip = vec![248u8; ds_w * 52];
            overlay_bar_band(&mut nav_strip, ds_w, 0, 52, 246, 1.0, true);

            // Track secondary nav offset in [0..52] (0 = fully hidden, 52 = fully visible at 44..96).
            let timeline: [(usize, usize); 11] = [
                (0, 52),
                (26, 26),  // sliding out 1:1 with downward scroll
                (52, 0),   // fully hidden
                (110, 0),
                (170, 0),
                (230, 0),
                (290, 0),
                (238, 52), // mid-scroll upward nudge (-52 px) -> nav strip slides back down to 44..96!
                (268, 22),
                (310, 0),
                (370, 0),
            ];
            let mut frames = Vec::with_capacity(timeline.len());
            for &(sy, visible_h) in &timeline {
                let mut f = slice_ds_frame(&page, ds_w, sy, h);
                overlay_bar_band(&mut f, ds_w, 0, 44, 248, 1.0, true);
                if visible_h > 0 {
                    let src_y0 = 52 - visible_h;
                    for dy in 0..visible_h {
                        let dst_off = (44 + dy) * ds_w;
                        let src_off = (src_y0 + dy) * ds_w;
                        f[dst_off..dst_off + ds_w]
                            .copy_from_slice(&nav_strip[src_off..src_off + ds_w]);
                    }
                }
                frames.push(f);
            }
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base_crop = CropBand::new(44, height, height).unwrap();
            let env =
                expand_collapsing_chrome_envelope(layout, height, &refs, base_crop, None).unwrap();
            assert!(env.expanded(), "X/Reddit slide-hide nav must expand top envelope");
            assert!(
                (92..=98).contains(&env.crop.top()),
                "X/Reddit slide-hide top envelope should cover ~96 px, got {}",
                env.crop.top()
            );
            assert_eq!(env.crop.bottom(), height);
            assert_eq!(env.bottom_expanded_px, 0);
        }
    }

    #[test]
    fn collapsing_envelope_exact_boundaries_caps_clamps_and_static_bg_flag() {
        let width = 400u32;
        let height = 400u32; // max_expand = 15% = 60 px, min_active = 200 px
        let h = height as usize;
        let layout = RoiHorizontalLayout::for_width(width).unwrap();
        let ds_w = layout.ds_width() as usize;

        // 1. Direct helper boundary: depth = 5 no-op vs depth = 6 expands; pad gap tolerance vs detach.
        assert_eq!(measure_boundary_mismatch_depth(&[true; 5], 12), 0);
        assert_eq!(measure_boundary_mismatch_depth(&[true; 6], 12), 6);
        let mut with_pad = vec![false; 10];
        with_pad.extend_from_slice(&[true; 6]);
        with_pad.extend_from_slice(&[false; 4]);
        with_pad.extend_from_slice(&[true; 2]); // hairline separator after short pad
        with_pad.extend_from_slice(&[false; 20]);
        assert_eq!(measure_boundary_mismatch_depth(&with_pad, 10), 22);
        // Detached block after gap > max_pad_gap (11 > 10) -> rejected!
        let mut detached = vec![false; 11];
        detached.extend_from_slice(&[true; 20]);
        assert_eq!(measure_boundary_mismatch_depth(&detached, 10), 0);

        // 2. End-to-end depth = 5 no-op vs depth = 6 expands on top of Q.
        let page = make_ds_luma_page(ds_w, 1000, 0xB00D_0005);
        for (bar_h, expect_expanded) in [(5usize, false), (6usize, true)] {
            let f0 = slice_ds_frame(&page, ds_w, 0, h);
            let mut f1 = slice_ds_frame(&page, ds_w, 30, h);
            // Invert pixels in [20 .. 20 + bar_h) on f1 so every row has massive MAD > row_thresh.
            for y in 20..(20 + bar_h) {
                for x in 0..ds_w {
                    f1[y * ds_w + x] = 255 - f1[y * ds_w + x];
                }
            }
            let base_crop = CropBand::new(20, height, height).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                height,
                &[f0.as_slice(), f1.as_slice()],
                base_crop,
                None,
            )
            .unwrap();
            assert_eq!(
                env.expanded(),
                expect_expanded,
                "bar_h={bar_h} expected expanded={expect_expanded}, got {env:?}"
            );
            if expect_expanded {
                assert_eq!(env.top_expanded_px, 6);
                assert_eq!(env.crop.top(), 26);
            } else {
                assert_eq!(env.crop, base_crop);
            }
        }

        // 3. 15% per-side cap (height = 400 -> max_expand = 60 px even if 110 px differ).
        {
            let f0 = slice_ds_frame(&page, ds_w, 0, h);
            let mut f1 = slice_ds_frame(&page, ds_w, 20, h);
            // 90 px of inverted bar on f1 below base_crop.top() = 10 -> must cap at +60 px (top = 70).
            for y in 10..100 {
                for x in 0..ds_w {
                    f1[y * ds_w + x] = 255 - f1[y * ds_w + x];
                }
            }
            let base_crop = CropBand::new(10, height, height).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                height,
                &[f0.as_slice(), f1.as_slice()],
                base_crop,
                None,
            )
            .unwrap();
            assert_eq!(env.top_expanded_px, 60);
            assert_eq!(env.crop.top(), 70);
            assert_eq!(env.bottom_expanded_px, 0);
        }

        // 4. >= 50% active-band clamp:
        //    (a) height = 800, base_crop = [150..650) (active = 500, min_active = 400 ->
        //        max_total_expand = 100), with 70 px bottom bar on f0 (`580..650`), clean f1,
        //        and 70 px top bar on f2 (`150..220`) -> raw 70 + 70 = 140 > 100 -> proportionally
        //        clamped to 50 + 50 = 100 (active = 400 == height / 2)!
        {
            let ch = 800u32;
            let ch_u = ch as usize;
            let clamp_page = make_ds_luma_page(ds_w, 1200, 0xC1A4_0040);
            let mut f0 = slice_ds_frame(&clamp_page, ds_w, 0, ch_u);
            let f1 = slice_ds_frame(&clamp_page, ds_w, 30, ch_u);
            let mut f2 = slice_ds_frame(&clamp_page, ds_w, 60, ch_u);
            overlay_bar_band(&mut f0, ds_w, 580, 650, 240, 1.0, true);
            overlay_bar_band(&mut f2, ds_w, 150, 220, 240, 1.0, true);
            let base_crop = CropBand::new(150, 650, ch).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                ch,
                &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
                base_crop,
                None,
            )
            .unwrap();
            assert!(env.expanded());
            assert_eq!(env.crop.active_height(), 400);
            assert_eq!(env.top_expanded_px + env.bottom_expanded_px, 100);
            assert!(env.crop.top() >= base_crop.top());
            assert!(env.crop.bottom() <= base_crop.bottom());
        }

        //    (b) base_crop already <= 50% active height ([110..290), active = 180 < 200):
        //        monotonic no-shrink guarantee -> env.crop == base_crop, expanded == false!
        {
            let f0 = slice_ds_frame(&page, ds_w, 0, h);
            let mut f1 = slice_ds_frame(&page, ds_w, 20, h);
            for y in 110..150 {
                for x in 0..ds_w {
                    f1[y * ds_w + x] = 255 - f1[y * ds_w + x];
                }
            }
            let tight_crop = CropBand::new(110, 290, height).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                height,
                &[f0.as_slice(), f1.as_slice()],
                tight_crop,
                None,
            )
            .unwrap();
            assert!(!env.expanded());
            assert_eq!(env.crop, tight_crop);
        }

        // 5. StaticBgLuma with detected == false vs detected == true:
        //    When detected == false (e.g., solid webpage / moving_pairs = 0), unmasked scan runs
        //    and detects a collapsing bar normally; when detected == true with all-inlier mask on
        //    a static photo boundary, static-bg masking suppresses false expansion.
        {
            let f0 = slice_ds_frame(&page, ds_w, 0, h);
            let mut f1 = slice_ds_frame(&page, ds_w, 24, h);
            for y in 20..50 {
                for x in 0..ds_w {
                    f1[y * ds_w + x] = 255 - f1[y * ds_w + x];
                }
            }
            let base_crop = CropBand::new(20, height, height).unwrap();

            // Undetected StaticBgLuma (uniform bg_luma -> spatial std == 0 -> detected == false)
            // even with inlier_mask all 1s must NOT mask out the collapsing bar!
            let bg_undetected = StaticBgLuma::from_raw(
                layout,
                height,
                vec![240u8; ds_w * h],
                vec![1u8; ds_w * h],
                4,
            )
            .unwrap();
            assert!(!bg_undetected.analyze_crop_band(base_crop).unwrap().detected);
            let env_undetected = expand_collapsing_chrome_envelope(
                layout,
                height,
                &[f0.as_slice(), f1.as_slice()],
                base_crop,
                Some(&bg_undetected),
            )
            .unwrap();
            assert!(env_undetected.expanded());
            assert_eq!(env_undetected.crop.top(), 50);

            // Detected StaticBgLuma whose top boundary [20..50) is 100% static-bg inlier
            // masks out those wallpaper rows -> zero expansion on top!
            let mut bg_luma = vec![0u8; ds_w * h];
            let mut inlier_mask = vec![0u8; ds_w * h];
            for y in 0..h {
                for x in 0..ds_w {
                    bg_luma[y * ds_w + x] = (30 + (y * 190) / h) as u8;
                    // Mark boundary [0..60) and right margin as static-bg inliers (>25% coverage, high std).
                    if y < 60 || x < ds_w / 3 {
                        inlier_mask[y * ds_w + x] = 1;
                    }
                }
            }
            let bg_detected =
                StaticBgLuma::from_raw(layout, height, bg_luma, inlier_mask, 4).unwrap();
            assert!(bg_detected.analyze_crop_band(base_crop).unwrap().detected);
            let env_detected = expand_collapsing_chrome_envelope(
                layout,
                height,
                &[f0.as_slice(), f1.as_slice()],
                base_crop,
                Some(&bg_detected),
            )
            .unwrap();
            assert!(!env_detected.expanded());
            assert_eq!(env_detected.crop, base_crop);
        }
    }

    #[test]
    fn collapsing_envelope_negative_guardrails_keep_base_crop_unchanged() {
        let width = 402u32;
        let height = 874u32;
        let h = height as usize;
        let layout = RoiHorizontalLayout::for_width(width).unwrap();
        let ds_w = layout.ds_width() as usize;
        let page = make_ds_luma_page(ds_w, 2200, 0x9E6A_710E);
        let offsets = [0usize, 30, 65, 110, 160, 215, 270, 330];

        // 1. Fixed opaque top (88 px) & bottom (64 px) chrome -> 0 expansion.
        {
            let frames: Vec<Vec<u8>> = offsets
                .iter()
                .map(|&sy| {
                    let mut f = slice_ds_frame(&page, ds_w, sy, h);
                    overlay_bar_band(&mut f, ds_w, 0, 88, 240, 1.0, true);
                    overlay_bar_band(&mut f, ds_w, h - 64, h, 240, 1.0, true);
                    f
                })
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base = CropBand::new(88, height - 64, height).unwrap();
            let env = expand_collapsing_chrome_envelope(layout, height, &refs, base, None).unwrap();
            assert!(!env.expanded());
            assert_eq!(env.crop, base);
        }

        // 2. Fixed frosted top (96 px) & bottom (72 px) chrome -> 0 expansion.
        {
            let frames: Vec<Vec<u8>> = offsets
                .iter()
                .map(|&sy| {
                    let mut f = slice_ds_frame(&page, ds_w, sy, h);
                    overlay_bar_band(&mut f, ds_w, 0, 96, 236, 0.85, true);
                    overlay_bar_band(&mut f, ds_w, h - 72, h, 236, 0.85, true);
                    f
                })
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base = CropBand::new(96, height - 72, height).unwrap();
            let env = expand_collapsing_chrome_envelope(layout, height, &refs, base, None).unwrap();
            assert!(!env.expanded());
            assert_eq!(env.crop, base);
        }

        // 3. 0 px fullscreen scrolling -> 0 expansion.
        {
            let frames: Vec<Vec<u8>> = offsets
                .iter()
                .map(|&sy| slice_ds_frame(&page, ds_w, sy, h))
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base = CropBand::full_frame(height).unwrap();
            let env = expand_collapsing_chrome_envelope(layout, height, &refs, base, None).unwrap();
            assert!(!env.expanded());
            assert_eq!(env.crop, base);
        }

        // 4. Home-Indicator-only bottom bar (24 px) -> 0 expansion.
        {
            let frames: Vec<Vec<u8>> = offsets
                .iter()
                .map(|&sy| {
                    let mut f = slice_ds_frame(&page, ds_w, sy, h);
                    overlay_bar_band(&mut f, ds_w, h - 24, h, 246, 1.0, false);
                    // Centered dark Home Indicator pill inside [h - 12 .. h - 7).
                    for y in (h - 12)..(h - 7) {
                        for x in (ds_w / 3)..((ds_w * 2) / 3) {
                            f[y * ds_w + x] = 28;
                        }
                    }
                    f
                })
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base = CropBand::new(0, height - 24, height).unwrap();
            let env = expand_collapsing_chrome_envelope(layout, height, &refs, base, None).unwrap();
            assert!(!env.expanded());
            assert_eq!(env.crop, base);
        }

        // 5. Textured static photo wallpaper with scrolling chat bubbles -> 0 expansion!
        {
            let mut wallpaper = vec![0u8; ds_w * h];
            for y in 0..h {
                for x in 0..ds_w {
                    wallpaper[y * ds_w + x] = (25 + ((y * 195) / h) + ((x * 5) % 25)) as u8;
                }
            }
            let bubble_offsets = [0usize, 36, 72, 108, 144, 180, 216, 252, 288, 324];
            let frames: Vec<Vec<u8>> = bubble_offsets
                .iter()
                .map(|&sy| {
                    let mut f = wallpaper.clone();
                    overlay_bar_band(&mut f, ds_w, 0, 72, 242, 1.0, true);
                    let pitch = 92usize;
                    let bh = 36usize;
                    for y in 72..h {
                        let doc_y = sy + y;
                        let bid = doc_y / pitch;
                        let ly = doc_y % pitch;
                        if ly < bh {
                            let bx0 = 14 + ((bid * 13) % 18);
                            let bx1 = (bx0 + 44).min(ds_w - 14);
                            for x in bx0..bx1 {
                                f[y * ds_w + x] = page[doc_y * ds_w + x];
                            }
                        }
                    }
                    f
                })
                .collect();
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let base = CropBand::new(72, height, height).unwrap();
            let static_bg =
                StaticBgLuma::from_probe_frames(layout, height, &refs, refs.len() - 1).unwrap();
            assert!(
                static_bg.analyze_crop_band(base).unwrap().detected,
                "textured static photo wallpaper must be detected"
            );
            let env = expand_collapsing_chrome_envelope(layout, height, &refs, base, Some(&static_bg))
                .unwrap();
            assert!(
                !env.expanded(),
                "static photo wallpaper must never falsely expand crop, got {env:?}"
            );
            assert_eq!(env.crop, base);
        }
    }

    #[test]
    fn collapsing_envelope_fail_fast_validation() {
        let layout = RoiHorizontalLayout::for_width(402).unwrap();
        let h = 200u32;
        let len = layout.luma_len(h).unwrap();
        let f0 = vec![128u8; len];
        let f1 = vec![128u8; len];
        let crop = CropBand::full_frame(h).unwrap();

        // 1. height < MIN_ACTIVE_BAND_PX
        let tiny_crop = CropBand::full_frame(h).unwrap();
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, MIN_ACTIVE_BAND_PX - 1, &[&f0, &f1], tiny_crop, None),
            Err(StitchError::InvalidCropBand { .. })
        ));

        // 2. base_crop.frame_height() != height
        let wrong_crop = CropBand::full_frame(h + 20).unwrap();
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[&f0, &f1], wrong_crop, None),
            Err(StitchError::InvalidCropBand { .. })
        ));

        // 3. Fewer than 2 frames
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[&f0], crop, None),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 })
        ));
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[], crop, None),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 0 })
        ));

        // 4. Mismatched frame buffer length
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[&f0, &f1[..len - 1]], crop, None),
            Err(StitchError::InvalidBufferLength { .. })
        ));

        // 5. Mismatched static_bg layout or height
        let bad_bg_height = StaticBgLuma::from_raw(
            layout,
            h + 10,
            vec![128u8; layout.luma_len(h + 10).unwrap()],
            vec![1u8; layout.luma_len(h + 10).unwrap()],
            3,
        )
        .unwrap();
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[&f0, &f1], crop, Some(&bad_bg_height)),
            Err(StitchError::InvalidConfig(_))
        ));

        let bad_layout = RoiHorizontalLayout::for_width(300).unwrap();
        let bad_bg_layout = StaticBgLuma::from_raw(
            bad_layout,
            h,
            vec![128u8; bad_layout.luma_len(h).unwrap()],
            vec![1u8; bad_layout.luma_len(h).unwrap()],
            3,
        )
        .unwrap();
        assert!(matches!(
            expand_collapsing_chrome_envelope(layout, h, &[&f0, &f1], crop, Some(&bad_bg_layout)),
            Err(StitchError::InvalidConfig(_))
        ));
    }

    #[test]
    fn collapsing_envelope_option_a_disambiguation_and_core_fallback() {
        let layout = RoiHorizontalLayout::for_width(400).unwrap();
        let ds_w = layout.ds_width() as usize;
        let page = make_ds_luma_page(ds_w, 1000, 0x0A10_0001);

        // 1. 3-frame component where a 24 px top bar appears ONLY on Q (f2) with delta = 20:
        //    f0 proves f1 clean -> Direction 2 suppressed -> exact top_expanded_px == 24 (0-px overshoot).
        {
            let h = 400u32;
            let hu = h as usize;
            let f0 = slice_ds_frame(&page, ds_w, 0, hu);
            let f1 = slice_ds_frame(&page, ds_w, 20, hu);
            let mut f2 = slice_ds_frame(&page, ds_w, 40, hu);
            for y in 20..44 {
                for x in 0..ds_w {
                    f2[y * ds_w + x] = 255 - f2[y * ds_w + x];
                }
            }
            let base = CropBand::new(20, h, h).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                h,
                &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
                base,
                None,
            )
            .unwrap();
            assert_eq!(env.top_expanded_px, 24);
            assert_eq!(env.bottom_expanded_px, 0);
            assert_eq!(env.crop.top(), 44);
        }

        // 2. 3-frame component where a 24 px bottom bar appears ONLY on P (f0) with delta = 20:
        //    f2 proves f1 clean -> Direction 4 suppressed -> exact bottom_expanded_px == 24 (0-px overshoot).
        {
            let h = 400u32;
            let hu = h as usize;
            let mut f0 = slice_ds_frame(&page, ds_w, 0, hu);
            let f1 = slice_ds_frame(&page, ds_w, 20, hu);
            let f2 = slice_ds_frame(&page, ds_w, 40, hu);
            for y in 356..380 {
                for x in 0..ds_w {
                    f0[y * ds_w + x] = 255 - f0[y * ds_w + x];
                }
            }
            let base = CropBand::new(0, 380, h).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                h,
                &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
                base,
                None,
            )
            .unwrap();
            assert_eq!(env.top_expanded_px, 0);
            assert_eq!(env.bottom_expanded_px, 24);
            assert_eq!(env.crop.bottom(), 356);
        }

        // 3. 3-frame component where a 24 px bottom bar appears ONLY on the final frame Q (f2)
        //    with delta = 12: Direction 4 fires cleanly -> exact bottom_expanded_px == 24!
        {
            let h = 400u32;
            let hu = h as usize;
            let f0 = slice_ds_frame(&page, ds_w, 0, hu);
            let f1 = slice_ds_frame(&page, ds_w, 12, hu);
            let mut f2 = slice_ds_frame(&page, ds_w, 24, hu);
            for y in 356..380 {
                for x in 0..ds_w {
                    f2[y * ds_w + x] = 255 - f2[y * ds_w + x];
                }
            }
            let base = CropBand::new(0, 380, h).unwrap();
            let env = expand_collapsing_chrome_envelope(
                layout,
                h,
                &[f0.as_slice(), f1.as_slice(), f2.as_slice()],
                base,
                None,
            )
            .unwrap();
            assert_eq!(env.top_expanded_px, 0);
            assert_eq!(env.bottom_expanded_px, 24);
            assert_eq!(env.crop.bottom(), 356);
        }

        // 4. Small height where `[max(top, 22%) .. min(bot, 80%))` < MIN_ACTIVE_BAND_PX:
        //    height = 120, base_crop = [10..86) -> pct_top = 26, pct_bot = 96 -> 86 - 26 = 60 < 64
        //    -> cleanly falls back to `core_crop = base_crop` without error and detects an 8 px bar!
        {
            let h = 120u32;
            let hu = h as usize;
            let f0 = slice_ds_frame(&page, ds_w, 0, hu);
            let mut f1 = slice_ds_frame(&page, ds_w, 16, hu);
            for y in 10..18 {
                for x in 0..ds_w {
                    f1[y * ds_w + x] = 255 - f1[y * ds_w + x];
                }
            }
            let base = CropBand::new(10, 86, h).unwrap();
            assert!(86 - ((u64::from(h) * 22) / 100) < u64::from(MIN_ACTIVE_BAND_PX));
            let env = expand_collapsing_chrome_envelope(
                layout,
                h,
                &[f0.as_slice(), f1.as_slice()],
                base,
                None,
            )
            .unwrap();
            assert_eq!(env.top_expanded_px, 8);
            assert_eq!(env.bottom_expanded_px, 0);
            assert_eq!(env.crop.top(), 18);
        }
    }

    #[test]
    fn auto_trim_zero_bottom_chrome_light_cards_do_not_falsely_trim() {
        // Regression test for Wave 2 Safari / slide-hide recordings with 0 px bottom chrome:
        // On a light-mode card feed at 402×874, scattered white card-padding rows appear on >50%
        // (e.g. 60%) of middle probe frames inside the 15% bottom band (131 rows). Previously
        // `median_f32` + non-contiguous row counting falsely marked `bottom_band.has_stable() = true`,
        // causing `single_border` to falsely trim start/end frames whenever dark card content
        // scrolled across those rows.
        let width = 402u32;
        let height = 874u32;
        let h = height as usize;
        let layout = RoiHorizontalLayout::for_width(width).unwrap();
        let ds_w = layout.ds_width() as usize;

        // Build a 402×874 light-mode card feed with 56 px opaque top chrome and 0 px bottom chrome.
        // Cards are 64 px tall with 96 px white gaps between them (pitch = 160 px -> 60% white
        // background across scrolling rows, so >50% of middle frames see white on many bottom rows,
        // while dark card rows [luma ~35] pass through the bottom band on ~40% of frames!).
        let page_h = 2600usize;
        let mut page = vec![248u8; ds_w * page_h];
        let card_pitch = 160usize;
        let card_h = 64usize;
        for y in 0..page_h {
            let local_y = y % card_pitch;
            if local_y < card_h {
                for x in 4..(ds_w - 4) {
                    page[y * ds_w + x] = if (local_y % 8) < 4 { 36 } else { 72 };
                }
            }
        }

        // 20 uniform probe frames across 5.0 seconds (`0..=5_000_000 us`), scrolling 48 px per step.
        let frame_count = 20usize;
        let duration_us = 5_000_000u64;
        let mut frame_bufs = Vec::with_capacity(frame_count);
        let mut timestamps_us = Vec::with_capacity(frame_count);
        for i in 0..frame_count {
            let sy = i * 48;
            let mut f = slice_ds_frame(&page, ds_w, sy, h);
            // Fixed opaque 56 px top header; 0 px bottom chrome!
            overlay_bar_band(&mut f, ds_w, 0, 56, 240, 1.0, true);
            frame_bufs.push(f);
            timestamps_us.push(((i as u64) * duration_us) / (frame_count as u64));
        }

        let probe_frames: Vec<ProbeLumaFrame<'_>> = frame_bufs
            .iter()
            .zip(timestamps_us.iter())
            .map(|(buf, &ts)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();

        let mid_indices: Vec<usize> = (5..=14).collect();
        let top_h = ((u64::from(height) * AUTOTRIM_TOP_BORDER_PCT) / 100) as usize;
        let bottom_h = ((u64::from(height) * AUTOTRIM_BOTTOM_BORDER_PCT) / 100) as usize;

        let top_band = StableBorderBand::analyze(&probe_frames, &mid_indices, 0, top_h, ds_w, h);
        let bottom_band =
            StableBorderBand::analyze(&probe_frames, &mid_indices, h - bottom_h, bottom_h, ds_w, h);

        assert!(
            top_band.has_stable(),
            "opaque 56 px top chrome must still be detected as stable"
        );
        assert!(
            !bottom_band.has_stable(),
            "0 px bottom chrome over light-mode scrolling cards must NOT falsely mark bottom_band stable"
        );

        let trim = detect_auto_trim(layout, height, &probe_frames, 0, duration_us).unwrap();
        assert_eq!(trim.start_reason, TrimReason::None);
        assert_eq!(trim.end_reason, TrimReason::None);
        assert_eq!(trim.trim_start_us, 0);
        assert_eq!(trim.trim_end_us, duration_us);
        assert_eq!(trim.clean_start_idx, 0);
        assert_eq!(trim.clean_end_idx, frame_count);

        // Positive sanity: adding a real 10 px (>= min_stable_rows = 8) static bottom bar IS
        // detected as stable!
        let mut with_bot_bufs = frame_bufs;
        for f in &mut with_bot_bufs {
            overlay_bar_band(f, ds_w, h - 10, h, 236, 1.0, false);
        }
        let with_bot_frames: Vec<ProbeLumaFrame<'_>> = with_bot_bufs
            .iter()
            .zip(timestamps_us.iter())
            .map(|(buf, &ts)| ProbeLumaFrame {
                timestamp_us: ts,
                luma: buf.as_slice(),
            })
            .collect();
        let real_bot_band = StableBorderBand::analyze(
            &with_bot_frames,
            &mid_indices,
            h - bottom_h,
            bottom_h,
            ds_w,
            h,
        );
        assert!(real_bot_band.has_stable());

        // Direct StableBorderBand::analyze boundary sub-assertions (h = 800 -> min_stable_rows = 8):
        let bh_h = 800usize;
        let band_h = 40usize;
        let rw = 16usize;
        let mid10: Vec<usize> = (0..10).collect();

        // 1. Scattered non-contiguous 100%-stable rows totaling >= min_stable_rows
        //    (two separated runs of `min_stable_rows - 1 = 7` rows = 14 total) -> !has_stable().
        {
            let mut bufs: Vec<Vec<u8>> = (0..10)
                .map(|i| vec![((i * 53) % 240) as u8; bh_h * rw])
                .collect();
            for buf in &mut bufs {
                for r in (0..7).chain(10..17) {
                    buf[r * rw..(r + 1) * rw].fill(220);
                }
            }
            let pframes: Vec<ProbeLumaFrame<'_>> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| ProbeLumaFrame {
                    timestamp_us: (i as u64) * 100_000,
                    luma: b.as_slice(),
                })
                .collect();
            let band = StableBorderBand::analyze(&pframes, &mid10, 0, band_h, rw, bh_h);
            assert!(
                !band.has_stable(),
                "non-contiguous 7+7 stable rows (< min_stable_rows=8 per run) must not be stable"
            );
        }

        // 2. Contiguous `min_stable_rows` (8) run where each individual row is stable on 90%
        //    (>= 80%) of middle frames, but staggered single-row spikes push the combined mask
        //    over AUTOTRIM_BORDER_STABLE_MAD on 8/10 (> 20%) frames -> stable_rows.clear()!
        {
            let mut bufs: Vec<Vec<u8>> = (0..10)
                .map(|i| vec![((i * 53) % 240) as u8; bh_h * rw])
                .collect();
            for (fi, buf) in bufs.iter_mut().enumerate() {
                for r in 0..8 {
                    let v = if fi == r { 0u8 } else { 200u8 };
                    buf[r * rw..(r + 1) * rw].fill(v);
                }
            }
            let pframes: Vec<ProbeLumaFrame<'_>> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| ProbeLumaFrame {
                    timestamp_us: (i as u64) * 100_000,
                    luma: b.as_slice(),
                })
                .collect();
            let band = StableBorderBand::analyze(&pframes, &mid10, 0, band_h, rw, bh_h);
            assert!(
                !band.has_stable(),
                "staggered per-frame spikes exceeding combined 80th-percentile MAD must clear stable_rows"
            );
        }
    }

    #[test]
    fn collapsing_envelope_safari_sparse_early_collapse_does_not_double_count_q_bar() {
        // Regression test for `collapsing-safari` E2E:
        // On `(P = Frame 0 @ y=0 topH=104, Q = Frame 1 @ y=38 topH=85, delta = 38)`, `P[104..123)`
        // is clean page content while `Q[66..85)` is `Q`'s own partially-collapsed top bar (and
        // no 3rd frame has `P[104..123)` in bounds because Frame 2 jumps to `y=80`). The unshifted
        // bar-pinned guard in Direction 2 must reject `Q[66..85)` so `top_expanded_px` stays exact
        // `48` (`56 + 48 = 104`), with zero `+19 px` overshoot to `123`!
        let width = 402u32;
        let height = 874u32;
        let h = height as usize;
        let layout = RoiHorizontalLayout::for_width(width).unwrap();
        let ds_w = layout.ds_width() as usize;
        let page = make_ds_luma_page(ds_w, 2200, 0x5AFA_0123);

        // (scroll_y, top_h, bot_h): sparse early collapse + mid-scroll upward re-expand to 104 / 84.
        let timeline: [(usize, usize, usize); 10] = [
            (0, 104, 84),   // Frame 0: fully expanded
            (38, 85, 50),   // Frame 1: partially collapsed (delta = 38 -> Q[66..85] vs P[104..123]!)
            (80, 64, 16),   // Frame 2: almost collapsed
            (130, 56, 0),   // Frame 3: collapsed
            (172, 56, 0),   // Frame 4: collapsed
            (220, 56, 0),   // Frame 5: collapsed
            (270, 56, 0),   // Frame 6: collapsed
            (238, 104, 84), // Frame 7: mid-scroll upward nudge re-expands to 104 / 84
            (290, 56, 0),   // Frame 8: collapsed again
            (350, 56, 0),   // Frame 9: collapsed
        ];

        let mut frames = Vec::with_capacity(timeline.len());
        for &(sy, top_h, bot_h) in &timeline {
            let mut f = slice_ds_frame(&page, ds_w, sy, h);
            // Fixed compact top bar 0..56 + smooth collapsing extra top bar 56..top_h.
            overlay_bar_band(&mut f, ds_w, 0, 56, 240, 1.0, true);
            if top_h > 56 {
                overlay_bar_band(&mut f, ds_w, 56, top_h, 236, 0.95, true);
            }
            if bot_h > 0 {
                overlay_bar_band(&mut f, ds_w, h - bot_h, h, 236, 0.95, true);
            }
            frames.push(f);
        }

        let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        let base_crop = CropBand::new(56, height, height).unwrap();
        let env =
            expand_collapsing_chrome_envelope(layout, height, &refs, base_crop, None).unwrap();

        assert!(env.expanded());
        assert_eq!(
            env.top_expanded_px, 48,
            "sparse early Safari collapse must give exact top_expanded_px=48 (cropTop=104), got {} (cropTop={})",
            env.top_expanded_px,
            env.crop.top()
        );
        assert_eq!(env.crop.top(), 104);
        assert_eq!(env.bottom_expanded_px, 84);
        assert_eq!(env.crop.bottom(), height - 84);

        // Symmetric Direction 4 regression: sparse partial bottom-bar collapse at the end of a
        // sequence (`P` has `botH = 84`, final frame `Q` at `delta = 38` has `botH = 50` with no
        // later frame witnessing `Q[786..824)`). `is_unshifted_row_pinned` prevents Direction 4
        // from double-counting `P`'s bottom bar onto `Q`, keeping exact `bottom_expanded_px == 84`!
        let bot_tail_timeline: [(usize, usize); 5] = [
            (0, 0),
            (60, 0),
            (120, 0),
            (160, 84), // P: expanded bottom toolbar
            (198, 50), // Q (final frame, delta = 38): partially collapsed bottom toolbar
        ];
        let mut bot_frames = Vec::with_capacity(bot_tail_timeline.len());
        for &(sy, bot_h) in &bot_tail_timeline {
            let mut f = slice_ds_frame(&page, ds_w, sy, h);
            if bot_h > 0 {
                overlay_bar_band(&mut f, ds_w, h - bot_h, h, 236, 0.95, true);
            }
            bot_frames.push(f);
        }
        let bot_refs: Vec<&[u8]> = bot_frames.iter().map(Vec::as_slice).collect();
        let full_base = CropBand::full_frame(height).unwrap();
        let bot_env =
            expand_collapsing_chrome_envelope(layout, height, &bot_refs, full_base, None).unwrap();
        assert_eq!(bot_env.top_expanded_px, 0);
        assert_eq!(
            bot_env.bottom_expanded_px, 84,
            "sparse end-of-sequence bottom collapse must give exact bottom_expanded_px=84, got {}",
            bot_env.bottom_expanded_px
        );
        assert_eq!(bot_env.crop.bottom(), height - 84);
    }
}
