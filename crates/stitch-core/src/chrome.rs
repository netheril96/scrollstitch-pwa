use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, ChromeStopReason, CropBand, FrameDims,
    MIN_ACTIVE_BAND_PX, ProbePairMetrics, RoiHorizontalLayout, StitchError, TrimReason,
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

/// `4×`-horizontally-downscaled ROI frosted chrome thresholds.
const FROSTED_MIN_EDGE_ENERGY_DS: f32 = 2.0;
const FROSTED_MAX_EDGE_MAD_DS: f32 = 2.0;
const FROSTED_PADDING_EDGE_MAD_DS: f32 = 1.5;

/// Auto-trim vertical border fractions and thresholds.
const AUTOTRIM_TOP_BORDER_PCT: u64 = 12;
const AUTOTRIM_BOTTOM_BORDER_PCT: u64 = 15;
const AUTOTRIM_MAX_TRIM_PCT: u128 = 35;
const AUTOTRIM_BORDER_STABLE_MAD: f32 = 6.0;
const AUTOTRIM_GLOBAL_DIM_THRESHOLD: f32 = 18.0;
const AUTOTRIM_BOTH_BORDERS_MIN_MAD: f32 = 18.0;
const AUTOTRIM_BOTH_BORDERS_SCALE: f32 = 3.0;
const AUTOTRIM_SINGLE_BORDER_SPIKE_MAD: f32 = 32.0;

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
struct FrostedThresholds {
    min_edge_energy: f32,
    max_edge_mad: f32,
    padding_edge_mad: f32,
}

impl FrostedThresholds {
    const FULL_WIDTH: Self = Self {
        min_edge_energy: FROSTED_MIN_EDGE_ENERGY,
        max_edge_mad: FROSTED_MAX_EDGE_MAD,
        padding_edge_mad: FROSTED_PADDING_EDGE_MAD,
    };

    const ROI_DOWNSCALED: Self = Self {
        min_edge_energy: FROSTED_MIN_EDGE_ENERGY_DS,
        max_edge_mad: FROSTED_MAX_EDGE_MAD_DS,
        padding_edge_mad: FROSTED_PADDING_EDGE_MAD_DS,
    };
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

/// Automatically detects leading/trailing out-of-session scene cuts (e.g. Control Center
/// dismissal or dimmed "Stop Recording" sheet) on `4×`-downscaled ROI probe frames.
///
/// - Selects canonical middle-session frames strictly by timestamp fraction `[0.25..0.75]`.
/// - Preserves legitimate light↔dark scrolling content when static borders remain intact.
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
    let top_bytes = top_h * w;
    let bottom_start = (h - bottom_h) * w;
    let bottom_bytes = bottom_h * w;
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

    // 2. Compute per-frame mean luma and canonical middle-session references.
    let mean_lumas: Vec<f32> = frames.iter().map(|f| frame_mean_luma(f.luma)).collect();
    let mut mid_lumas: Vec<f32> = mid_indices.iter().map(|&i| mean_lumas[i]).collect();
    let session_luma = median_f32(&mut mid_lumas);
    let mut mid_luma_devs: Vec<f32> = mid_indices
        .iter()
        .map(|&i| (mean_lumas[i] - session_luma).abs())
        .collect();
    let session_luma_mad = median_f32(&mut mid_luma_devs);

    let ref_top = compute_median_region(frames, &mid_indices, 0, top_bytes);
    let ref_bottom = compute_median_region(frames, &mid_indices, bottom_start, bottom_bytes);

    let mut mid_top_mads: Vec<f32> = mid_indices
        .iter()
        .map(|&i| slice_mad(&frames[i].luma[..top_bytes], &ref_top))
        .collect();
    let session_top_mad = median_f32(&mut mid_top_mads);

    let mut mid_bottom_mads: Vec<f32> = mid_indices
        .iter()
        .map(|&i| slice_mad(&frames[i].luma[bottom_start..bottom_start + bottom_bytes], &ref_bottom))
        .collect();
    let session_bottom_mad = median_f32(&mut mid_bottom_mads);

    let borders_stable_in_session = session_top_mad <= AUTOTRIM_BORDER_STABLE_MAD
        && session_bottom_mad <= AUTOTRIM_BORDER_STABLE_MAD;
    let dim_threshold = AUTOTRIM_GLOBAL_DIM_THRESHOLD.max(2.5 * session_luma_mad);
    let top_both_threshold =
        AUTOTRIM_BOTH_BORDERS_MIN_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_top_mad);
    let bottom_both_threshold =
        AUTOTRIM_BOTH_BORDERS_MIN_MAD.max(AUTOTRIM_BOTH_BORDERS_SCALE * session_bottom_mad);

    // 3. Classify each frame against the canonical session.
    let max_trim_us = ((u128::from(span_us) * AUTOTRIM_MAX_TRIM_PCT) / 100) as u64;
    let max_lead_ts_us = first_ts_us.saturating_add(max_trim_us);
    let min_trail_ts_us = duration_us.saturating_sub(max_trim_us);

    let mut frame_reasons = vec![TrimReason::None; frames.len()];
    for (k, frame) in frames.iter().enumerate() {
        let in_boundary_window =
            frame.timestamp_us <= max_lead_ts_us || frame.timestamp_us >= min_trail_ts_us;
        if !in_boundary_window {
            continue;
        }

        let top_ref_mad = slice_mad(&frame.luma[..top_bytes], &ref_top);
        let bottom_ref_mad = slice_mad(
            &frame.luma[bottom_start..bottom_start + bottom_bytes],
            &ref_bottom,
        );

        // Light<->dark content guard: intact static borders guarantee in-session content
        // regardless of global luma shifts.
        if borders_stable_in_session
            && top_ref_mad <= AUTOTRIM_BORDER_STABLE_MAD
            && bottom_ref_mad <= AUTOTRIM_BORDER_STABLE_MAD
        {
            continue;
        }

        let luma_diff = (mean_lumas[k] - session_luma).abs();
        let is_dimmed = luma_diff > dim_threshold;
        let both_borders =
            top_ref_mad > top_both_threshold && bottom_ref_mad > bottom_both_threshold;
        let single_border = (top_ref_mad > AUTOTRIM_SINGLE_BORDER_SPIKE_MAD
            && session_top_mad <= AUTOTRIM_BORDER_STABLE_MAD)
            || (bottom_ref_mad > AUTOTRIM_SINGLE_BORDER_SPIKE_MAD
                && session_bottom_mad <= AUTOTRIM_BORDER_STABLE_MAD);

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

    // 4. Compute consecutive pair metrics for diagnostics.
    let mut pairs = Vec::with_capacity(frames.len() - 1);
    for i in 0..(frames.len() - 1) {
        let a = frames[i].luma;
        let b = frames[i + 1].luma;
        let central_mad = slice_mad(&a[central_start..central_end], &b[central_start..central_end]);
        let top_mad = slice_mad(&a[..top_bytes], &b[..top_bytes]);
        let bottom_mad = slice_mad(
            &a[bottom_start..bottom_start + bottom_bytes],
            &b[bottom_start..bottom_start + bottom_bytes],
        );
        let luma_shift = mean_lumas[i + 1] - mean_lumas[i];

        let transition_in_out =
            (frame_reasons[i] != TrimReason::None) != (frame_reasons[i + 1] != TrimReason::None);
        let borders_intact_pair = borders_stable_in_session
            && top_mad <= AUTOTRIM_BORDER_STABLE_MAD
            && bottom_mad <= AUTOTRIM_BORDER_STABLE_MAD;
        let sharp_pair_cut = !borders_intact_pair
            && (luma_shift.abs() > dim_threshold
                || (top_mad > top_both_threshold && bottom_mad > bottom_both_threshold));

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

fn classify_row(m: RowMetrics, thresholds: FrostedThresholds) -> RowKind {
    if m.pixel_mad <= OPAQUE_ROW_MAD_THRESHOLD
        || m.static_pixel_fraction >= OPAQUE_STATIC_FRACTION_THRESHOLD
    {
        return RowKind::OpaqueStatic;
    }

    if m.pixel_mad <= FROSTED_MAX_PIXEL_MAD {
        if m.edge_energy >= thresholds.min_edge_energy
            && m.edge_mad <= (m.edge_energy * 0.25).min(thresholds.max_edge_mad)
        {
            return RowKind::FrostedAnchor;
        }
        if m.edge_energy < thresholds.min_edge_energy && m.edge_mad <= thresholds.padding_edge_mad {
            return RowKind::FrostedBlurPadding;
        }
    }

    RowKind::Moving
}

/// Scans inward along an iterator of `RowKind`s from either top or bottom edge.
///
/// Consumes opaque static rows and frosted-chrome rows. Blurred padding rows without pinned
/// horizontal edges are only consumed if anchored by a `FrostedAnchor` row (either already seen
/// or encountered ahead before hitting a `Moving` row), preventing scrolling horizontal stripes
/// from being misclassified as translucent chrome.
fn scan_chrome_extent(kinds: impl Iterator<Item = RowKind>, max_rows: usize) -> usize {
    let mut confirmed = 0usize;
    let mut pending_blur = false;
    let mut saw_frosted_anchor = false;

    for (idx, kind) in kinds.enumerate() {
        if idx >= max_rows {
            break;
        }
        match kind {
            RowKind::OpaqueStatic => {
                if pending_blur {
                    break;
                }
                confirmed = idx + 1;
            }
            RowKind::FrostedAnchor => {
                saw_frosted_anchor = true;
                pending_blur = false;
                confirmed = idx + 1;
            }
            RowKind::FrostedBlurPadding => {
                if saw_frosted_anchor {
                    confirmed = idx + 1;
                } else {
                    pending_blur = true;
                }
            }
            RowKind::Moving => {
                break;
            }
        }
    }

    confirmed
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

fn detect_chrome_from_pairs_with_thresholds(
    height_u32: u32,
    pairs: &[ChromePairMetrics],
    thresholds: FrostedThresholds,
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
            pixel_mad: median_f32(&mut pair_pix_mads),
            static_pixel_fraction: percentile_20_f32(&mut pair_static_fracs),
            edge_mad: median_f32(&mut pair_edge_mads),
            edge_energy: median_f32(&mut pair_edge_energies),
        };
        row_kinds.push(classify_row(metrics, thresholds));
        row_metrics.push(metrics);
    }

    let max_one_side = height - (MIN_ACTIVE_BAND_PX as usize);
    let raw_top = scan_chrome_extent(row_kinds.iter().copied(), max_one_side) as u32;
    let raw_bottom_chrome =
        scan_chrome_extent(row_kinds.iter().rev().copied(), max_one_side) as u32;
    let raw_bottom = height_u32.saturating_sub(raw_bottom_chrome);

    let top_stop_y = raw_top.min(height_u32 - 1);
    let bottom_stop_y = raw_bottom.saturating_sub(1).min(height_u32 - 1);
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

/// Detects static top and bottom UI chrome from precomputed full-width consecutive
/// [`ChromePairMetrics`].
pub fn detect_chrome_from_pairs(
    height: u32,
    pairs: &[ChromePairMetrics],
) -> Result<ChromeDetection, StitchError> {
    detect_chrome_from_pairs_with_thresholds(height, pairs, FrostedThresholds::FULL_WIDTH)
}

fn detect_chrome_internal(
    frame_width: usize,
    height_u32: u32,
    x0: usize,
    x1: usize,
    frames: &[&[u8]],
    thresholds: FrostedThresholds,
) -> Result<ChromeDetection, StitchError> {
    debug_assert!(frame_width > 0 && x0 < x1 && x1 <= frame_width);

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

    let expected_len = (frame_width as u64)
        .checked_mul(u64::from(height_u32))
        .ok_or(StitchError::InvalidDimension {
            width: frame_width as u32,
            height: height_u32,
        })?;
    for frame in frames {
        let actual = frame.len() as u64;
        if actual != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len,
                actual,
            });
        }
    }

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

    detect_chrome_from_pairs_with_thresholds(height_u32, &pairs, thresholds)
}

/// Detects static top and bottom UI chrome from a sequence of sparse probe full-width grayscale frames.
///
/// - Filters consecutive pairs to **moving pairs** so stationary pauses never dilute scrolling rows.
/// - Uses median row MAD and 20th-percentile `static_pixel_fraction` to ignore pulsing indicators
///   and clock ticks without swallowing sparse scrolling chat rows.
/// - Handles both opaque chrome and translucent/frosted iOS nav/tab bars.
/// - Allows `top == 0` and/or `bottom == height` (0-px chrome) and guarantees
///   `bottom - top >= MIN_ACTIVE_BAND_PX`.
pub fn detect_chrome(dims: FrameDims, frames: &[&[u8]]) -> Result<ChromeDetection, StitchError> {
    let layout = RoiHorizontalLayout::for_width(dims.width())?;
    let x0 = layout.roi_start() as usize;
    let x1 = x0 + (layout.roi_width() as usize);
    detect_chrome_internal(
        dims.width() as usize,
        dims.height(),
        x0,
        x1,
        frames,
        FrostedThresholds::FULL_WIDTH,
    )
}

/// Detects static top and bottom UI chrome from `4×`-horizontally-downscaled ROI grayscale probe frames.
pub fn detect_chrome_roi(
    layout: RoiHorizontalLayout,
    height: u32,
    frames: &[&[u8]],
) -> Result<ChromeDetection, StitchError> {
    let ds_w = layout.ds_width() as usize;
    detect_chrome_internal(
        ds_w,
        height,
        0,
        ds_w,
        frames,
        FrostedThresholds::ROI_DOWNSCALED,
    )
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
    fn unanchored_blur_followed_by_opaque_static_does_not_expand_chrome() {
        // Leading unanchored blur followed by an opaque row must stop at 0 rather than
        // bridging across unanchored changing rows.
        let seq1 = [
            RowKind::FrostedBlurPadding,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(scan_chrome_extent(seq1.into_iter(), 10), 0);

        // Opaque row followed by unanchored blur then another opaque row stops at the first opaque row.
        let seq2 = [
            RowKind::OpaqueStatic,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(scan_chrome_extent(seq2.into_iter(), 10), 1);

        // Blur anchored by a FrostedAnchor still bridges cleanly.
        let seq3 = [
            RowKind::FrostedBlurPadding,
            RowKind::FrostedAnchor,
            RowKind::FrostedBlurPadding,
            RowKind::OpaqueStatic,
            RowKind::Moving,
        ];
        assert_eq!(scan_chrome_extent(seq3.into_iter(), 10), 4);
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
    fn detect_chrome_roi_ignores_pulsing_recording_dot_and_ticking_clock() {
        let layout = RoiHorizontalLayout::for_width(400).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 300usize;
        let page = make_textured_page(w, 1800);
        let top_chrome = 42usize;
        let bottom_chrome = 30usize;

        let owned: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let mut frame =
                    render_frame_with_opaque_chrome(&page, w, h, i * 45, top_chrome, bottom_chrome);
                // Pulsing red recording indicator covering 10% of top status bar width (9 cols),
                // oscillating violently between 20 and 240 on every single frame!
                let dot_luma = if i % 2 == 0 { 20u8 } else { 240u8 };
                let dot_w = w / 10; // 10% of width
                for y in 4..20 {
                    for x in 6..(6 + dot_w) {
                        frame[y * w + x] = dot_luma;
                    }
                }
                // Ticking status-bar clock digit changing across 3% of width on frames 5..10.
                if i >= 5 {
                    let clock_w = (w * 3 / 100).max(2);
                    for y in 6..18 {
                        for x in (w - 10 - clock_w)..(w - 10) {
                            frame[y * w + x] = 15;
                        }
                    }
                }
                frame
            })
            .collect();
        let refs: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();

        let res = detect_chrome_roi(layout, h as u32, &refs).unwrap();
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
    fn detect_chrome_roi_does_not_swallow_sparse_scrolling_chat_rows() {
        let layout = RoiHorizontalLayout::for_width(400).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 260usize;
        let top_chrome = 32usize;
        let bottom_chrome = 24usize;

        // Build a tall chat page with white background (250) and sparse dark message bubbles:
        // bubbles alternate widths (12%..18%) and horizontal positions as they scroll vertically,
        // so individual pairs have static_pixel_fraction in [0.76..0.88] with median > 0.85 if
        // mis-aggregated, whereas 20th-percentile static_pixel_fraction catches the scrolling motion!
        let page_h = 1800usize;
        let mut page = vec![250u8; w * page_h];
        for y in 0..page_h {
            let block = y / 16;
            let row_slice = &mut page[y * w..(y + 1) * w];
            // Place a dark bubble occupying 12%..18% of row width at a block-varying X offset.
            let bubble_w = if block % 3 == 0 {
                (w * 18) / 100 // 16 cols (18%)
            } else {
                (w * 12) / 100 // 10 cols (12%)
            };
            let bubble_x = if block % 2 == 0 {
                6
            } else {
                w - 6 - bubble_w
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

        let res = detect_chrome_roi(layout, h as u32, &refs).unwrap();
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
    fn detect_chrome_roi_detects_frosted_header_at_4x_downscale_and_slow_scroll() {
        let dims = FrameDims::new(320, 240).unwrap();
        let w = dims.width() as usize;
        let h = dims.height() as usize;
        let page = make_textured_page(w, 1200);
        let top_chrome = 44usize;
        let tints: [u8; 6] = [180, 205, 190, 215, 185, 210];

        let mut layout_opt = None;
        let mut owned_ds = Vec::new();
        for (idx, &tint) in tints.iter().enumerate() {
            let sy = idx * 40;
            let mut rgba = vec![0u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let v = if y < top_chrome {
                        // Frosted glass with 8px-wide pinned title strokes (survives 4x downscale).
                        if (10..34).contains(&y) && ((x / 8) % 2 == 0) {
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
            let (layout, ds_luma) = rgba_to_roi_downscaled_luma(&rgba, dims).unwrap();
            layout_opt = Some(layout);
            owned_ds.push(ds_luma);
        }

        let layout = layout_opt.unwrap();
        let refs: Vec<&[u8]> = owned_ds.iter().map(Vec::as_slice).collect();
        let res = detect_chrome_roi(layout, dims.height(), &refs).unwrap();
        assert_eq!(res.moving_pairs, 5);
        assert_eq!(res.crop.top(), top_chrome as u32);
        assert_eq!(res.crop.bottom(), dims.height());
        assert_eq!(res.top_stop_reason.unwrap().y, top_chrome as u32);
        assert_eq!(res.bottom_stop_reason.unwrap().y, dims.height() - 1);

        // Verify PAIR_MOTION_THRESHOLD = 1.5 detects slow scrolling over mostly static background
        // (central MAD ~2.0, which v1's 2.5 threshold would have dropped as stationary).
        let ds_w = layout.ds_width() as usize;
        let mut slow0 = vec![200u8; ds_w * h];
        let mut slow1 = vec![200u8; ds_w * h];
        // Active band boundary rows (y = 20..26 and y = h-26..h-20) plus 12 rows inside the
        // central band (10% of central height 120) have a 20%-wide moving card (diff = 100):
        // row MAD = 20.0 (> 2.5), static_pixel_fraction = 0.80 (< 0.85), central MAD = 2.0 (>= 1.5, < 2.5).
        let moving_rows = (20..26).chain(80..92).chain((h - 26)..(h - 20));
        for y in moving_rows {
            for x in 0..(ds_w / 5) {
                slow0[y * ds_w + x] = 100;
                slow1[y * ds_w + x] = 200;
            }
        }
        let slow_res =
            detect_chrome_roi(layout, dims.height(), &[slow0.as_slice(), slow1.as_slice()])
                .unwrap();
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
    fn detect_chrome_roi_20th_percentile_tolerates_two_glitches_and_rejects_three_of_ten() {
        let layout = RoiHorizontalLayout::for_width(400).unwrap();
        let w = layout.ds_width() as usize; // 90 px
        let h = 260usize;
        let page = make_textured_page(w, 1800);
        let top_chrome = 32usize;
        let bottom_chrome = 24usize;

        // Build 11 frames -> 10 moving pairs. Rows 28..32 carry a pulsing indicator (10% of width
        // changes by 200 every frame -> pair pixel_mad = 20.0 > 2.5, static_pixel_fraction = 0.90).
        // Inject a 40%-wide transient glitch on selected frames so affected pairs drop to
        // static_pixel_fraction = 0.60 (< 0.85).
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
                    let dot_luma = if i % 2 == 0 { 20u8 } else { 220u8 };
                    let dot_w = w / 10; // 9 cols (10%)
                    for y in 28..top_chrome {
                        for x in 0..dot_w {
                            frame[y * w + x] = dot_luma;
                        }
                        if glitch_frames.contains(&i) {
                            // Corrupt 36 additional cols (40% of width) -> static_pixel_fraction = 0.50.
                            for x in dot_w..(dot_w + (w * 40) / 100) {
                                frame[y * w + x] = 10;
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
        let res_two = detect_chrome_roi(layout, h as u32, &refs_two).unwrap();
        assert_eq!(res_two.moving_pairs, 10);
        assert_eq!(res_two.crop.top(), top_chrome as u32);

        // Glitched frames 5 (pairs 4,5) and 10 (pair 9) affect 3 of 10 moving pairs (30% > 20%) -> rejected!
        let owned_three = build_frames(&[5, 10]);
        let refs_three: Vec<&[u8]> = owned_three.iter().map(Vec::as_slice).collect();
        let res_three = detect_chrome_roi(layout, h as u32, &refs_three).unwrap();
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

        // 2. Unanchored leading pending_blur followed by opaque static row stops at y = 0.
        let layout = RoiHorizontalLayout::for_width(240).unwrap();
        let w = layout.ds_width() as usize;
        let h = 160usize;
        let page = make_textured_page(w, 1200);
        let tints = [180u8, 205, 190, 215];
        let blur_frames: Vec<Vec<u8>> = tints
            .iter()
            .enumerate()
            .map(|(i, &tint)| {
                let mut f = render_frame_with_opaque_chrome(&page, w, h, i * 35, 16, 0);
                // Rows 0..6: uniform shifting tint (zero horizontal edges -> FrostedBlurPadding).
                // Rows 6..16: static opaque -> unanchored pending_blur must break at raw_top = 0.
                for y in 0..6 {
                    f[y * w..(y + 1) * w].fill(tint);
                }
                f
            })
            .collect();
        let blur_refs: Vec<&[u8]> = blur_frames.iter().map(Vec::as_slice).collect();
        let blur_res = detect_chrome_roi(layout, h as u32, &blur_refs).unwrap();
        assert_eq!(blur_res.crop.top(), 0);
        let blur_stop = blur_res.top_stop_reason.expect("top_stop_reason populated");
        assert_eq!(blur_stop.y, 0);
        assert!(blur_stop.edge_energy < FROSTED_MIN_EDGE_ENERGY_DS);

        // 3. Proportional clamping (height 100, top 35 static + bottom 35 static -> clamped 18..82)
        // still reports exact scan stop rows y = 35 and y = 64.
        let clamp_h = 100usize;
        let clamp_frames: Vec<Vec<u8>> = (0..4)
            .map(|i| render_frame_with_opaque_chrome(&page, w, clamp_h, i * 25, 35, 35))
            .collect();
        let clamp_refs: Vec<&[u8]> = clamp_frames.iter().map(Vec::as_slice).collect();
        let clamp_res = detect_chrome_roi(layout, clamp_h as u32, &clamp_refs).unwrap();
        assert_eq!(clamp_res.crop.top(), 18);
        assert_eq!(clamp_res.crop.bottom(), 82);
        assert_eq!(clamp_res.top_stop_reason.unwrap().y, 35);
        assert_eq!(clamp_res.bottom_stop_reason.unwrap().y, 64);

        // 4. max_one_side saturation (height 100, top 45 static -> max_one_side = 36).
        let max_side_frames: Vec<Vec<u8>> = (0..4)
            .map(|i| render_frame_with_opaque_chrome(&page, w, clamp_h, i * 25, 45, 0))
            .collect();
        let max_side_refs: Vec<&[u8]> = max_side_frames.iter().map(Vec::as_slice).collect();
        let max_side_res = detect_chrome_roi(layout, clamp_h as u32, &max_side_refs).unwrap();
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
}
