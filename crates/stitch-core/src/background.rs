use crate::store::{ByteStore, RgbStripStore, row_stride_bytes};
use crate::types::{
    BYTES_PER_RGB_PIXEL, CropBand, MAX_OPFS_BYTES, RoiHorizontalLayout, StaticBgSummary,
    StitchError, StoreError, StripLimits,
};

/// Maximum absolute luma difference (`|px - median| <= 6`) to classify a probe sample
/// as a static-background inlier.
pub const STATIC_BG_INLIER_DIFF: u8 = 6;

/// Minimum percentage of probe frames (`>= 65%`) that must agree within [`STATIC_BG_INLIER_DIFF`]
/// for a pixel to be marked as a static-background inlier.
const STATIC_BG_INLIER_MIN_PCT: u64 = 65;

/// Minimum number of moving probe pairs required before static-background detection can trigger.
pub const STATIC_BG_MIN_MOVING_PAIRS: usize = 2;

/// Minimum fraction of active-band pixels classified as static inliers to detect a static background.
pub const STATIC_BG_MIN_COVERAGE: f32 = 0.15;

/// Minimum spatial standard deviation of static-inlier luma required to distinguish a textured
/// static photo/gradient from a uniform solid-color webpage.
pub const STATIC_BG_MIN_SPATIAL_STD: f32 = 6.0;

/// Minimum distinct moving frames required for streaming full-resolution RGB median extraction.
pub const MIN_MOVING_FRAMES_FOR_BG_MEDIAN: u32 = 3;

/// Streaming chunk height in rows for full-resolution median extraction and alpha compositing.
const STREAM_CHUNK_ROWS: u32 = 64;

/// Lower max-channel RGB difference threshold (`<= 14` -> alpha `0`, pure background).
const ALPHA_DIFF_LOW: u8 = 14;

/// Upper max-channel RGB difference threshold (`>= 34` -> alpha `255`, solid foreground).
const ALPHA_DIFF_HIGH: u8 = 34;

#[inline]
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

/// Full-height `ds_width × frame_height` temporal-median luma background model built across
/// clean probe frames and sliced on demand to `[crop.top .. crop.bottom)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticBgLuma {
    layout: RoiHorizontalLayout,
    height: u32,
    bg_luma: Vec<u8>,
    inlier_mask: Vec<u8>,
    moving_pairs: usize,
}

/// Active-band `[crop.top .. crop.bottom)` slice of [`StaticBgLuma`] aligned 1-to-1 with
/// [`crate::matcher::DownscaledBand`].
#[derive(Debug, Clone, PartialEq)]
pub struct StaticBgBand {
    layout: RoiHorizontalLayout,
    height: u32,
    bg_luma: Vec<u8>,
    inlier_mask: Vec<u8>,
    summary: StaticBgSummary,
}

impl StaticBgBand {
    pub const fn layout(&self) -> RoiHorizontalLayout {
        self.layout
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub fn bg_luma(&self) -> &[u8] {
        &self.bg_luma
    }

    pub fn inlier_mask(&self) -> &[u8] {
        &self.inlier_mask
    }

    pub const fn summary(&self) -> StaticBgSummary {
        self.summary
    }

    pub const fn is_detected(&self) -> bool {
        self.summary.detected
    }
}

impl StaticBgLuma {
    /// Builds a full-height static background luma model from `4×`-horizontally-downscaled ROI
    /// probe luma frames.
    pub fn from_probe_frames(
        layout: RoiHorizontalLayout,
        height: u32,
        frames: &[&[u8]],
        moving_pairs: usize,
    ) -> Result<Self, StitchError> {
        if height == 0 {
            return Err(StitchError::InvalidDimension {
                width: layout.ds_width(),
                height: 0,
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

        let frame_count = frames.len();
        let frame_count_u64 = frame_count as u64;
        let min_inliers_scaled = frame_count_u64 * STATIC_BG_INLIER_MIN_PCT;

        let mut bg_luma = vec![0u8; expected_len];
        let mut inlier_mask = vec![0u8; expected_len];
        let mut samples = Vec::with_capacity(frame_count);

        for i in 0..expected_len {
            samples.clear();
            for frame in frames {
                samples.push(frame[i]);
            }
            let med = median_u8(&mut samples);
            bg_luma[i] = med;

            let inliers = samples
                .iter()
                .filter(|&&v| v.abs_diff(med) <= STATIC_BG_INLIER_DIFF)
                .count() as u64;
            inlier_mask[i] = u8::from(inliers * 100 >= min_inliers_scaled);
        }

        Ok(Self {
            layout,
            height,
            bg_luma,
            inlier_mask,
            moving_pairs,
        })
    }

    /// Reconstructs a validated [`StaticBgLuma`] from raw serialized buffers (used across the WASM boundary).
    pub fn from_raw(
        layout: RoiHorizontalLayout,
        height: u32,
        bg_luma: Vec<u8>,
        inlier_mask: Vec<u8>,
        moving_pairs: usize,
    ) -> Result<Self, StitchError> {
        if height == 0 {
            return Err(StitchError::InvalidDimension {
                width: layout.ds_width(),
                height: 0,
            });
        }
        let expected_len = layout.luma_len(height)?;
        if bg_luma.len() != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len as u64,
                actual: bg_luma.len() as u64,
            });
        }
        if inlier_mask.len() != expected_len {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_len as u64,
                actual: inlier_mask.len() as u64,
            });
        }
        if inlier_mask.iter().any(|&v| v > 1) {
            return Err(StitchError::InvalidConfig(
                "static background inlier mask must contain only 0 or 1 bytes".to_owned(),
            ));
        }

        Ok(Self {
            layout,
            height,
            bg_luma,
            inlier_mask,
            moving_pairs,
        })
    }

    pub const fn layout(&self) -> RoiHorizontalLayout {
        self.layout
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub fn bg_luma(&self) -> &[u8] {
        &self.bg_luma
    }

    pub fn inlier_mask(&self) -> &[u8] {
        &self.inlier_mask
    }

    pub const fn moving_pairs(&self) -> usize {
        self.moving_pairs
    }

    fn crop_byte_range(&self, crop: CropBand) -> Result<(usize, usize), StitchError> {
        if crop.frame_height() != self.height {
            return Err(StitchError::InvalidCropBand {
                top: crop.top(),
                bottom: crop.bottom(),
                frame_height: self.height,
                min_active_band_px: crate::types::MIN_ACTIVE_BAND_PX,
            });
        }
        let ds_w = self.layout.ds_width() as usize;
        let start = (crop.top() as usize) * ds_w;
        let end = (crop.bottom() as usize) * ds_w;
        Ok((start, end))
    }

    /// Evaluates static-background coverage, spatial texture, and detection status strictly
    /// within the active crop band `[crop.top .. crop.bottom)`.
    pub fn analyze_crop_band(&self, crop: CropBand) -> Result<StaticBgSummary, StitchError> {
        let (start, end) = self.crop_byte_range(crop)?;
        let bg_slice = &self.bg_luma[start..end];
        let mask_slice = &self.inlier_mask[start..end];
        let total_pixels = bg_slice.len() as u64;
        debug_assert!(total_pixels > 0);

        let mut inlier_count: u64 = 0;
        let mut sum_bg: u64 = 0;
        let mut sum_bg_sq: u64 = 0;
        for (&luma, &is_inlier) in bg_slice.iter().zip(mask_slice.iter()) {
            if is_inlier != 0 {
                let v = u64::from(luma);
                inlier_count += 1;
                sum_bg += v;
                sum_bg_sq += v * v;
            }
        }

        let coverage_fraction = (inlier_count as f64 / total_pixels as f64) as f32;
        let foreground_fraction =
            ((total_pixels - inlier_count) as f64 / total_pixels as f64) as f32;

        let bg_spatial_std = if inlier_count < 2 {
            0.0
        } else {
            let n = u128::from(inlier_count);
            let s = u128::from(sum_bg);
            let s2 = u128::from(sum_bg_sq);
            let var_num = n.saturating_mul(s2).saturating_sub(s * s);
            let var = (var_num as f64) / ((n as f64) * (n as f64));
            var.max(0.0).sqrt() as f32
        };

        let detected = self.moving_pairs >= STATIC_BG_MIN_MOVING_PAIRS
            && coverage_fraction >= STATIC_BG_MIN_COVERAGE
            && bg_spatial_std >= STATIC_BG_MIN_SPATIAL_STD;

        Ok(StaticBgSummary {
            detected,
            coverage_fraction,
            bg_spatial_std,
            foreground_fraction,
        })
    }

    /// Slices `[crop.top .. crop.bottom)` into an active-band [`StaticBgBand`] aligned 1-to-1
    /// with [`crate::matcher::DownscaledBand`].
    pub fn slice_crop_band(&self, crop: CropBand) -> Result<StaticBgBand, StitchError> {
        let summary = self.analyze_crop_band(crop)?;
        let (start, end) = self.crop_byte_range(crop)?;
        Ok(StaticBgBand {
            layout: self.layout,
            height: crop.active_height(),
            bg_luma: self.bg_luma[start..end].to_vec(),
            inlier_mask: self.inlier_mask[start..end].to_vec(),
            summary,
        })
    }
}

/// Summary metadata returned by [`build_rgb_median_background`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BgMedianResult {
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub solid_color_rgb: [u8; 3],
}

fn histogram_median(hist: &[u64; 256], total: u64) -> u8 {
    debug_assert!(total > 0);
    if total % 2 == 1 {
        let target = total / 2;
        let mut acc = 0u64;
        for (val, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if acc > target {
                return val as u8;
            }
        }
        255
    } else {
        let lo_target = total / 2 - 1;
        let hi_target = total / 2;
        let mut acc = 0u64;
        let mut lo_val = 0u16;
        let mut found_lo = false;
        for (val, &cnt) in hist.iter().enumerate() {
            acc += cnt;
            if !found_lo && acc > lo_target {
                lo_val = val as u16;
                found_lo = true;
            }
            if acc > hi_target {
                return ((lo_val + val as u16) / 2) as u8;
            }
        }
        255
    }
}

/// Streams `frame_count` stacked full-resolution RGB24 active bands from `probe_frames_store`
/// in 64-row chunks, writes the exact per-channel temporal-median background to `bg_median_out`
/// (sealed with `FLAG_FINALIZED`), and computes the exact median `solid_color_rgb` in O(1) RAM.
pub fn build_rgb_median_background<R: ByteStore, W: ByteStore>(
    probe_frames_store: &mut RgbStripStore<R>,
    bg_median_out: W,
    band_height: u32,
    frame_count: u32,
) -> Result<(RgbStripStore<W>, BgMedianResult), StitchError> {
    if frame_count < MIN_MOVING_FRAMES_FOR_BG_MEDIAN {
        return Err(StitchError::InsufficientMovingFramesForBackground {
            found: frame_count,
            required: MIN_MOVING_FRAMES_FOR_BG_MEDIAN,
        });
    }
    let width = probe_frames_store.width();
    if band_height == 0 {
        return Err(StitchError::InvalidDimension { width, height: 0 });
    }
    if !probe_frames_store.is_finalized() {
        return Err(StitchError::CorruptStripStore(
            "probe background frame store is not finalized".to_owned(),
        ));
    }

    let expected_total_height = band_height.checked_mul(frame_count).ok_or_else(|| {
        StitchError::CorruptStripStore(format!(
            "probe background height {band_height} * {frame_count} overflows u32"
        ))
    })?;
    if probe_frames_store.height() != expected_total_height {
        return Err(StitchError::CorruptStripStore(format!(
            "probe background store height mismatch: expected {expected_total_height} ({frame_count} frames x {band_height} rows), found {}",
            probe_frames_store.height()
        )));
    }

    let row_bytes_u64 = row_stride_bytes(width)?;
    let row_bytes = usize::try_from(row_bytes_u64)
        .map_err(|_| StitchError::StorageIoError(StoreError::OffsetOverflow))?;
    let max_chunk_rows = STREAM_CHUNK_ROWS.min(band_height) as usize;
    let max_chunk_bytes = row_bytes
        .checked_mul(max_chunk_rows)
        .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
    let frame_count_usize = usize::try_from(frame_count)
        .map_err(|_| StitchError::StorageIoError(StoreError::OffsetOverflow))?;
    let total_scratch_bytes = max_chunk_bytes
        .checked_mul(frame_count_usize)
        .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;

    let mut out_store = RgbStripStore::create(
        bg_median_out,
        probe_frames_store.width_nz(),
        StripLimits {
            max_height_px: band_height,
            max_bytes: MAX_OPFS_BYTES,
        },
    )?;

    let mut all_chunks = vec![0u8; total_scratch_bytes];
    let mut out_chunk = vec![0u8; max_chunk_bytes];
    let mut samples = vec![0u8; frame_count_usize];
    let mut hist_r = [0u64; 256];
    let mut hist_g = [0u64; 256];
    let mut hist_b = [0u64; 256];

    let mut row_start = 0u32;
    while row_start < band_height {
        let rows = (band_height - row_start).min(STREAM_CHUNK_ROWS);
        let cur_chunk_bytes = (rows as usize) * row_bytes;

        for k in 0..frame_count {
            let src_row = k * band_height + row_start;
            let k_usize = k as usize;
            let dst = &mut all_chunks[k_usize * cur_chunk_bytes..(k_usize + 1) * cur_chunk_bytes];
            probe_frames_store.read_rows(src_row, rows, dst)?;
        }

        let out_slice = &mut out_chunk[..cur_chunk_bytes];
        for (b, out_byte) in out_slice.iter_mut().enumerate() {
            for k in 0..frame_count_usize {
                samples[k] = all_chunks[k * cur_chunk_bytes + b];
            }
            *out_byte = median_u8(&mut samples);
        }

        for px in out_slice.as_chunks::<{ BYTES_PER_RGB_PIXEL as usize }>().0 {
            hist_r[usize::from(px[0])] += 1;
            hist_g[usize::from(px[1])] += 1;
            hist_b[usize::from(px[2])] += 1;
        }

        out_store.append_rows(out_slice)?;
        row_start += rows;
    }

    out_store.finalize()?;

    let total_pixels = u64::from(width) * u64::from(band_height);
    let solid_color_rgb = [
        histogram_median(&hist_r, total_pixels),
        histogram_median(&hist_g, total_pixels),
        histogram_median(&hist_b, total_pixels),
    ];

    Ok((
        out_store,
        BgMedianResult {
            width,
            height: band_height,
            frame_count,
            solid_color_rgb,
        },
    ))
}

/// Maps a monotonic strip content row coordinate `strip_content_y` (`output_y - crop.top`)
/// into `[0 .. band_height)` via an exact seamless triangle-wave reflection
/// (`0, 1, ..., H-1, H-2, ..., 1, 0, 1, ...`).
pub const fn mirror_row_index(strip_content_y: u64, band_height: u32) -> u32 {
    if band_height <= 1 {
        return 0;
    }
    let last = (band_height - 1) as u64;
    let period = 2 * last;
    let phase = strip_content_y % period;
    if phase <= last {
        phase as u32
    } else {
        (period - phase) as u32
    }
}

#[inline]
fn raw_foreground_alpha(frame_rgb: [u8; 3], bg_rgb: [u8; 3]) -> u8 {
    let d = frame_rgb[0]
        .abs_diff(bg_rgb[0])
        .max(frame_rgb[1].abs_diff(bg_rgb[1]))
        .max(frame_rgb[2].abs_diff(bg_rgb[2]));
    if d <= ALPHA_DIFF_LOW {
        0
    } else if d >= ALPHA_DIFF_HIGH {
        255
    } else {
        let num = u32::from(d - ALPHA_DIFF_LOW) * 255;
        let den = u32::from(ALPHA_DIFF_HIGH - ALPHA_DIFF_LOW);
        ((num + den / 2) / den) as u8
    }
}

/// Target replacement background for [`BackgroundCompositor::composite_rows`].
///
/// Makes `Crossfade` and unused parallel parameters unrepresentable at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositeTarget {
    Mirror { output_content_y_start: u64 },
    Solid { rgb: [u8; 3] },
}

/// Streaming 64-row foreground alpha compositor with reusable scratch buffers and 1-row
/// screen-coordinate halos for bit-for-bit chunked 3×3 dilation parity.
///
/// Strictly separates screen coordinate `src_row` (compared against `bg_store[src_row]` to compute
/// foreground alpha with a 1-row top/bottom halo) from strip coordinate
/// `mirror_row_index(output_content_y, band_height)` (used for [`CompositeTarget::Mirror`]).
#[derive(Debug)]
pub struct BackgroundCompositor {
    width: u32,
    band_height: u32,
    row_bytes: usize,
    bg_halo_buf: Vec<u8>,
    raw_alpha_halo: Vec<u8>,
    h_dilated_halo: Vec<u8>,
    mirror_chunk_buf: Vec<u8>,
}

impl BackgroundCompositor {
    /// Allocates reusable bounded 64-row streaming buffers for active bands of size `width × band_height`.
    pub fn new(width: u32, band_height: u32) -> Result<Self, StitchError> {
        if width == 0 || band_height == 0 {
            return Err(StitchError::InvalidDimension {
                width,
                height: band_height,
            });
        }

        let row_bytes_u64 = row_stride_bytes(width)?;
        let row_bytes = usize::try_from(row_bytes_u64)
            .map_err(|_| StitchError::StorageIoError(StoreError::OffsetOverflow))?;
        let w = usize::try_from(width)
            .map_err(|_| StitchError::StorageIoError(StoreError::OffsetOverflow))?;

        let max_chunk_rows = STREAM_CHUNK_ROWS.min(band_height);
        let max_halo_rows = max_chunk_rows.saturating_add(2).min(band_height) as usize;
        let max_halo_bytes = max_halo_rows
            .checked_mul(row_bytes)
            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
        let max_halo_pixels = max_halo_rows
            .checked_mul(w)
            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
        let max_mirror_bytes = (max_chunk_rows as usize)
            .checked_mul(row_bytes)
            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;

        Ok(Self {
            width,
            band_height,
            row_bytes,
            bg_halo_buf: vec![0u8; max_halo_bytes],
            raw_alpha_halo: vec![0u8; max_halo_pixels],
            h_dilated_halo: vec![0u8; max_halo_pixels],
            mirror_chunk_buf: vec![0u8; max_mirror_bytes],
        })
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn band_height(&self) -> u32 {
        self.band_height
    }

    /// Composites `row_count` rows of `frame_band_rgb` (`[src_start_row .. src_start_row + row_count)`)
    /// onto `target` (`Mirror` or `Solid`), writing packed RGB24 scanlines into `out_rgb`.
    pub fn composite_rows<S: ByteStore>(
        &mut self,
        frame_band_rgb: &[u8],
        src_start_row: u32,
        row_count: u32,
        target: CompositeTarget,
        bg_store: &mut RgbStripStore<S>,
        out_rgb: &mut [u8],
    ) -> Result<(), StitchError> {
        let Some(src_end_row) = src_start_row.checked_add(row_count) else {
            return Err(StitchError::InvalidRowRange {
                start_row: src_start_row,
                row_count,
                total_height: self.band_height,
            });
        };
        if src_end_row > self.band_height {
            return Err(StitchError::InvalidRowRange {
                start_row: src_start_row,
                row_count,
                total_height: self.band_height,
            });
        }

        let row_bytes_u64 = self.row_bytes as u64;
        let expected_frame_bytes = row_bytes_u64
            .checked_mul(u64::from(self.band_height))
            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
        if (frame_band_rgb.len() as u64) != expected_frame_bytes {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_frame_bytes,
                actual: frame_band_rgb.len() as u64,
            });
        }

        let expected_out_bytes = row_bytes_u64
            .checked_mul(u64::from(row_count))
            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
        if (out_rgb.len() as u64) != expected_out_bytes {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_out_bytes,
                actual: out_rgb.len() as u64,
            });
        }

        if !bg_store.is_finalized()
            || bg_store.width() != self.width
            || bg_store.height() != self.band_height
        {
            return Err(StitchError::CorruptStripStore(format!(
                "background median store mismatch: expected finalized {}x{}, found {}x{} (finalized={})",
                self.width,
                self.band_height,
                bg_store.width(),
                bg_store.height(),
                bg_store.is_finalized()
            )));
        }

        if row_count == 0 {
            return Ok(());
        }

        let w = self.width as usize;
        let row_bytes = self.row_bytes;
        let band_height = self.band_height;

        let mut rel_row = 0u32;
        while rel_row < row_count {
            let sub_rows = (row_count - rel_row).min(STREAM_CHUNK_ROWS);
            let sub_start = src_start_row + rel_row;
            let sub_end = sub_start + sub_rows;

            // 1-row top/bottom halo in screen coordinates for bit-for-bit chunked 3x3 dilation parity.
            let halo_start = sub_start.saturating_sub(1);
            let halo_end = sub_end.saturating_add(1).min(band_height);
            let halo_rows = (halo_end - halo_start) as usize;
            let halo_bytes = halo_rows * row_bytes;

            bg_store.read_rows(
                halo_start,
                halo_rows as u32,
                &mut self.bg_halo_buf[..halo_bytes],
            )?;

            // Compute raw alpha and horizontal 1x3 max dilation over the halo rows.
            for hy in 0..halo_rows {
                let screen_y = (halo_start as usize) + hy;
                let frame_row = &frame_band_rgb[screen_y * row_bytes..(screen_y + 1) * row_bytes];
                let bg_row = &self.bg_halo_buf[hy * row_bytes..(hy + 1) * row_bytes];
                let raw_row = &mut self.raw_alpha_halo[hy * w..(hy + 1) * w];

                for (x, dst_raw) in raw_row.iter_mut().enumerate() {
                    let b = x * 3;
                    *dst_raw = raw_foreground_alpha(
                        [frame_row[b], frame_row[b + 1], frame_row[b + 2]],
                        [bg_row[b], bg_row[b + 1], bg_row[b + 2]],
                    );
                }

                let h_row = &mut self.h_dilated_halo[hy * w..(hy + 1) * w];
                for (x, dst_a) in h_row.iter_mut().enumerate() {
                    let left = raw_row[x.saturating_sub(1)];
                    let center = raw_row[x];
                    let right = raw_row[(x + 1).min(w - 1)];
                    *dst_a = left.max(center).max(right);
                }
            }

            // In Mirror mode, because |mirror_row_index(y+1) - mirror_row_index(y)| <= 1, all
            // reflected rows for this <=64-row chunk form a contiguous span [min_m..=max_m] of
            // length <= sub_rows, readable in a single bounded OPFS I/O call.
            let mirror_min_row = match target {
                CompositeTarget::Mirror {
                    output_content_y_start,
                } => {
                    let mut min_m = u32::MAX;
                    let mut max_m = 0u32;
                    for r in 0..sub_rows {
                        let strip_y = output_content_y_start
                            .checked_add(u64::from(rel_row + r))
                            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
                        let m = mirror_row_index(strip_y, band_height);
                        min_m = min_m.min(m);
                        max_m = max_m.max(m);
                    }
                    let span_rows = max_m - min_m + 1;
                    debug_assert!(span_rows <= sub_rows);
                    bg_store.read_rows(
                        min_m,
                        span_rows,
                        &mut self.mirror_chunk_buf[..(span_rows as usize) * row_bytes],
                    )?;
                    min_m
                }
                CompositeTarget::Solid { .. } => 0,
            };

            // Vertical 3x1 max dilation + foreground-over-replacement alpha compositing.
            for r in 0..sub_rows {
                let screen_y = sub_start + r;
                let hy = (screen_y - halo_start) as usize;
                let hy_prev = hy.saturating_sub(1);
                let hy_next = (hy + 1).min(halo_rows - 1);

                let h_prev = &self.h_dilated_halo[hy_prev * w..(hy_prev + 1) * w];
                let h_curr = &self.h_dilated_halo[hy * w..(hy + 1) * w];
                let h_next = &self.h_dilated_halo[hy_next * w..(hy_next + 1) * w];

                let frame_row = &frame_band_rgb
                    [(screen_y as usize) * row_bytes..(screen_y as usize + 1) * row_bytes];
                let out_row_idx = (rel_row + r) as usize;
                let dst_row = &mut out_rgb[out_row_idx * row_bytes..(out_row_idx + 1) * row_bytes];

                match target {
                    CompositeTarget::Mirror {
                        output_content_y_start,
                    } => {
                        let strip_y = output_content_y_start
                            .checked_add(u64::from(rel_row + r))
                            .ok_or(StitchError::StorageIoError(StoreError::OffsetOverflow))?;
                        let m_idx =
                            (mirror_row_index(strip_y, band_height) - mirror_min_row) as usize;
                        let rep_row =
                            &self.mirror_chunk_buf[m_idx * row_bytes..(m_idx + 1) * row_bytes];

                        for x in 0..w {
                            let a = u16::from(h_prev[x].max(h_curr[x]).max(h_next[x]));
                            let inv_a = 255 - a;
                            let b = x * 3;
                            dst_row[b] = ((a * u16::from(frame_row[b])
                                + inv_a * u16::from(rep_row[b])
                                + 127)
                                / 255) as u8;
                            dst_row[b + 1] = ((a * u16::from(frame_row[b + 1])
                                + inv_a * u16::from(rep_row[b + 1])
                                + 127)
                                / 255) as u8;
                            dst_row[b + 2] = ((a * u16::from(frame_row[b + 2])
                                + inv_a * u16::from(rep_row[b + 2])
                                + 127)
                                / 255) as u8;
                        }
                    }
                    CompositeTarget::Solid { rgb: solid_rgb } => {
                        for x in 0..w {
                            let a = u16::from(h_prev[x].max(h_curr[x]).max(h_next[x]));
                            let inv_a = 255 - a;
                            let b = x * 3;
                            dst_row[b] = ((a * u16::from(frame_row[b])
                                + inv_a * u16::from(solid_rgb[0])
                                + 127)
                                / 255) as u8;
                            dst_row[b + 1] = ((a * u16::from(frame_row[b + 1])
                                + inv_a * u16::from(solid_rgb[1])
                                + 127)
                                / 255) as u8;
                            dst_row[b + 2] = ((a * u16::from(frame_row[b + 2])
                                + inv_a * u16::from(solid_rgb[2])
                                + 127)
                                / 255) as u8;
                        }
                    }
                }
            }

            rel_row += sub_rows;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::store::MemStore;

    fn make_textured_photo_luma(w: usize, h: usize) -> Vec<u8> {
        let mut bg = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                // Smooth scenic photo-like gradient + multi-frequency hills/clouds texture (std ~ 45).
                let grad = (y * 160 / h.max(1)) as i32;
                let wave = (((x * 13 + y * 7) % 60) as i32) - 30;
                bg[y * w + x] = (50 + grad + wave).clamp(10, 245) as u8;
            }
        }
        bg
    }

    #[test]
    fn static_bg_luma_distinguishes_textured_photo_from_solid_webpage() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize;
        let h = 200usize;
        let crop = CropBand::new(20, 180, h as u32).unwrap();

        // 1. Textured static photo with scrolling foreground cards covering ~25% of each frame.
        let photo = make_textured_photo_luma(w, h);
        let photo_frames: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                let mut f = photo.clone();
                // Scrolling card of height 40 moving down by 20px per frame.
                let card_y0 = 20 + (i * 18) % 120;
                let card_y1 = (card_y0 + 36).min(180);
                for y in card_y0..card_y1 {
                    for x in (w / 6)..(w * 5 / 6) {
                        f[y * w + x] = 240;
                    }
                }
                f
            })
            .collect();
        let photo_refs: Vec<&[u8]> = photo_frames.iter().map(Vec::as_slice).collect();

        let bg_photo = StaticBgLuma::from_probe_frames(layout, h as u32, &photo_refs, 7).unwrap();
        let summary_photo = bg_photo.analyze_crop_band(crop).unwrap();
        assert!(summary_photo.detected, "textured static photo must be detected");
        assert!(summary_photo.coverage_fraction > 0.70);
        assert!(summary_photo.bg_spatial_std > 20.0);
        assert!(summary_photo.foreground_fraction < 0.30);

        // Slicing matches analyze_crop_band and preserves exact dimensions.
        let band = bg_photo.slice_crop_band(crop).unwrap();
        assert_eq!(band.summary(), summary_photo);
        assert_eq!(band.height(), crop.active_height());
        assert_eq!(band.bg_luma().len(), w * (crop.active_height() as usize));
        assert!(band.is_detected());

        // Insufficient moving_pairs (< 2) disables detection even on textured photo.
        let bg_static = StaticBgLuma::from_probe_frames(layout, h as u32, &photo_refs, 1).unwrap();
        assert!(!bg_static.analyze_crop_band(crop).unwrap().detected);

        // 2. Solid white webpage (and solid black OLED webpage) with scrolling dark/light cards:
        // high static coverage, but bg_spatial_std < 6.0 -> MUST NOT detect static photo!
        for &page_luma in &[250u8, 12u8] {
            let fg_luma = if page_luma > 128 { 30u8 } else { 230u8 };
            let solid_frames: Vec<Vec<u8>> = (0..8)
                .map(|i| {
                    let mut f = vec![page_luma; w * h];
                    let card_y0 = 20 + (i * 18) % 120;
                    let card_y1 = (card_y0 + 30).min(180);
                    for y in card_y0..card_y1 {
                        for x in (w / 5)..(w * 4 / 5) {
                            f[y * w + x] = fg_luma;
                        }
                    }
                    f
                })
                .collect();
            let solid_refs: Vec<&[u8]> = solid_frames.iter().map(Vec::as_slice).collect();
            let bg_solid =
                StaticBgLuma::from_probe_frames(layout, h as u32, &solid_refs, 7).unwrap();
            let sum_solid = bg_solid.analyze_crop_band(crop).unwrap();
            assert!(
                !sum_solid.detected,
                "solid webpage (luma={page_luma}) must not trigger static-photo detection"
            );
            assert!(sum_solid.bg_spatial_std < STATIC_BG_MIN_SPATIAL_STD);
        }

        // 3. Roundtrip via from_raw and validation errors.
        let rebuilt = StaticBgLuma::from_raw(
            bg_photo.layout(),
            bg_photo.height(),
            bg_photo.bg_luma().to_vec(),
            bg_photo.inlier_mask().to_vec(),
            bg_photo.moving_pairs(),
        )
        .unwrap();
        assert_eq!(rebuilt, bg_photo);

        let mut bad_mask = bg_photo.inlier_mask().to_vec();
        bad_mask[0] = 2;
        assert!(matches!(
            StaticBgLuma::from_raw(layout, h as u32, bg_photo.bg_luma().to_vec(), bad_mask, 5),
            Err(StitchError::InvalidConfig(_))
        ));
        assert!(matches!(
            StaticBgLuma::from_probe_frames(layout, 0, &photo_refs, 5),
            Err(StitchError::InvalidDimension { .. })
        ));
        assert!(matches!(
            StaticBgLuma::from_probe_frames(layout, h as u32, &photo_refs[..1], 5),
            Err(StitchError::InsufficientFramesInTrimRange { frame_count: 1 })
        ));
        let wrong_crop = CropBand::new(0, 100, 150).unwrap();
        assert!(matches!(
            bg_photo.analyze_crop_band(wrong_crop),
            Err(StitchError::InvalidCropBand { .. })
        ));
    }

    #[test]
    fn build_rgb_median_background_matches_naive_reference_across_multiple_chunks() {
        let width = 48u32;
        let band_h = 150u32; // Spans 3 chunks: 64 + 64 + 22 rows!
        let frame_count = 5u32;
        let row_bytes = (width as usize) * 3;
        let band_bytes = row_bytes * (band_h as usize);

        // Deterministic textured RGB photo + per-frame scrolling foreground blocks.
        let mut true_bg = vec![0u8; band_bytes];
        for y in 0..(band_h as usize) {
            for x in 0..(width as usize) {
                let b = y * row_bytes + x * 3;
                true_bg[b] = ((x * 5 + y) % 240) as u8;
                true_bg[b + 1] = ((x * 3 + y * 2 + 40) % 240) as u8;
                true_bg[b + 2] = ((255 - y + x * 2) % 240) as u8;
            }
        }

        let mut frames = Vec::with_capacity(frame_count as usize);
        for k in 0..(frame_count as usize) {
            let mut f = true_bg.clone();
            // Paint a distinct moving foreground block per frame + slight codec jitter (±1).
            for (idx, px) in f.iter_mut().enumerate() {
                if (idx + k) % 7 == 0 {
                    *px = px.saturating_add((k % 2) as u8);
                }
            }
            let block_y0 = (k * 28) % (band_h as usize - 24);
            for y in block_y0..(block_y0 + 24) {
                for x in 8..40 {
                    let b = y * row_bytes + x * 3;
                    f[b] = 250;
                    f[b + 1] = 20;
                    f[b + 2] = 20;
                }
            }
            frames.push(f);
        }

        // Write stacked frames to probe RgbStripStore.
        let mut probe_store = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        for f in &frames {
            probe_store.append_rows(f).unwrap();
        }
        probe_store.finalize().unwrap();

        let (mut median_store, result) =
            build_rgb_median_background(&mut probe_store, MemStore::new(), band_h, frame_count)
                .unwrap();

        assert_eq!(result.width, width);
        assert_eq!(result.height, band_h);
        assert_eq!(result.frame_count, frame_count);
        assert!(median_store.is_finalized());

        let mut actual_median = vec![0u8; band_bytes];
        median_store
            .read_rows(0, band_h, &mut actual_median)
            .unwrap();

        // Naive full-frame sort reference.
        let mut expected_median = vec![0u8; band_bytes];
        let mut col = vec![0u8; frame_count as usize];
        for i in 0..band_bytes {
            for k in 0..(frame_count as usize) {
                col[k] = frames[k][i];
            }
            expected_median[i] = median_u8(&mut col);
        }
        assert_eq!(actual_median, expected_median);

        // Verify exact solid_color_rgb against naive full-array sort median per channel!
        for c in 0..3 {
            let mut vals: Vec<u8> = expected_median
                .as_chunks::<3>()
                .0
                .iter()
                .map(|px| px[c])
                .collect();
            let naive_med = median_u8(&mut vals);
            assert_eq!(result.solid_color_rgb[c], naive_med);
        }

        // Fail-fast: < 3 frames returns InsufficientMovingFramesForBackground.
        assert_eq!(
            build_rgb_median_background(&mut probe_store, MemStore::new(), band_h, 2)
                .unwrap_err(),
            StitchError::InsufficientMovingFramesForBackground {
                found: 2,
                required: 3,
            }
        );

        // Fail-fast: mismatched probe_frames_store height returns CorruptStripStore.
        assert!(matches!(
            build_rgb_median_background(&mut probe_store, MemStore::new(), band_h, 4),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(matches!(
            build_rgb_median_background(&mut probe_store, MemStore::new(), 0, frame_count),
            Err(StitchError::InvalidDimension { .. })
        ));

        // Fail-fast: unfinalized probe_frames_store returns CorruptStripStore.
        let mut unfinalized = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        for f in &frames {
            unfinalized.append_rows(f).unwrap();
        }
        assert!(matches!(
            build_rgb_median_background(&mut unfinalized, MemStore::new(), band_h, frame_count),
            Err(StitchError::CorruptStripStore(_))
        ));

        // Odd pixel count (width = 7, band_h = 9 -> 63 pixels) exercises the `total % 2 == 1`
        // branch of histogram_median and verifies exact parity with naive sort median.
        let odd_w = 7u32;
        let odd_h = 9u32;
        let odd_bytes = (odd_w * odd_h * 3) as usize;
        let mut odd_probe = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(odd_w).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        let mut odd_frames = Vec::new();
        for k in 0..3u8 {
            let f: Vec<u8> = (0..odd_bytes)
                .map(|i| ((i * 19 + usize::from(k) * 37) % 251) as u8)
                .collect();
            odd_probe.append_rows(&f).unwrap();
            odd_frames.push(f);
        }
        odd_probe.finalize().unwrap();
        let (mut odd_out, odd_res) =
            build_rgb_median_background(&mut odd_probe, MemStore::new(), odd_h, 3).unwrap();
        let mut odd_med = vec![0u8; odd_bytes];
        odd_out.read_rows(0, odd_h, &mut odd_med).unwrap();
        for c in 0..3 {
            let mut vals: Vec<u8> = odd_med.as_chunks::<3>().0.iter().map(|px| px[c]).collect();
            assert_eq!(vals.len() % 2, 1);
            assert_eq!(odd_res.solid_color_rgb[c], median_u8(&mut vals));
        }
    }

    #[test]
    fn mirror_row_index_reflection_continuity_and_edge_heights() {
        // H = 1 always returns 0.
        for y in [0u64, 1, 2, 100, u64::MAX] {
            assert_eq!(mirror_row_index(y, 1), 0);
        }
        // H = 2 alternates 0, 1, 0, 1, ...
        let h2: Vec<u32> = (0..6).map(|y| mirror_row_index(y, 2)).collect();
        assert_eq!(h2, vec![0, 1, 0, 1, 0, 1]);

        // H = 5: 0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2
        let h5: Vec<u32> = (0..11).map(|y| mirror_row_index(y, 5)).collect();
        assert_eq!(h5, vec![0, 1, 2, 3, 4, 3, 2, 1, 0, 1, 2]);

        // Continuity invariant: |mirror(y+1) - mirror(y)| <= 1 across a large range.
        let h = 137u32;
        for y in 0..600u64 {
            let a = mirror_row_index(y, h);
            let b = mirror_row_index(y + 1, h);
            assert!(a < h && b < h);
            assert!(a.abs_diff(b) <= 1);
        }

        // Large u64 coordinate does not overflow.
        let large = mirror_row_index(u64::MAX - 5, 2400);
        assert!(large < 2400);
    }

    /// Reference unchunked full-band compositor for differential bit-for-bit parity verification.
    fn composite_band_reference(
        frame_band_rgb: &[u8],
        bg_rgb: &[u8],
        width: usize,
        band_h: usize,
        target: CompositeTarget,
    ) -> Vec<u8> {
        let row_bytes = width * 3;
        let mut raw = vec![0u8; width * band_h];
        for y in 0..band_h {
            for x in 0..width {
                let b = y * row_bytes + x * 3;
                raw[y * width + x] = raw_foreground_alpha(
                    [frame_band_rgb[b], frame_band_rgb[b + 1], frame_band_rgb[b + 2]],
                    [bg_rgb[b], bg_rgb[b + 1], bg_rgb[b + 2]],
                );
            }
        }

        let mut out = vec![0u8; width * band_h * 3];
        for y in 0..band_h {
            for x in 0..width {
                // Direct 3x3 spatial max over raw alpha.
                let mut max_a = 0u8;
                for dy in -1i32..=1 {
                    let ny = (y as i32 + dy).clamp(0, band_h as i32 - 1) as usize;
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                        max_a = max_a.max(raw[ny * width + nx]);
                    }
                }
                let a = u16::from(max_a);
                let inv_a = 255 - a;
                let b = y * row_bytes + x * 3;
                let rep = match target {
                    CompositeTarget::Mirror {
                        output_content_y_start,
                    } => {
                        let strip_y = output_content_y_start + (y as u64);
                        let m_y = mirror_row_index(strip_y, band_h as u32) as usize;
                        let mb = m_y * row_bytes + x * 3;
                        [bg_rgb[mb], bg_rgb[mb + 1], bg_rgb[mb + 2]]
                    }
                    CompositeTarget::Solid { rgb } => rgb,
                };
                for c in 0..3 {
                    out[b + c] =
                        ((a * u16::from(frame_band_rgb[b + c]) + inv_a * u16::from(rep[c]) + 127)
                            / 255) as u8;
                }
            }
        }
        out
    }

    #[test]
    fn composite_band_rows_bit_for_bit_parity_across_chunks_and_mirror_folds() {
        let width = 40usize;
        let band_h = 150usize; // Crosses 64-row and 128-row chunk boundaries!
        let row_bytes = width * 3;

        // Distinct non-uniform background photo so any coordinate error is immediately visible.
        let mut bg_rgb = vec![0u8; band_h * row_bytes];
        for y in 0..band_h {
            for x in 0..width {
                let b = y * row_bytes + x * 3;
                bg_rgb[b] = ((y * 3 + x * 5) % 230 + 10) as u8;
                bg_rgb[b + 1] = ((240 - y + x * 2) % 230 + 10) as u8;
                bg_rgb[b + 2] = ((y * 2 + x * 7 + 50) % 230 + 10) as u8;
            }
        }

        // Frame has foreground objects placed directly straddling row 63/64 and row 127/128
        // (exact 64-row chunk boundaries!) plus soft semi-transparent edge pixels (diff in 15..33).
        let mut frame_rgb = bg_rgb.clone();
        for &(cy, cx) in &[(0usize, 0usize), (63, 10), (64, 15), (127, 20), (149, width - 1)] {
            let b = cy * row_bytes + cx * 3;
            frame_rgb[b] = frame_rgb[b].saturating_add(120);
            frame_rgb[b + 1] = frame_rgb[b + 1].saturating_sub(80);
            frame_rgb[b + 2] = 255;
        }
        // Soft ramp test pixel (diff = 22 -> partial alpha).
        {
            let b = 65 * row_bytes + 5 * 3;
            frame_rgb[b] = bg_rgb[b].saturating_add(22);
        }

        let mut bg_store = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width as u32).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        bg_store.append_rows(&bg_rgb).unwrap();
        bg_store.finalize().unwrap();

        let mut compositor = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
        assert_eq!(compositor.width(), width as u32);
        assert_eq!(compositor.band_height(), band_h as u32);

        let solid_rgb = [242u8, 240, 236];
        // Start at output_content_y = 100 so rows [100..250) cross the Mirror reflection fold at y = 149!
        let output_y_start = 100u64;

        let targets = [
            CompositeTarget::Mirror {
                output_content_y_start: output_y_start,
            },
            CompositeTarget::Solid { rgb: solid_rgb },
        ];

        for target in targets {
            let expected =
                composite_band_reference(&frame_rgb, &bg_rgb, width, band_h, target);

            // 1. Single call over entire band (exercises internal 64-row streaming chunks + halo).
            let mut full_out = vec![0u8; band_h * row_bytes];
            compositor
                .composite_rows(&frame_rgb, 0, band_h as u32, target, &mut bg_store, &mut full_out)
                .unwrap();
            assert_eq!(full_out, expected, "full-band chunked parity failed for {target:?}");

            // 2. Arbitrary external slice calls (13-row slices + final remainder) reusing the same compositor!
            let mut sliced_out = vec![0u8; band_h * row_bytes];
            let mut y = 0u32;
            while y < band_h as u32 {
                let cnt = ((band_h as u32) - y).min(13);
                let slice_target = match target {
                    CompositeTarget::Mirror {
                        output_content_y_start,
                    } => CompositeTarget::Mirror {
                        output_content_y_start: output_content_y_start + u64::from(y),
                    },
                    solid => solid,
                };
                compositor
                    .composite_rows(
                        &frame_rgb,
                        y,
                        cnt,
                        slice_target,
                        &mut bg_store,
                        &mut sliced_out[(y as usize) * row_bytes..((y + cnt) as usize) * row_bytes],
                    )
                    .unwrap();
                y += cnt;
            }
            assert_eq!(
                sliced_out, expected,
                "13-row external slice parity failed for {target:?}"
            );
        }
    }

    #[test]
    fn background_compositor_boundaries_and_fail_fast_errors() {
        // Zero geometry rejected in constructor.
        assert_eq!(
            BackgroundCompositor::new(0, 10).unwrap_err(),
            StitchError::InvalidDimension {
                width: 0,
                height: 10,
            }
        );
        assert_eq!(
            BackgroundCompositor::new(10, 0).unwrap_err(),
            StitchError::InvalidDimension {
                width: 10,
                height: 0,
            }
        );

        // 1x1 edge geometry works cleanly for both Mirror and Solid plus row_count == 0.
        let bg_1x1 = [50u8, 60, 70];
        let fg_1x1 = [200u8, 210, 220];
        let mut store_1x1 = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(1).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        store_1x1.append_rows(&bg_1x1).unwrap();
        store_1x1.finalize().unwrap();

        let mut comp_1x1 = BackgroundCompositor::new(1, 1).unwrap();
        let mut empty_out = [];
        comp_1x1
            .composite_rows(
                &fg_1x1,
                0,
                0,
                CompositeTarget::Solid { rgb: [1, 2, 3] },
                &mut store_1x1,
                &mut empty_out,
            )
            .unwrap();

        let mut out_1x1 = [0u8; 3];
        comp_1x1
            .composite_rows(
                &fg_1x1,
                0,
                1,
                CompositeTarget::Mirror {
                    output_content_y_start: 5,
                },
                &mut store_1x1,
                &mut out_1x1,
            )
            .unwrap();
        assert_eq!(out_1x1, fg_1x1);

        // Background-matching 1x1 pixel gets replaced by Solid rgb.
        comp_1x1
            .composite_rows(
                &bg_1x1,
                0,
                1,
                CompositeTarget::Solid { rgb: [9, 8, 7] },
                &mut store_1x1,
                &mut out_1x1,
            )
            .unwrap();
        assert_eq!(out_1x1, [9, 8, 7]);

        // Error boundaries on a 4x4 compositor.
        let mut comp = BackgroundCompositor::new(4, 4).unwrap();
        let frame_4x4 = vec![100u8; 4 * 4 * 3];
        let mut store_4x4 = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(4).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        store_4x4.append_rows(&frame_4x4).unwrap();

        // Unfinalized bg_store -> CorruptStripStore.
        let mut out_2rows = vec![0u8; 4 * 2 * 3];
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4,
                0,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_4x4,
                &mut out_2rows,
            ),
            Err(StitchError::CorruptStripStore(_))
        ));

        store_4x4.finalize().unwrap();

        // Dimension-mismatched bg_store -> CorruptStripStore.
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4,
                0,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_1x1,
                &mut out_2rows,
            ),
            Err(StitchError::CorruptStripStore(_))
        ));

        // InvalidRowRange: out-of-bounds and u32 overflow (src_start_row + row_count).
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4,
                3,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_4x4,
                &mut out_2rows,
            ),
            Err(StitchError::InvalidRowRange { .. })
        ));
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4,
                u32::MAX,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_4x4,
                &mut out_2rows,
            ),
            Err(StitchError::InvalidRowRange { .. })
        ));

        // InvalidBufferLength for frame_band_rgb and out_rgb.
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4[..12],
                0,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_4x4,
                &mut out_2rows,
            ),
            Err(StitchError::InvalidBufferLength { .. })
        ));
        assert!(matches!(
            comp.composite_rows(
                &frame_4x4,
                0,
                2,
                CompositeTarget::Solid { rgb: [0, 0, 0] },
                &mut store_4x4,
                &mut out_2rows[..12],
            ),
            Err(StitchError::InvalidBufferLength { .. })
        ));

        // Mirror mode output_content_y_start == u64::MAX with >= 2 rows fails with OffsetOverflow.
        assert_eq!(
            comp.composite_rows(
                &frame_4x4,
                0,
                2,
                CompositeTarget::Mirror {
                    output_content_y_start: u64::MAX,
                },
                &mut store_4x4,
                &mut out_2rows,
            ),
            Err(StitchError::StorageIoError(StoreError::OffsetOverflow))
        );
    }

    #[test]
    fn static_bg_luma_adversarial_dense_chat_color_collision_and_css_gradient() {
        let layout = RoiHorizontalLayout::for_width(320).unwrap();
        let w = layout.ds_width() as usize; // 72 px
        let h = 200u32;
        let hu = h as usize;
        let crop = CropBand::full_frame(h).unwrap();
        let wallpaper = make_textured_photo_luma(w, hu);

        // 1. Dense >70% foreground chat/media coverage over textured photo wallpaper:
        //    Distinct scrolling cards cover >85% of every row across 10 frames so almost no pixels
        //    remain visible in >= 65% of frames -> graceful `detected == false`, zero panic.
        let dense_frames: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let mut frame = wallpaper.clone();
                let sy = i * 29;
                for y in 0..hu {
                    let doc_y = sy + y;
                    let card_id = doc_y / 32;
                    let local_y = doc_y % 32;
                    // Dense varied-tone cards covering 28/32 rows (87.5% vertical) and 90% width!
                    if local_y < 28 {
                        let card_base = (40 + ((card_id * 59) % 190)) as u8;
                        let x0 = (w * 5) / 100;
                        let x1 = (w * 95) / 100;
                        for x in x0..x1 {
                            frame[y * w + x] = if (x + card_id * 11 + local_y).is_multiple_of(3) {
                                card_base.saturating_sub(35)
                            } else {
                                card_base
                            };
                        }
                    }
                }
                frame
            })
            .collect();
        let dense_refs: Vec<&[u8]> = dense_frames.iter().map(Vec::as_slice).collect();
        let dense_bg = StaticBgLuma::from_probe_frames(layout, h, &dense_refs, 9).unwrap();
        let dense_summary = dense_bg.analyze_crop_band(crop).unwrap();
        assert!(
            !dense_summary.detected,
            "dense >70% occluded chat should not falsely lock static background: {dense_summary:?}"
        );
        assert!(dense_summary.coverage_fraction < STATIC_BG_MIN_COVERAGE);

        // 2. Color-colliding bubbles over textured photo wallpaper (foreground bubbles share
        //    mid-gray luma ~120 matching part of the wallpaper, while still moving across ~30%
        //    of the viewport): static wallpaper remains cleanly detected with finite stats.
        let colliding_frames: Vec<Vec<u8>> = (0..10)
            .map(|i| {
                let mut frame = wallpaper.clone();
                let sy = i * 47;
                for y in 0..hu {
                    let doc_y = sy + y;
                    let card_id = doc_y / 120;
                    let local_y = doc_y % 120;
                    if local_y < 30 {
                        let x0 = 12 + ((card_id * 17) % (w / 3));
                        let x1 = (x0 + w / 3).min(w - 6);
                        for x in x0..x1 {
                            // Mid-gray bubble luma ~122 collides with mid-tone wallpaper pixels.
                            frame[y * w + x] = if (x + local_y).is_multiple_of(5) { 22 } else { 122 };
                        }
                    }
                }
                frame
            })
            .collect();
        let colliding_refs: Vec<&[u8]> = colliding_frames.iter().map(Vec::as_slice).collect();
        let colliding_bg = StaticBgLuma::from_probe_frames(layout, h, &colliding_refs, 9).unwrap();
        let colliding_summary = colliding_bg.analyze_crop_band(crop).unwrap();
        assert!(colliding_summary.detected);
        assert!(colliding_summary.coverage_fraction >= STATIC_BG_MIN_COVERAGE);
        assert!(colliding_summary.bg_spatial_std >= STATIC_BG_MIN_SPATIAL_STD);

        // 3. Flat solid webpage negative guardrail (`detected == false`).
        let solid_frames: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                let mut frame = vec![248u8; w * hu];
                let sy = i * 40;
                for y in 0..hu {
                    if (sy + y) % 80 < 20 {
                        frame[y * w + 10..y * w + w - 10].fill(30);
                    }
                }
                frame
            })
            .collect();
        let solid_refs: Vec<&[u8]> = solid_frames.iter().map(Vec::as_slice).collect();
        let solid_bg = StaticBgLuma::from_probe_frames(layout, h, &solid_refs, 7).unwrap();
        let solid_summary = solid_bg.analyze_crop_band(crop).unwrap();
        assert!(!solid_summary.detected);
        assert!(solid_summary.bg_spatial_std < STATIC_BG_MIN_SPATIAL_STD);

        // 4. Subtle CSS linear-gradient webpage negative guardrail (smooth vertical gradient
        //    luma 249 -> 236, std ~3.8 < STATIC_BG_MIN_SPATIAL_STD = 6.0 -> `detected == false`).
        let gradient_frames: Vec<Vec<u8>> = (0..8)
            .map(|i| {
                let mut frame = vec![0u8; w * hu];
                let sy = i * 42;
                for y in 0..hu {
                    let grad_luma = (249 - ((y * 13) / hu)) as u8;
                    frame[y * w..(y + 1) * w].fill(grad_luma);
                    if (sy + y) % 90 < 22 {
                        frame[y * w + 12..y * w + w - 12].fill(26);
                    }
                }
                frame
            })
            .collect();
        let gradient_refs: Vec<&[u8]> = gradient_frames.iter().map(Vec::as_slice).collect();
        let gradient_bg = StaticBgLuma::from_probe_frames(layout, h, &gradient_refs, 7).unwrap();
        let gradient_summary = gradient_bg.analyze_crop_band(crop).unwrap();
        assert!(
            !gradient_summary.detected,
            "subtle CSS linear-gradient webpage must not trigger photo-wallpaper mode: {gradient_summary:?}"
        );
        assert!(gradient_summary.bg_spatial_std < STATIC_BG_MIN_SPATIAL_STD);
    }
}
