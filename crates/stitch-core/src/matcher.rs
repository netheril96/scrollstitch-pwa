use crate::background::StaticBgBand;
use crate::chrome::downsample_interleaved_row_to_roi_luma;
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, MIN_OVERLAP_PX, MatchOutcome, RoiHorizontalLayout,
    StitchError,
};

/// Minimum normalized cross-correlation required for a confident vertical scroll match.
pub const CONFIDENCE_THRESHOLD: f32 = 0.65;

/// Frame-to-frame MAD below which `dy == 0` is classified as stationary.
pub const STATIC_MAD_EPS: f32 = 1.5;

/// Minimum pixel variance (`sigma^2`) required before computing NCC; prevents `0 / 0 = NaN`
/// on uniform/flat white or dark-mode OLED regions.
pub const VAR_EPS: f64 = 4.0;

/// Minimum absolute luma difference from the static background to classify a pixel as foreground.
const FG_DIFF_THRESHOLD: u8 = 10;

/// Minimum number of overlapping foreground pixels required for a valid foreground-masked shift score.
pub const MIN_MASKED_OVERLAP_PIXELS: u64 = 64;

/// Minimum vertical separation (`|dy - best_dy| >= 16` px) for computing `runner_up_confidence`.
const RUNNER_UP_MIN_SEPARATION_PX: u32 = 16;

/// Coarse 1D profile penalty applied when one frame has foreground in a bucket and the other is pure background.
const COARSE_OCCUPANCY_MISMATCH_PENALTY: u64 = 64;

/// Number of horizontal profile buckets per row used in the fast coarse 1D search.
const PROFILE_BUCKETS: usize = 8;

/// Maximum number of coarse candidate shifts forwarded to the fine 2D NCC pass.
const COARSE_TOP_K: usize = 24;

/// Local vertical refinement radius (`±3` px) evaluated around the top fine candidates.
const FINE_REFINE_RADIUS: i32 = 3;

/// Exact integer accumulation statistics over two equal-length grayscale byte slices.
///
/// Computing all sums in exact `u64` guarantees bit-for-bit parity between the scalar
/// implementation and the `wasm32` `simd128` kernel (zero floating-point associativity drift).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PatchStats {
    pub count: u64,
    pub sum_a: u64,
    pub sum_b: u64,
    pub sum_aa: u64,
    pub sum_bb: u64,
    pub sum_ab: u64,
    pub sum_abs_diff: u64,
}

impl PatchStats {
    /// Mean absolute difference (`[0.0, 255.0]`). Returns `0.0` when `count == 0`.
    pub fn mad(self) -> f32 {
        if self.count == 0 {
            0.0
        } else {
            (self.sum_abs_diff as f64 / self.count as f64) as f32
        }
    }

    /// Returns `true` if either patch has variance below [`VAR_EPS`] (flat/blank region).
    pub fn is_flat(self) -> bool {
        if self.count == 0 {
            return true;
        }
        let n = self.count as f64;
        let inv_n2 = 1.0 / (n * n);
        let var_a = (n * (self.sum_aa as f64) - (self.sum_a as f64) * (self.sum_a as f64)) * inv_n2;
        let var_b = (n * (self.sum_bb as f64) - (self.sum_b as f64) * (self.sum_b as f64)) * inv_n2;
        var_a < VAR_EPS || var_b < VAR_EPS
    }

    /// Computes Lin's Concordance Correlation Coefficient (CCC) in `[-1.0, 1.0]`.
    ///
    /// By AM-GM, `CCC <= NCC` always holds, with equality iff both patches have identical
    /// mean and variance. This preserves high confidence (`~0.95+`) on real scroll overlaps
    /// with compression jitter while rejecting spurious shape coincidences between unrelated
    /// regions of different brightness or contrast. Returns `0.0` for flat/empty patches
    /// (guaranteed finite, never `NaN`).
    pub fn ccc(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let n = self.count as f64;
        let sa = self.sum_a as f64;
        let sb = self.sum_b as f64;
        let var_a_scaled = n * (self.sum_aa as f64) - sa * sa;
        let var_b_scaled = n * (self.sum_bb as f64) - sb * sb;
        let min_scaled_var = VAR_EPS * n * n;

        if var_a_scaled < min_scaled_var || var_b_scaled < min_scaled_var {
            return 0.0;
        }

        let mean_diff_scaled = sa - sb;
        let denom = var_a_scaled + var_b_scaled + mean_diff_scaled * mean_diff_scaled;
        if denom <= 0.0 || !denom.is_finite() {
            return 0.0;
        }

        let cov_scaled = n * (self.sum_ab as f64) - sa * sb;
        ((2.0 * cov_scaled) / denom).clamp(-1.0, 1.0) as f32
    }

    /// Computes normalized cross-correlation in `[-1.0, 1.0]`, returning `0.0` for flat/empty patches
    /// (guaranteed finite, never `NaN`).
    pub fn ncc(self) -> f32 {
        if self.count == 0 {
            return 0.0;
        }
        let n = self.count as f64;
        let sa = self.sum_a as f64;
        let sb = self.sum_b as f64;
        let var_a_scaled = n * (self.sum_aa as f64) - sa * sa;
        let var_b_scaled = n * (self.sum_bb as f64) - sb * sb;
        let min_scaled_var = VAR_EPS * n * n;

        if var_a_scaled < min_scaled_var || var_b_scaled < min_scaled_var {
            return 0.0;
        }

        let denom = (var_a_scaled * var_b_scaled).sqrt();
        if denom <= 0.0 || !denom.is_finite() {
            return 0.0;
        }

        let num = n * (self.sum_ab as f64) - sa * sb;
        (num / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Scalar reference implementation of [`PatchStats`] over two equal-length `&[u8]` slices.
///
/// # Panics
/// Panics in debug builds if `a.len() != b.len()`; in release builds uses the shorter slice length.
pub fn patch_stats_scalar(a: &[u8], b: &[u8]) -> PatchStats {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    let mut sum_aa: u64 = 0;
    let mut sum_bb: u64 = 0;
    let mut sum_ab: u64 = 0;
    let mut sum_abs_diff: u64 = 0;

    for (&pa, &pb) in a[..len].iter().zip(b[..len].iter()) {
        let ua = u64::from(pa);
        let ub = u64::from(pb);
        sum_a += ua;
        sum_b += ub;
        sum_aa += ua * ua;
        sum_bb += ub * ub;
        sum_ab += ua * ub;
        sum_abs_diff += u64::from(pa.abs_diff(pb));
    }

    PatchStats {
        count: len as u64,
        sum_a,
        sum_b,
        sum_aa,
        sum_bb,
        sum_ab,
        sum_abs_diff,
    }
}

/// WebAssembly SIMD128 kernel producing bit-for-bit identical [`PatchStats`] to [`patch_stats_scalar`].
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub fn patch_stats_simd128(a: &[u8], b: &[u8]) -> PatchStats {
    use core::arch::wasm32::*;

    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());
    let a = &a[..len];
    let b = &b[..len];

    // Flush u32x4 accumulators into u64 every 4096 chunks (64 KiB).
    // Worst-case lane value after 4096 chunks: 4096 * (4 * 255 * 255) = 1_065_369_600 < i32::MAX.
    const FLUSH_CHUNKS: usize = 4096;

    #[inline]
    fn hsum_u32x4(v: v128) -> u64 {
        u64::from(u32x4_extract_lane::<0>(v))
            + u64::from(u32x4_extract_lane::<1>(v))
            + u64::from(u32x4_extract_lane::<2>(v))
            + u64::from(u32x4_extract_lane::<3>(v))
    }

    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    let mut sum_aa: u64 = 0;
    let mut sum_bb: u64 = 0;
    let mut sum_ab: u64 = 0;
    let mut sum_abs_diff: u64 = 0;

    let mut acc_a = u32x4_splat(0);
    let mut acc_b = u32x4_splat(0);
    let mut acc_aa = u32x4_splat(0);
    let mut acc_bb = u32x4_splat(0);
    let mut acc_ab = u32x4_splat(0);
    let mut acc_sad = u32x4_splat(0);

    let full_chunks = len / 16;
    let mut chunk_idx = 0usize;

    while chunk_idx < full_chunks {
        let offset = chunk_idx * 16;
        // SAFETY: `offset + 16 <= len <= a.len()` and `b.len()`; `v128_load` supports unaligned loads.
        let (va, vb) = unsafe {
            (
                v128_load(a.as_ptr().add(offset) as *const v128),
                v128_load(b.as_ptr().add(offset) as *const v128),
            )
        };

        let a_lo = u16x8_extend_low_u8x16(va);
        let a_hi = u16x8_extend_high_u8x16(va);
        let b_lo = u16x8_extend_low_u8x16(vb);
        let b_hi = u16x8_extend_high_u8x16(vb);

        // Sum of pixels (u8 -> u16 -> pairwise u32).
        acc_a = u32x4_add(acc_a, u32x4_extadd_pairwise_u16x8(u16x8_add(a_lo, a_hi)));
        acc_b = u32x4_add(acc_b, u32x4_extadd_pairwise_u16x8(u16x8_add(b_lo, b_hi)));

        // Sum of absolute differences via unsigned max - min.
        let diff = u8x16_sub(u8x16_max(va, vb), u8x16_min(va, vb));
        let d_lo = u16x8_extend_low_u8x16(diff);
        let d_hi = u16x8_extend_high_u8x16(diff);
        acc_sad = u32x4_add(acc_sad, u32x4_extadd_pairwise_u16x8(u16x8_add(d_lo, d_hi)));

        // Sum of squares and cross-products via exact positive i16x8 dot product into i32x4.
        acc_aa = u32x4_add(acc_aa, i32x4_dot_i16x8(a_lo, a_lo));
        acc_aa = u32x4_add(acc_aa, i32x4_dot_i16x8(a_hi, a_hi));
        acc_bb = u32x4_add(acc_bb, i32x4_dot_i16x8(b_lo, b_lo));
        acc_bb = u32x4_add(acc_bb, i32x4_dot_i16x8(b_hi, b_hi));
        acc_ab = u32x4_add(acc_ab, i32x4_dot_i16x8(a_lo, b_lo));
        acc_ab = u32x4_add(acc_ab, i32x4_dot_i16x8(a_hi, b_hi));

        chunk_idx += 1;
        if chunk_idx.is_multiple_of(FLUSH_CHUNKS) {
            sum_a += hsum_u32x4(acc_a);
            sum_b += hsum_u32x4(acc_b);
            sum_aa += hsum_u32x4(acc_aa);
            sum_bb += hsum_u32x4(acc_bb);
            sum_ab += hsum_u32x4(acc_ab);
            sum_abs_diff += hsum_u32x4(acc_sad);

            acc_a = u32x4_splat(0);
            acc_b = u32x4_splat(0);
            acc_aa = u32x4_splat(0);
            acc_bb = u32x4_splat(0);
            acc_ab = u32x4_splat(0);
            acc_sad = u32x4_splat(0);
        }
    }

    sum_a += hsum_u32x4(acc_a);
    sum_b += hsum_u32x4(acc_b);
    sum_aa += hsum_u32x4(acc_aa);
    sum_bb += hsum_u32x4(acc_bb);
    sum_ab += hsum_u32x4(acc_ab);
    sum_abs_diff += hsum_u32x4(acc_sad);

    let tail_start = full_chunks * 16;
    if tail_start < len {
        let tail = patch_stats_scalar(&a[tail_start..], &b[tail_start..]);
        sum_a += tail.sum_a;
        sum_b += tail.sum_b;
        sum_aa += tail.sum_aa;
        sum_bb += tail.sum_bb;
        sum_ab += tail.sum_ab;
        sum_abs_diff += tail.sum_abs_diff;
    }

    PatchStats {
        count: len as u64,
        sum_a,
        sum_b,
        sum_aa,
        sum_bb,
        sum_ab,
        sum_abs_diff,
    }
}

/// Dispatches to `patch_stats_simd128` when compiled for `wasm32 +simd128`, else `patch_stats_scalar`.
#[inline]
pub fn patch_stats(a: &[u8], b: &[u8]) -> PatchStats {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        patch_stats_simd128(a, b)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        patch_stats_scalar(a, b)
    }
}

/// Computes exact integer [`PatchStats`] strictly over pixels where `mask_a[i] != 0 || mask_b[i] != 0`.
pub fn patch_stats_masked(a: &[u8], b: &[u8], mask_a: &[u8], mask_b: &[u8]) -> PatchStats {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), mask_a.len());
    debug_assert_eq!(a.len(), mask_b.len());
    let len = a.len().min(b.len()).min(mask_a.len()).min(mask_b.len());

    let mut count: u64 = 0;
    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    let mut sum_aa: u64 = 0;
    let mut sum_bb: u64 = 0;
    let mut sum_ab: u64 = 0;
    let mut sum_abs_diff: u64 = 0;

    for i in 0..len {
        if mask_a[i] != 0 || mask_b[i] != 0 {
            let pa = a[i];
            let pb = b[i];
            let ua = u64::from(pa);
            let ub = u64::from(pb);
            count += 1;
            sum_a += ua;
            sum_b += ub;
            sum_aa += ua * ua;
            sum_bb += ub * ub;
            sum_ab += ua * ub;
            sum_abs_diff += u64::from(pa.abs_diff(pb));
        }
    }

    PatchStats {
        count,
        sum_a,
        sum_b,
        sum_aa,
        sum_bb,
        sum_ab,
        sum_abs_diff,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FgRowProfile {
    means: [u8; PROFILE_BUCKETS],
    occ_mask: u8,
}

/// Compact downscaled grayscale active-band representation held as the stitcher's anchor.
///
/// Excludes the left/right 5% horizontal margin (when `width >= 40`) to ignore the iOS
/// scrollbar, downscales horizontally by `4×`, preserves full vertical resolution for exact
/// 1-pixel `dy` alignment, and precomputes an 8-bucket per-row profile (plus optional
/// foreground mask and foreground-only coarse profile when a textured static background is active).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownscaledBand {
    source_width: u32,
    width: u32,
    height: u32,
    luma: Vec<u8>,
    row_profile: Vec<[u8; PROFILE_BUCKETS]>,
    fg_mask: Option<Vec<u8>>,
    fg_pixel_count: u64,
    fg_row_profile: Option<Vec<FgRowProfile>>,
}

impl DownscaledBand {
    /// Builds a [`DownscaledBand`] from a packed RGB24 active-band buffer (`width * height * 3`).
    pub fn from_rgb24(rgb: &[u8], width: u32, height: u32) -> Result<Self, StitchError> {
        Self::from_rgb24_with_bg(rgb, width, height, None)
    }

    /// Builds a [`DownscaledBand`] from a packed RGBA32 active-band buffer (`width * height * 4`).
    pub fn from_rgba32(rgba: &[u8], width: u32, height: u32) -> Result<Self, StitchError> {
        Self::from_rgba32_with_bg(rgba, width, height, None)
    }

    /// Builds a [`DownscaledBand`] from packed RGB24 with an optional active-band static background model.
    pub fn from_rgb24_with_bg(
        rgb: &[u8],
        width: u32,
        height: u32,
        static_bg: Option<&StaticBgBand>,
    ) -> Result<Self, StitchError> {
        Self::from_interleaved(rgb, width, height, BYTES_PER_RGB_PIXEL as usize, static_bg)
    }

    /// Builds a [`DownscaledBand`] from packed RGBA32 with an optional active-band static background model.
    pub fn from_rgba32_with_bg(
        rgba: &[u8],
        width: u32,
        height: u32,
        static_bg: Option<&StaticBgBand>,
    ) -> Result<Self, StitchError> {
        Self::from_interleaved(rgba, width, height, BYTES_PER_RGBA_PIXEL as usize, static_bg)
    }

    /// Builds a [`DownscaledBand`] directly from a pre-downscaled `layout.ds_width() × height`
    /// ROI luma slice (aligned 1-to-1 with `downsample_interleaved_row_to_roi_luma`), reusing
    /// the exact same 8-bucket coarse profile and foreground-mask builder as [`Self::from_rgb24_with_bg`].
    pub(crate) fn from_roi_downscaled_luma_with_bg(
        luma: &[u8],
        layout: RoiHorizontalLayout,
        height: u32,
        static_bg: Option<&StaticBgBand>,
    ) -> Result<Self, StitchError> {
        if height == 0 {
            return Err(StitchError::InvalidDimension {
                width: layout.source_width(),
                height: 0,
            });
        }
        let expected = layout.luma_len(height)?;
        if luma.len() != expected {
            return Err(StitchError::InvalidBufferLength {
                expected: expected as u64,
                actual: luma.len() as u64,
            });
        }
        Self::from_luma_vec_with_bg(luma.to_vec(), layout, height, static_bg)
    }

    fn from_interleaved(
        bytes: &[u8],
        width: u32,
        height: u32,
        channels: usize,
        static_bg: Option<&StaticBgBand>,
    ) -> Result<Self, StitchError> {
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimension { width, height });
        }

        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|px| px.checked_mul(channels as u64))
            .ok_or(StitchError::InvalidDimension { width, height })?;
        let actual = bytes.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }

        let layout = RoiHorizontalLayout::for_width(width)?;
        let src_w = width as usize;
        let h = height as usize;
        let ds_w = layout.ds_width() as usize;

        let mut luma = vec![0u8; layout.luma_len(height)?];
        let row_stride = src_w * channels;
        for y in 0..h {
            let src_row = &bytes[y * row_stride..(y + 1) * row_stride];
            let dst_row = &mut luma[y * ds_w..(y + 1) * ds_w];
            downsample_interleaved_row_to_roi_luma(src_row, channels, layout, dst_row);
        }

        Self::from_luma_vec_with_bg(luma, layout, height, static_bg)
    }

    fn from_luma_vec_with_bg(
        luma: Vec<u8>,
        layout: RoiHorizontalLayout,
        height: u32,
        static_bg: Option<&StaticBgBand>,
    ) -> Result<Self, StitchError> {
        if let Some(bg) = static_bg
            && (bg.layout() != layout || bg.height() != height)
        {
            return Err(StitchError::ResolutionChangedMidStream {
                expected_width: bg.layout().source_width(),
                expected_height: bg.height(),
                actual_width: layout.source_width(),
                actual_height: height,
            });
        }

        let h = height as usize;
        let ds_w = layout.ds_width() as usize;
        debug_assert_eq!(luma.len(), ds_w * h);

        let mut row_profile = vec![[0u8; PROFILE_BUCKETS]; h];
        for (y, prof) in row_profile.iter_mut().enumerate() {
            let dst_row = &luma[y * ds_w..(y + 1) * ds_w];
            for (b_idx, slot) in prof.iter_mut().enumerate() {
                let bx0 = (b_idx * ds_w) / PROFILE_BUCKETS;
                let bx1 = (((b_idx + 1) * ds_w) / PROFILE_BUCKETS)
                    .max(bx0 + 1)
                    .min(ds_w);
                let mut b_acc: u32 = 0;
                for &v in &dst_row[bx0..bx1] {
                    b_acc += u32::from(v);
                }
                let cnt = (bx1 - bx0) as u32;
                *slot = ((b_acc + cnt / 2) / cnt) as u8;
            }
        }

        let (fg_mask, fg_pixel_count, fg_row_profile) = match static_bg {
            Some(bg) if bg.is_detected() => {
                let (mask, count, fg_prof) =
                    build_foreground_mask_and_profile(&luma, bg.bg_luma(), ds_w, h);
                (Some(mask), count, Some(fg_prof))
            }
            _ => (None, 0, None),
        };

        Ok(Self {
            source_width: layout.source_width(),
            width: ds_w as u32,
            height,
            luma,
            row_profile,
            fg_mask,
            fg_pixel_count,
            fg_row_profile,
        })
    }

    pub const fn source_width(&self) -> u32 {
        self.source_width
    }

    pub const fn width(&self) -> u32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub fn luma(&self) -> &[u8] {
        &self.luma
    }

    pub fn has_fg_mask(&self) -> bool {
        self.fg_mask.is_some()
    }

    pub const fn fg_pixel_count(&self) -> u64 {
        self.fg_pixel_count
    }

    pub fn fg_mask(&self) -> Option<&[u8]> {
        self.fg_mask.as_deref()
    }
}

/// Computes a 1-pass separable 3×3 dilated binary foreground mask (`|luma - bg_luma| > 10`)
/// and an 8-bucket per-row foreground-only coarse profile `(means, occupancy_bitmask)`.
fn build_foreground_mask_and_profile(
    luma: &[u8],
    bg_luma: &[u8],
    ds_w: usize,
    h: usize,
) -> (Vec<u8>, u64, Vec<FgRowProfile>) {
    debug_assert_eq!(luma.len(), ds_w * h);
    debug_assert_eq!(bg_luma.len(), ds_w * h);

    // 1. Threshold + horizontal 1x3 dilation.
    let mut h_dilated = vec![0u8; ds_w * h];
    let mut raw_row = vec![0u8; ds_w];
    for y in 0..h {
        let row_off = y * ds_w;
        for x in 0..ds_w {
            raw_row[x] = u8::from(luma[row_off + x].abs_diff(bg_luma[row_off + x]) > FG_DIFF_THRESHOLD);
        }
        let h_row = &mut h_dilated[row_off..row_off + ds_w];
        for (x, dst) in h_row.iter_mut().enumerate() {
            *dst = raw_row[x.saturating_sub(1)] | raw_row[x] | raw_row[(x + 1).min(ds_w - 1)];
        }
    }

    // 2. Vertical 3x1 dilation + per-row foreground-only coarse 8-bucket profile.
    let mut fg_mask = vec![0u8; ds_w * h];
    let mut fg_row_profile = vec![FgRowProfile::default(); h];
    let mut fg_pixel_count = 0u64;

    for y in 0..h {
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(h - 1);
        let prev_row = &h_dilated[y_prev * ds_w..(y_prev + 1) * ds_w];
        let curr_row = &h_dilated[y * ds_w..(y + 1) * ds_w];
        let next_row = &h_dilated[y_next * ds_w..(y_next + 1) * ds_w];

        let dst_mask = &mut fg_mask[y * ds_w..(y + 1) * ds_w];
        for x in 0..ds_w {
            let v = prev_row[x] | curr_row[x] | next_row[x];
            dst_mask[x] = v;
            fg_pixel_count += u64::from(v);
        }

        let src_luma = &luma[y * ds_w..(y + 1) * ds_w];
        let prof = &mut fg_row_profile[y];
        let mut occ = 0u8;
        for (b_idx, slot) in prof.means.iter_mut().enumerate() {
            let bx0 = (b_idx * ds_w) / PROFILE_BUCKETS;
            let bx1 = (((b_idx + 1) * ds_w) / PROFILE_BUCKETS)
                .max(bx0 + 1)
                .min(ds_w);
            let mut acc: u32 = 0;
            let mut cnt: u32 = 0;
            for x in bx0..bx1 {
                if dst_mask[x] != 0 {
                    acc += u32::from(src_luma[x]);
                    cnt += 1;
                }
            }
            if let Some(mean) = (acc + cnt / 2).checked_div(cnt) {
                *slot = mean as u8;
                occ |= 1u8 << b_idx;
            }
        }
        prof.occ_mask = occ;
    }

    (fg_mask, fg_pixel_count, fg_row_profile)
}

#[derive(Debug, Clone, Copy)]
struct ShiftScore {
    dy: i32,
    ncc: f32,
    mad: f32,
}

/// Decides ONCE per matching call whether to run foreground-masked matching.
///
/// Using `||` on the minimum foreground pixel count ensures that if one frame has scrolling
/// foreground content and the other is pure static wallpaper (`0` foreground pixels), we stay
/// in masked mode and emit `LowConfidenceGap` instead of falsely locking onto the static photo
/// at `dy = 0`, while two 100%-background frames still fall through cleanly to `Static`.
fn should_use_masked(anchor: &DownscaledBand, curr: &DownscaledBand) -> bool {
    anchor.has_fg_mask()
        && curr.has_fg_mask()
        && (anchor.fg_pixel_count() >= MIN_MASKED_OVERLAP_PIXELS
            || curr.fg_pixel_count() >= MIN_MASKED_OVERLAP_PIXELS)
}

fn eval_shift_stats_mode(
    anchor: &DownscaledBand,
    curr: &DownscaledBand,
    dy: i32,
    use_masked: bool,
) -> PatchStats {
    let w = anchor.width as usize;
    let h = anchor.height as usize;
    let abs_dy = dy.unsigned_abs() as usize;
    debug_assert!(abs_dy < h);

    let overlap_rows = h - abs_dy;
    let overlap_bytes = overlap_rows * w;

    let (a_start, b_start) = if dy >= 0 {
        (abs_dy * w, 0usize)
    } else {
        (0usize, abs_dy * w)
    };

    let a_slice = &anchor.luma[a_start..a_start + overlap_bytes];
    let b_slice = &curr.luma[b_start..b_start + overlap_bytes];

    if use_masked {
        let mask_a = anchor
            .fg_mask
            .as_deref()
            .expect("use_masked requires anchor fg_mask");
        let mask_b = curr
            .fg_mask
            .as_deref()
            .expect("use_masked requires curr fg_mask");
        patch_stats_masked(
            a_slice,
            b_slice,
            &mask_a[a_start..a_start + overlap_bytes],
            &mask_b[b_start..b_start + overlap_bytes],
        )
    } else {
        patch_stats(a_slice, b_slice)
    }
}

fn score_from_stats(stats: PatchStats, dy: i32, use_masked: bool) -> ShiftScore {
    if use_masked && stats.count < MIN_MASKED_OVERLAP_PIXELS {
        // Never fall back to unmasked per shift; insufficient foreground overlap scores 0.0.
        ShiftScore {
            dy,
            ncc: 0.0,
            mad: 255.0,
        }
    } else {
        ShiftScore {
            dy,
            ncc: stats.ccc(),
            mad: stats.mad(),
        }
    }
}

fn eval_shift_mode(
    anchor: &DownscaledBand,
    curr: &DownscaledBand,
    dy: i32,
    use_masked: bool,
) -> ShiftScore {
    let stats = eval_shift_stats_mode(anchor, curr, dy, use_masked);
    score_from_stats(stats, dy, use_masked)
}

fn coarse_profile_mad(anchor: &DownscaledBand, curr: &DownscaledBand, dy: i32, row_step: usize) -> f32 {
    let h = anchor.height as usize;
    let abs_dy = dy.unsigned_abs() as usize;
    let overlap_rows = h - abs_dy;

    let (a_off, b_off) = if dy >= 0 { (abs_dy, 0) } else { (0, abs_dy) };

    let mut diff_sum: u64 = 0;
    let mut rows_sampled: u64 = 0;
    let mut r = 0usize;
    while r < overlap_rows {
        let pa = &anchor.row_profile[a_off + r];
        let pb = &curr.row_profile[b_off + r];
        for i in 0..PROFILE_BUCKETS {
            diff_sum += u64::from(pa[i].abs_diff(pb[i]));
        }
        rows_sampled += 1;
        r += row_step;
    }

    if rows_sampled == 0 {
        f32::MAX
    } else {
        (diff_sum as f64 / (rows_sampled * PROFILE_BUCKETS as u64) as f64) as f32
    }
}

fn coarse_profile_mad_masked(
    anchor: &DownscaledBand,
    curr: &DownscaledBand,
    dy: i32,
    row_step: usize,
) -> f32 {
    let a_prof = anchor
        .fg_row_profile
        .as_deref()
        .expect("masked coarse search requires anchor fg_row_profile");
    let b_prof = curr
        .fg_row_profile
        .as_deref()
        .expect("masked coarse search requires curr fg_row_profile");

    let h = anchor.height as usize;
    let abs_dy = dy.unsigned_abs() as usize;
    let overlap_rows = h - abs_dy;
    let (a_off, b_off) = if dy >= 0 { (abs_dy, 0) } else { (0, abs_dy) };

    let mut diff_sum: u64 = 0;
    let mut active_buckets: u64 = 0;
    let mut both_buckets: u64 = 0;
    let mut r = 0usize;
    while r < overlap_rows {
        let pa = a_prof[a_off + r];
        let pb = b_prof[b_off + r];
        let either = pa.occ_mask | pb.occ_mask;
        if either != 0 {
            let both = pa.occ_mask & pb.occ_mask;
            for i in 0..PROFILE_BUCKETS {
                let bit = 1u8 << i;
                if (both & bit) != 0 {
                    diff_sum += u64::from(pa.means[i].abs_diff(pb.means[i]));
                    active_buckets += 1;
                    both_buckets += 1;
                } else if (either & bit) != 0 {
                    diff_sum += COARSE_OCCUPANCY_MISMATCH_PENALTY;
                    active_buckets += 1;
                }
            }
        }
        r += row_step;
    }

    if active_buckets == 0 || both_buckets == 0 {
        f32::MAX
    } else {
        (diff_sum as f64 / active_buckets as f64) as f32
    }
}

fn compute_runner_up_confidence(scores: &[ShiftScore], best_dy: i32) -> f32 {
    scores
        .iter()
        .filter(|s| s.dy.abs_diff(best_dy) >= RUNNER_UP_MIN_SEPARATION_PX)
        .map(|s| s.ncc)
        .fold(0.0f32, f32::max)
}

fn validate_band_pair(anchor: &DownscaledBand, curr: &DownscaledBand) -> Result<(), StitchError> {
    if anchor.source_width != curr.source_width
        || anchor.width != curr.width
        || anchor.height != curr.height
    {
        return Err(StitchError::ResolutionChangedMidStream {
            expected_width: anchor.source_width,
            expected_height: anchor.height,
            actual_width: curr.source_width,
            actual_height: curr.height,
        });
    }

    if anchor.height < MIN_OVERLAP_PX {
        return Err(StitchError::InvalidCropBand {
            top: 0,
            bottom: anchor.height,
            frame_height: anchor.height,
            min_active_band_px: MIN_OVERLAP_PX,
        });
    }

    Ok(())
}

/// Strict total ordering on [`ShiftScore`] (descending NCC, then ascending MAD, then smaller `|dy|`).
fn cmp_shift_score_strict(a: &ShiftScore, b: &ShiftScore) -> std::cmp::Ordering {
    b.ncc
        .total_cmp(&a.ncc)
        .then_with(|| a.mad.total_cmp(&b.mad))
        .then_with(|| a.dy.unsigned_abs().cmp(&b.dy.unsigned_abs()))
        .then_with(|| a.dy.cmp(&b.dy))
}

/// Order-independent selection of the best score among evaluated shifts:
/// within `NCC_TIE_EPS` of the maximum NCC, prefers lowest MAD then smallest `|dy|`.
fn select_best_shift(scores: &[ShiftScore]) -> ShiftScore {
    const NCC_TIE_EPS: f32 = 0.005;
    debug_assert!(!scores.is_empty());

    let max_ncc = scores
        .iter()
        .map(|s| s.ncc)
        .fold(f32::NEG_INFINITY, f32::max);
    let threshold = max_ncc - NCC_TIE_EPS;

    scores
        .iter()
        .copied()
        .filter(|s| s.ncc >= threshold)
        .min_by(|a, b| {
            a.mad
                .total_cmp(&b.mad)
                .then_with(|| a.dy.unsigned_abs().cmp(&b.dy.unsigned_abs()))
                .then_with(|| b.ncc.total_cmp(&a.ncc))
                .then_with(|| a.dy.cmp(&b.dy))
        })
        .unwrap_or(scores[0])
}

fn max_vertical_shift(height: u32) -> i32 {
    ((u64::from(height) * 85) / 100)
        .min(u64::from(height - MIN_OVERLAP_PX))
        .min(i32::MAX as u64) as i32
}

/// Computes the vertical scroll offset `dy` from `anchor` to `curr`.
///
/// Sign convention:
/// - `dy > 0`: downward scroll (content moves up on screen; `anchor[dy..]` aligns with `curr[..h-dy]`).
/// - `dy < 0`: upward scroll / rubber-band bounce (`anchor[..h-|dy|]` aligns with `curr[|dy|..]`).
/// - `MatchOutcome::Static`: stationary frame (`dy == 0` with `MAD < STATIC_MAD_EPS`).
/// - `MatchOutcome::LowConfidenceGap`: best alignment confidence is below [`CONFIDENCE_THRESHOLD`].
pub fn match_bands(anchor: &DownscaledBand, curr: &DownscaledBand) -> Result<MatchOutcome, StitchError> {
    validate_band_pair(anchor, curr)?;

    let h = anchor.height;
    let max_shift = max_vertical_shift(h);
    let use_masked = should_use_masked(anchor, curr);

    // Fast path for stationary frames and identical flat frames.
    let stats0 = eval_shift_stats_mode(anchor, curr, 0, use_masked);
    let score0 = score_from_stats(stats0, 0, use_masked);
    if score0.mad < STATIC_MAD_EPS
        && (!use_masked || stats0.count >= MIN_MASKED_OVERLAP_PIXELS)
        && (stats0.is_flat() || score0.ncc >= 0.995)
    {
        return Ok(MatchOutcome::Static);
    }

    // Coarse 1D 8-bucket profile scan over [-max_shift, +max_shift].
    let shift_step = if max_shift > 128 { 2i32 } else { 1i32 };
    let row_step = if h > 400 { 2usize } else { 1usize };

    let mut coarse_scores: Vec<(i32, f32)> =
        Vec::with_capacity(((2 * max_shift) / shift_step + 2) as usize);
    let mut dy = -max_shift;
    while dy <= max_shift {
        let coarse_mad = if use_masked {
            coarse_profile_mad_masked(anchor, curr, dy, row_step)
        } else {
            coarse_profile_mad(anchor, curr, dy, row_step)
        };
        coarse_scores.push((dy, coarse_mad));
        dy += shift_step;
    }

    // Sort by lowest coarse MAD and pick up to COARSE_TOP_K well-spaced candidates (plus dy = 0).
    coarse_scores.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut candidates: Vec<i32> = Vec::with_capacity(COARSE_TOP_K + 1);
    candidates.push(0);

    for &(cand_dy, _) in &coarse_scores {
        if candidates.len() > COARSE_TOP_K {
            break;
        }
        if candidates.iter().all(|&existing| (existing - cand_dy).abs() >= 3) {
            candidates.push(cand_dy);
        }
    }

    // Fine 2D CCC evaluation of coarse candidates.
    let mut fine_scores: Vec<ShiftScore> = Vec::with_capacity(candidates.len() + 24);
    fine_scores.push(score0);
    for &cand_dy in candidates.iter().skip(1) {
        fine_scores.push(eval_shift_mode(anchor, curr, cand_dy, use_masked));
    }

    // Refine ±3 px around the top 3 fine candidates using a strict total order.
    fine_scores.sort_by(cmp_shift_score_strict);

    let refine_centers: Vec<i32> = fine_scores.iter().take(3).map(|s| s.dy).collect();

    for center in refine_centers {
        for delta in -FINE_REFINE_RADIUS..=FINE_REFINE_RADIUS {
            let cand_dy = center + delta;
            if cand_dy < -max_shift || cand_dy > max_shift {
                continue;
            }
            if fine_scores.iter().any(|s| s.dy == cand_dy) {
                continue;
            }
            fine_scores.push(eval_shift_mode(anchor, curr, cand_dy, use_masked));
        }
    }

    let best = select_best_shift(&fine_scores);
    let runner_up_confidence = compute_runner_up_confidence(&fine_scores, best.dy);

    if best.dy == 0 && best.mad < STATIC_MAD_EPS {
        Ok(MatchOutcome::Static)
    } else if best.ncc >= CONFIDENCE_THRESHOLD {
        Ok(MatchOutcome::Matched {
            dy: best.dy,
            confidence: best.ncc,
            runner_up_confidence,
        })
    } else {
        Ok(MatchOutcome::LowConfidenceGap {
            best_dy: best.dy,
            confidence: best.ncc,
        })
    }
}

/// Evaluates shifts strictly inside `[center_dy - radius ..= center_dy + radius]` clamped to
/// `[-max_shift ..= +max_shift]` using the same single-mode masked/unmasked rule as [`match_bands`].
///
/// Used at large-stride commits to refine `commit_delta` directly against `prev_committed_band`
/// and eliminate cumulative drift across intermediate tracking anchor hops.
pub fn match_bands_local(
    anchor: &DownscaledBand,
    curr: &DownscaledBand,
    center_dy: i32,
    radius: u32,
) -> Result<MatchOutcome, StitchError> {
    validate_band_pair(anchor, curr)?;

    let max_shift = max_vertical_shift(anchor.height);
    let min_s = -i64::from(max_shift);
    let max_s = i64::from(max_shift);
    let lo = (i64::from(center_dy) - i64::from(radius)).clamp(min_s, max_s) as i32;
    let hi = (i64::from(center_dy) + i64::from(radius)).clamp(min_s, max_s) as i32;

    let use_masked = should_use_masked(anchor, curr);
    let mut scores = Vec::with_capacity((hi - lo + 1) as usize);
    for dy in lo..=hi {
        scores.push(eval_shift_mode(anchor, curr, dy, use_masked));
    }

    let best = select_best_shift(&scores);
    let runner_up_confidence = compute_runner_up_confidence(&scores, best.dy);

    if best.dy == 0 && best.mad < STATIC_MAD_EPS {
        Ok(MatchOutcome::Static)
    } else if best.ncc >= CONFIDENCE_THRESHOLD {
        Ok(MatchOutcome::Matched {
            dy: best.dy,
            confidence: best.ncc,
            runner_up_confidence,
        })
    } else {
        Ok(MatchOutcome::LowConfidenceGap {
            best_dy: best.dy,
            confidence: best.ncc,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgb_page(width: usize, page_height: usize, seed: u32) -> Vec<u8> {
        let mut page = vec![240u8; width * page_height * 3];
        for y in 0..page_height {
            let row_id = (y / 14) as u32;
            let in_text = (y % 14) < 9;
            // Unique horizontal paragraph width per row block so different vertical offsets don't alias.
            let line_len = width / 3 + (((row_id.wrapping_mul(73) ^ seed) as usize) % (width / 2));
            let indent = (((row_id.wrapping_mul(29) ^ seed) as usize) % (width / 5)).min(width / 4);
            for x in 0..width {
                let idx = (y * width + x) * 3;
                let h = ((x as u32)
                    .wrapping_mul(31)
                    .wrapping_add((y as u32).wrapping_mul(19))
                    .wrapping_add(row_id.wrapping_mul(101))
                    ^ seed)
                    & 0xff;
                if in_text && x >= indent && x < (indent + line_len).min(width) && ((x + (row_id as usize * 5)) % 7 < 4)
                {
                    let base = 25u8.wrapping_add((h % 70) as u8);
                    page[idx] = base;
                    page[idx + 1] = base.wrapping_add(10);
                    page[idx + 2] = base.wrapping_add(20);
                } else {
                    let bg = 215u8.wrapping_add((h % 30) as u8);
                    page[idx] = bg;
                    page[idx + 1] = bg;
                    page[idx + 2] = bg;
                }
            }
        }
        page
    }

    fn slice_band_rgb(page: &[u8], width: usize, y_start: usize, band_h: usize) -> Vec<u8> {
        let row_bytes = width * 3;
        page[y_start * row_bytes..(y_start + band_h) * row_bytes].to_vec()
    }

    fn match_bands_bruteforce_ref(anchor: &DownscaledBand, curr: &DownscaledBand) -> ShiftScore {
        let max_shift = max_vertical_shift(anchor.height);
        let use_masked = should_use_masked(anchor, curr);
        let scores: Vec<ShiftScore> = (-max_shift..=max_shift)
            .map(|dy| eval_shift_mode(anchor, curr, dy, use_masked))
            .collect();
        select_best_shift(&scores)
    }

    #[test]
    fn exact_downward_and_upward_shifts() {
        let width = 200usize;
        let band_h = 400usize;
        let page = make_rgb_page(width, 1600, 0x1234);

        let anchor_rgb = slice_band_rgb(&page, width, 500, band_h);
        let anchor = DownscaledBand::from_rgb24(&anchor_rgb, width as u32, band_h as u32).unwrap();

        for &dy in &[1i32, 17, 64, 300, -25, -120] {
            let curr_y = (500i32 + dy) as usize;
            let curr_rgb = slice_band_rgb(&page, width, curr_y, band_h);
            let curr = DownscaledBand::from_rgb24(&curr_rgb, width as u32, band_h as u32).unwrap();

            let outcome = match_bands(&anchor, &curr).expect("match should succeed");
            match outcome {
                MatchOutcome::Matched {
                    dy: found_dy,
                    confidence,
                    ..
                } => {
                    assert_eq!(found_dy, dy, "expected exact dy={dy}, got {found_dy}");
                    assert!(confidence > 0.95, "expected high confidence, got {confidence}");
                }
                other => panic!("expected Matched for dy={dy}, got {other:?}"),
            }
        }
    }

    #[test]
    fn stationary_frame_returns_static() {
        let width = 160usize;
        let band_h = 200usize;
        let page = make_rgb_page(width, 600, 77);
        let band_rgb = slice_band_rgb(&page, width, 100, band_h);
        let a = DownscaledBand::from_rgb24(&band_rgb, width as u32, band_h as u32).unwrap();
        let b = DownscaledBand::from_rgb24(&band_rgb, width as u32, band_h as u32).unwrap();

        assert_eq!(match_bands(&a, &b).unwrap(), MatchOutcome::Static);
    }

    #[test]
    fn flat_white_and_dark_oled_frames_never_produce_nan() {
        let width = 120u32;
        let height = 128u32;

        let white = vec![255u8; (width * height * 3) as usize];
        let black = vec![0u8; (width * height * 3) as usize];

        let b_white = DownscaledBand::from_rgb24(&white, width, height).unwrap();
        let b_black = DownscaledBand::from_rgb24(&black, width, height).unwrap();

        // Identical flat frames -> Static.
        assert_eq!(match_bands(&b_white, &b_white).unwrap(), MatchOutcome::Static);
        assert_eq!(match_bands(&b_black, &b_black).unwrap(), MatchOutcome::Static);

        // Flat white vs flat black -> LowConfidenceGap with finite 0.0 confidence (no NaN!).
        match match_bands(&b_white, &b_black).unwrap() {
            MatchOutcome::LowConfidenceGap { confidence, .. } => {
                assert!(confidence.is_finite());
                assert_eq!(confidence, 0.0);
            }
            other => panic!("expected LowConfidenceGap for white->black, got {other:?}"),
        }
    }

    #[test]
    fn right_edge_scrollbar_inside_margin_does_not_corrupt_dy() {
        let width = 200usize; // 5% margin = 10 px on left and right
        let band_h = 300usize;
        let page = make_rgb_page(width, 1000, 0x9999);

        let mut anchor_rgb = slice_band_rgb(&page, width, 100, band_h);
        let mut curr_rgb = slice_band_rgb(&page, width, 142, band_h); // true dy = +42

        // Paint a high-contrast scrollbar moving in the OPPOSITE direction inside the right 8px (< 5% margin).
        for y in 20..120 {
            for x in (width - 8)..width {
                let idx = (y * width + x) * 3;
                anchor_rgb[idx..idx + 3].copy_from_slice(&[0, 0, 0]);
            }
        }
        for y in 160..260 {
            for x in (width - 8)..width {
                let idx = (y * width + x) * 3;
                curr_rgb[idx..idx + 3].copy_from_slice(&[0, 0, 0]);
            }
        }

        let a = DownscaledBand::from_rgb24(&anchor_rgb, width as u32, band_h as u32).unwrap();
        let b = DownscaledBand::from_rgb24(&curr_rgb, width as u32, band_h as u32).unwrap();

        match match_bands(&a, &b).unwrap() {
            MatchOutcome::Matched { dy, confidence, .. } => {
                assert_eq!(dy, 42);
                assert!(confidence > 0.95);
            }
            other => panic!("expected Matched(42), got {other:?}"),
        }
    }

    /// Generates a varied non-periodic 2D textured page (distinct cards/glyphs/thumbnails) for gap testing.
    fn make_varied_rgb_page(width: usize, page_height: usize, mut rng: u64) -> Vec<u8> {
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut page = vec![235u8; width * page_height * 3];
        let tile = 6usize;
        for ty in 0..page_height.div_ceil(tile) {
            let y0 = ty * tile;
            let y1 = (y0 + tile).min(page_height);
            for tx in 0..width.div_ceil(tile) {
                let x0 = tx * tile;
                let x1 = (x0 + tile).min(width);
                let r = (next() & 0xff) as u8;
                let g = (next() & 0xff) as u8;
                let b = (next() & 0xff) as u8;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let idx = (yy * width + xx) * 3;
                        page[idx] = r;
                        page[idx + 1] = g;
                        page[idx + 2] = b;
                    }
                }
            }
        }
        page
    }

    #[test]
    fn unrelated_frames_and_huge_flick_return_low_confidence_gap() {
        let width = 160usize;
        let band_h = 200usize;
        let page_a = make_varied_rgb_page(width, 800, 0x1111_2222_3333_4444);
        let page_b = make_varied_rgb_page(width, 800, 0x9999_AAAA_BBBB_CCCC);

        let a = DownscaledBand::from_rgb24(
            &slice_band_rgb(&page_a, width, 0, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        let b = DownscaledBand::from_rgb24(
            &slice_band_rgb(&page_b, width, 300, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();

        match match_bands(&a, &b).unwrap() {
            MatchOutcome::LowConfidenceGap { confidence, .. } => {
                assert!(confidence.is_finite());
                assert!(confidence < CONFIDENCE_THRESHOLD);
            }
            other => panic!("expected LowConfidenceGap for unrelated frames, got {other:?}"),
        }

        // >90% jump on the same varied page exceeds max_shift (85%) -> LowConfidenceGap.
        let jumped = DownscaledBand::from_rgb24(
            &slice_band_rgb(&page_a, width, 500, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        match match_bands(&a, &jumped).unwrap() {
            MatchOutcome::LowConfidenceGap { confidence, .. } => {
                assert!(confidence < CONFIDENCE_THRESHOLD);
            }
            other => panic!("expected LowConfidenceGap for >90% flick, got {other:?}"),
        }
    }

    #[test]
    fn patch_stats_scalar_edge_lengths_and_extremes() {
        for &len in &[0usize, 1, 15, 16, 17, 31, 32, 33, 257] {
            let zeros = vec![0u8; len];
            let maxs = vec![255u8; len];

            let s0 = patch_stats_scalar(&zeros, &zeros);
            assert_eq!(s0.count, len as u64);
            assert_eq!(s0.sum_a, 0);
            assert_eq!(s0.sum_abs_diff, 0);
            assert!(s0.is_flat());
            assert_eq!(s0.ncc(), 0.0);

            let sm = patch_stats_scalar(&maxs, &maxs);
            assert_eq!(sm.count, len as u64);
            assert_eq!(sm.sum_a, (len as u64) * 255);
            assert_eq!(sm.sum_aa, (len as u64) * 255 * 255);
            assert_eq!(sm.sum_ab, (len as u64) * 255 * 255);
            assert_eq!(sm.sum_abs_diff, 0);
            assert!(sm.is_flat());
            assert_eq!(sm.ncc(), 0.0);

            let s_diff = patch_stats_scalar(&zeros, &maxs);
            assert_eq!(s_diff.sum_abs_diff, (len as u64) * 255);
            assert_eq!(s_diff.sum_ab, 0);
            assert_eq!(s_diff.ncc(), 0.0);
        }
    }

    #[test]
    fn differential_coarse_to_fine_matches_bruteforce_over_seeded_shifts() {
        let width = 180usize;
        let band_h = 260usize;
        let page = make_rgb_page(width, 2000, 0xCAFE_BABE);

        // Simple deterministic xorshift64 PRNG.
        let mut rng: u64 = 0x5EED_1234_ABCD_EF01;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let max_shift = (band_h - MIN_OVERLAP_PX as usize).min((band_h * 85) / 100) as i32;
        for _ in 0..25 {
            let base_y = 400 + (next_u64() as usize % 600);
            let span = (2 * max_shift + 1) as u64;
            let true_dy = (next_u64() % span) as i32 - max_shift;
            let curr_y = (base_y as i32 + true_dy) as usize;

            let a = DownscaledBand::from_rgb24(
                &slice_band_rgb(&page, width, base_y, band_h),
                width as u32,
                band_h as u32,
            )
            .unwrap();
            let b = DownscaledBand::from_rgb24(
                &slice_band_rgb(&page, width, curr_y, band_h),
                width as u32,
                band_h as u32,
            )
            .unwrap();

            let ref_best = match_bands_bruteforce_ref(&a, &b);
            let fast = match_bands(&a, &b).unwrap();

            if true_dy == 0 {
                assert_eq!(fast, MatchOutcome::Static);
            } else {
                match fast {
                    MatchOutcome::Matched { dy, confidence, .. } => {
                        assert_eq!(dy, ref_best.dy, "coarse-to-fine diverged from brute-force for true_dy={true_dy}");
                        assert_eq!(dy, true_dy);
                        assert!((confidence - ref_best.ncc).abs() < 1e-5);
                    }
                    other => panic!("expected Matched for true_dy={true_dy}, got {other:?}"),
                }
            }
        }
    }

    #[test]
    fn from_rgba32_matches_from_rgb24_and_rejects_mismatched_dims() {
        let width = 80u32;
        let height = 80u32;
        let rgb = make_rgb_page(width as usize, height as usize, 42);
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }

        let b_rgb = DownscaledBand::from_rgb24(&rgb, width, height).unwrap();
        let b_rgba = DownscaledBand::from_rgba32(&rgba, width, height).unwrap();
        assert_eq!(b_rgb, b_rgba);

        let smaller = DownscaledBand::from_rgb24(
            &make_rgb_page(80, 64, 42),
            80,
            64,
        )
        .unwrap();
        assert!(matches!(
            match_bands(&b_rgb, &smaller),
            Err(StitchError::ResolutionChangedMidStream { .. })
        ));
    }

    #[test]
    fn rejects_distinct_source_widths_with_same_downscaled_width() {
        // width 100 -> margin 5, roi_w 90, ds_w 22; width 101 -> margin 5, roi_w 91, ds_w 22.
        let b100 =
            DownscaledBand::from_rgb24(&make_rgb_page(100, 80, 1), 100, 80).unwrap();
        let b101 =
            DownscaledBand::from_rgb24(&make_rgb_page(101, 80, 1), 101, 80).unwrap();
        assert_eq!(b100.width(), b101.width());
        assert_eq!(
            match_bands(&b100, &b101),
            Err(StitchError::ResolutionChangedMidStream {
                expected_width: 100,
                expected_height: 80,
                actual_width: 101,
                actual_height: 80,
            })
        );
    }

    #[test]
    fn dark_mode_oled_textured_scrolling_matches_accurately() {
        let width = 180usize;
        let page_h = 1000usize;
        let band_h = 260usize;

        // Dark OLED background (~8..18) with light-gray/white cards and text (~190..240).
        let mut page = vec![10u8; width * page_h * 3];
        for y in 0..page_h {
            let block = (y / 16) as u32;
            let in_line = (y % 16) < 9;
            let line_len = width / 4 + ((block.wrapping_mul(61) as usize) % (width / 2));
            let indent = (block.wrapping_mul(23) as usize) % (width / 4);
            for x in 0..width {
                let idx = (y * width + x) * 3;
                if in_line && x >= indent && x < (indent + line_len).min(width) && ((x + block as usize * 3) % 6 < 4) {
                    let fg = 190u8 + (((x as u32).wrapping_mul(17) ^ block.wrapping_mul(43)) & 0x2f) as u8;
                    page[idx] = fg;
                    page[idx + 1] = fg;
                    page[idx + 2] = fg.saturating_add(10);
                } else {
                    page[idx] = 8;
                    page[idx + 1] = 10;
                    page[idx + 2] = 14;
                }
            }
        }

        let anchor = DownscaledBand::from_rgb24(
            &slice_band_rgb(&page, width, 300, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();

        for &dy in &[53i32, -31] {
            let curr = DownscaledBand::from_rgb24(
                &slice_band_rgb(&page, width, (300i32 + dy) as usize, band_h),
                width as u32,
                band_h as u32,
            )
            .unwrap();
            match match_bands(&anchor, &curr).unwrap() {
                MatchOutcome::Matched {
                    dy: found,
                    confidence,
                    ..
                } => {
                    assert_eq!(found, dy);
                    assert!(confidence > 0.95);
                }
                other => panic!("expected Matched({dy}) on dark OLED page, got {other:?}"),
            }
        }
    }

    #[test]
    fn boundary_heights_narrow_widths_and_invalid_band_inputs() {
        // Invalid dimensions and buffer lengths on DownscaledBand constructors.
        assert_eq!(
            DownscaledBand::from_rgb24(&[], 0, 64),
            Err(StitchError::InvalidDimension {
                width: 0,
                height: 64
            })
        );
        assert_eq!(
            DownscaledBand::from_rgba32(&[], 64, 0),
            Err(StitchError::InvalidDimension {
                width: 64,
                height: 0
            })
        );
        assert_eq!(
            DownscaledBand::from_rgb24(&[0u8; 10], 10, 10),
            Err(StitchError::InvalidBufferLength {
                expected: 300,
                actual: 10,
            })
        );

        // height == MIN_OVERLAP_PX - 1 (31) -> InvalidCropBand.
        let h31 = MIN_OVERLAP_PX - 1;
        let b31 = DownscaledBand::from_rgb24(&make_rgb_page(80, h31 as usize, 5), 80, h31).unwrap();
        assert_eq!(
            match_bands(&b31, &b31),
            Err(StitchError::InvalidCropBand {
                top: 0,
                bottom: h31,
                frame_height: h31,
                min_active_band_px: MIN_OVERLAP_PX,
            })
        );

        // height == MIN_OVERLAP_PX (32) -> max_shift == 0, no panic.
        let h32 = MIN_OVERLAP_PX;
        let b32_a =
            DownscaledBand::from_rgb24(&make_varied_rgb_page(80, h32 as usize, 10), 80, h32)
                .unwrap();
        let b32_b =
            DownscaledBand::from_rgb24(&make_varied_rgb_page(80, h32 as usize, 20), 80, h32)
                .unwrap();
        assert_eq!(match_bands(&b32_a, &b32_a).unwrap(), MatchOutcome::Static);
        assert!(matches!(
            match_bands(&b32_a, &b32_b).unwrap(),
            MatchOutcome::LowConfidenceGap { best_dy: 0, .. }
        ));

        // Narrow widths 1..=3 where ds_w == 1 < PROFILE_BUCKETS (8) work cleanly.
        for w in 1u32..=3 {
            let page = make_varied_rgb_page(w as usize, 200, 0xABCD + u64::from(w));
            let a = DownscaledBand::from_rgb24(&slice_band_rgb(&page, w as usize, 20, 80), w, 80)
                .unwrap();
            let b = DownscaledBand::from_rgb24(&slice_band_rgb(&page, w as usize, 40, 80), w, 80)
                .unwrap();
            assert_eq!(a.width(), 1);
            assert_eq!(match_bands(&a, &a).unwrap(), MatchOutcome::Static);
            let outcome = match_bands(&a, &b).unwrap();
            assert!(matches!(
                outcome,
                MatchOutcome::Matched { dy: 20, .. } | MatchOutcome::LowConfidenceGap { .. }
            ));
        }

        // max_vertical_shift overflow safety on extreme u32::MAX.
        assert_eq!(max_vertical_shift(u32::MAX), i32::MAX);
    }

    /// Renders a textured scenic RGB24 wallpaper (`width x band_h`) with strong 2D gradients
    /// and waves (spatial std ~ 45) to simulate a static chat/app photo background.
    fn make_scenic_wallpaper_rgb(width: usize, band_h: usize) -> Vec<u8> {
        let mut bg = vec![0u8; width * band_h * 3];
        for y in 0..band_h {
            for x in 0..width {
                let idx = (y * width + x) * 3;
                let grad = (y * 140 / band_h.max(1)) as i32;
                let hwave = (((x * 11 + y * 5) % 56) as i32) - 28;
                let vwave = (((x * 3 + y * 9) % 44) as i32) - 22;
                bg[idx] = (55 + grad + hwave).clamp(15, 220) as u8;
                bg[idx + 1] = (65 + grad + vwave).clamp(15, 220) as u8;
                bg[idx + 2] = (85 + grad - hwave / 2).clamp(15, 220) as u8;
            }
        }
        bg
    }

    /// Renders a scrolling frame over a static wallpaper (`~70%` static photo, `~30%` unique
    /// bright/dark foreground cards with distinct widths, positions, and internal text stripes).
    fn render_frame_over_static_wallpaper(
        wallpaper: &[u8],
        width: usize,
        band_h: usize,
        scroll_y: usize,
    ) -> Vec<u8> {
        let mut frame = wallpaper.to_vec();
        // Cards placed every 130px in virtual document space, height 42px, width ~50..70% of row
        // -> ~20-25% total foreground coverage over ~75-80% static photo wallpaper.
        let card_pitch = 130usize;
        let card_h = 42usize;

        for y in 0..band_h {
            let doc_y = scroll_y + y;
            let card_id = (doc_y / card_pitch) as u32;
            let local_y = doc_y % card_pitch;
            if local_y >= card_h {
                continue;
            }
            // Unique horizontal span and polarity per card so different scroll positions never alias.
            let span_w = (width * (38 + ((card_id.wrapping_mul(37) % 24) as usize))) / 100;
            let x0 = (width / 10)
                + ((card_id.wrapping_mul(53) as usize) % width.saturating_sub(span_w + width / 5).max(1));
            let x1 = (x0 + span_w).min(width - width / 12);

            for x in x0..x1 {
                let idx = (y * width + x) * 3;
                let is_text = (local_y % 11) >= 3
                    && (local_y % 11) <= 7
                    && x > x0 + 6
                    && x + 6 < x1
                    && (((x as u32).wrapping_mul(13) ^ card_id.wrapping_mul(71) ^ (local_y as u32 * 29)) & 7) < 4;
                if is_text {
                    let dark = 12u8 + ((card_id * 17) % 24) as u8;
                    frame[idx] = dark;
                    frame[idx + 1] = dark;
                    frame[idx + 2] = dark + 10;
                } else {
                    // Crisp white/off-white card bubble contrasting strongly against the photo wallpaper.
                    let card_v = if card_id.is_multiple_of(3) { 248u8 } else { 238u8 };
                    frame[idx] = card_v;
                    frame[idx + 1] = card_v;
                    frame[idx + 2] = 252;
                }
            }
        }
        frame
    }

    fn build_static_bg_band_from_rgb_frames(
        width: u32,
        band_h: u32,
        rgb_frames: &[Vec<u8>],
    ) -> StaticBgBand {
        let dims = crate::types::FrameDims::new(width, band_h).unwrap();
        let mut layout_opt = None;
        let mut luma_frames = Vec::with_capacity(rgb_frames.len());
        for rgb in rgb_frames {
            let (layout, luma) = crate::chrome::rgb_to_roi_downscaled_luma(rgb, dims).unwrap();
            layout_opt = Some(layout);
            luma_frames.push(luma);
        }
        let refs: Vec<&[u8]> = luma_frames.iter().map(Vec::as_slice).collect();
        let bg_luma = crate::background::StaticBgLuma::from_probe_frames(
            layout_opt.unwrap(),
            band_h,
            &refs,
            rgb_frames.len() - 1,
        )
        .unwrap();
        let crop = crate::types::CropBand::full_frame(band_h).unwrap();
        bg_luma.slice_crop_band(crop).unwrap()
    }

    #[test]
    fn static_photo_bg_large_dy_beats_unmasked_wallpaper_lock() {
        let width = 200usize;
        let band_h = 1400usize;
        let wallpaper = make_scenic_wallpaper_rgb(width, band_h);

        // Probe frames scrolling across the static wallpaper to learn StaticBgBand.
        let probe_frames: Vec<Vec<u8>> = (0..8)
            .map(|i| render_frame_over_static_wallpaper(&wallpaper, width, band_h, i * 180))
            .collect();
        let bg_band = build_static_bg_band_from_rgb_frames(width as u32, band_h as u32, &probe_frames);
        assert!(
            bg_band.is_detected(),
            "70% scenic wallpaper should be detected: {:?}",
            bg_band.summary()
        );

        let anchor_rgb = render_frame_over_static_wallpaper(&wallpaper, width, band_h, 200);
        let anchor_unmasked =
            DownscaledBand::from_rgb24(&anchor_rgb, width as u32, band_h as u32).unwrap();
        let anchor_masked = DownscaledBand::from_rgb24_with_bg(
            &anchor_rgb,
            width as u32,
            band_h as u32,
            Some(&bg_band),
        )
        .unwrap();
        assert!(anchor_masked.has_fg_mask());

        for &true_dy in &[400i32, 1000i32] {
            let curr_rgb = render_frame_over_static_wallpaper(
                &wallpaper,
                width,
                band_h,
                200 + (true_dy as usize),
            );

            // Unmasked dense matcher is fooled by the 70% static photo wallpaper (biases to dy=0 or fails!).
            let curr_unmasked =
                DownscaledBand::from_rgb24(&curr_rgb, width as u32, band_h as u32).unwrap();
            let unmasked_outcome = match_bands(&anchor_unmasked, &curr_unmasked).unwrap();
            assert!(
                !matches!(unmasked_outcome, MatchOutcome::Matched { dy, .. } if dy == true_dy),
                "expected unmasked matcher to be biased by 70% static wallpaper at dy={true_dy}, got {unmasked_outcome:?}"
            );

            // Foreground-masked matcher nails exact dy with high confidence!
            let curr_masked = DownscaledBand::from_rgb24_with_bg(
                &curr_rgb,
                width as u32,
                band_h as u32,
                Some(&bg_band),
            )
            .unwrap();
            match match_bands(&anchor_masked, &curr_masked).unwrap() {
                MatchOutcome::Matched {
                    dy,
                    confidence,
                    runner_up_confidence,
                } => {
                    assert_eq!(dy, true_dy, "masked matcher must find exact dy={true_dy}");
                    assert!(
                        confidence > CONFIDENCE_THRESHOLD,
                        "expected confident masked match (> {CONFIDENCE_THRESHOLD}), got {confidence}"
                    );
                    assert!(runner_up_confidence.is_finite());
                }
                other => panic!("expected masked Matched({true_dy}), got {other:?}"),
            }
        }
    }

    #[test]
    fn differential_masked_matching_matches_bruteforce_and_avoids_dy0_inversion() {
        let width = 160usize;
        let band_h = 260usize;
        let wallpaper = make_scenic_wallpaper_rgb(width, band_h);

        // Probe frames shifted by 45px across 130px card pitch so every wallpaper pixel
        // is exposed in >= 65% of probe frames (true median recovers the exact wallpaper).
        let probe_frames: Vec<Vec<u8>> = (0..10)
            .map(|i| render_frame_over_static_wallpaper(&wallpaper, width, band_h, i * 45))
            .collect();
        let bg_band = build_static_bg_band_from_rgb_frames(width as u32, band_h as u32, &probe_frames);
        assert!(bg_band.is_detected());

        let mut rng: u64 = 0xD1FF_9876_5432_10AB;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let max_shift = max_vertical_shift(band_h as u32);
        for _ in 0..16 {
            let base_y = 300 + (next_u64() as usize % 400);
            // Keep shift within range that leaves at least one foreground card in the overlap.
            let span = (2 * (max_shift / 2) + 1) as u64;
            let true_dy = (next_u64() % span) as i32 - (max_shift / 2);
            let curr_y = (base_y as i32 + true_dy) as usize;

            let a_rgb = render_frame_over_static_wallpaper(&wallpaper, width, band_h, base_y);
            let b_rgb = render_frame_over_static_wallpaper(&wallpaper, width, band_h, curr_y);
            let a = DownscaledBand::from_rgb24_with_bg(&a_rgb, width as u32, band_h as u32, Some(&bg_band))
                .unwrap();
            let b = DownscaledBand::from_rgb24_with_bg(&b_rgb, width as u32, band_h as u32, Some(&bg_band))
                .unwrap();

            let ref_best = match_bands_bruteforce_ref(&a, &b);
            let fast = match_bands(&a, &b).unwrap();

            if true_dy == 0 {
                assert_eq!(fast, MatchOutcome::Static);
            } else {
                match fast {
                    MatchOutcome::Matched { dy, confidence, .. } => {
                        assert_eq!(dy, ref_best.dy, "masked coarse-to-fine diverged from brute force");
                        assert_eq!(dy, true_dy);
                        assert!((confidence - ref_best.ncc).abs() < 1e-5);
                    }
                    other => panic!("expected masked Matched({true_dy}), got {other:?}"),
                }
            }
        }

        // Sparse foreground case: small card near top of frame A (y = 10..40) and a DIFFERENT
        // small card near bottom of frame B (y = 210..240) -> no true match, and shifts with
        // < MIN_MASKED_OVERLAP_PIXELS must score 0.0 (never invert to dy = 0 via unmasked fallback!).
        let mut sparse_a = wallpaper.clone();
        let mut sparse_b = wallpaper.clone();
        for y in 10..40 {
            for x in 40..120 {
                let idx = (y * width + x) * 3;
                sparse_a[idx..idx + 3].copy_from_slice(&[245, 245, 250]);
            }
        }
        for y in 210..240 {
            for x in 40..120 {
                let idx = (y * width + x) * 3;
                sparse_b[idx..idx + 3].copy_from_slice(&[20, 20, 25]);
            }
        }
        let ba_sparse =
            DownscaledBand::from_rgb24_with_bg(&sparse_a, width as u32, band_h as u32, Some(&bg_band))
                .unwrap();
        let bb_sparse =
            DownscaledBand::from_rgb24_with_bg(&sparse_b, width as u32, band_h as u32, Some(&bg_band))
                .unwrap();
        assert!(ba_sparse.fg_pixel_count() >= MIN_MASKED_OVERLAP_PIXELS);
        assert!(bb_sparse.fg_pixel_count() >= MIN_MASKED_OVERLAP_PIXELS);
        match match_bands(&ba_sparse, &bb_sparse).unwrap() {
            MatchOutcome::LowConfidenceGap { confidence, .. } => {
                assert!(confidence.is_finite());
                assert!(confidence < CONFIDENCE_THRESHOLD);
            }
            other => panic!("expected LowConfidenceGap for disjoint sparse cards, got {other:?}"),
        }

        // 100%-background frames:
        // (1) Identical 100%-background frames -> Static (no NaN).
        let pure_bg = DownscaledBand::from_rgb24_with_bg(
            &wallpaper,
            width as u32,
            band_h as u32,
            Some(&bg_band),
        )
        .unwrap();
        assert_eq!(pure_bg.fg_pixel_count(), 0);
        assert_eq!(match_bands(&pure_bg, &pure_bg).unwrap(), MatchOutcome::Static);

        // (2) Foreground frame vs 100%-background frame -> LowConfidenceGap (NOT false dy = 0!).
        match match_bands(&ba_sparse, &pure_bg).unwrap() {
            MatchOutcome::LowConfidenceGap { confidence, .. } => {
                assert!(confidence.is_finite());
                assert!(confidence < CONFIDENCE_THRESHOLD);
            }
            other => panic!("expected LowConfidenceGap for fg->pure_bg, got {other:?}"),
        }

        // Mismatched StaticBgBand dimensions rejected fail-fast.
        assert!(matches!(
            DownscaledBand::from_rgb24_with_bg(&wallpaper[..width * 100 * 3], width as u32, 100, Some(&bg_band)),
            Err(StitchError::ResolutionChangedMidStream { .. })
        ));
    }

    #[test]
    fn match_bands_local_accuracy_clamping_and_masked_parity() {
        let width = 180usize;
        let band_h = 300usize;
        let page = make_rgb_page(width, 1200, 0x7777);

        let a = DownscaledBand::from_rgb24(&slice_band_rgb(&page, width, 300, band_h), width as u32, band_h as u32).unwrap();
        let b = DownscaledBand::from_rgb24(&slice_band_rgb(&page, width, 385, band_h), width as u32, band_h as u32).unwrap();

        // True dy = +85; local refinement centered at 85 with radius 12 (< 16) finds exact +85
        // and reports runner_up_confidence == 0.0 (no shift >= 16 px away from best_dy).
        match match_bands_local(&a, &b, 85, 12).unwrap() {
            MatchOutcome::Matched {
                dy,
                confidence,
                runner_up_confidence,
            } => {
                assert_eq!(dy, 85);
                assert!(confidence > 0.95);
                assert!(runner_up_confidence.is_finite());
                assert_eq!(runner_up_confidence, 0.0);
            }
            other => panic!("expected local Matched(85), got {other:?}"),
        }

        // Local refinement centered off by 7px (center=78, radius=12) also recovers exact +85.
        match match_bands_local(&a, &b, 78, 12).unwrap() {
            MatchOutcome::Matched { dy, confidence, .. } => {
                assert_eq!(dy, 85);
                assert!(confidence > 0.95);
            }
            other => panic!("expected local Matched(85), got {other:?}"),
        }

        // Mismatched dimensions fail fast with ResolutionChangedMidStream.
        let smaller = DownscaledBand::from_rgb24(
            &slice_band_rgb(&page, width, 0, band_h - 20),
            width as u32,
            (band_h - 20) as u32,
        )
        .unwrap();
        assert!(matches!(
            match_bands_local(&a, &smaller, 0, 12),
            Err(StitchError::ResolutionChangedMidStream { .. })
        ));

        // Sub-minimum height (< MIN_OVERLAP_PX) fails fast with InvalidCropBand.
        let h31 = MIN_OVERLAP_PX - 1;
        let tiny = DownscaledBand::from_rgb24(&make_rgb_page(80, h31 as usize, 9), 80, h31).unwrap();
        assert_eq!(
            match_bands_local(&tiny, &tiny, 0, 4),
            Err(StitchError::InvalidCropBand {
                top: 0,
                bottom: h31,
                frame_height: h31,
                min_active_band_px: MIN_OVERLAP_PX,
            })
        );

        // Identical frames with 0 inside local window -> Static.
        assert_eq!(match_bands_local(&a, &a, 4, 6).unwrap(), MatchOutcome::Static);

        // Clamping extreme center_dy beyond ±max_shift and radius = 0 does not panic.
        let extreme_hi = match_bands_local(&a, &b, 10_000, 12).unwrap();
        assert!(matches!(extreme_hi, MatchOutcome::LowConfidenceGap { .. }));
        let extreme_lo = match_bands_local(&a, &b, -10_000, 0).unwrap();
        assert!(matches!(extreme_lo, MatchOutcome::LowConfidenceGap { .. }));

        // Local masked matching over a 70% static photo wallpaper recovers exact dy.
        let wallpaper = make_scenic_wallpaper_rgb(width, band_h);
        let probe: Vec<Vec<u8>> = (0..10)
            .map(|i| render_frame_over_static_wallpaper(&wallpaper, width, band_h, i * 45))
            .collect();
        let bg_band = build_static_bg_band_from_rgb_frames(width as u32, band_h as u32, &probe);
        let ma = DownscaledBand::from_rgb24_with_bg(
            &render_frame_over_static_wallpaper(&wallpaper, width, band_h, 100),
            width as u32,
            band_h as u32,
            Some(&bg_band),
        )
        .unwrap();
        let mb = DownscaledBand::from_rgb24_with_bg(
            &render_frame_over_static_wallpaper(&wallpaper, width, band_h, 210),
            width as u32,
            band_h as u32,
            Some(&bg_band),
        )
        .unwrap();
        match match_bands_local(&ma, &mb, 102, 12).unwrap() {
            MatchOutcome::Matched { dy, confidence, .. } => {
                assert_eq!(dy, 110);
                assert!(confidence > 0.80, "expected high local masked confidence, got {confidence}");
            }
            other => panic!("expected local masked Matched(110), got {other:?}"),
        }
    }

    #[test]
    fn runner_up_confidence_distinguishes_unique_from_periodic_patterns() {
        let width = 160usize;
        let band_h = 280usize;

        // 1. Unique varied page -> runner_up_confidence is low (< 0.45).
        let unique_page = make_varied_rgb_page(width, 900, 0x1357_2468_9ACE_BDF0);
        let ua = DownscaledBand::from_rgb24(
            &slice_band_rgb(&unique_page, width, 100, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        let ub = DownscaledBand::from_rgb24(
            &slice_band_rgb(&unique_page, width, 160, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        match match_bands(&ua, &ub).unwrap() {
            MatchOutcome::Matched {
                dy,
                confidence,
                runner_up_confidence,
            } => {
                assert_eq!(dy, 60);
                assert!(confidence > 0.95);
                assert!(
                    runner_up_confidence < 0.45,
                    "expected low runner_up_confidence on unique content, got {runner_up_confidence}"
                );
            }
            other => panic!("expected Matched(60) on unique page, got {other:?}"),
        }

        // 2. Strictly periodic repeating card list (period = 48 px >= 16 px separation) ->
        // runner_up_confidence is high (> 0.85), surfacing shift ambiguity cleanly!
        let period = 48usize;
        let tile = make_varied_rgb_page(width, period, 0xAAAA_5555_1111_2222);
        let mut periodic_page = Vec::with_capacity(width * 900 * 3);
        for y in 0..900 {
            let ty = y % period;
            periodic_page.extend_from_slice(&tile[ty * width * 3..(ty + 1) * width * 3]);
        }
        let pa = DownscaledBand::from_rgb24(
            &slice_band_rgb(&periodic_page, width, 100, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        // Shift by half a period (24 px) so dy = +24, -24, +72, ... all align identically
        // (avoiding dy = 48 == period which is identical to dy = 0 / Static).
        let pb = DownscaledBand::from_rgb24(
            &slice_band_rgb(&periodic_page, width, 124, band_h),
            width as u32,
            band_h as u32,
        )
        .unwrap();
        match match_bands(&pa, &pb).unwrap() {
            MatchOutcome::Matched {
                confidence,
                runner_up_confidence,
                ..
            } => {
                assert!(confidence > 0.95);
                assert!(
                    runner_up_confidence > 0.85,
                    "expected elevated runner_up_confidence on periodic content, got {runner_up_confidence}"
                );
            }
            other => panic!("expected Matched on periodic page, got {other:?}"),
        }
    }

    #[test]
    fn from_roi_downscaled_luma_with_bg_matches_from_rgb24_with_bg_bit_for_bit() {
        use crate::background::StaticBgLuma;
        use crate::chrome::rgb_to_roi_downscaled_luma;
        use crate::types::{CropBand, FrameDims};

        let width = 402u32;
        let band_h = 200u32;
        let dims = FrameDims::new(width, band_h).unwrap();
        let page = make_varied_rgb_page(width as usize, 500, 0x77AA_3311);
        let band_rgb = slice_band_rgb(&page, width as usize, 40, band_h as usize);
        let (layout, ds_luma) = rgb_to_roi_downscaled_luma(&band_rgb, dims).unwrap();

        // 1. Parity with static_bg = None.
        let via_rgb = DownscaledBand::from_rgb24_with_bg(&band_rgb, width, band_h, None).unwrap();
        let via_luma =
            DownscaledBand::from_roi_downscaled_luma_with_bg(&ds_luma, layout, band_h, None)
                .unwrap();
        assert_eq!(via_luma, via_rgb);

        // 2. Parity with static_bg = Some(detected StaticBgBand).
        let ds_w = layout.ds_width() as usize;
        let bg_luma: Vec<u8> = (0..(ds_w * band_h as usize))
            .map(|i| (((i / ds_w) * 3 + (i % ds_w) * 7) % 200 + 25) as u8)
            .collect();
        let inlier_mask = vec![1u8; bg_luma.len()];
        let static_bg =
            StaticBgLuma::from_raw(layout, band_h, bg_luma, inlier_mask, 4).unwrap();
        let bg_band = static_bg
            .slice_crop_band(CropBand::full_frame(band_h).unwrap())
            .unwrap();
        assert!(bg_band.is_detected());

        let via_rgb_bg =
            DownscaledBand::from_rgb24_with_bg(&band_rgb, width, band_h, Some(&bg_band)).unwrap();
        let via_luma_bg = DownscaledBand::from_roi_downscaled_luma_with_bg(
            &ds_luma,
            layout,
            band_h,
            Some(&bg_band),
        )
        .unwrap();
        assert_eq!(via_luma_bg, via_rgb_bg);
        assert!(via_luma_bg.has_fg_mask());

        // 3. Fail-fast validation: zero height, bad buffer length, mismatched static_bg.
        assert!(matches!(
            DownscaledBand::from_roi_downscaled_luma_with_bg(&[], layout, 0, None),
            Err(StitchError::InvalidDimension { height: 0, .. })
        ));
        assert!(matches!(
            DownscaledBand::from_roi_downscaled_luma_with_bg(
                &ds_luma[..ds_luma.len() - 1],
                layout,
                band_h,
                None
            ),
            Err(StitchError::InvalidBufferLength { .. })
        ));
        let wrong_layout = RoiHorizontalLayout::for_width(320).unwrap();
        let wrong_luma = vec![0u8; wrong_layout.luma_len(band_h).unwrap()];
        assert!(matches!(
            DownscaledBand::from_roi_downscaled_luma_with_bg(
                &wrong_luma,
                wrong_layout,
                band_h,
                Some(&bg_band)
            ),
            Err(StitchError::ResolutionChangedMidStream { .. })
        ));
    }
}
