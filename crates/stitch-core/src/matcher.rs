use crate::chrome::rgb_pixel_luma;
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, MIN_OVERLAP_PX, MatchOutcome, StitchError,
};

/// Minimum normalized cross-correlation required for a confident vertical scroll match.
pub const CONFIDENCE_THRESHOLD: f32 = 0.65;

/// Frame-to-frame MAD below which `dy == 0` is classified as stationary.
pub const STATIC_MAD_EPS: f32 = 1.5;

/// Minimum pixel variance (`sigma^2`) required before computing NCC; prevents `0 / 0 = NaN`
/// on uniform/flat white or dark-mode OLED regions.
pub const VAR_EPS: f64 = 4.0;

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

/// Compact downscaled grayscale active-band representation held as the stitcher's anchor.
///
/// Excludes the left/right 5% horizontal margin (when `width >= 40`) to ignore the iOS
/// scrollbar, downscales horizontally by `4×`, preserves full vertical resolution for exact
/// 1-pixel `dy` alignment, and precomputes an 8-bucket per-row profile for fast coarse search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownscaledBand {
    source_width: u32,
    width: u32,
    height: u32,
    luma: Vec<u8>,
    row_profile: Vec<[u8; PROFILE_BUCKETS]>,
}

impl DownscaledBand {
    /// Builds a [`DownscaledBand`] from a packed RGB24 active-band buffer (`width * height * 3`).
    pub fn from_rgb24(rgb: &[u8], width: u32, height: u32) -> Result<Self, StitchError> {
        Self::from_interleaved(rgb, width, height, BYTES_PER_RGB_PIXEL as usize)
    }

    /// Builds a [`DownscaledBand`] from a packed RGBA32 active-band buffer (`width * height * 4`).
    pub fn from_rgba32(rgba: &[u8], width: u32, height: u32) -> Result<Self, StitchError> {
        Self::from_interleaved(rgba, width, height, BYTES_PER_RGBA_PIXEL as usize)
    }

    fn from_interleaved(
        bytes: &[u8],
        width: u32,
        height: u32,
        channels: usize,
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

        let src_w = width as usize;
        let h = height as usize;
        let margin = if src_w >= 40 { src_w / 20 } else { 0 };
        let roi_start = margin;
        let roi_w = src_w - 2 * margin;
        let ds_w = (roi_w / 4).max(1);

        let mut luma = vec![0u8; ds_w * h];
        let mut row_profile = vec![[0u8; PROFILE_BUCKETS]; h];

        let row_stride = src_w * channels;
        for y in 0..h {
            let src_row = &bytes[y * row_stride..(y + 1) * row_stride];
            let dst_row = &mut luma[y * ds_w..(y + 1) * ds_w];

            for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                let x_begin = roi_start + dx * 4;
                let x_end = if dx + 1 == ds_w {
                    roi_start + roi_w
                } else {
                    (x_begin + 4).min(roi_start + roi_w)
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

            let prof = &mut row_profile[y];
            for (b_idx, slot) in prof.iter_mut().enumerate() {
                let bx0 = (b_idx * ds_w) / PROFILE_BUCKETS;
                let bx1 = (((b_idx + 1) * ds_w) / PROFILE_BUCKETS).max(bx0 + 1).min(ds_w);
                let mut b_acc: u32 = 0;
                for &v in &dst_row[bx0..bx1] {
                    b_acc += u32::from(v);
                }
                let cnt = (bx1 - bx0) as u32;
                *slot = ((b_acc + cnt / 2) / cnt) as u8;
            }
        }

        Ok(Self {
            source_width: width,
            width: ds_w as u32,
            height,
            luma,
            row_profile,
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
}

#[derive(Debug, Clone, Copy)]
struct ShiftScore {
    dy: i32,
    ncc: f32,
    mad: f32,
}

fn eval_shift_stats(anchor: &DownscaledBand, curr: &DownscaledBand, dy: i32) -> PatchStats {
    let w = anchor.width as usize;
    let h = anchor.height as usize;
    let abs_dy = dy.unsigned_abs() as usize;
    debug_assert!(abs_dy < h);

    let overlap_rows = h - abs_dy;
    let overlap_bytes = overlap_rows * w;

    let (a_slice, b_slice) = if dy >= 0 {
        let a_start = abs_dy * w;
        (&anchor.luma[a_start..a_start + overlap_bytes], &curr.luma[..overlap_bytes])
    } else {
        let b_start = abs_dy * w;
        (&anchor.luma[..overlap_bytes], &curr.luma[b_start..b_start + overlap_bytes])
    };

    patch_stats(a_slice, b_slice)
}

fn eval_shift(anchor: &DownscaledBand, curr: &DownscaledBand, dy: i32) -> ShiftScore {
    let stats = eval_shift_stats(anchor, curr, dy);
    ShiftScore {
        dy,
        ncc: stats.ccc(),
        mad: stats.mad(),
    }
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

    let h = anchor.height;
    let max_shift = max_vertical_shift(h);

    // Fast path for stationary frames and identical flat frames.
    let stats0 = eval_shift_stats(anchor, curr, 0);
    let mad0 = stats0.mad();
    let ncc0 = stats0.ccc();
    if mad0 < STATIC_MAD_EPS && (stats0.is_flat() || ncc0 >= 0.995) {
        return Ok(MatchOutcome::Static);
    }

    // Coarse 1D 8-bucket profile scan over [-max_shift, +max_shift].
    let shift_step = if max_shift > 128 { 2i32 } else { 1i32 };
    let row_step = if h > 400 { 2usize } else { 1usize };

    let mut coarse_scores: Vec<(i32, f32)> =
        Vec::with_capacity(((2 * max_shift) / shift_step + 2) as usize);
    let mut dy = -max_shift;
    while dy <= max_shift {
        coarse_scores.push((dy, coarse_profile_mad(anchor, curr, dy, row_step)));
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

    // Fine 2D NCC evaluation of coarse candidates.
    let mut fine_scores: Vec<ShiftScore> = Vec::with_capacity(candidates.len() + 24);
    fine_scores.push(ShiftScore {
        dy: 0,
        ncc: ncc0,
        mad: mad0,
    });
    for &cand_dy in candidates.iter().skip(1) {
        fine_scores.push(eval_shift(anchor, curr, cand_dy));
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
            fine_scores.push(eval_shift(anchor, curr, cand_dy));
        }
    }

    let best = select_best_shift(&fine_scores);

    if best.dy == 0 && best.mad < STATIC_MAD_EPS {
        Ok(MatchOutcome::Static)
    } else if best.ncc >= CONFIDENCE_THRESHOLD {
        Ok(MatchOutcome::Matched {
            dy: best.dy,
            confidence: best.ncc,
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
        let scores: Vec<ShiftScore> = (-max_shift..=max_shift)
            .map(|dy| eval_shift(anchor, curr, dy))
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
            MatchOutcome::Matched { dy, confidence } => {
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
                    MatchOutcome::Matched { dy, confidence } => {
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
}
