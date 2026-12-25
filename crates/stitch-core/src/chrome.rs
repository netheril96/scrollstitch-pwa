use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, CropBand, FrameDims, MIN_ACTIVE_BAND_PX,
    StitchError,
};

/// Minimum central-band MAD between consecutive probe frames required to classify
/// a pair as a moving pair (filters out stationary pauses at recording start/end).
const PAIR_MOTION_THRESHOLD: f32 = 2.5;

/// Maximum aggregated per-row pixel MAD for opaque static chrome (status bar, solid nav/tab bars).
const OPAQUE_ROW_MAD_THRESHOLD: f32 = 2.5;

/// Maximum aggregated per-row pixel MAD permitted for a translucent/frosted iOS chrome row
/// whose blurred background tint shifts while foreground text/icons stay pinned.
const FROSTED_MAX_PIXEL_MAD: f32 = 36.0;

/// Minimum mean horizontal-edge energy (`|I(x+1) - I(x)|`) required to identify pinned
/// foreground structure (text/icons) on a translucent/frosted bar.
const FROSTED_MIN_EDGE_ENERGY: f32 = 4.0;

/// Maximum aggregated horizontal-edge diff for a frosted bar row (also bounded to 25% of edge energy).
const FROSTED_MAX_EDGE_MAD: f32 = 3.5;

/// Maximum horizontal-edge diff for blurred frosted padding adjacent to a pinned frosted anchor.
const FROSTED_PADDING_EDGE_MAD: f32 = 2.0;

/// Result of sparse-probe static chrome detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChromeDetection {
    pub crop: CropBand,
    pub moving_pairs: usize,
    pub total_pairs: usize,
}

/// Converts a single sRGB pixel `(r, g, b)` to BT.601 integer luma.
#[inline]
pub(crate) fn rgb_pixel_luma(r: u8, g: u8, b: u8) -> u8 {
    ((77u32 * u32::from(r) + 150u32 * u32::from(g) + 29u32 * u32::from(b) + 128) >> 8) as u8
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

#[derive(Debug, Clone, Copy)]
enum RowKind {
    OpaqueStatic,
    FrostedAnchor,
    FrostedBlurPadding,
    Moving,
}

#[derive(Debug, Clone, Copy)]
struct RowMetrics {
    pixel_mad: f32,
    edge_mad: f32,
    edge_energy: f32,
}

fn horizontal_roi(width: usize) -> (usize, usize) {
    let margin = if width >= 40 { width / 20 } else { 0 };
    (margin, width - margin)
}

fn central_band_mad(a: &[u8], b: &[u8], width: usize, height: usize) -> f32 {
    let (x0, x1) = horizontal_roi(width);
    let y0 = height / 4;
    let y1 = ((height * 3) / 4).max(y0 + 1).min(height);

    let mut sum_diff: u64 = 0;
    let mut count: u64 = 0;
    for y in y0..y1 {
        let row_start = y * width;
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

fn high_percentile(values: &mut [f32]) -> f32 {
    debug_assert!(!values.is_empty());
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() * 4) / 5).min(values.len() - 1);
    values[idx]
}

fn classify_row(m: RowMetrics) -> RowKind {
    if m.pixel_mad <= OPAQUE_ROW_MAD_THRESHOLD {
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

/// Detects static top and bottom UI chrome from a sequence of sparse probe grayscale frames.
///
/// - Filters consecutive pairs to **moving pairs** so stationary pauses never dilute scrolling rows.
/// - Handles both opaque chrome and translucent/frosted iOS nav/tab bars.
/// - Allows `top == 0` and/or `bottom == height` (0-px chrome) and guarantees
///   `bottom - top >= MIN_ACTIVE_BAND_PX`.
pub fn detect_chrome(dims: FrameDims, frames: &[&[u8]]) -> Result<ChromeDetection, StitchError> {
    let width = dims.width() as usize;
    let height = dims.height() as usize;

    if dims.height() < MIN_ACTIVE_BAND_PX {
        return Err(StitchError::InvalidCropBand {
            top: 0,
            bottom: dims.height(),
            frame_height: dims.height(),
            min_active_band_px: MIN_ACTIVE_BAND_PX,
        });
    }

    if frames.len() < 2 {
        return Err(StitchError::InsufficientFramesInTrimRange {
            frame_count: frames.len() as u32,
        });
    }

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

    let total_pairs = frames.len() - 1;
    let mut moving_pair_indices = Vec::with_capacity(total_pairs);
    for i in 0..total_pairs {
        if central_band_mad(frames[i], frames[i + 1], width, height) >= PAIR_MOTION_THRESHOLD {
            moving_pair_indices.push(i);
        }
    }

    let moving_pairs = moving_pair_indices.len();
    if moving_pairs == 0 {
        return Ok(ChromeDetection {
            crop: CropBand::full_frame(dims.height())?,
            moving_pairs: 0,
            total_pairs,
        });
    }

    let (x0, x1) = horizontal_roi(width);
    let roi_w = x1 - x0;
    let edge_w = roi_w.saturating_sub(1);

    let mut pair_pix_mads = Vec::with_capacity(moving_pairs);
    let mut pair_edge_mads = Vec::with_capacity(moving_pairs);
    let mut row_kinds = Vec::with_capacity(height);

    for y in 0..height {
        pair_pix_mads.clear();
        pair_edge_mads.clear();
        let mut edge_energy_acc: f64 = 0.0;
        let row_start = y * width;

        for &pair_idx in &moving_pair_indices {
            let ra = &frames[pair_idx][row_start + x0..row_start + x1];
            let rb = &frames[pair_idx + 1][row_start + x0..row_start + x1];

            let mut pix_diff_sum: u64 = 0;
            for (&pa, &pb) in ra.iter().zip(rb.iter()) {
                pix_diff_sum += u64::from(pa.abs_diff(pb));
            }
            pair_pix_mads.push((pix_diff_sum as f64 / roi_w as f64) as f32);

            if edge_w > 0 {
                let mut edge_diff_sum: u64 = 0;
                let mut edge_energy_sum: u64 = 0;
                for x in 0..edge_w {
                    let ga = i32::from(ra[x + 1]) - i32::from(ra[x]);
                    let gb = i32::from(rb[x + 1]) - i32::from(rb[x]);
                    edge_diff_sum += u64::from(ga.abs_diff(gb));
                    edge_energy_sum += u64::from(ga.unsigned_abs()) + u64::from(gb.unsigned_abs());
                }
                pair_edge_mads.push((edge_diff_sum as f64 / edge_w as f64) as f32);
                edge_energy_acc += edge_energy_sum as f64 / (2.0 * edge_w as f64);
            } else {
                pair_edge_mads.push(0.0);
            }
        }

        let metrics = RowMetrics {
            pixel_mad: high_percentile(&mut pair_pix_mads),
            edge_mad: high_percentile(&mut pair_edge_mads),
            edge_energy: (edge_energy_acc / moving_pairs as f64) as f32,
        };
        row_kinds.push(classify_row(metrics));
    }

    let max_one_side = height - (MIN_ACTIVE_BAND_PX as usize);
    let raw_top = scan_chrome_extent(row_kinds.iter().copied(), max_one_side) as u32;
    let raw_bottom_chrome =
        scan_chrome_extent(row_kinds.iter().rev().copied(), max_one_side) as u32;
    let raw_bottom = dims.height().saturating_sub(raw_bottom_chrome);

    let (top, bottom) = if raw_bottom <= raw_top || (raw_bottom - raw_top) < MIN_ACTIVE_BAND_PX {
        let total_chrome = raw_top.saturating_add(raw_bottom_chrome);
        let max_total_chrome = dims.height() - MIN_ACTIVE_BAND_PX;
        let clamped_top = if total_chrome == 0 {
            0
        } else {
            ((u64::from(raw_top) * u64::from(max_total_chrome)) / u64::from(total_chrome)) as u32
        };
        (clamped_top, clamped_top + MIN_ACTIVE_BAND_PX)
    } else {
        (raw_top, raw_bottom)
    };

    let crop = CropBand::new(top, bottom, dims.height())?;
    Ok(ChromeDetection {
        crop,
        moving_pairs,
        total_pairs,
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
    }
}
