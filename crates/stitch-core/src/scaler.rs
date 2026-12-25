use std::num::NonZeroU32;

use crate::store::{ByteStore, RgbStripStore};
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, MAX_FRAME_PIXELS, ScalePreset, StitchError,
};

/// Maximum number of full-width RGB24 source rows buffered at once by [`StreamingScaler`].
const SCALER_WINDOW_ROWS: u32 = 64;

/// Maximum byte budget (16 MiB) for a sliding source-row window so ultra-wide strips
/// never allocate excessive RAM or overflow 32-bit `wasm32` address space.
const MAX_WINDOW_BYTES: usize = 16 * 1024 * 1024;

fn checked_rgb_stride(width: u32, height: u32) -> Result<usize, StitchError> {
    let stride_u64 = u64::from(width) * BYTES_PER_RGB_PIXEL;
    let stride = usize::try_from(stride_u64).map_err(|_| StitchError::FrameDimensionsUnsupported {
        width,
        height,
        max_pixels: MAX_FRAME_PIXELS,
    })?;
    if stride == 0 || stride > isize::MAX as usize {
        return Err(StitchError::FrameDimensionsUnsupported {
            width,
            height,
            max_pixels: MAX_FRAME_PIXELS,
        });
    }
    Ok(stride)
}

fn bounded_window_layout(
    src_width: u32,
    src_height: u32,
    src_stride: usize,
    max_needed_rows: u32,
    min_required_rows: u32,
) -> Result<(u32, usize), StitchError> {
    let min_rows = (min_required_rows.min(max_needed_rows)).max(1) as usize;
    let max_by_bytes = (MAX_WINDOW_BYTES / src_stride).max(min_rows);
    let win_rows = (max_needed_rows as usize)
        .min(SCALER_WINDOW_ROWS as usize)
        .min(max_by_bytes)
        .max(min_rows)
        .min(max_needed_rows as usize);

    let win_bytes = src_stride
        .checked_mul(win_rows)
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or(StitchError::FrameDimensionsUnsupported {
            width: src_width,
            height: src_height,
            max_pixels: MAX_FRAME_PIXELS,
        })?;
    let win_rows_u32 =
        u32::try_from(win_rows).map_err(|_| StitchError::FrameDimensionsUnsupported {
            width: src_width,
            height: src_height,
            max_pixels: MAX_FRAME_PIXELS,
        })?;
    Ok((win_rows_u32, win_bytes))
}

/// Rendered RGBA32 preview tile ready for zero-copy transfer to an off-screen/on-screen `<canvas>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreviewTile {
    pub width: u32,
    pub height: u32,
    pub start_row: u32,
    pub source_rows: u32,
    pub rgba: Vec<u8>,
}

/// Sliding-window streaming downscaler reading packed RGB24 rows from a finalized
/// [`RgbStripStore`] in bounded chunks (never loading the full image into RAM).
#[derive(Debug)]
pub struct StreamingScaler {
    src_width: u32,
    src_height: u32,
    src_stride: usize,
    out_width: NonZeroU32,
    out_height: NonZeroU32,
    preset: ScalePreset,
    next_out_y: u32,
    max_window_rows: u32,
    window_start: u32,
    window_rows: u32,
    window_buf: Vec<u8>,
}

impl StreamingScaler {
    /// Creates a new [`StreamingScaler`] for a finalized strip store and scale preset.
    pub fn new<S: ByteStore>(
        strip_store: &RgbStripStore<S>,
        preset: ScalePreset,
    ) -> Result<Self, StitchError> {
        if !strip_store.is_finalized() {
            return Err(StitchError::CorruptStripStore(
                "cannot scale an unfinalized strip store".to_owned(),
            ));
        }

        let src_width = strip_store.width();
        let src_height = strip_store.height();
        let (out_width, out_height) = preset.output_dims(src_width, src_height)?;

        let src_stride = checked_rgb_stride(src_width, src_height)?;
        let min_req_rows = match preset {
            ScalePreset::Full => 1,
            ScalePreset::Half | ScalePreset::ThreeQuarters => 2,
            ScalePreset::Quarter => 4,
        };
        let (max_window_rows, win_bytes) =
            bounded_window_layout(src_width, src_height, src_stride, src_height, min_req_rows)?;

        Ok(Self {
            src_width,
            src_height,
            src_stride,
            out_width,
            out_height,
            preset,
            next_out_y: 0,
            max_window_rows,
            window_start: 0,
            window_rows: 0,
            window_buf: vec![0u8; win_bytes],
        })
    }

    pub const fn src_width(&self) -> u32 {
        self.src_width
    }

    pub const fn src_height(&self) -> u32 {
        self.src_height
    }

    pub const fn out_width(&self) -> u32 {
        self.out_width.get()
    }

    pub const fn out_height(&self) -> u32 {
        self.out_height.get()
    }

    pub const fn out_width_nz(&self) -> NonZeroU32 {
        self.out_width
    }

    pub const fn out_height_nz(&self) -> NonZeroU32 {
        self.out_height
    }

    pub const fn preset(&self) -> ScalePreset {
        self.preset
    }

    pub const fn out_row_bytes(&self) -> u64 {
        (self.out_width.get() as u64) * BYTES_PER_RGB_PIXEL
    }

    pub const fn rows_emitted(&self) -> u32 {
        self.next_out_y
    }

    /// Reads and scales the next sequential output row into `out_row`.
    ///
    /// Returns `Ok(true)` if a row was produced, or `Ok(false)` once all `out_height` rows
    /// have been emitted.
    pub fn next_row<S: ByteStore>(
        &mut self,
        strip_store: &mut RgbStripStore<S>,
        out_row: &mut [u8],
    ) -> Result<bool, StitchError> {
        if self.next_out_y >= self.out_height.get() {
            return Ok(false);
        }
        let y = self.next_out_y;
        self.read_scaled_row(strip_store, y, out_row)?;
        self.next_out_y += 1;
        Ok(true)
    }

    /// Reads and scales a specific output row `out_y` into `out_row` (`out_width * 3` bytes).
    pub fn read_scaled_row<S: ByteStore>(
        &mut self,
        strip_store: &mut RgbStripStore<S>,
        out_y: u32,
        out_row: &mut [u8],
    ) -> Result<(), StitchError> {
        if out_y >= self.out_height.get() {
            return Err(StitchError::InvalidRowRange {
                start_row: out_y,
                row_count: 1,
                total_height: self.out_height.get(),
            });
        }

        let expected = self.out_row_bytes();
        let actual = out_row.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }

        let (sy_start, sy_end) = source_span_for_preset(self.preset, out_y, self.src_height);
        self.ensure_window(strip_store, sy_start, sy_end)?;

        let src_row_bytes = self.src_stride;
        let rel_start = (sy_start - self.window_start) as usize;

        match self.preset {
            ScalePreset::Full => {
                let row_slice =
                    &self.window_buf[rel_start * src_row_bytes..(rel_start + 1) * src_row_bytes];
                out_row.copy_from_slice(row_slice);
            }
            ScalePreset::Half => {
                let row_count = (sy_end - sy_start) as usize;
                let src_rows = &self.window_buf
                    [rel_start * src_row_bytes..(rel_start + row_count) * src_row_bytes];
                scale_box_row(src_rows, self.src_width as usize, row_count, 2, out_row);
            }
            ScalePreset::Quarter => {
                let row_count = (sy_end - sy_start) as usize;
                let src_rows = &self.window_buf
                    [rel_start * src_row_bytes..(rel_start + row_count) * src_row_bytes];
                scale_box_row(src_rows, self.src_width as usize, row_count, 4, out_row);
            }
            ScalePreset::ThreeQuarters => {
                let (y_taps, y_tap_count) = three_quarters_taps(out_y, self.src_height);
                scale_three_quarters_row(
                    &self.window_buf,
                    self.window_start,
                    self.src_width as usize,
                    &y_taps[..y_tap_count],
                    out_row,
                );
            }
        }

        Ok(())
    }

    fn ensure_window<S: ByteStore>(
        &mut self,
        strip_store: &mut RgbStripStore<S>,
        need_start: u32,
        need_end: u32,
    ) -> Result<(), StitchError> {
        let win_end = self.window_start.saturating_add(self.window_rows);
        if self.window_rows > 0 && need_start >= self.window_start && need_end <= win_end {
            return Ok(());
        }

        let read_rows = (self.src_height - need_start).min(self.max_window_rows);
        debug_assert!(read_rows >= need_end - need_start);
        let byte_len = (read_rows as usize) * self.src_stride;

        strip_store.read_rows(need_start, read_rows, &mut self.window_buf[..byte_len])?;
        self.window_start = need_start;
        self.window_rows = read_rows;
        Ok(())
    }
}

/// Returns the inclusive-exclusive source row range `[sy_start, sy_end)` required for `out_y`.
fn source_span_for_preset(preset: ScalePreset, out_y: u32, src_height: u32) -> (u32, u32) {
    match preset {
        ScalePreset::Full => (out_y, out_y + 1),
        ScalePreset::Half => {
            let s0 = out_y.saturating_mul(2).min(src_height - 1);
            let s1 = s0.saturating_add(2).min(src_height);
            (s0, s1)
        }
        ScalePreset::Quarter => {
            let s0 = out_y.saturating_mul(4).min(src_height - 1);
            let s1 = s0.saturating_add(4).min(src_height);
            (s0, s1)
        }
        ScalePreset::ThreeQuarters => {
            let (taps, count) = three_quarters_taps(out_y, src_height);
            let s0 = taps[0].0;
            let s1 = taps[count - 1].0 + 1;
            (s0, s1)
        }
    }
}

/// Returns the `(source_index, weight)` taps for exact rational `3/4` area averaging:
/// `[3, 1]/4`, `[2, 2]/4`, `[1, 3]/4`, dropping any out-of-bounds tap when `src_dim == 1`
/// so callers renormalize by the actual sum of weights without edge darkening.
#[inline]
fn three_quarters_taps(out_idx: u32, src_dim: u32) -> ([(u32, u32); 2], usize) {
    let group = out_idx / 3;
    let phase = out_idx % 3;
    let base = group.saturating_mul(4);

    let (i0, w0, i1, w1) = match phase {
        0 => (base, 3u32, base + 1, 1u32),
        1 => (base + 1, 2u32, base + 2, 2u32),
        _ => (base + 2, 1u32, base + 3, 3u32),
    };

    if i1 < src_dim {
        ([(i0, w0), (i1, w1)], 2)
    } else {
        ([(i0.min(src_dim - 1), w0), (0, 0)], 1)
    }
}

fn scale_box_row(
    src_rows: &[u8],
    src_width: usize,
    row_count: usize,
    factor: usize,
    out_row: &mut [u8],
) {
    let src_stride = src_width * 3;
    let out_w = out_row.len() / 3;

    for (ox, out_px) in out_row.as_chunks_mut::<3>().0.iter_mut().enumerate().take(out_w) {
        let sx0 = (ox * factor).min(src_width - 1);
        let sx1 = (sx0 + factor).min(src_width);
        let count_x = sx1 - sx0;
        let denom = (row_count * count_x) as u32;
        let half = denom / 2;

        let mut r_sum: u32 = 0;
        let mut g_sum: u32 = 0;
        let mut b_sum: u32 = 0;

        for ry in 0..row_count {
            let row_base = ry * src_stride;
            for sx in sx0..sx1 {
                let idx = row_base + sx * 3;
                r_sum += u32::from(src_rows[idx]);
                g_sum += u32::from(src_rows[idx + 1]);
                b_sum += u32::from(src_rows[idx + 2]);
            }
        }

        out_px[0] = ((r_sum + half) / denom) as u8;
        out_px[1] = ((g_sum + half) / denom) as u8;
        out_px[2] = ((b_sum + half) / denom) as u8;
    }
}

fn scale_three_quarters_row(
    window_buf: &[u8],
    window_start: u32,
    src_width: usize,
    y_taps: &[(u32, u32)],
    out_row: &mut [u8],
) {
    let src_stride = src_width * 3;
    let src_w_u32 = src_width as u32;

    for (ox, out_px) in out_row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        let (x_taps, x_count) = three_quarters_taps(ox as u32, src_w_u32);
        let mut r_sum: u32 = 0;
        let mut g_sum: u32 = 0;
        let mut b_sum: u32 = 0;
        let mut w_sum: u32 = 0;

        for &(sy, wy) in y_taps {
            let row_base = ((sy - window_start) as usize) * src_stride;
            for &(sx, wx) in &x_taps[..x_count] {
                let w = wy * wx;
                let idx = row_base + (sx as usize) * 3;
                r_sum += u32::from(window_buf[idx]) * w;
                g_sum += u32::from(window_buf[idx + 1]) * w;
                b_sum += u32::from(window_buf[idx + 2]) * w;
                w_sum += w;
            }
        }

        let half = w_sum / 2;
        out_px[0] = ((r_sum + half) / w_sum) as u8;
        out_px[1] = ((g_sum + half) / w_sum) as u8;
        out_px[2] = ((b_sum + half) / w_sum) as u8;
    }
}

/// Renders a single virtualized preview tile covering `[start_row .. start_row + row_count)`
/// from a finalized [`RgbStripStore`], scaled proportionally to `target_width` as packed RGBA32
/// (`alpha = 255`). Reads source rows in small bounded chunks.
pub fn render_preview_tile_rgba<S: ByteStore>(
    strip_store: &mut RgbStripStore<S>,
    start_row: u32,
    row_count: u32,
    target_width: NonZeroU32,
) -> Result<PreviewTile, StitchError> {
    if !strip_store.is_finalized() {
        return Err(StitchError::CorruptStripStore(
            "cannot render preview tile from an unfinalized strip store".to_owned(),
        ));
    }

    let total_height = strip_store.height();
    let Some(end_row) = start_row.checked_add(row_count) else {
        return Err(StitchError::InvalidRowRange {
            start_row,
            row_count,
            total_height,
        });
    };
    if row_count == 0 || end_row > total_height {
        return Err(StitchError::InvalidRowRange {
            start_row,
            row_count,
            total_height,
        });
    }

    let src_w = strip_store.width();
    let out_w = target_width.get();
    let out_h_u64 = ((u64::from(row_count) * u64::from(out_w)) / u64::from(src_w)).max(1);
    let out_h = u32::try_from(out_h_u64).map_err(|_| StitchError::FrameDimensionsUnsupported {
        width: out_w,
        height: u32::MAX,
        max_pixels: MAX_FRAME_PIXELS,
    })?;

    let tile_pixels = u64::from(out_w) * u64::from(out_h);
    if tile_pixels > MAX_FRAME_PIXELS {
        return Err(StitchError::FrameDimensionsUnsupported {
            width: out_w,
            height: out_h,
            max_pixels: MAX_FRAME_PIXELS,
        });
    }

    let rgba_len = usize::try_from(tile_pixels * BYTES_PER_RGBA_PIXEL)
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(StitchError::FrameDimensionsUnsupported {
            width: out_w,
            height: out_h,
            max_pixels: MAX_FRAME_PIXELS,
        })?;
    let mut rgba = vec![0u8; rgba_len];

    let src_stride = checked_rgb_stride(src_w, total_height)?;
    let (max_chunk, chunk_bytes) =
        bounded_window_layout(src_w, total_height, src_stride, row_count, 1)?;
    let mut chunk_buf = vec![0u8; chunk_bytes];
    let mut loaded_start = 0u32;
    let mut loaded_rows = 0u32;

    // Precompute horizontal source intervals [sx0..sx1) for each output column.
    let mut x_spans = Vec::with_capacity(out_w as usize);
    for ox in 0..out_w {
        let sx0 = ((u64::from(ox) * u64::from(src_w)) / u64::from(out_w)) as usize;
        let sx1_raw = ((u64::from(ox + 1) * u64::from(src_w)).div_ceil(u64::from(out_w))) as usize;
        let sx1 = sx1_raw.max(sx0 + 1).min(src_w as usize);
        x_spans.push((sx0, sx1));
    }

    // Hoist per-row channel accumulators outside the output-row loop to avoid per-row heap churn.
    let mut row_r = vec![0u64; out_w as usize];
    let mut row_g = vec![0u64; out_w as usize];
    let mut row_b = vec![0u64; out_w as usize];

    for oy in 0..out_h {
        let rel_sy0 = ((u64::from(oy) * u64::from(row_count)) / u64::from(out_h)) as u32;
        let rel_sy1_raw =
            ((u64::from(oy + 1) * u64::from(row_count)).div_ceil(u64::from(out_h))) as u32;
        let rel_sy1 = rel_sy1_raw.max(rel_sy0 + 1).min(row_count);
        let abs_sy0 = start_row + rel_sy0;
        let abs_sy1 = start_row + rel_sy1;
        let span_y = abs_sy1 - abs_sy0;

        row_r.fill(0);
        row_g.fill(0);
        row_b.fill(0);

        let mut cur_y = abs_sy0;
        while cur_y < abs_sy1 {
            let loaded_end = loaded_start.saturating_add(loaded_rows);
            if loaded_rows == 0 || cur_y < loaded_start || cur_y >= loaded_end {
                let remaining = end_row - cur_y;
                let to_read = remaining.min(max_chunk);
                let byte_len = (to_read as usize) * src_stride;
                strip_store.read_rows(cur_y, to_read, &mut chunk_buf[..byte_len])?;
                loaded_start = cur_y;
                loaded_rows = to_read;
            }

            let seg_end = abs_sy1.min(loaded_start + loaded_rows);
            for sy in cur_y..seg_end {
                let row_base = ((sy - loaded_start) as usize) * src_stride;
                for (ox, &(sx0, sx1)) in x_spans.iter().enumerate() {
                    let mut r = 0u64;
                    let mut g = 0u64;
                    let mut b = 0u64;
                    for sx in sx0..sx1 {
                        let idx = row_base + sx * 3;
                        r += u64::from(chunk_buf[idx]);
                        g += u64::from(chunk_buf[idx + 1]);
                        b += u64::from(chunk_buf[idx + 2]);
                    }
                    row_r[ox] += r;
                    row_g[ox] += g;
                    row_b[ox] += b;
                }
            }
            cur_y = seg_end;
        }

        let dst_row_base = (oy as usize) * (out_w as usize) * 4;
        for (ox, &(sx0, sx1)) in x_spans.iter().enumerate() {
            let denom = u64::from(span_y) * ((sx1 - sx0) as u64);
            let half = denom / 2;
            let dst = dst_row_base + ox * 4;
            rgba[dst] = ((row_r[ox] + half) / denom) as u8;
            rgba[dst + 1] = ((row_g[ox] + half) / denom) as u8;
            rgba[dst + 2] = ((row_b[ox] + half) / denom) as u8;
            rgba[dst + 3] = 255;
        }
    }

    Ok(PreviewTile {
        width: out_w,
        height: out_h,
        start_row,
        source_rows: row_count,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::MemStore;
    use crate::types::StripLimits;

    fn make_finalized_strip(width: u32, height: u32, pixels: &[u8]) -> RgbStripStore<MemStore> {
        let mut store = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        store.append_rows(pixels).unwrap();
        assert_eq!(store.height(), height);
        store.finalize().unwrap();
        store
    }

    fn reference_downscale_full_image(
        src: &[u8],
        src_w: u32,
        src_h: u32,
        preset: ScalePreset,
    ) -> (u32, u32, Vec<u8>) {
        let (out_w_nz, out_h_nz) = preset.output_dims(src_w, src_h).unwrap();
        let out_w = out_w_nz.get();
        let out_h = out_h_nz.get();
        let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 3];

        for oy in 0..out_h {
            for ox in 0..out_w {
                let dst = ((oy as usize) * (out_w as usize) + (ox as usize)) * 3;
                match preset {
                    ScalePreset::Full => {
                        let s = ((oy as usize) * (src_w as usize) + (ox as usize)) * 3;
                        out[dst..dst + 3].copy_from_slice(&src[s..s + 3]);
                    }
                    ScalePreset::Half | ScalePreset::Quarter => {
                        let f = if preset == ScalePreset::Half { 2u32 } else { 4u32 };
                        let y0 = (oy * f).min(src_h - 1);
                        let y1 = (y0 + f).min(src_h);
                        let x0 = (ox * f).min(src_w - 1);
                        let x1 = (x0 + f).min(src_w);
                        let denom = (y1 - y0) * (x1 - x0);
                        let (mut r, mut g, mut b) = (0u32, 0u32, 0u32);
                        for sy in y0..y1 {
                            for sx in x0..x1 {
                                let s = ((sy as usize) * (src_w as usize) + (sx as usize)) * 3;
                                r += u32::from(src[s]);
                                g += u32::from(src[s + 1]);
                                b += u32::from(src[s + 2]);
                            }
                        }
                        out[dst] = ((r + denom / 2) / denom) as u8;
                        out[dst + 1] = ((g + denom / 2) / denom) as u8;
                        out[dst + 2] = ((b + denom / 2) / denom) as u8;
                    }
                    ScalePreset::ThreeQuarters => {
                        let (yt, yc) = three_quarters_taps(oy, src_h);
                        let (xt, xc) = three_quarters_taps(ox, src_w);
                        let (mut r, mut g, mut b, mut wsum) = (0u32, 0u32, 0u32, 0u32);
                        for &(sy, wy) in &yt[..yc] {
                            for &(sx, wx) in &xt[..xc] {
                                let w = wy * wx;
                                let s = ((sy as usize) * (src_w as usize) + (sx as usize)) * 3;
                                r += u32::from(src[s]) * w;
                                g += u32::from(src[s + 1]) * w;
                                b += u32::from(src[s + 2]) * w;
                                wsum += w;
                            }
                        }
                        out[dst] = ((r + wsum / 2) / wsum) as u8;
                        out[dst + 1] = ((g + wsum / 2) / wsum) as u8;
                        out[dst + 2] = ((b + wsum / 2) / wsum) as u8;
                    }
                }
            }
        }
        (out_w, out_h, out)
    }

    #[test]
    fn edge_dimensions_1_3_5_7_preserve_uniform_color_across_all_presets() {
        let color = [173u8, 42, 219];
        let presets = [
            ScalePreset::Full,
            ScalePreset::ThreeQuarters,
            ScalePreset::Half,
            ScalePreset::Quarter,
        ];

        for &w in &[1u32, 3, 5, 7] {
            for &h in &[1u32, 3, 5, 7] {
                let mut src = Vec::with_capacity((w * h * 3) as usize);
                for _ in 0..(w * h) {
                    src.extend_from_slice(&color);
                }

                for &preset in &presets {
                    let mut strip = make_finalized_strip(w, h, &src);
                    let mut scaler = StreamingScaler::new(&strip, preset).unwrap();
                    let (exp_w, exp_h) = preset.output_dims(w, h).unwrap();
                    assert_eq!(scaler.out_width(), exp_w.get());
                    assert_eq!(scaler.out_height(), exp_h.get());

                    let mut row = vec![0u8; (exp_w.get() * 3) as usize];
                    let mut emitted = 0u32;
                    while scaler.next_row(&mut strip, &mut row).unwrap() {
                        for px in row.as_chunks::<3>().0 {
                            assert_eq!(
                                px, &color,
                                "edge darkening/corruption at {w}x{h} preset {preset:?}"
                            );
                        }
                        emitted += 1;
                    }
                    assert_eq!(emitted, exp_h.get());
                    assert!(!scaler.next_row(&mut strip, &mut row).unwrap());
                }
            }
        }
    }

    #[test]
    fn differential_parity_against_reference_across_seeded_random_images() {
        let mut rng: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next_u8 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng & 0xff) as u8
        };

        // Include heights > SCALER_WINDOW_ROWS (64) to exercise sliding window refills & boundaries.
        let sizes = [(13u32, 137u32), (31, 95), (65, 199), (1, 130), (130, 1)];
        let presets = [
            ScalePreset::Full,
            ScalePreset::ThreeQuarters,
            ScalePreset::Half,
            ScalePreset::Quarter,
        ];

        for &(w, h) in &sizes {
            let mut src = vec![0u8; (w as usize) * (h as usize) * 3];
            for b in &mut src {
                *b = next_u8();
            }

            for &preset in &presets {
                let (ref_w, ref_h, ref_pixels) = reference_downscale_full_image(&src, w, h, preset);

                let mut strip = make_finalized_strip(w, h, &src);
                let mut scaler = StreamingScaler::new(&strip, preset).unwrap();
                assert_eq!((scaler.out_width(), scaler.out_height()), (ref_w, ref_h));

                let mut actual = Vec::with_capacity(ref_pixels.len());
                let mut row = vec![0u8; (ref_w as usize) * 3];
                while scaler.next_row(&mut strip, &mut row).unwrap() {
                    actual.extend_from_slice(&row);
                }
                assert_eq!(
                    actual, ref_pixels,
                    "streaming scaler diverged from reference at {w}x{h} preset {preset:?}"
                );
            }
        }
    }

    #[test]
    fn preview_tile_rgba_renders_accurate_slice_and_rejects_invalid_ranges() {
        let w = 100u32;
        let h = 150u32;
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            let color = if y < 75 { [200u8, 40, 10] } else { [10u8, 120, 240] };
            for _ in 0..w {
                pixels.extend_from_slice(&color);
            }
        }
        let mut strip = make_finalized_strip(w, h, &pixels);

        // Tile covering rows [75..150) at target_width=50 -> 50x37 RGBA, all alpha 255, blue-ish.
        let tile = render_preview_tile_rgba(&mut strip, 75, 75, NonZeroU32::new(50).unwrap())
            .expect("tile render ok");
        assert_eq!(tile.width, 50);
        assert_eq!(tile.height, 37);
        assert_eq!(tile.start_row, 75);
        assert_eq!(tile.source_rows, 75);
        assert_eq!(tile.rgba.len(), 50 * 37 * 4);
        for px in tile.rgba.as_chunks::<4>().0 {
            assert_eq!(px, &[10, 120, 240, 255]);
        }

        // Invalid ranges fail closed.
        assert!(matches!(
            render_preview_tile_rgba(&mut strip, 0, 0, NonZeroU32::new(50).unwrap()),
            Err(StitchError::InvalidRowRange { .. })
        ));
        assert!(matches!(
            render_preview_tile_rgba(&mut strip, 100, 60, NonZeroU32::new(50).unwrap()),
            Err(StitchError::InvalidRowRange { .. })
        ));
    }

    #[test]
    fn preview_tile_multi_chunk_vertical_accumulation_and_pixel_limit() {
        // 150 rows (> SCALER_WINDOW_ROWS = 64) downscaled to a 1x1 tile -> span_y = 150 across 3 chunks.
        let w = 150u32;
        let h = 150u32;
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            // First 75 rows = (0, 100, 200), last 75 rows = (100, 200, 40) -> exact mean = (50, 150, 120).
            let color = if y < 75 { [0u8, 100, 200] } else { [100u8, 200, 40] };
            for _ in 0..w {
                pixels.extend_from_slice(&color);
            }
        }
        let mut strip = make_finalized_strip(w, h, &pixels);

        let tile = render_preview_tile_rgba(&mut strip, 0, h, NonZeroU32::new(1).unwrap())
            .expect("multi-chunk vertical tile render ok");
        assert_eq!((tile.width, tile.height), (1, 1));
        assert_eq!(tile.rgba, vec![50, 150, 120, 255]);

        // target_width = 5000 on 150x150 strip -> out_w = 5000, out_h = 5000 => 25M px > MAX_FRAME_PIXELS.
        assert_eq!(
            render_preview_tile_rgba(&mut strip, 0, h, NonZeroU32::new(5_000).unwrap()),
            Err(StitchError::FrameDimensionsUnsupported {
                width: 5_000,
                height: 5_000,
                max_pixels: MAX_FRAME_PIXELS,
            })
        );
    }
}
