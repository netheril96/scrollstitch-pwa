use std::cell::RefCell;
use std::io::{self, BufWriter, Write};
use std::rc::Rc;

use jpeg_encoder::{ImageBuffer, JpegColorType, SamplingFactor, rgb_to_ycbcr};

use crate::scaler::StreamingScaler;
use crate::store::{ByteStore, RgbStripStore};
use crate::types::{ExportFormat, JpegQuality, MAX_STITCHED_HEIGHT_PX, ScalePreset, StitchError};

/// Buffer capacity (64 KiB) used for streaming PNG and JPEG writes to the backing [`ByteStore`].
const ENCODE_BUF_BYTES: usize = 64 * 1024;

/// Progress callback throttle interval in output rows during JPEG streaming encode.
const JPEG_PROGRESS_ROW_INTERVAL: u32 = 256;

/// Summary returned upon successful completion of PNG or JPEG encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeSummary {
    pub width: u32,
    pub height: u32,
    pub bytes_written: u64,
}

/// Incremental progress returned by [`PngStreamEncoder::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeProgress {
    pub rows_written: u32,
    pub total_rows: u32,
    pub done: bool,
}

#[derive(Debug)]
struct SinkInner<W: ByteStore> {
    store: W,
    offset: u64,
    output_height: u32,
    max_bytes: u64,
    error: Option<StitchError>,
}

fn latched_error<W: ByteStore>(shared: &Rc<RefCell<SinkInner<W>>>) -> Option<StitchError> {
    shared.borrow().error.clone()
}

fn latch_error<W: ByteStore>(shared: &Rc<RefCell<SinkInner<W>>>, err: StitchError) {
    let mut inner = shared.borrow_mut();
    if inner.error.is_none() {
        inner.error = Some(err);
    }
}

/// `std::io::Write` adapter backed by a [`ByteStore`] that preserves typed [`StitchError`]s
/// (such as [`StitchError::StorageQuotaExceeded`] vs [`StitchError::StorageIoError`]) across
/// third-party `io::Write` boundaries and drop-time flushes.
#[derive(Debug)]
pub struct ByteStoreWriter<W: ByteStore> {
    shared: Rc<RefCell<SinkInner<W>>>,
}

impl<W: ByteStore> ByteStoreWriter<W> {
    fn new(shared: Rc<RefCell<SinkInner<W>>>) -> Self {
        Self { shared }
    }
}

impl<W: ByteStore> Write for ByteStoreWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut inner = self.shared.borrow_mut();
        if inner.error.is_some() {
            return Err(io::Error::other("encode aborted due to prior error"));
        }
        if buf.is_empty() {
            return Ok(0);
        }

        let len = buf.len() as u64;
        let Some(next_offset) = inner.offset.checked_add(len) else {
            inner.error = Some(StitchError::OutputLimitExceeded {
                height: inner.output_height,
                max_height: MAX_STITCHED_HEIGHT_PX,
                projected_bytes: u64::MAX,
                max_bytes: inner.max_bytes,
            });
            return Err(io::Error::other("output byte offset overflow"));
        };

        if next_offset > inner.max_bytes {
            inner.error = Some(StitchError::OutputLimitExceeded {
                height: inner.output_height,
                max_height: MAX_STITCHED_HEIGHT_PX,
                projected_bytes: next_offset,
                max_bytes: inner.max_bytes,
            });
            return Err(io::Error::other("output byte limit exceeded"));
        }

        let offset = inner.offset;
        match inner.store.write_all_at(offset, buf) {
            Ok(()) => {
                inner.offset = next_offset;
                Ok(buf.len())
            }
            Err(err) => {
                inner.error = Some(err.into());
                Err(io::Error::other("backing store write failed"))
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        let mut inner = self.shared.borrow_mut();
        if inner.error.is_some() {
            return Err(io::Error::other("encode aborted due to prior error"));
        }
        match inner.store.flush() {
            Ok(()) => Ok(()),
            Err(err) => {
                inner.error = Some(err.into());
                Err(io::Error::other("backing store flush failed"))
            }
        }
    }
}

/// Buffered sink that checks the shared `error` slot *before* buffering writes so a read error
/// recorded inside `jpeg_encoder::ImageBuffer::fill_buffers` aborts on the very next
/// `JfifWrite::write_all` call without encoding the rest of the image.
struct CheckedBufferedSink<W: ByteStore> {
    shared: Rc<RefCell<SinkInner<W>>>,
    buf: BufWriter<ByteStoreWriter<W>>,
}

impl<W: ByteStore> CheckedBufferedSink<W> {
    fn new(shared: Rc<RefCell<SinkInner<W>>>) -> Self {
        let writer = ByteStoreWriter::new(Rc::clone(&shared));
        Self {
            shared,
            buf: BufWriter::with_capacity(ENCODE_BUF_BYTES, writer),
        }
    }
}

impl<W: ByteStore> Write for CheckedBufferedSink<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.shared.borrow().error.is_some() {
            return Err(io::Error::other("encode aborted"));
        }
        self.buf.write(data)
    }

    fn flush(&mut self) -> io::Result<()> {
        if self.shared.borrow().error.is_some() {
            return Err(io::Error::other("encode aborted"));
        }
        self.buf.flush()
    }
}

/// Chunked, cancellable streaming PNG encoder reading from a finalized [`RgbStripStore`]
/// via [`StreamingScaler`] and writing sequentially into an output [`ByteStore`].
pub struct PngStreamEncoder<R: ByteStore, W: ByteStore + 'static> {
    strip_store: RgbStripStore<R>,
    scaler: StreamingScaler,
    row_buf: Vec<u8>,
    stream_writer: png::StreamWriter<'static, BufWriter<ByteStoreWriter<W>>>,
    shared: Rc<RefCell<SinkInner<W>>>,
    rows_written: u32,
    total_rows: u32,
}

impl<R: ByteStore, W: ByteStore + 'static> PngStreamEncoder<R, W> {
    /// Starts a new streaming PNG encode, truncating `out_store` to 0 and writing the PNG header.
    pub fn new(
        strip_store: RgbStripStore<R>,
        mut out_store: W,
        scale: ScalePreset,
        max_output_bytes: u64,
    ) -> Result<Self, StitchError> {
        let scaler = StreamingScaler::new(&strip_store, scale)?;
        let out_w = scaler.out_width();
        let out_h = scaler.out_height();
        ExportFormat::Png.validate_dimensions(out_w, out_h)?;

        out_store.truncate(0)?;

        let shared = Rc::new(RefCell::new(SinkInner {
            store: out_store,
            offset: 0,
            output_height: out_h,
            max_bytes: max_output_bytes,
            error: None,
        }));
        let buf_writer =
            BufWriter::with_capacity(ENCODE_BUF_BYTES, ByteStoreWriter::new(Rc::clone(&shared)));

        let mut encoder = png::Encoder::new(buf_writer, out_w, out_h);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        // Order matters in `png` 0.18: `set_compression` also updates the filter, so set
        // `Filter::Sub` immediately afterwards.
        encoder.set_compression(png::Compression::Fast);
        encoder.set_filter(png::Filter::Sub);

        let writer = match encoder.write_header() {
            Ok(w) => w,
            Err(err) => {
                let final_err = latched_error(&shared)
                    .unwrap_or_else(|| StitchError::EncodeError(err.to_string()));
                latch_error(&shared, final_err.clone());
                return Err(final_err);
            }
        };

        let stream_writer = match writer.into_stream_writer_with_size(ENCODE_BUF_BYTES) {
            Ok(sw) => sw,
            Err(err) => {
                let final_err = latched_error(&shared)
                    .unwrap_or_else(|| StitchError::EncodeError(err.to_string()));
                latch_error(&shared, final_err.clone());
                return Err(final_err);
            }
        };

        let row_bytes = usize::try_from(scaler.out_row_bytes()).map_err(|_| {
            StitchError::InvalidDimension {
                width: out_w,
                height: out_h,
            }
        })?;

        Ok(Self {
            strip_store,
            scaler,
            row_buf: vec![0u8; row_bytes],
            stream_writer,
            shared,
            rows_written: 0,
            total_rows: out_h,
        })
    }

    pub const fn out_width(&self) -> u32 {
        self.scaler.out_width()
    }

    pub const fn out_height(&self) -> u32 {
        self.total_rows
    }

    pub const fn rows_written(&self) -> u32 {
        self.rows_written
    }

    /// Encodes up to `max_rows` scaled rows, returning incremental progress so callers can
    /// yield to the event loop and honor cancellation cleanly.
    pub fn step(&mut self, max_rows: u32) -> Result<EncodeProgress, StitchError> {
        if let Some(err) = latched_error(&self.shared) {
            return Err(err);
        }

        let mut processed = 0u32;
        while processed < max_rows && self.rows_written < self.total_rows {
            let produced = match self
                .scaler
                .next_row(&mut self.strip_store, &mut self.row_buf)
            {
                Ok(p) => p,
                Err(err) => {
                    latch_error(&self.shared, err.clone());
                    return Err(err);
                }
            };
            if !produced {
                break;
            }
            if let Err(err) = self.stream_writer.write_all(&self.row_buf) {
                let final_err = latched_error(&self.shared)
                    .unwrap_or_else(|| StitchError::EncodeError(err.to_string()));
                latch_error(&self.shared, final_err.clone());
                return Err(final_err);
            }
            self.rows_written += 1;
            processed += 1;
        }

        Ok(EncodeProgress {
            rows_written: self.rows_written,
            total_rows: self.total_rows,
            done: self.rows_written == self.total_rows,
        })
    }

    /// Cancels an in-flight PNG encode cleanly without issuing trailing `BufWriter`/`IEND` writes
    /// on drop, returning the reusable [`RgbStripStore`].
    pub fn abort(self) -> RgbStripStore<R> {
        latch_error(&self.shared, StitchError::Cancelled);
        let strip_store = self.strip_store;
        drop(self.stream_writer);
        drop(self.shared);
        strip_store
    }

    /// Finalizes the PNG stream (flushing `IDAT`, writing `IEND`, flushing the `BufWriter` and
    /// backing [`ByteStore`], and verifying byte count). Fails closed if called before all rows
    /// have been written or if any write/flush error occurred (including during `IEND`).
    pub fn finish(self) -> Result<(RgbStripStore<R>, W, EncodeSummary), StitchError> {
        if let Some(err) = latched_error(&self.shared) {
            drop(self.stream_writer);
            return Err(err);
        }

        if self.rows_written < self.total_rows {
            let err = StitchError::EncodeError(format!(
                "cannot finish PNG encoder early: wrote {} of {} rows",
                self.rows_written, self.total_rows
            ));
            latch_error(&self.shared, err.clone());
            drop(self.stream_writer);
            return Err(err);
        }

        let width = self.scaler.out_width();
        let height = self.total_rows;
        let strip_store = self.strip_store;
        let shared = self.shared;

        // `finish()` flushes deflate/IDAT and drops the owned `png::Writer` + `BufWriter`,
        // writing and flushing `IEND` into `ByteStoreWriter` (which latches any drop-time
        // storage error in `shared.borrow().error`).
        let finish_res = self.stream_writer.finish();

        if let Some(captured) = latched_error(&shared) {
            return Err(captured);
        }
        if let Err(err) = finish_res {
            return Err(StitchError::EncodeError(err.to_string()));
        }

        let mut inner = Rc::try_unwrap(shared)
            .map_err(|_| StitchError::EncodeError("PNG writer sink still borrowed".to_owned()))?
            .into_inner();

        inner.store.flush()?;
        let actual_len = inner.store.len()?;
        if actual_len != inner.offset {
            return Err(StitchError::EncodeError(format!(
                "PNG output length mismatch: expected {} bytes, backing store has {actual_len}",
                inner.offset
            )));
        }

        Ok((
            strip_store,
            inner.store,
            EncodeSummary {
                width,
                height,
                bytes_written: inner.offset,
            },
        ))
    }
}

/// Convenience batch helper encoding an entire finalized strip store to PNG in 256-row steps.
pub fn encode_png<R: ByteStore, W: ByteStore + 'static>(
    strip_store: RgbStripStore<R>,
    out_store: W,
    scale: ScalePreset,
    max_output_bytes: u64,
) -> Result<(RgbStripStore<R>, W, EncodeSummary), StitchError> {
    let mut enc = PngStreamEncoder::new(strip_store, out_store, scale, max_output_bytes)?;
    loop {
        let progress = enc.step(256)?;
        if progress.done {
            break;
        }
    }
    enc.finish()
}

struct JpegReaderState<'a, R: ByteStore, F: FnMut(u32, u32)> {
    strip_store: &'a mut RgbStripStore<R>,
    scaler: StreamingScaler,
    row_buf: Vec<u8>,
    on_progress: F,
}

struct StreamingJpegBuffer<'a, R: ByteStore, W: ByteStore, F: FnMut(u32, u32)> {
    out_w: u16,
    out_h: u16,
    reader: RefCell<JpegReaderState<'a, R, F>>,
    shared_sink: Rc<RefCell<SinkInner<W>>>,
}

impl<R: ByteStore, W: ByteStore, F: FnMut(u32, u32)> ImageBuffer
    for StreamingJpegBuffer<'_, R, W, F>
{
    fn get_jpeg_color_type(&self) -> JpegColorType {
        JpegColorType::Ycbcr
    }

    fn width(&self) -> u16 {
        self.out_w
    }

    fn height(&self) -> u16 {
        self.out_h
    }

    fn fill_buffers(&self, y: u16, buffers: &mut [Vec<u8>; 4]) {
        let width = usize::from(self.out_w);
        if self.shared_sink.borrow().error.is_some() {
            // Fail-closed contract: push `width` zero bytes so `jpeg-encoder` never panics
            // with out-of-bounds access before reaching its next `JfifWrite::write_all` check.
            buffers[0].resize(buffers[0].len() + width, 0);
            buffers[1].resize(buffers[1].len() + width, 0);
            buffers[2].resize(buffers[2].len() + width, 0);
            return;
        }

        let mut state = self.reader.borrow_mut();
        let read_result = {
            let JpegReaderState {
                strip_store,
                scaler,
                row_buf,
                ..
            } = &mut *state;
            scaler.read_scaled_row(*strip_store, u32::from(y), row_buf)
        };

        if let Err(err) = read_result {
            self.shared_sink.borrow_mut().error = Some(err);
            buffers[0].resize(buffers[0].len() + width, 0);
            buffers[1].resize(buffers[1].len() + width, 0);
            buffers[2].resize(buffers[2].len() + width, 0);
            return;
        }

        buffers[0].reserve(width);
        buffers[1].reserve(width);
        buffers[2].reserve(width);
        for px in state.row_buf.as_chunks::<3>().0 {
            let (luma, cb, cr) = rgb_to_ycbcr(px[0], px[1], px[2]);
            buffers[0].push(luma);
            buffers[1].push(cb);
            buffers[2].push(cr);
        }

        let rows_done = u32::from(y) + 1;
        let total_rows = u32::from(self.out_h);
        if rows_done.is_multiple_of(JPEG_PROGRESS_ROW_INTERVAL) || rows_done == total_rows {
            (state.on_progress)(rows_done, total_rows);
        }
    }
}

/// Fail-closed streaming JPEG encoder reading scaled rows from a finalized [`RgbStripStore`]
/// and writing sequentially into an output [`ByteStore`].
///
/// - Enforces JPEG's hard `65_535` px `SOF0` dimension limit up front (`JpegDimensionLimitExceeded`).
/// - Uses `4:4:4` (`SamplingFactor::F_1_1`) for `quality >= 85` (crisp colored UI text) and
///   `4:2:0` (`SamplingFactor::F_2_2`) below `85`.
/// - Propagates any read or write [`StitchError`] (including row-`0` read failures and
///   `QuotaExceeded`) fail-closed with zero panics.
pub fn encode_jpeg<R: ByteStore, W: ByteStore, F: FnMut(u32, u32)>(
    strip_store: &mut RgbStripStore<R>,
    mut out_store: W,
    scale: ScalePreset,
    quality: JpegQuality,
    max_output_bytes: u64,
    on_progress: F,
) -> Result<(W, EncodeSummary), StitchError> {
    let scaler = StreamingScaler::new(strip_store, scale)?;
    let out_w = scaler.out_width();
    let out_h = scaler.out_height();

    ExportFormat::Jpeg { quality }.validate_dimensions(out_w, out_h)?;

    let out_w_u16 = u16::try_from(out_w).map_err(|_| StitchError::JpegDimensionLimitExceeded {
        width: out_w,
        height: out_h,
        max_dimension: crate::types::JPEG_MAX_DIMENSION,
    })?;
    let out_h_u16 = u16::try_from(out_h).map_err(|_| StitchError::JpegDimensionLimitExceeded {
        width: out_w,
        height: out_h,
        max_dimension: crate::types::JPEG_MAX_DIMENSION,
    })?;

    out_store.truncate(0)?;

    let shared = Rc::new(RefCell::new(SinkInner {
        store: out_store,
        offset: 0,
        output_height: out_h,
        max_bytes: max_output_bytes,
        error: None,
    }));

    let row_bytes = usize::try_from(scaler.out_row_bytes()).map_err(|_| {
        StitchError::InvalidDimension {
            width: out_w,
            height: out_h,
        }
    })?;

    let mut sink = CheckedBufferedSink::new(Rc::clone(&shared));
    let mut encoder = jpeg_encoder::Encoder::new(&mut sink, quality.get());
    encoder.set_sampling_factor(if quality.get() >= 85 {
        SamplingFactor::F_1_1
    } else {
        SamplingFactor::F_2_2
    });

    let jpeg_buffer = StreamingJpegBuffer {
        out_w: out_w_u16,
        out_h: out_h_u16,
        reader: RefCell::new(JpegReaderState {
            strip_store,
            scaler,
            row_buf: vec![0u8; row_bytes],
            on_progress,
        }),
        shared_sink: Rc::clone(&shared),
    };

    let encode_res = encoder.encode_image(jpeg_buffer);

    // ALWAYS check the permanently latched error slot first (keeping it latched until after
    // `sink` drops so `BufWriter::drop` never issues trailing writes on failure).
    if let Some(captured) = latched_error(&shared) {
        drop(sink);
        return Err(captured);
    }
    if let Err(err) = encode_res {
        let final_err = StitchError::EncodeError(err.to_string());
        latch_error(&shared, final_err.clone());
        drop(sink);
        return Err(final_err);
    }

    if let Err(err) = sink.flush() {
        let final_err = latched_error(&shared)
            .unwrap_or_else(|| StitchError::EncodeError(err.to_string()));
        latch_error(&shared, final_err.clone());
        drop(sink);
        return Err(final_err);
    }
    drop(sink);

    let mut inner = Rc::try_unwrap(shared)
        .map_err(|_| StitchError::EncodeError("JPEG writer sink still borrowed".to_owned()))?
        .into_inner();

    inner.store.flush()?;
    let actual_len = inner.store.len()?;
    if actual_len != inner.offset {
        return Err(StitchError::EncodeError(format!(
            "JPEG output length mismatch: expected {} bytes, backing store has {actual_len}",
            inner.offset
        )));
    }

    Ok((
        inner.store,
        EncodeSummary {
            width: out_w,
            height: out_h,
            bytes_written: inner.offset,
        },
    ))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::num::NonZeroU32;

    use super::*;
    use crate::store::{FLAG_FINALIZED, MemStore, STRIP_VERSION, StripHeader};
    use crate::types::{JPEG_MAX_DIMENSION, MAX_OPFS_BYTES, StoreError, StripLimits};

    fn make_ui_rgb_image(width: u32, height: u32) -> Vec<u8> {
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for y in 0..height {
            for x in 0..width {
                let band = (y / 20) % 4;
                let (r, g, b) = match band {
                    0 => (240u8, 242, 248),
                    1 => {
                        if (x % 12) < 6 && (y % 20) < 12 {
                            (25, 35, 60)
                        } else {
                            (245, 245, 245)
                        }
                    }
                    2 => (
                        ((x * 3) & 0xff) as u8,
                        ((y * 2) & 0xff) as u8,
                        (((x + y) * 5) & 0xff) as u8,
                    ),
                    _ => (20, 22, 28),
                };
                pixels.push(r);
                pixels.push(g);
                pixels.push(b);
            }
        }
        pixels
    }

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

    fn decode_png_rgb(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        let decoder = png::Decoder::new(Cursor::new(bytes));
        let mut reader = decoder.read_info().expect("valid PNG header");
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).expect("valid PNG frame");
        assert_eq!(info.color_type, png::ColorType::Rgb);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        buf.truncate(info.buffer_size());
        (info.width, info.height, buf)
    }

    /// Parses the JPEG `SOF0` segment to verify horizontal/vertical luma sampling factor byte.
    fn extract_jpeg_sof0_luma_sampling(jpeg: &[u8]) -> Option<(u16, u16, u8)> {
        if jpeg.len() < 4 || jpeg[0] != 0xff || jpeg[1] != 0xd8 {
            return None;
        }
        let mut i = 2usize;
        while i + 4 <= jpeg.len() {
            if jpeg[i] != 0xff {
                return None;
            }
            while i < jpeg.len() && jpeg[i] == 0xff {
                i += 1;
            }
            if i >= jpeg.len() {
                break;
            }
            let marker = jpeg[i];
            i += 1;
            if marker == 0xd9 || marker == 0xda {
                break;
            }
            if i + 2 > jpeg.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([jpeg[i], jpeg[i + 1]]) as usize;
            if seg_len < 2 || i + seg_len > jpeg.len() {
                break;
            }
            if marker == 0xc0 && seg_len >= 11 {
                let height = u16::from_be_bytes([jpeg[i + 3], jpeg[i + 4]]);
                let width = u16::from_be_bytes([jpeg[i + 5], jpeg[i + 6]]);
                // Component 1 (Y) sampling byte is at offset 9 inside SOF0 payload (after 2-byte len).
                let luma_sampling = jpeg[i + 9];
                return Some((width, height, luma_sampling));
            }
            i += seg_len;
        }
        None
    }

    /// Fault-injecting ByteStore for testing row-0 read failures, mid-stream read failures,
    /// and mid-write quota errors.
    #[derive(Debug)]
    struct FaultStore {
        inner: MemStore,
        fail_read_on_call: Option<(usize, StoreError)>,
        fail_write_on_call: Option<(usize, StoreError)>,
        fail_flush_on_call: Option<(usize, StoreError)>,
        read_calls: usize,
        write_calls: usize,
        flush_calls: usize,
    }

    impl FaultStore {
        fn new(inner: MemStore) -> Self {
            Self {
                inner,
                fail_read_on_call: None,
                fail_write_on_call: None,
                fail_flush_on_call: None,
                read_calls: 0,
                write_calls: 0,
                flush_calls: 0,
            }
        }
    }

    impl ByteStore for FaultStore {
        fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
            self.read_calls += 1;
            if let Some((n, ref err)) = self.fail_read_on_call
                && self.read_calls >= n
            {
                return Err(err.clone());
            }
            self.inner.read_exact_at(offset, buf)
        }

        fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
            self.write_calls += 1;
            if let Some((n, ref err)) = self.fail_write_on_call
                && self.write_calls >= n
            {
                return Err(err.clone());
            }
            self.inner.write_all_at(offset, buf)
        }

        fn len(&mut self) -> Result<u64, StoreError> {
            self.inner.len()
        }

        fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
            self.inner.truncate(len)
        }

        fn flush(&mut self) -> Result<(), StoreError> {
            self.flush_calls += 1;
            if let Some((n, ref err)) = self.fail_flush_on_call
                && self.flush_calls >= n
            {
                return Err(err.clone());
            }
            self.inner.flush()
        }
    }

    /// Virtual zero-allocation finalized strip store reporting arbitrary header dimensions
    /// so we can test `65_535` vs `65_536` JPEG dimension validation without allocating 65k rows.
    struct VirtualHeaderStore {
        width: u32,
        height: u32,
    }

    impl ByteStore for VirtualHeaderStore {
        fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
            if offset == 0 && buf.len() == 32 {
                let hdr = StripHeader {
                    version: STRIP_VERSION,
                    width: self.width,
                    height: self.height,
                    flags: FLAG_FINALIZED,
                    reserved: [0u8; 8],
                };
                buf.copy_from_slice(&hdr.encode());
                return Ok(());
            }
            buf.fill(128);
            Ok(())
        }

        fn write_all_at(&mut self, _offset: u64, _buf: &[u8]) -> Result<(), StoreError> {
            Ok(())
        }

        fn len(&mut self) -> Result<u64, StoreError> {
            crate::store::strip_total_bytes(self.width, self.height)
        }

        fn truncate(&mut self, _len: u64) -> Result<(), StoreError> {
            Ok(())
        }

        fn flush(&mut self) -> Result<(), StoreError> {
            Ok(())
        }
    }

    #[test]
    fn png_roundtrip_lossless_chunked_parity_and_early_finish_rejection() {
        let w = 64u32;
        let h = 90u32;
        let pixels = make_ui_rgb_image(w, h);

        // Full 1/1 batch encode -> lossless pixel-for-pixel roundtrip.
        let strip = make_finalized_strip(w, h, &pixels);
        let (strip, out_batch, summary_batch) =
            encode_png(strip, MemStore::new(), ScalePreset::Full, MAX_OPFS_BYTES).unwrap();
        assert_eq!(summary_batch.width, w);
        assert_eq!(summary_batch.height, h);
        assert_eq!(summary_batch.bytes_written, out_batch.as_slice().len() as u64);

        let (dec_w, dec_h, dec_pixels) = decode_png_rgb(out_batch.as_slice());
        assert_eq!((dec_w, dec_h), (w, h));
        assert_eq!(dec_pixels, pixels);

        // Multi-step chunked encode (step(17)) produces byte-for-byte identical PNG output.
        let mut chunked =
            PngStreamEncoder::new(strip, MemStore::new(), ScalePreset::Full, MAX_OPFS_BYTES)
                .unwrap();
        let mut steps = 0usize;
        loop {
            let p = chunked.step(17).unwrap();
            steps += 1;
            if p.done {
                assert_eq!(p.rows_written, h);
                break;
            }
        }
        assert!(steps > 1);
        let (strip, out_chunked, summary_chunked) = chunked.finish().unwrap();
        assert_eq!(summary_chunked, summary_batch);
        assert_eq!(out_chunked.as_slice(), out_batch.as_slice());

        // Scaled Half preset round-trip verifies exact dimensions.
        let (strip, out_half, summary_half) =
            encode_png(strip, MemStore::new(), ScalePreset::Half, MAX_OPFS_BYTES).unwrap();
        let (hw, hh, _) = decode_png_rgb(out_half.as_slice());
        assert_eq!((hw, hh), (32, 45));
        assert_eq!((summary_half.width, summary_half.height), (32, 45));

        // Premature finish() before all rows written fails closed.
        let mut partial =
            PngStreamEncoder::new(strip, MemStore::new(), ScalePreset::Full, MAX_OPFS_BYTES)
                .unwrap();
        let p = partial.step(10).unwrap();
        assert!(!p.done);
        assert!(matches!(
            partial.finish(),
            Err(StitchError::EncodeError(_))
        ));
    }

    #[test]
    fn jpeg_roundtrip_sampling_factors_and_psnr() {
        let w = 96u32;
        let h = 128u32;
        let pixels = make_ui_rgb_image(w, h);
        let mut strip = make_finalized_strip(w, h, &pixels);

        // Quality 90 (>= 85) -> SamplingFactor::F_1_1 (SOF0 luma sampling byte 0x11) and high PSNR.
        let mut progress_calls = Vec::new();
        let (out_hi, sum_hi) = encode_jpeg(
            &mut strip,
            MemStore::new(),
            ScalePreset::Full,
            JpegQuality::new(90).unwrap(),
            MAX_OPFS_BYTES,
            |done, total| progress_calls.push((done, total)),
        )
        .unwrap();
        assert_eq!((sum_hi.width, sum_hi.height), (w, h));
        assert_eq!(progress_calls.last().copied(), Some((h, h)));

        let jpg_hi = out_hi.as_slice();
        assert_eq!(&jpg_hi[0..2], &[0xff, 0xd8]); // SOI
        assert_eq!(&jpg_hi[jpg_hi.len() - 2..], &[0xff, 0xd9]); // EOI
        assert_eq!(
            extract_jpeg_sof0_luma_sampling(jpg_hi),
            Some((w as u16, h as u16, 0x11))
        );

        let mut decoder_hi = zune_jpeg::JpegDecoder::new(Cursor::new(jpg_hi));
        let decoded_hi = decoder_hi.decode().expect("zune-jpeg decodes q=90 JPEG");
        assert_eq!(decoder_hi.dimensions(), Some((w as usize, h as usize)));
        assert_eq!(decoded_hi.len(), pixels.len());

        let mse: f64 = pixels
            .iter()
            .zip(decoded_hi.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / (pixels.len() as f64);
        let psnr = if mse == 0.0 {
            100.0
        } else {
            10.0 * ((255.0 * 255.0) / mse).log10()
        };
        assert!(psnr > 30.0, "expected high PSNR for q=90 JPEG, got {psnr:.2} dB");

        // Quality 75 (< 85) -> SamplingFactor::F_2_2 (SOF0 luma sampling byte 0x22).
        let (out_lo, _) = encode_jpeg(
            &mut strip,
            MemStore::new(),
            ScalePreset::Full,
            JpegQuality::new(75).unwrap(),
            MAX_OPFS_BYTES,
            |_, _| {},
        )
        .unwrap();
        assert_eq!(
            extract_jpeg_sof0_luma_sampling(out_lo.as_slice()),
            Some((w as u16, h as u16, 0x22))
        );
        let mut decoder_lo = zune_jpeg::JpegDecoder::new(Cursor::new(out_lo.as_slice()));
        let decoded_lo = decoder_lo.decode().expect("zune-jpeg decodes q=75 JPEG");
        assert_eq!(decoded_lo.len(), pixels.len());
    }

    #[test]
    fn jpeg_dimension_limit_65535_vs_65536_boundary() {
        let q = JpegQuality::DEFAULT;

        // 65_536 height fails fast with JpegDimensionLimitExceeded BEFORE reading pixels.
        let mut strip_over_h = RgbStripStore::open_finalized(VirtualHeaderStore {
            width: 8,
            height: JPEG_MAX_DIMENSION + 1,
        })
        .unwrap();
        assert_eq!(
            encode_jpeg(
                &mut strip_over_h,
                MemStore::new(),
                ScalePreset::Full,
                q,
                MAX_OPFS_BYTES,
                |_, _| {}
            )
            .unwrap_err(),
            StitchError::JpegDimensionLimitExceeded {
                width: 8,
                height: JPEG_MAX_DIMENSION + 1,
                max_dimension: JPEG_MAX_DIMENSION,
            }
        );

        // 65_536 width fails fast with JpegDimensionLimitExceeded.
        let mut strip_over_w = RgbStripStore::open_finalized(VirtualHeaderStore {
            width: JPEG_MAX_DIMENSION + 1,
            height: 8,
        })
        .unwrap();
        assert_eq!(
            encode_jpeg(
                &mut strip_over_w,
                MemStore::new(),
                ScalePreset::Full,
                q,
                MAX_OPFS_BYTES,
                |_, _| {}
            )
            .unwrap_err(),
            StitchError::JpegDimensionLimitExceeded {
                width: JPEG_MAX_DIMENSION + 1,
                height: 8,
                max_dimension: JPEG_MAX_DIMENSION,
            }
        );

        // Exact 65_535 height (with narrow width=1) encodes a valid SOF0 header cleanly!
        let mut strip_exact = RgbStripStore::open_finalized(VirtualHeaderStore {
            width: 1,
            height: JPEG_MAX_DIMENSION,
        })
        .unwrap();
        let (out_exact, sum_exact) = encode_jpeg(
            &mut strip_exact,
            MemStore::new(),
            ScalePreset::Full,
            JpegQuality::new(85).unwrap(),
            MAX_OPFS_BYTES,
            |_, _| {},
        )
        .expect("exact 65_535px JPEG must succeed");
        assert_eq!((sum_exact.width, sum_exact.height), (1, JPEG_MAX_DIMENSION));
        assert_eq!(
            extract_jpeg_sof0_luma_sampling(out_exact.as_slice()),
            Some((1, JPEG_MAX_DIMENSION as u16, 0x11))
        );
    }

    #[test]
    fn jpeg_row_zero_and_midstream_read_errors_fail_closed_without_panic() {
        let w = 32u32;
        let h = 160u32; // > SCALER_WINDOW_ROWS (64) so mid-stream reads occur
        let pixels = make_ui_rgb_image(w, h);
        let valid_backing = make_finalized_strip(w, h, &pixels).into_inner();

        // 1. Row-0 read failure (read call 1 = open_finalized header, call 2 = first window read at row 0).
        {
            let mut fault = FaultStore::new(valid_backing.clone());
            fault.fail_read_on_call = Some((2, StoreError::Io("opfs row-0 read failure".to_owned())));
            let mut strip = RgbStripStore::open_finalized(fault).unwrap();

            let err = encode_jpeg(
                &mut strip,
                MemStore::new(),
                ScalePreset::Full,
                JpegQuality::DEFAULT,
                MAX_OPFS_BYTES,
                |_, _| {},
            )
            .unwrap_err();
            assert_eq!(
                err,
                StitchError::StorageIoError(StoreError::Io("opfs row-0 read failure".to_owned()))
            );
            // Confirm fail-closed abort prevented scanning the remaining windows.
            assert_eq!(strip.store().read_calls, 2);
        }

        // 2. Mid-stream read failure (call 3 = second 64-row window).
        {
            let mut fault = FaultStore::new(valid_backing.clone());
            fault.fail_read_on_call = Some((3, StoreError::UnexpectedEof));
            let mut strip = RgbStripStore::open_finalized(fault).unwrap();

            let err = encode_jpeg(
                &mut strip,
                MemStore::new(),
                ScalePreset::Full,
                JpegQuality::DEFAULT,
                MAX_OPFS_BYTES,
                |_, _| {},
            )
            .unwrap_err();
            assert_eq!(err, StitchError::StorageIoError(StoreError::UnexpectedEof));
            assert_eq!(strip.store().read_calls, 3);
        }

        // 3. Mid-stream read failure during PNG encoding.
        {
            let mut fault = FaultStore::new(valid_backing);
            fault.fail_read_on_call = Some((3, StoreError::Io("png mid-stream read fail".to_owned())));
            let strip = RgbStripStore::open_finalized(fault).unwrap();

            let err = encode_png(strip, MemStore::new(), ScalePreset::Full, MAX_OPFS_BYTES)
                .unwrap_err();
            assert_eq!(
                err,
                StitchError::StorageIoError(StoreError::Io("png mid-stream read fail".to_owned()))
            );
        }
    }

    #[test]
    fn quota_exceeded_mid_write_preserved_for_both_png_and_jpeg() {
        let w = 128u32;
        let h = 128u32;
        let pixels = make_ui_rgb_image(w, h);

        // PNG output store hits QuotaExceeded mid-write (128 bytes is too small for a 128x128 PNG).
        {
            let strip = make_finalized_strip(w, h, &pixels);
            let err = encode_png(
                strip,
                MemStore::with_max_bytes(128),
                ScalePreset::Full,
                MAX_OPFS_BYTES,
            )
            .unwrap_err();
            assert_eq!(err, StitchError::StorageQuotaExceeded);
        }

        // JPEG output store hits QuotaExceeded mid-write.
        {
            let mut strip = make_finalized_strip(w, h, &pixels);
            let err = encode_jpeg(
                &mut strip,
                MemStore::with_max_bytes(256),
                ScalePreset::Full,
                JpegQuality::DEFAULT,
                MAX_OPFS_BYTES,
                |_, _| {},
            )
            .unwrap_err();
            assert_eq!(err, StitchError::StorageQuotaExceeded);
        }

        // FaultStore returning QuotaExceeded on write #1 (even on small PNG/JPEG).
        {
            let mut strip = make_finalized_strip(16, 16, &make_ui_rgb_image(16, 16));
            let mut fault_out = FaultStore::new(MemStore::new());
            fault_out.fail_write_on_call = Some((1, StoreError::QuotaExceeded));
            let err = encode_jpeg(
                &mut strip,
                fault_out,
                ScalePreset::Full,
                JpegQuality::DEFAULT,
                MAX_OPFS_BYTES,
                |_, _| {},
            )
            .unwrap_err();
            assert_eq!(err, StitchError::StorageQuotaExceeded);
        }
    }

    #[test]
    fn latched_error_prevents_trailing_writes_on_drop_and_abort() {
        /// Shared-counter ByteStore so tests can observe write calls even after encoder drop.
        #[derive(Clone, Debug)]
        struct SharedCounterStore {
            inner: Rc<RefCell<FaultStore>>,
        }

        impl ByteStore for SharedCounterStore {
            fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
                self.inner.borrow_mut().read_exact_at(offset, buf)
            }
            fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
                self.inner.borrow_mut().write_all_at(offset, buf)
            }
            fn len(&mut self) -> Result<u64, StoreError> {
                self.inner.borrow_mut().len()
            }
            fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
                self.inner.borrow_mut().truncate(len)
            }
            fn flush(&mut self) -> Result<(), StoreError> {
                self.inner.borrow_mut().flush()
            }
        }

        let w = 64u32;
        let h = 128u32;
        let pixels = make_ui_rgb_image(w, h);
        let valid_backing = make_finalized_strip(w, h, &pixels).into_inner();

        // 1. Row-0 JPEG read failure: zero writes to output store, including on BufWriter::drop!
        {
            let mut read_fault = FaultStore::new(valid_backing.clone());
            read_fault.fail_read_on_call = Some((2, StoreError::Io("row-0 fail".to_owned())));
            let mut strip = RgbStripStore::open_finalized(read_fault).unwrap();

            let out_tracker = SharedCounterStore {
                inner: Rc::new(RefCell::new(FaultStore::new(MemStore::new()))),
            };
            let err = encode_jpeg(
                &mut strip,
                out_tracker.clone(),
                ScalePreset::Full,
                JpegQuality::DEFAULT,
                MAX_OPFS_BYTES,
                |_, _| {},
            )
            .unwrap_err();
            assert_eq!(
                err,
                StitchError::StorageIoError(StoreError::Io("row-0 fail".to_owned()))
            );
            assert_eq!(
                out_tracker.inner.borrow().write_calls,
                0,
                "row-0 JPEG read failure must never flush buffered header/zeros on drop"
            );
        }

        // 2. Mid-write PNG error: dropping PngStreamEncoder after failed step() issues ZERO extra writes.
        {
            let mut rng: u64 = 0x5555_AAAA_1111_2222;
            let mut big_pixels = vec![0u8; 256 * 256 * 3];
            for b in &mut big_pixels {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                *b = (rng & 0xff) as u8;
            }

            let big_strip = make_finalized_strip(256, 256, &big_pixels);
            let mut big_fault = FaultStore::new(MemStore::new());
            big_fault.fail_write_on_call = Some((1, StoreError::QuotaExceeded));
            let big_tracker = SharedCounterStore {
                inner: Rc::new(RefCell::new(big_fault)),
            };
            let mut big_enc = PngStreamEncoder::new(
                big_strip,
                big_tracker.clone(),
                ScalePreset::Full,
                MAX_OPFS_BYTES,
            )
            .unwrap();
            let step_err = big_enc.step(256).unwrap_err();
            assert_eq!(step_err, StitchError::StorageQuotaExceeded);
            let writes_at_error = big_tracker.inner.borrow().write_calls;
            assert_eq!(writes_at_error, 1);

            drop(big_enc);
            assert_eq!(
                big_tracker.inner.borrow().write_calls,
                writes_at_error,
                "dropping failed PngStreamEncoder must not issue trailing writes"
            );
        }

        // 3. PngStreamEncoder::abort() latches Cancelled, issues zero trailing writes on drop,
        //    and returns a reusable RgbStripStore.
        {
            let strip = RgbStripStore::open_finalized(valid_backing).unwrap();
            let out_tracker = SharedCounterStore {
                inner: Rc::new(RefCell::new(FaultStore::new(MemStore::new()))),
            };
            let mut enc = PngStreamEncoder::new(
                strip,
                out_tracker.clone(),
                ScalePreset::Full,
                MAX_OPFS_BYTES,
            )
            .unwrap();
            let p = enc.step(16).unwrap();
            assert!(!p.done);
            let writes_before_abort = out_tracker.inner.borrow().write_calls;

            let mut recovered_strip = enc.abort();
            assert_eq!(
                out_tracker.inner.borrow().write_calls,
                writes_before_abort,
                "abort() must suppress trailing IEND/BufWriter flush writes"
            );
            // Recovered strip store remains readable and reusable.
            let mut row = vec![0u8; (w as usize) * 3];
            recovered_strip.read_rows(0, 1, &mut row).unwrap();
            assert_eq!(row.as_slice(), &pixels[..(w as usize) * 3]);
        }
    }

    #[test]
    fn max_output_bytes_limit_and_png_finish_flush_error() {
        let w = 96u32;
        let h = 112u32;
        let pixels = make_ui_rgb_image(w, h);

        // 1. PNG max_output_bytes ceiling reports accurate output_height.
        {
            let strip = make_finalized_strip(w, h, &pixels);
            let err = encode_png(strip, MemStore::new(), ScalePreset::Full, 64).unwrap_err();
            assert!(
                matches!(
                    err,
                    StitchError::OutputLimitExceeded {
                        height,
                        max_height,
                        max_bytes: 64,
                        ..
                    } if height == h && max_height == MAX_STITCHED_HEIGHT_PX
                ),
                "unexpected error: {err:?}"
            );
        }

        // 2. JPEG max_output_bytes ceiling reports accurate output_height.
        {
            let mut strip = make_finalized_strip(w, h, &pixels);
            let err = encode_jpeg(
                &mut strip,
                MemStore::new(),
                ScalePreset::Half,
                JpegQuality::DEFAULT,
                64,
                |_, _| {},
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    StitchError::OutputLimitExceeded {
                        height: 56,
                        max_height,
                        max_bytes: 64,
                        ..
                    } if max_height == MAX_STITCHED_HEIGHT_PX
                ),
                "unexpected error: {err:?}"
            );
        }

        // 3. Backing-store flush() failure during PngStreamEncoder::finish() fails closed.
        {
            let strip = make_finalized_strip(32, 32, &make_ui_rgb_image(32, 32));
            let mut fault_out = FaultStore::new(MemStore::new());
            fault_out.fail_flush_on_call = Some((1, StoreError::Io("final flush failed".to_owned())));
            let err = encode_png(strip, fault_out, ScalePreset::Full, MAX_OPFS_BYTES).unwrap_err();
            assert_eq!(
                err,
                StitchError::StorageIoError(StoreError::Io("final flush failed".to_owned()))
            );
        }
    }
}
