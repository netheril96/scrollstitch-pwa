use std::num::NonZeroU32;

use crate::types::{BYTES_PER_RGB_PIXEL, StitchError, StoreError, StripLimits};

/// Magic header prefix identifying a ScrollStitch packed RGB24 strip file.
pub const STRIP_MAGIC: [u8; 8] = *b"SSTRP001";

/// Current binary format version for `strips.rgb`.
pub const STRIP_VERSION: u32 = 1;

/// Fixed little-endian header size in bytes:
/// `magic(8) + version(4) + width(4) + height(4) + flags(4) + reserved(8) = 32`.
pub const STRIP_HEADER_BYTES: u64 = 32;

/// Header flag bit set only after all pixel scanlines have been written and flushed.
pub const FLAG_FINALIZED: u32 = 1 << 0;

/// Narrow random-access byte storage seam decoupling `stitch-core` from OPFS / OS files.
pub trait ByteStore {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError>;
    fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError>;
    fn len(&mut self) -> Result<u64, StoreError>;
    fn truncate(&mut self, len: u64) -> Result<(), StoreError>;
    fn flush(&mut self) -> Result<(), StoreError>;

    fn is_empty(&mut self) -> Result<bool, StoreError> {
        Ok(self.len()? == 0)
    }
}

impl<S: ByteStore + ?Sized> ByteStore for &mut S {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
        (**self).read_exact_at(offset, buf)
    }

    fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
        (**self).write_all_at(offset, buf)
    }

    fn len(&mut self) -> Result<u64, StoreError> {
        (**self).len()
    }

    fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
        (**self).truncate(len)
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        (**self).flush()
    }
}

/// Computes the byte stride of one RGB24 row (`width * 3`) using checked `u64` arithmetic.
pub fn row_stride_bytes(width: u32) -> Result<u64, StoreError> {
    u64::from(width)
        .checked_mul(BYTES_PER_RGB_PIXEL)
        .ok_or(StoreError::OffsetOverflow)
}

/// Computes total pixel payload bytes (`width * 3 * height`) using checked `u64` arithmetic.
pub fn strip_data_bytes(width: u32, height: u32) -> Result<u64, StoreError> {
    row_stride_bytes(width)?
        .checked_mul(u64::from(height))
        .ok_or(StoreError::OffsetOverflow)
}

/// Computes total `strips.rgb` file size (`32 + width * 3 * height`) using checked `u64` arithmetic.
pub fn strip_total_bytes(width: u32, height: u32) -> Result<u64, StoreError> {
    STRIP_HEADER_BYTES
        .checked_add(strip_data_bytes(width, height)?)
        .ok_or(StoreError::OffsetOverflow)
}

/// Computes the byte offset of `row` inside `strips.rgb` (`32 + row * width * 3`).
pub fn row_byte_offset(width: u32, row: u32) -> Result<u64, StoreError> {
    let row_offset = row_stride_bytes(width)?
        .checked_mul(u64::from(row))
        .ok_or(StoreError::OffsetOverflow)?;
    STRIP_HEADER_BYTES
        .checked_add(row_offset)
        .ok_or(StoreError::OffsetOverflow)
}

/// Decoded 32-byte header of a `strips.rgb` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripHeader {
    pub version: u32,
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub reserved: [u8; 8],
}

impl StripHeader {
    /// Serializes the header into its canonical 32-byte little-endian layout.
    pub fn encode(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&STRIP_MAGIC);
        out[8..12].copy_from_slice(&self.version.to_le_bytes());
        out[12..16].copy_from_slice(&self.width.to_le_bytes());
        out[16..20].copy_from_slice(&self.height.to_le_bytes());
        out[20..24].copy_from_slice(&self.flags.to_le_bytes());
        out[24..32].copy_from_slice(&self.reserved);
        out
    }

    /// Parses and validates a 32-byte raw header buffer.
    pub fn decode(raw: &[u8; 32]) -> Result<Self, StitchError> {
        if raw[0..8] != STRIP_MAGIC {
            return Err(StitchError::CorruptStripStore(
                "invalid strip store magic bytes".to_owned(),
            ));
        }

        let version = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if version != STRIP_VERSION {
            return Err(StitchError::CorruptStripStore(format!(
                "unsupported strip store version {version} (expected {STRIP_VERSION})"
            )));
        }

        let width = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let height = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
        let flags = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let mut reserved = [0u8; 8];
        reserved.copy_from_slice(&raw[24..32]);

        if (flags & !FLAG_FINALIZED) != 0 {
            return Err(StitchError::CorruptStripStore(format!(
                "unknown strip store flags 0x{flags:08x}"
            )));
        }

        if reserved != [0u8; 8] {
            return Err(StitchError::CorruptStripStore(
                "non-zero reserved bytes in strip store header".to_owned(),
            ));
        }

        Ok(Self {
            version,
            width,
            height,
            flags,
            reserved,
        })
    }
}

/// Summary metadata for a finalized [`RgbStripStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripMetadata {
    pub width: NonZeroU32,
    pub height: NonZeroU32,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoreState {
    Writable,
    Finalized,
}

/// Packed RGB24 scanline store backed by an arbitrary [`ByteStore`].
///
/// Enforces fail-closed pre-append resource ceilings, explicit finalization (`FLAG_FINALIZED`),
/// and exact checked `u64` length/offset verification on open and read.
#[derive(Debug)]
pub struct RgbStripStore<S: ByteStore> {
    store: S,
    width: NonZeroU32,
    height: u32,
    limits: StripLimits,
    state: StoreState,
}

impl<S: ByteStore> RgbStripStore<S> {
    /// Creates and initializes a new writable strip store with an unfinalized header (`flags = 0`, `height = 0`).
    pub fn create(
        mut store: S,
        width: NonZeroU32,
        limits: StripLimits,
    ) -> Result<Self, StitchError> {
        if limits.max_height_px == 0 || limits.max_bytes < STRIP_HEADER_BYTES {
            return Err(StitchError::OutputLimitExceeded {
                height: 0,
                max_height: limits.max_height_px,
                projected_bytes: STRIP_HEADER_BYTES,
                max_bytes: limits.max_bytes,
            });
        }

        let initial_header = StripHeader {
            version: STRIP_VERSION,
            width: width.get(),
            height: 0,
            flags: 0,
            reserved: [0u8; 8],
        };

        store.truncate(0)?;
        store.write_all_at(0, &initial_header.encode())?;
        store.flush()?;

        Ok(Self {
            store,
            width,
            height: 0,
            limits,
            state: StoreState::Writable,
        })
    }

    /// Opens an existing finalized strip store in fail-closed read mode.
    ///
    /// Rejects invalid magic, unsupported version, missing `FLAG_FINALIZED`, zero geometry,
    /// `u64` size overflow, or any truncation / trailing-byte mismatch.
    pub fn open_finalized(mut store: S) -> Result<Self, StitchError> {
        let actual_len = store.len()?;
        if actual_len < STRIP_HEADER_BYTES {
            return Err(StitchError::CorruptStripStore(format!(
                "strip store too small ({actual_len} bytes < {STRIP_HEADER_BYTES} byte header)"
            )));
        }

        let mut raw_header = [0u8; 32];
        store.read_exact_at(0, &mut raw_header)?;
        let header = StripHeader::decode(&raw_header)?;

        if (header.flags & FLAG_FINALIZED) == 0 {
            return Err(StitchError::CorruptStripStore(
                "strip store is missing FLAG_FINALIZED (likely incomplete or crashed write)"
                    .to_owned(),
            ));
        }

        let Some(width) = NonZeroU32::new(header.width) else {
            return Err(StitchError::CorruptStripStore(
                "strip store header has zero width".to_owned(),
            ));
        };

        if header.height == 0 {
            return Err(StitchError::CorruptStripStore(
                "finalized strip store header has zero height".to_owned(),
            ));
        }

        let expected_len = strip_total_bytes(width.get(), header.height).map_err(|_| {
            StitchError::CorruptStripStore(format!(
                "strip store dimensions {}x{} overflow u64 byte length",
                width.get(),
                header.height
            ))
        })?;

        if actual_len != expected_len {
            return Err(StitchError::CorruptStripStore(format!(
                "strip store length mismatch: expected {expected_len} bytes for {}x{}, found {actual_len}",
                width.get(),
                header.height
            )));
        }

        Ok(Self {
            store,
            width,
            height: header.height,
            limits: StripLimits::default(),
            state: StoreState::Finalized,
        })
    }

    /// Appends one or more packed RGB24 scanlines to a writable strip store.
    ///
    /// Validates alignment, `u64` byte offsets, `max_height_px`, and `max_bytes` **before**
    /// issuing any write so rejected appends never mutate the backing store.
    pub fn append_rows(&mut self, rgb_bytes: &[u8]) -> Result<u32, StitchError> {
        if self.state != StoreState::Writable {
            return Err(StitchError::StoreAlreadyFinalized);
        }

        if rgb_bytes.is_empty() {
            return Ok(0);
        }

        let row_bytes = row_stride_bytes(self.width.get())?;
        let byte_len = rgb_bytes.len() as u64;
        if !byte_len.is_multiple_of(row_bytes) {
            let nearest_valid = ((byte_len / row_bytes).saturating_add(1)).saturating_mul(row_bytes);
            return Err(StitchError::InvalidBufferLength {
                expected: nearest_valid,
                actual: byte_len,
            });
        }

        let rows_u64 = byte_len / row_bytes;
        let Ok(rows_to_add) = u32::try_from(rows_u64) else {
            return Err(StitchError::OutputLimitExceeded {
                height: u32::MAX,
                max_height: self.limits.max_height_px,
                projected_bytes: u64::MAX,
                max_bytes: self.limits.max_bytes,
            });
        };

        let Some(next_height) = self.height.checked_add(rows_to_add) else {
            return Err(StitchError::OutputLimitExceeded {
                height: u32::MAX,
                max_height: self.limits.max_height_px,
                projected_bytes: u64::MAX,
                max_bytes: self.limits.max_bytes,
            });
        };

        let projected_bytes = match strip_total_bytes(self.width.get(), next_height) {
            Ok(total) => total,
            Err(StoreError::OffsetOverflow) => {
                return Err(StitchError::OutputLimitExceeded {
                    height: next_height,
                    max_height: self.limits.max_height_px,
                    projected_bytes: u64::MAX,
                    max_bytes: self.limits.max_bytes,
                });
            }
            Err(other) => return Err(other.into()),
        };

        if next_height > self.limits.max_height_px || projected_bytes > self.limits.max_bytes {
            return Err(StitchError::OutputLimitExceeded {
                height: next_height,
                max_height: self.limits.max_height_px,
                projected_bytes,
                max_bytes: self.limits.max_bytes,
            });
        }

        let write_offset = row_byte_offset(self.width.get(), self.height)?;
        self.store.write_all_at(write_offset, rgb_bytes)?;
        self.height = next_height;

        Ok(rows_to_add)
    }

    /// Flushes all scanlines, writes the finalized header with `FLAG_FINALIZED`, and seals the store.
    pub fn finalize(&mut self) -> Result<StripMetadata, StitchError> {
        if self.state != StoreState::Writable {
            return Err(StitchError::StoreAlreadyFinalized);
        }

        let Some(height_nz) = NonZeroU32::new(self.height) else {
            return Err(StitchError::CorruptStripStore(
                "cannot finalize strip store with zero rows".to_owned(),
            ));
        };

        let total_bytes = strip_total_bytes(self.width.get(), height_nz.get())?;

        // Flush payload first and verify exact backing length before stamping FLAG_FINALIZED
        // so a prior partial write error can never be sealed as a valid strip store.
        self.store.flush()?;
        let actual_len = self.store.len()?;
        if actual_len != total_bytes {
            return Err(StitchError::CorruptStripStore(format!(
                "backing store length mismatch before finalize: expected {total_bytes} bytes, found {actual_len}"
            )));
        }

        let final_header = StripHeader {
            version: STRIP_VERSION,
            width: self.width.get(),
            height: height_nz.get(),
            flags: FLAG_FINALIZED,
            reserved: [0u8; 8],
        };
        self.store.write_all_at(0, &final_header.encode())?;
        self.store.flush()?;

        self.state = StoreState::Finalized;

        Ok(StripMetadata {
            width: self.width,
            height: height_nz,
            total_bytes,
        })
    }

    /// Reads `row_count` packed RGB24 scanlines starting at `start_row` into `out`.
    ///
    /// Only permitted on finalized stores. Validates row bounds and exact output slice length.
    pub fn read_rows(
        &mut self,
        start_row: u32,
        row_count: u32,
        out: &mut [u8],
    ) -> Result<(), StitchError> {
        if self.state != StoreState::Finalized {
            return Err(StitchError::CorruptStripStore(
                "cannot read rows from an unfinalized strip store".to_owned(),
            ));
        }

        let Some(end_row) = start_row.checked_add(row_count) else {
            return Err(StitchError::InvalidRowRange {
                start_row,
                row_count,
                total_height: self.height,
            });
        };

        if end_row > self.height {
            return Err(StitchError::InvalidRowRange {
                start_row,
                row_count,
                total_height: self.height,
            });
        }

        let expected_bytes = row_stride_bytes(self.width.get())?
            .checked_mul(u64::from(row_count))
            .ok_or(StoreError::OffsetOverflow)?;
        let actual_bytes = out.len() as u64;
        if actual_bytes != expected_bytes {
            return Err(StitchError::InvalidBufferLength {
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }

        if row_count == 0 {
            return Ok(());
        }

        let offset = row_byte_offset(self.width.get(), start_row)?;
        self.store.read_exact_at(offset, out)?;
        Ok(())
    }

    pub const fn width(&self) -> u32 {
        self.width.get()
    }

    pub const fn width_nz(&self) -> NonZeroU32 {
        self.width
    }

    pub const fn height(&self) -> u32 {
        self.height
    }

    pub const fn row_bytes(&self) -> u64 {
        (self.width.get() as u64) * BYTES_PER_RGB_PIXEL
    }

    pub fn total_bytes(&self) -> Result<u64, StoreError> {
        strip_total_bytes(self.width.get(), self.height)
    }

    pub const fn is_finalized(&self) -> bool {
        matches!(self.state, StoreState::Finalized)
    }

    pub const fn limits(&self) -> StripLimits {
        self.limits
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn into_inner(self) -> S {
        self.store
    }
}

/// In-memory [`ByteStore`] implementation for deterministic unit tests and host tooling.
#[derive(Debug, Default, Clone)]
pub struct MemStore {
    data: Vec<u8>,
    max_bytes: Option<u64>,
}

impl MemStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_bytes(max_bytes: u64) -> Self {
        Self {
            data: Vec::new(),
            max_bytes: Some(max_bytes),
        }
    }

    pub fn from_vec(data: Vec<u8>) -> Self {
        Self {
            data,
            max_bytes: None,
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn into_inner(self) -> Vec<u8> {
        self.data
    }
}

impl ByteStore for MemStore {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
        let len = buf.len() as u64;
        let end = offset.checked_add(len).ok_or(StoreError::OffsetOverflow)?;
        if end > self.data.len() as u64 {
            return Err(StoreError::UnexpectedEof);
        }

        let start_idx = usize::try_from(offset).map_err(|_| StoreError::OffsetOverflow)?;
        let end_idx = usize::try_from(end).map_err(|_| StoreError::OffsetOverflow)?;
        buf.copy_from_slice(&self.data[start_idx..end_idx]);
        Ok(())
    }

    fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
        let len = buf.len() as u64;
        let end = offset.checked_add(len).ok_or(StoreError::OffsetOverflow)?;
        if let Some(limit) = self.max_bytes
            && end > limit
        {
            return Err(StoreError::QuotaExceeded);
        }

        let start_idx = usize::try_from(offset).map_err(|_| StoreError::OffsetOverflow)?;
        let end_idx = usize::try_from(end).map_err(|_| StoreError::OffsetOverflow)?;
        if end_idx > self.data.len() {
            self.data.resize(end_idx, 0);
        }
        self.data[start_idx..end_idx].copy_from_slice(buf);
        Ok(())
    }

    fn len(&mut self) -> Result<u64, StoreError> {
        Ok(self.data.len() as u64)
    }

    fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
        if let Some(limit) = self.max_bytes
            && len > limit
        {
            return Err(StoreError::QuotaExceeded);
        }
        let new_len = usize::try_from(len).map_err(|_| StoreError::OffsetOverflow)?;
        self.data.resize(new_len, 0);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        Ok(())
    }
}

/// Native `std::fs::File`-backed [`ByteStore`] for host integration tests.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub struct FileStore {
    file: std::fs::File,
}

#[cfg(not(target_arch = "wasm32"))]
impl FileStore {
    pub fn new(file: std::fs::File) -> Self {
        Self { file }
    }

    pub fn into_inner(self) -> std::fs::File {
        self.file
    }

    fn map_io_err(err: std::io::Error) -> StoreError {
        match err.kind() {
            std::io::ErrorKind::UnexpectedEof => StoreError::UnexpectedEof,
            std::io::ErrorKind::WriteZero => StoreError::WriteZero,
            std::io::ErrorKind::StorageFull => StoreError::QuotaExceeded,
            _ => StoreError::Io(err.to_string()),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ByteStore for FileStore {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
        use std::io::{Read, Seek, SeekFrom};

        offset
            .checked_add(buf.len() as u64)
            .ok_or(StoreError::OffsetOverflow)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(Self::map_io_err)?;
        self.file.read_exact(buf).map_err(Self::map_io_err)
    }

    fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
        use std::io::{Seek, SeekFrom, Write};

        offset
            .checked_add(buf.len() as u64)
            .ok_or(StoreError::OffsetOverflow)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(Self::map_io_err)?;
        self.file.write_all(buf).map_err(Self::map_io_err)
    }

    fn len(&mut self) -> Result<u64, StoreError> {
        self.file
            .metadata()
            .map(|m| m.len())
            .map_err(Self::map_io_err)
    }

    fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
        self.file.set_len(len).map_err(Self::map_io_err)
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        use std::io::Write;
        self.file.flush().map_err(Self::map_io_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::MAX_STITCHED_HEIGHT_PX;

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
                && self.read_calls == n
            {
                return Err(err.clone());
            }
            self.inner.read_exact_at(offset, buf)
        }

        fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
            self.write_calls += 1;
            if let Some((n, ref err)) = self.fail_write_on_call
                && self.write_calls == n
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
                && self.flush_calls == n
            {
                return Err(err.clone());
            }
            self.inner.flush()
        }
    }

    fn make_row(width: u32, seed: u8) -> Vec<u8> {
        let mut row = Vec::with_capacity((width as usize) * 3);
        for x in 0..width {
            let v = seed.wrapping_add((x & 0xff) as u8);
            row.push(v);
            row.push(v.wrapping_mul(3));
            row.push(v ^ 0x5a);
        }
        row
    }

    #[test]
    fn header_exact_32_byte_layout_roundtrip() {
        let header = StripHeader {
            version: STRIP_VERSION,
            width: 0x1122_3344,
            height: 0x5566_7788,
            flags: FLAG_FINALIZED,
            reserved: [0u8; 8],
        };

        let encoded = header.encode();
        assert_eq!(encoded.len(), STRIP_HEADER_BYTES as usize);
        assert_eq!(&encoded[0..8], b"SSTRP001");
        assert_eq!(&encoded[8..12], &1u32.to_le_bytes());
        assert_eq!(&encoded[12..16], &0x1122_3344u32.to_le_bytes());
        assert_eq!(&encoded[16..20], &0x5566_7788u32.to_le_bytes());
        assert_eq!(&encoded[20..24], &FLAG_FINALIZED.to_le_bytes());
        assert_eq!(&encoded[24..32], &[0u8; 8]);

        let decoded = StripHeader::decode(&encoded).expect("valid header should decode");
        assert_eq!(decoded, header);
    }

    #[test]
    fn checked_u64_offset_math_and_overflow() {
        assert_eq!(row_stride_bytes(1170), Ok(3510));
        assert_eq!(strip_data_bytes(1170, 100), Ok(351_000));
        assert_eq!(strip_total_bytes(1170, 100), Ok(351_032));
        assert_eq!(row_byte_offset(1170, 0), Ok(32));
        assert_eq!(row_byte_offset(1170, 10), Ok(35_132));

        // Values exceeding 32-bit usize (> 4 GiB) work cleanly in u64.
        assert_eq!(
            row_byte_offset(10_000, 200_000),
            Ok(32 + 10_000u64 * 3 * 200_000u64)
        );

        // width = u32::MAX, height = u32::MAX overflows u64 -> OffsetOverflow.
        assert_eq!(
            strip_data_bytes(u32::MAX, u32::MAX),
            Err(StoreError::OffsetOverflow)
        );
        assert_eq!(
            strip_total_bytes(u32::MAX, u32::MAX),
            Err(StoreError::OffsetOverflow)
        );
        assert_eq!(
            row_byte_offset(u32::MAX, u32::MAX),
            Err(StoreError::OffsetOverflow)
        );
    }

    #[test]
    fn create_append_finalize_reopen_and_read_rows() {
        let width = NonZeroU32::new(4).unwrap();
        let mut store = RgbStripStore::create(MemStore::new(), width, StripLimits::default())
            .expect("create should succeed");

        // Initial unfinalized state: 32-byte header on disk, height 0.
        assert!(!store.is_finalized());
        assert_eq!(store.width(), 4);
        assert_eq!(store.height(), 0);
        assert_eq!(store.row_bytes(), 12);
        assert_eq!(store.store().as_slice().len(), 32);

        // Empty append is a valid no-op.
        assert_eq!(store.append_rows(&[]).unwrap(), 0);
        assert_eq!(store.height(), 0);

        // Reading before finalize fails closed.
        let mut scratch = vec![0u8; 12];
        assert!(matches!(
            store.read_rows(0, 1, &mut scratch),
            Err(StitchError::CorruptStripStore(_))
        ));

        // Append single row, then multiple rows.
        let r0 = make_row(4, 10);
        let r1 = make_row(4, 20);
        let r2 = make_row(4, 30);
        assert_eq!(store.append_rows(&r0).unwrap(), 1);
        let mut batch = Vec::new();
        batch.extend_from_slice(&r1);
        batch.extend_from_slice(&r2);
        assert_eq!(store.append_rows(&batch).unwrap(), 2);
        assert_eq!(store.height(), 3);

        let meta = store.finalize().expect("finalize should succeed");
        assert!(store.is_finalized());
        assert_eq!(meta.width, width);
        assert_eq!(meta.height.get(), 3);
        assert_eq!(meta.total_bytes, 32 + 3 * 12);

        // Appending or finalizing again after finalize fails closed.
        assert_eq!(
            store.append_rows(&r0),
            Err(StitchError::StoreAlreadyFinalized)
        );
        assert_eq!(store.append_rows(&[]), Err(StitchError::StoreAlreadyFinalized));
        assert_eq!(store.finalize(), Err(StitchError::StoreAlreadyFinalized));

        // Reopen from raw backing bytes and verify every slice read.
        let raw_backing = store.into_inner();
        let mut reader =
            RgbStripStore::open_finalized(raw_backing).expect("finalized store should open");
        assert_eq!(reader.width(), 4);
        assert_eq!(reader.height(), 3);

        // Zero-row read at valid offset is a no-op.
        reader.read_rows(3, 0, &mut []).expect("0-row read at end valid");

        // Single row reads.
        reader.read_rows(0, 1, &mut scratch).unwrap();
        assert_eq!(scratch, r0);
        reader.read_rows(2, 1, &mut scratch).unwrap();
        assert_eq!(scratch, r2);

        // Multi-row read.
        let mut two_rows = vec![0u8; 24];
        reader.read_rows(1, 2, &mut two_rows).unwrap();
        assert_eq!(&two_rows[0..12], r1.as_slice());
        assert_eq!(&two_rows[12..24], r2.as_slice());

        // Out-of-bounds and wrong buffer size reads fail closed.
        assert!(matches!(
            reader.read_rows(3, 1, &mut scratch),
            Err(StitchError::InvalidRowRange { .. })
        ));
        assert!(matches!(
            reader.read_rows(u32::MAX, 1, &mut scratch),
            Err(StitchError::InvalidRowRange { .. })
        ));
        let mut short = vec![0u8; 11];
        assert_eq!(
            reader.read_rows(0, 1, &mut short),
            Err(StitchError::InvalidBufferLength {
                expected: 12,
                actual: 11,
            })
        );
    }

    #[test]
    fn finalize_empty_store_fails_closed() {
        let width = NonZeroU32::new(4).unwrap();
        let mut store = RgbStripStore::create(MemStore::new(), width, StripLimits::default())
            .expect("create should succeed");
        assert!(matches!(
            store.finalize(),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(!store.is_finalized());
    }

    #[test]
    fn pre_append_rejections_leave_store_unchanged() {
        let width = NonZeroU32::new(4).unwrap(); // 12 bytes/row
        let limits = StripLimits {
            max_height_px: 3,
            max_bytes: 32 + 24, // allows at most 2 rows (56 bytes)
        };
        let mut store =
            RgbStripStore::create(MemStore::new(), width, limits).expect("create valid");

        let r0 = make_row(4, 1);
        store.append_rows(&r0).unwrap();
        let len_after_r0 = store.store().as_slice().len();
        assert_eq!(len_after_r0, 44);

        // Unaligned buffer rejected before writing.
        assert!(matches!(
            store.append_rows(&[0u8; 5]),
            Err(StitchError::InvalidBufferLength { .. })
        ));
        assert_eq!(store.store().as_slice().len(), len_after_r0);
        assert_eq!(store.height(), 1);

        // Exceeding max_bytes (2 more rows => 32 + 36 = 68 > 56) rejected before writing.
        let mut two_rows = make_row(4, 2);
        two_rows.extend_from_slice(&make_row(4, 3));
        assert_eq!(
            store.append_rows(&two_rows),
            Err(StitchError::OutputLimitExceeded {
                height: 3,
                max_height: 3,
                projected_bytes: 68,
                max_bytes: 56,
            })
        );
        assert_eq!(store.store().as_slice().len(), len_after_r0);
        assert_eq!(store.height(), 1);

        // Exactly hitting max_bytes (1 more row => 56 bytes) succeeds.
        store.append_rows(&make_row(4, 2)).unwrap();
        assert_eq!(store.height(), 2);
        assert_eq!(store.store().as_slice().len(), 56);

        // Exceeding max_height_px with generous byte ceiling rejected before writing.
        let height_limits = StripLimits {
            max_height_px: 2,
            max_bytes: 1024,
        };
        let mut hstore =
            RgbStripStore::create(MemStore::new(), width, height_limits).expect("create valid");
        hstore.append_rows(&two_rows).unwrap();
        assert_eq!(hstore.store().as_slice().len(), 56);
        assert_eq!(
            hstore.append_rows(&r0),
            Err(StitchError::OutputLimitExceeded {
                height: 3,
                max_height: 2,
                projected_bytes: 68,
                max_bytes: 1024,
            })
        );
        assert_eq!(hstore.store().as_slice().len(), 56);
        assert_eq!(hstore.height(), 2);

        // Default height limit constant sanity check.
        assert_eq!(StripLimits::default().max_height_px, MAX_STITCHED_HEIGHT_PX);
    }

    #[test]
    fn open_finalized_rejects_corrupt_unfinalized_and_mismatched_stores() {
        let width = NonZeroU32::new(4).unwrap();
        let mut writer = RgbStripStore::create(MemStore::new(), width, StripLimits::default())
            .expect("create valid");
        writer.append_rows(&make_row(4, 7)).unwrap();

        // 1. Unfinalized (crash before finalize) fails closed.
        let unfinalized_bytes = writer.store().as_slice().to_vec();
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(unfinalized_bytes)),
            Err(StitchError::CorruptStripStore(_))
        ));

        writer.finalize().unwrap();
        let valid_bytes = writer.into_inner().into_inner();

        // 2. Truncated header (< 32 bytes).
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(valid_bytes[..31].to_vec())),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 3. Wrong magic bytes.
        let mut bad_magic = valid_bytes.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(bad_magic)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 4. Unsupported version.
        let mut bad_version = valid_bytes.clone();
        bad_version[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(bad_version)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 5. Unknown flags bit.
        let mut bad_flags = valid_bytes.clone();
        bad_flags[20..24].copy_from_slice(&(FLAG_FINALIZED | (1 << 7)).to_le_bytes());
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(bad_flags)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 6. Non-zero reserved bytes.
        let mut bad_reserved = valid_bytes.clone();
        bad_reserved[31] = 1;
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(bad_reserved)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 7. Zero width or zero height in header.
        let mut zero_width = valid_bytes.clone();
        zero_width[12..16].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(zero_width)),
            Err(StitchError::CorruptStripStore(_))
        ));

        let mut zero_height = valid_bytes.clone();
        zero_height[16..20].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(zero_height)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 8. Truncated pixel payload (1 byte missing).
        let mut truncated = valid_bytes.clone();
        truncated.pop();
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(truncated)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 9. Extra trailing byte.
        let mut trailing = valid_bytes.clone();
        trailing.push(0);
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(trailing)),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 10. Overflowing width * height in header (u32::MAX x u32::MAX).
        let mut overflow_hdr = valid_bytes;
        overflow_hdr[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        overflow_hdr[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            RgbStripStore::open_finalized(MemStore::from_vec(overflow_hdr)),
            Err(StitchError::CorruptStripStore(_))
        ));
    }

    #[test]
    fn fault_injecting_store_propagates_quota_eof_writezero_and_io() {
        let width = NonZeroU32::new(4).unwrap();

        // QuotaExceeded on backing store maps to StorageQuotaExceeded.
        let mut quota_store =
            RgbStripStore::create(MemStore::with_max_bytes(40), width, StripLimits::default())
                .expect("32-byte header fits in 40 bytes");
        assert_eq!(
            quota_store.append_rows(&make_row(4, 1)),
            Err(StitchError::StorageQuotaExceeded)
        );
        assert_eq!(quota_store.height(), 0);

        // WriteZero on append_rows maps to StorageIoError(WriteZero) and leaves height unchanged.
        let mut wz = FaultStore::new(MemStore::new());
        wz.fail_write_on_call = Some((2, StoreError::WriteZero)); // call 1 is initial header
        let mut wz_strip =
            RgbStripStore::create(wz, width, StripLimits::default()).expect("header write succeeds");
        assert_eq!(
            wz_strip.append_rows(&make_row(4, 1)),
            Err(StitchError::StorageIoError(StoreError::WriteZero))
        );
        assert_eq!(wz_strip.height(), 0);

        // Flush failure during finalize leaves store unfinalized.
        let mut fl = FaultStore::new(MemStore::new());
        fl.fail_flush_on_call = Some((2, StoreError::Io("disk flush failed".to_owned()))); // call 1 is create()
        let mut fl_strip =
            RgbStripStore::create(fl, width, StripLimits::default()).expect("create succeeds");
        fl_strip.append_rows(&make_row(4, 1)).unwrap();
        assert_eq!(
            fl_strip.finalize(),
            Err(StitchError::StorageIoError(StoreError::Io(
                "disk flush failed".to_owned()
            )))
        );
        assert!(!fl_strip.is_finalized());

        // UnexpectedEof during read_rows propagates cleanly.
        let mut ok_strip =
            RgbStripStore::create(MemStore::new(), width, StripLimits::default()).unwrap();
        ok_strip.append_rows(&make_row(4, 9)).unwrap();
        ok_strip.finalize().unwrap();
        let backing = ok_strip.into_inner();

        let mut eof_fault = FaultStore::new(backing);
        eof_fault.fail_read_on_call = Some((2, StoreError::UnexpectedEof)); // call 1 is open_finalized header read
        let mut reader = RgbStripStore::open_finalized(eof_fault).expect("header read succeeds");
        let mut out = vec![0u8; 12];
        assert_eq!(
            reader.read_rows(0, 1, &mut out),
            Err(StitchError::StorageIoError(StoreError::UnexpectedEof))
        );
    }

    #[test]
    fn create_limit_boundaries() {
        let width = NonZeroU32::new(4).unwrap();

        // max_bytes == STRIP_HEADER_BYTES - 1 (31) fails fast before touching store.
        let err_31 = RgbStripStore::create(
            MemStore::new(),
            width,
            StripLimits {
                max_height_px: 10,
                max_bytes: STRIP_HEADER_BYTES - 1,
            },
        )
        .unwrap_err();
        assert_eq!(
            err_31,
            StitchError::OutputLimitExceeded {
                height: 0,
                max_height: 10,
                projected_bytes: STRIP_HEADER_BYTES,
                max_bytes: STRIP_HEADER_BYTES - 1,
            }
        );

        // max_bytes == STRIP_HEADER_BYTES (32) succeeds for create.
        let ok_32 = RgbStripStore::create(
            MemStore::new(),
            width,
            StripLimits {
                max_height_px: 10,
                max_bytes: STRIP_HEADER_BYTES,
            },
        )
        .expect("32-byte limit allows header creation");
        assert_eq!(ok_32.store().as_slice().len(), STRIP_HEADER_BYTES as usize);

        // max_height_px == 0 fails fast.
        let err_zero_h = RgbStripStore::create(
            MemStore::new(),
            width,
            StripLimits {
                max_height_px: 0,
                max_bytes: 1024,
            },
        )
        .unwrap_err();
        assert_eq!(
            err_zero_h,
            StitchError::OutputLimitExceeded {
                height: 0,
                max_height: 0,
                projected_bytes: STRIP_HEADER_BYTES,
                max_bytes: 1024,
            }
        );
    }

    #[test]
    fn mem_store_offset_overflow() {
        let mut store = MemStore::new();
        let mut buf = [0u8; 1];
        assert_eq!(
            store.read_exact_at(u64::MAX, &mut buf),
            Err(StoreError::OffsetOverflow)
        );
        assert_eq!(
            store.write_all_at(u64::MAX, &[0xaa]),
            Err(StoreError::OffsetOverflow)
        );
    }

    #[test]
    fn finalize_fails_closed_after_partial_write_error() {
        struct PartialWriteStore {
            inner: MemStore,
            write_calls: usize,
        }

        impl ByteStore for PartialWriteStore {
            fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
                self.inner.read_exact_at(offset, buf)
            }

            fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
                self.write_calls += 1;
                if self.write_calls == 3 {
                    // Simulate partial write of half a row before failing with WriteZero.
                    self.inner.write_all_at(offset, &buf[..buf.len() / 2])?;
                    return Err(StoreError::WriteZero);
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
                self.inner.flush()
            }
        }

        let width = NonZeroU32::new(4).unwrap(); // 12 bytes/row
        let partial = PartialWriteStore {
            inner: MemStore::new(),
            write_calls: 0,
        };
        let mut store =
            RgbStripStore::create(partial, width, StripLimits::default()).expect("create ok");

        // Call 2: first row succeeds (length becomes 44).
        store.append_rows(&make_row(4, 1)).unwrap();
        assert_eq!(store.height(), 1);

        // Call 3: second row writes 6 partial bytes then errors (length becomes 50, height stays 1).
        assert_eq!(
            store.append_rows(&make_row(4, 2)),
            Err(StitchError::StorageIoError(StoreError::WriteZero))
        );
        assert_eq!(store.height(), 1);
        assert_eq!(store.store().inner.as_slice().len(), 50);

        // Finalize must detect actual_len (50) != total_bytes (44) and fail closed without setting FLAG_FINALIZED.
        assert!(matches!(
            store.finalize(),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(!store.is_finalized());

        let raw_hdr: [u8; 32] = store.store().inner.as_slice()[0..32].try_into().unwrap();
        let hdr = StripHeader::decode(&raw_hdr).expect("header still readable");
        assert_eq!(hdr.flags & FLAG_FINALIZED, 0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn file_store_roundtrip_on_isolated_temp_file() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        struct TempFileGuard(std::path::PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let unique = format!(
            "scrollstitch-strip-test-{}-{}-{}.rgb",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let guard = TempFileGuard(std::env::temp_dir().join(unique));

        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&guard.0)
            .expect("temp file create_new");

        let width = NonZeroU32::new(5).unwrap();
        let row0 = make_row(5, 11);
        let row1 = make_row(5, 22);

        let mut writer = RgbStripStore::create(FileStore::new(file), width, StripLimits::default())
            .expect("create ok");
        writer.append_rows(&row0).unwrap();
        writer.append_rows(&row1).unwrap();
        let meta = writer.finalize().unwrap();
        assert_eq!(meta.height.get(), 2);

        let mut reader = RgbStripStore::open_finalized(writer.into_inner()).unwrap();
        let mut buf = vec![0u8; 30];
        reader.read_rows(0, 2, &mut buf).unwrap();
        assert_eq!(&buf[0..15], row0.as_slice());
        assert_eq!(&buf[15..30], row1.as_slice());
    }
}
