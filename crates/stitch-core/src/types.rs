use std::error::Error;
use std::fmt;
use std::num::NonZeroU32;

/// Maximum pixel area permitted for a single decoded video frame (`<= 16M` px to stay
/// safely within iOS Safari's `16,777,216` px `<canvas>` / `OffscreenCanvas` limit).
pub const MAX_FRAME_PIXELS: u64 = 16_000_000;

/// Minimum active vertical scroll band height in pixels (`crop.bottom - crop.top`).
pub const MIN_ACTIVE_BAND_PX: u32 = 64;

/// Maximum stitched output height in pixels before Stage 1 aborts fail-closed.
pub const MAX_STITCHED_HEIGHT_PX: u32 = 200_000;

/// Maximum OPFS strip storage budget in bytes (1 GiB).
pub const MAX_OPFS_BYTES: u64 = 1024 * 1024 * 1024;

/// Hard JPEG `SOF0` 16-bit dimension limit.
pub const JPEG_MAX_DIMENSION: u32 = 65_535;

/// Packed RGB24 storage footprint per pixel.
pub const BYTES_PER_RGB_PIXEL: u64 = 3;

/// Packed RGBA32 footprint per pixel.
pub const BYTES_PER_RGBA_PIXEL: u64 = 4;

/// Minimum vertical overlap in pixels required for fine 2D NCC scroll matching.
pub const MIN_OVERLAP_PX: u32 = 32;

/// Low-level errors returned by a [`crate::store::ByteStore`] implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoreError {
    Io(String),
    UnexpectedEof,
    WriteZero,
    QuotaExceeded,
    OffsetOverflow,
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "storage I/O error: {msg}"),
            Self::UnexpectedEof => write!(f, "unexpected end of storage stream"),
            Self::WriteZero => write!(f, "storage write made zero progress"),
            Self::QuotaExceeded => write!(f, "storage quota exceeded"),
            Self::OffsetOverflow => write!(f, "storage byte offset overflow"),
        }
    }
}

impl Error for StoreError {}

/// Exhaustive typed domain errors covering all failure conditions across `stitch-core`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StitchError {
    UnsupportedBrowser(String),
    StorageUnavailable(String),
    UnsupportedMedia(String),
    FrameDimensionsUnsupported {
        width: u32,
        height: u32,
        max_pixels: u64,
    },
    ResolutionChangedMidStream {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    DecodeError(String),
    InvalidCropBand {
        top: u32,
        bottom: u32,
        frame_height: u32,
        min_active_band_px: u32,
    },
    InvalidTrimRange {
        start_us: u64,
        end_us: u64,
        duration_us: u64,
    },
    InsufficientFramesInTrimRange {
        frame_count: u32,
    },
    InvalidJpegQuality {
        quality: u8,
    },
    InvalidDimension {
        width: u32,
        height: u32,
    },
    NoScrollDetected,
    UnmatchableVideo {
        confident_matches: u32,
        gap_count: u32,
    },
    JpegDimensionLimitExceeded {
        width: u32,
        height: u32,
        max_dimension: u32,
    },
    OutputLimitExceeded {
        height: u32,
        max_height: u32,
        projected_bytes: u64,
        max_bytes: u64,
    },
    StorageQuotaExceeded,
    StorageIoError(StoreError),
    CorruptStripStore(String),
    InvalidBufferLength {
        expected: u64,
        actual: u64,
    },
    InvalidRowRange {
        start_row: u32,
        row_count: u32,
        total_height: u32,
    },
    StoreAlreadyFinalized,
    EncodeError(String),
    InvalidConfig(String),
    InsufficientMovingFramesForBackground {
        found: u32,
        required: u32,
    },
    Cancelled,
}

impl StitchError {
    /// Stable machine-readable error code mapped 1-to-1 across the WASM/JS boundary.
    pub const fn error_code(&self) -> &'static str {
        match self {
            Self::UnsupportedBrowser(_) => "UNSUPPORTED_BROWSER",
            Self::StorageUnavailable(_) => "STORAGE_UNAVAILABLE",
            Self::UnsupportedMedia(_) => "UNSUPPORTED_MEDIA",
            Self::FrameDimensionsUnsupported { .. } => "FRAME_DIMENSIONS_UNSUPPORTED",
            Self::ResolutionChangedMidStream { .. } => "RESOLUTION_CHANGED_MID_STREAM",
            Self::DecodeError(_) => "DECODE_ERROR",
            Self::InvalidCropBand { .. } => "INVALID_CROP_BAND",
            Self::InvalidTrimRange { .. } => "INVALID_TRIM_RANGE",
            Self::InsufficientFramesInTrimRange { .. } => "INSUFFICIENT_FRAMES_IN_TRIM_RANGE",
            Self::InvalidJpegQuality { .. } => "INVALID_JPEG_QUALITY",
            Self::InvalidDimension { .. } => "INVALID_DIMENSION",
            Self::NoScrollDetected => "NO_SCROLL_DETECTED",
            Self::UnmatchableVideo { .. } => "UNMATCHABLE_VIDEO",
            Self::JpegDimensionLimitExceeded { .. } => "JPEG_DIMENSION_LIMIT_EXCEEDED",
            Self::OutputLimitExceeded { .. } => "OUTPUT_LIMIT_EXCEEDED",
            Self::StorageQuotaExceeded => "STORAGE_QUOTA_EXCEEDED",
            Self::StorageIoError(_) => "STORAGE_IO_ERROR",
            Self::CorruptStripStore(_) => "CORRUPT_STRIP_STORE",
            Self::InvalidBufferLength { .. } => "INVALID_BUFFER_LENGTH",
            Self::InvalidRowRange { .. } => "INVALID_ROW_RANGE",
            Self::StoreAlreadyFinalized => "STORE_ALREADY_FINALIZED",
            Self::EncodeError(_) => "ENCODE_ERROR",
            Self::InvalidConfig(_) => "INVALID_CONFIG",
            Self::InsufficientMovingFramesForBackground { .. } => {
                "INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND"
            }
            Self::Cancelled => "CANCELLED",
        }
    }
}

impl From<StoreError> for StitchError {
    fn from(err: StoreError) -> Self {
        match err {
            StoreError::QuotaExceeded => Self::StorageQuotaExceeded,
            other => Self::StorageIoError(other),
        }
    }
}

impl fmt::Display for StitchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedBrowser(msg) => write!(f, "unsupported browser capability: {msg}"),
            Self::StorageUnavailable(msg) => write!(f, "OPFS storage unavailable: {msg}"),
            Self::UnsupportedMedia(msg) => write!(f, "unsupported media: {msg}"),
            Self::FrameDimensionsUnsupported {
                width,
                height,
                max_pixels,
            } => write!(
                f,
                "unsupported frame dimensions {width}x{height} (max pixels: {max_pixels})"
            ),
            Self::ResolutionChangedMidStream {
                expected_width,
                expected_height,
                actual_width,
                actual_height,
            } => write!(
                f,
                "video resolution changed mid-stream from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
            ),
            Self::DecodeError(msg) => write!(f, "video decode error: {msg}"),
            Self::InvalidCropBand {
                top,
                bottom,
                frame_height,
                min_active_band_px,
            } => write!(
                f,
                "invalid crop band [{top}..{bottom}] for frame height {frame_height} (minimum active height: {min_active_band_px}px)"
            ),
            Self::InvalidTrimRange {
                start_us,
                end_us,
                duration_us,
            } => write!(
                f,
                "invalid trim range [{start_us}..{end_us}] for duration {duration_us}us"
            ),
            Self::InsufficientFramesInTrimRange { frame_count } => write!(
                f,
                "trimmed range yielded only {frame_count} decodable frame(s); at least 2 are required"
            ),
            Self::InvalidJpegQuality { quality } => {
                write!(f, "invalid JPEG quality {quality}; expected 1..=100")
            }
            Self::InvalidDimension { width, height } => {
                write!(f, "invalid zero image dimension {width}x{height}")
            }
            Self::NoScrollDetected => write!(f, "no vertical scroll progression detected"),
            Self::UnmatchableVideo {
                confident_matches,
                gap_count,
            } => write!(
                f,
                "video could not be reliably stitched (confident matches: {confident_matches}, gaps: {gap_count})"
            ),
            Self::JpegDimensionLimitExceeded {
                width,
                height,
                max_dimension,
            } => write!(
                f,
                "JPEG output dimensions {width}x{height} exceed the {max_dimension}px limit; select a smaller scale or PNG"
            ),
            Self::OutputLimitExceeded {
                height,
                max_height,
                projected_bytes,
                max_bytes,
            } => write!(
                f,
                "stitched output limit exceeded (height {height}/{max_height}px, bytes {projected_bytes}/{max_bytes})"
            ),
            Self::StorageQuotaExceeded => write!(f, "browser storage quota exceeded"),
            Self::StorageIoError(err) => write!(f, "storage I/O failure: {err}"),
            Self::CorruptStripStore(msg) => write!(f, "corrupt strip store: {msg}"),
            Self::InvalidBufferLength { expected, actual } => {
                write!(f, "invalid buffer length: expected {expected} bytes, got {actual}")
            }
            Self::InvalidRowRange {
                start_row,
                row_count,
                total_height,
            } => write!(
                f,
                "row range [{start_row}..+{row_count}] out of bounds for height {total_height}"
            ),
            Self::StoreAlreadyFinalized => {
                write!(f, "cannot append rows after strip store has been finalized")
            }
            Self::EncodeError(msg) => write!(f, "image encode error: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::InsufficientMovingFramesForBackground { found, required } => write!(
                f,
                "insufficient distinct moving frames for background extraction (found {found}, required at least {required})"
            ),
            Self::Cancelled => write!(f, "operation cancelled"),
        }
    }
}

impl Error for StitchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::StorageIoError(err) => Some(err),
            _ => None,
        }
    }
}

/// Validated non-zero video frame geometry within [`MAX_FRAME_PIXELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameDims {
    width: NonZeroU32,
    height: NonZeroU32,
}

impl FrameDims {
    /// Parses and validates frame dimensions once at the system boundary.
    pub fn new(width: u32, height: u32) -> Result<Self, StitchError> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(StitchError::FrameDimensionsUnsupported {
                width,
                height,
                max_pixels: MAX_FRAME_PIXELS,
            });
        };

        let pixels = u64::from(w.get()) * u64::from(h.get());
        if pixels > MAX_FRAME_PIXELS {
            return Err(StitchError::FrameDimensionsUnsupported {
                width,
                height,
                max_pixels: MAX_FRAME_PIXELS,
            });
        }

        Ok(Self {
            width: w,
            height: h,
        })
    }

    pub const fn width(self) -> u32 {
        self.width.get()
    }

    pub const fn height(self) -> u32 {
        self.height.get()
    }

    pub const fn width_nz(self) -> NonZeroU32 {
        self.width
    }

    pub const fn height_nz(self) -> NonZeroU32 {
        self.height
    }

    /// Total pixels in one frame (`<= MAX_FRAME_PIXELS`).
    pub const fn pixel_count(self) -> u64 {
        (self.width.get() as u64) * (self.height.get() as u64)
    }

    /// Byte length of one packed RGB24 scanline (`width * 3`).
    pub const fn rgb_row_bytes(self) -> u64 {
        (self.width.get() as u64) * BYTES_PER_RGB_PIXEL
    }

    /// Fallible `usize` conversion of [`Self::rgb_row_bytes`] for 32-bit `wasm32` safety.
    pub fn rgb_row_bytes_usize(self) -> Result<usize, StitchError> {
        usize::try_from(self.rgb_row_bytes()).map_err(|_| StitchError::StorageIoError(StoreError::OffsetOverflow))
    }

    /// Total byte length of a full RGB24 frame.
    pub const fn rgb_frame_bytes(self) -> u64 {
        self.pixel_count() * BYTES_PER_RGB_PIXEL
    }

    /// Byte length of one packed RGBA32 scanline (`width * 4`).
    pub const fn rgba_row_bytes(self) -> u64 {
        (self.width.get() as u64) * BYTES_PER_RGBA_PIXEL
    }

    /// Total byte length of a full RGBA32 frame.
    pub const fn rgba_frame_bytes(self) -> u64 {
        self.pixel_count() * BYTES_PER_RGBA_PIXEL
    }
}

/// Validated active scrolling vertical band `[top..bottom)` within `[0..frame_height)`.
///
/// Explicitly permits `top == 0` and/or `bottom == frame_height` for chrome-free recordings
/// while guaranteeing `bottom - top >= MIN_ACTIVE_BAND_PX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CropBand {
    top: u32,
    bottom: u32,
    frame_height: u32,
}

impl CropBand {
    pub fn new(top: u32, bottom: u32, frame_height: u32) -> Result<Self, StitchError> {
        if top >= bottom || bottom > frame_height || (bottom - top) < MIN_ACTIVE_BAND_PX {
            return Err(StitchError::InvalidCropBand {
                top,
                bottom,
                frame_height,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            });
        }

        Ok(Self {
            top,
            bottom,
            frame_height,
        })
    }

    /// Convenience constructor for a chrome-free full-height band `[0..frame_height)`.
    pub fn full_frame(frame_height: u32) -> Result<Self, StitchError> {
        Self::new(0, frame_height, frame_height)
    }

    pub const fn top(self) -> u32 {
        self.top
    }

    pub const fn bottom(self) -> u32 {
        self.bottom
    }

    pub const fn frame_height(self) -> u32 {
        self.frame_height
    }

    pub const fn active_height(self) -> u32 {
        self.bottom - self.top
    }

    pub const fn top_chrome_height(self) -> u32 {
        self.top
    }

    pub const fn bottom_chrome_height(self) -> u32 {
        self.frame_height - self.bottom
    }
}

/// Validated video trim window `[start_us..end_us]` within `[0..duration_us]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TrimRange {
    start_us: u64,
    end_us: u64,
    duration_us: u64,
}

impl TrimRange {
    pub fn new(start_us: u64, end_us: u64, duration_us: u64) -> Result<Self, StitchError> {
        if start_us >= end_us || end_us > duration_us {
            return Err(StitchError::InvalidTrimRange {
                start_us,
                end_us,
                duration_us,
            });
        }

        Ok(Self {
            start_us,
            end_us,
            duration_us,
        })
    }

    pub fn full_duration(duration_us: u64) -> Result<Self, StitchError> {
        Self::new(0, duration_us, duration_us)
    }

    pub const fn start_us(self) -> u64 {
        self.start_us
    }

    pub const fn end_us(self) -> u64 {
        self.end_us
    }

    pub const fn duration_us(self) -> u64 {
        self.duration_us
    }

    pub const fn trimmed_duration_us(self) -> u64 {
        self.end_us - self.start_us
    }
}

/// Supported export scale presets using exact rational box downscaling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalePreset {
    Full,
    ThreeQuarters,
    Half,
    Quarter,
}

impl ScalePreset {
    /// Returns the exact rational scale factor `(numerator, denominator)`.
    pub const fn ratio(self) -> (u32, u32) {
        match self {
            Self::Full => (1, 1),
            Self::ThreeQuarters => (3, 4),
            Self::Half => (1, 2),
            Self::Quarter => (1, 4),
        }
    }

    /// Computes a single scaled dimension `((dim * num) / den).max(1)` guaranteed non-zero.
    pub const fn output_dim(self, dim: NonZeroU32) -> NonZeroU32 {
        let (num, den) = self.ratio();
        let scaled = ((dim.get() as u64) * (num as u64)) / (den as u64);
        let clamped = if scaled == 0 { 1 } else { scaled as u32 };
        match NonZeroU32::new(clamped) {
            Some(v) => v,
            None => unreachable!(),
        }
    }

    /// Validates non-zero input dimensions and returns scaled `(width, height)`.
    pub fn output_dims(
        self,
        width: u32,
        height: u32,
    ) -> Result<(NonZeroU32, NonZeroU32), StitchError> {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return Err(StitchError::InvalidDimension { width, height });
        };
        Ok((self.output_dim(w), self.output_dim(h)))
    }
}

/// Validated JPEG quality factor in `1..=100`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JpegQuality(u8);

impl JpegQuality {
    pub const MIN: u8 = 1;
    pub const MAX: u8 = 100;
    pub const DEFAULT: Self = Self(85);

    pub const fn new(quality: u8) -> Result<Self, StitchError> {
        if quality < Self::MIN || quality > Self::MAX {
            return Err(StitchError::InvalidJpegQuality { quality });
        }
        Ok(Self(quality))
    }

    pub const fn get(self) -> u8 {
        self.0
    }
}

/// Supported export image formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExportFormat {
    Png,
    Jpeg { quality: JpegQuality },
}

impl ExportFormat {
    /// Validates output dimensions against format ceilings (e.g. JPEG's `65_535` px limit).
    pub const fn validate_dimensions(self, width: u32, height: u32) -> Result<(), StitchError> {
        if width == 0 || height == 0 {
            return Err(StitchError::InvalidDimension { width, height });
        }

        match self {
            Self::Png => Ok(()),
            Self::Jpeg { .. } => {
                if width > JPEG_MAX_DIMENSION || height > JPEG_MAX_DIMENSION {
                    Err(StitchError::JpegDimensionLimitExceeded {
                        width,
                        height,
                        max_dimension: JPEG_MAX_DIMENSION,
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    pub const fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg { .. } => "image/jpeg",
        }
    }

    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg { .. } => "jpg",
        }
    }
}

/// Configurable height and storage limits enforced before every strip append.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripLimits {
    pub max_height_px: u32,
    pub max_bytes: u64,
}

impl Default for StripLimits {
    fn default() -> Self {
        Self {
            max_height_px: MAX_STITCHED_HEIGHT_PX,
            max_bytes: MAX_OPFS_BYTES,
        }
    }
}

/// Result of aligning a candidate active band against the current stitch anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MatchOutcome {
    Static,
    Matched {
        dy: i32,
        confidence: f32,
        runner_up_confidence: f32,
    },
    LowConfidenceGap {
        best_dy: i32,
        confidence: f32,
    },
}

/// Classification of a committed stitch seam in the output strip.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SeamKind {
    Confident,
    LowConfidenceGap,
}

/// Shared ROI horizontal downscale coordinate layout (Single Source of Truth used by
/// probe frames, `StaticBgLuma`, and `DownscaledBand`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RoiHorizontalLayout {
    source_width: u32,
    margin: u32,
    roi_start: u32,
    roi_width: u32,
    ds_width: u32,
}

impl RoiHorizontalLayout {
    /// Computes the horizontal ROI (excluding left/right 5% scrollbar margin when `source_width >= 40`)
    /// and `4×` horizontally downscaled width.
    pub fn for_width(source_width: u32) -> Result<Self, StitchError> {
        if source_width == 0 {
            return Err(StitchError::InvalidDimension {
                width: 0,
                height: 0,
            });
        }
        let margin = if source_width >= 40 {
            source_width / 20
        } else {
            0
        };
        let roi_start = margin;
        let roi_width = source_width - 2 * margin;
        let ds_width = (roi_width / 4).max(1);
        Ok(Self {
            source_width,
            margin,
            roi_start,
            roi_width,
            ds_width,
        })
    }

    pub const fn source_width(self) -> u32 {
        self.source_width
    }

    pub const fn margin(self) -> u32 {
        self.margin
    }

    pub const fn roi_start(self) -> u32 {
        self.roi_start
    }

    pub const fn roi_width(self) -> u32 {
        self.roi_width
    }

    pub const fn ds_width(self) -> u32 {
        self.ds_width
    }

    /// Total byte length of a `ds_width × height` downscaled luma buffer.
    pub fn luma_len(self, height: u32) -> Result<usize, StitchError> {
        let len_u64 = u64::from(self.ds_width)
            .checked_mul(u64::from(height))
            .ok_or(StitchError::InvalidDimension {
                width: self.ds_width,
                height,
            })?;
        usize::try_from(len_u64).map_err(|_| StitchError::InvalidDimension {
            width: self.ds_width,
            height,
        })
    }
}

/// User-selectable background compositing mode for static-background handling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum BackgroundMode {
    #[default]
    Crossfade,
    Mirror,
    Solid,
}

impl BackgroundMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Crossfade => "crossfade",
            Self::Mirror => "mirror",
            Self::Solid => "solid",
        }
    }

    /// Strictly parses a canonical background mode string; fails fast with [`StitchError::InvalidConfig`].
    pub fn parse_str(raw: &str) -> Result<Self, StitchError> {
        match raw {
            "crossfade" => Ok(Self::Crossfade),
            "mirror" => Ok(Self::Mirror),
            "solid" => Ok(Self::Solid),
            other => Err(StitchError::InvalidConfig(format!(
                "unsupported background mode '{other}'; expected crossfade, mirror, or solid"
            ))),
        }
    }
}

/// Reason why leading or trailing probe frames were auto-trimmed out of the canonical session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TrimReason {
    #[default]
    None,
    GlobalDimming,
    BorderChange,
    BothBordersChanged,
}

impl TrimReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GlobalDimming => "globalDimming",
            Self::BorderChange => "borderChange",
            Self::BothBordersChanged => "bothBordersChanged",
        }
    }
}

/// Consecutive-frame metrics computed during sparse video probing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbePairMetrics {
    pub t0_us: u64,
    pub t1_us: u64,
    pub central_mad: f32,
    pub top_mad: f32,
    pub bottom_mad: f32,
    pub luma_shift: f32,
    pub is_scene_cut: bool,
}

/// Diagnostic metrics at the exact row where top or bottom chrome scanning terminated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChromeStopReason {
    pub y: u32,
    pub pixel_mad: f32,
    pub static_pixel_fraction: f32,
    pub edge_mad: f32,
    pub edge_energy: f32,
}

/// Summary metrics describing static-background detection over the active crop band.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StaticBgSummary {
    pub detected: bool,
    pub coverage_fraction: f32,
    pub bg_spatial_std: f32,
    pub foreground_fraction: f32,
}

/// Telemetry record emitted for each committed stitch seam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeamRecord {
    pub output_y: u32,
    pub frame_index: u32,
    pub timestamp_us: u64,
    pub dy: i32,
    pub confidence: f32,
    pub kind: SeamKind,
    pub seam_source_y: u32,
    pub feather_rows: u32,
    pub seam_jump_ratio: f32,
    pub runner_up_confidence: f32,
}

/// Aggregate numeric telemetry collected during Stage 1 stitching.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StitchStats {
    pub frames_processed: u32,
    pub frames_skipped: u32,
    pub confident_matches: u32,
    pub gap_count: u32,
    pub upward_corrections: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub strip_bytes_written: u64,
    pub mean_confidence: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_dims_boundaries() {
        // Zero dimensions rejected.
        assert_eq!(
            FrameDims::new(0, 100),
            Err(StitchError::FrameDimensionsUnsupported {
                width: 0,
                height: 100,
                max_pixels: MAX_FRAME_PIXELS,
            })
        );
        assert_eq!(
            FrameDims::new(100, 0),
            Err(StitchError::FrameDimensionsUnsupported {
                width: 100,
                height: 0,
                max_pixels: MAX_FRAME_PIXELS,
            })
        );

        // Exact MAX_FRAME_PIXELS (4000 * 4000 = 16_000_000) succeeds.
        let exact = FrameDims::new(4_000, 4_000).expect("exact 16M pixels should succeed");
        assert_eq!(exact.width(), 4_000);
        assert_eq!(exact.height(), 4_000);
        assert_eq!(exact.pixel_count(), MAX_FRAME_PIXELS);
        assert_eq!(exact.rgb_row_bytes(), 12_000);
        assert_eq!(exact.rgb_row_bytes_usize().unwrap(), 12_000);
        assert_eq!(exact.rgb_frame_bytes(), 48_000_000);
        assert_eq!(exact.rgba_row_bytes(), 16_000);
        assert_eq!(exact.rgba_frame_bytes(), 64_000_000);

        // Exact MAX_FRAME_PIXELS + 1 (16_000_001 x 1) fails.
        assert_eq!(
            FrameDims::new(16_000_001, 1),
            Err(StitchError::FrameDimensionsUnsupported {
                width: 16_000_001,
                height: 1,
                max_pixels: MAX_FRAME_PIXELS,
            })
        );

        // Extreme u32::MAX * u32::MAX does not panic or wrap.
        assert!(matches!(
            FrameDims::new(u32::MAX, u32::MAX),
            Err(StitchError::FrameDimensionsUnsupported { .. })
        ));
    }

    #[test]
    fn crop_band_boundaries_and_zero_chrome() {
        // Exact MIN_ACTIVE_BAND_PX (64) with zero top and bottom chrome succeeds.
        let full = CropBand::full_frame(MIN_ACTIVE_BAND_PX).expect("64px full frame valid");
        assert_eq!(full.top(), 0);
        assert_eq!(full.bottom(), 64);
        assert_eq!(full.active_height(), 64);
        assert_eq!(full.top_chrome_height(), 0);
        assert_eq!(full.bottom_chrome_height(), 0);

        // MIN_ACTIVE_BAND_PX - 1 (63) fails.
        assert_eq!(
            CropBand::new(0, 63, 100),
            Err(StitchError::InvalidCropBand {
                top: 0,
                bottom: 63,
                frame_height: 100,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            })
        );

        // Non-zero top and bottom chrome at exact 64px band succeeds.
        let band = CropBand::new(120, 184, 300).expect("exact 64px interior band valid");
        assert_eq!(band.top_chrome_height(), 120);
        assert_eq!(band.active_height(), 64);
        assert_eq!(band.bottom_chrome_height(), 116);

        // Inverted, equal, and out-of-bounds crop lines fail.
        assert!(matches!(
            CropBand::new(200, 200, 300),
            Err(StitchError::InvalidCropBand { .. })
        ));
        assert!(matches!(
            CropBand::new(250, 100, 300),
            Err(StitchError::InvalidCropBand { .. })
        ));
        assert!(matches!(
            CropBand::new(0, 301, 300),
            Err(StitchError::InvalidCropBand { .. })
        ));
    }

    #[test]
    fn trim_range_boundaries() {
        // Zero duration always fails.
        assert!(matches!(
            TrimRange::full_duration(0),
            Err(StitchError::InvalidTrimRange { .. })
        ));

        // start == end fails.
        assert!(matches!(
            TrimRange::new(500, 500, 1_000),
            Err(StitchError::InvalidTrimRange { .. })
        ));

        // start > end fails.
        assert!(matches!(
            TrimRange::new(501, 500, 1_000),
            Err(StitchError::InvalidTrimRange { .. })
        ));

        // end == duration succeeds.
        let exact = TrimRange::new(250, 1_000, 1_000).expect("end == duration valid");
        assert_eq!(exact.start_us(), 250);
        assert_eq!(exact.end_us(), 1_000);
        assert_eq!(exact.duration_us(), 1_000);
        assert_eq!(exact.trimmed_duration_us(), 750);

        // end == duration + 1 fails.
        assert_eq!(
            TrimRange::new(0, 1_001, 1_000),
            Err(StitchError::InvalidTrimRange {
                start_us: 0,
                end_us: 1_001,
                duration_us: 1_000,
            })
        );
    }

    #[test]
    fn scale_preset_tiny_and_large_dimensions() {
        let cases: &[(u32, u32, u32, u32, u32)] = &[
            // (input, Full, ThreeQuarters, Half, Quarter)
            (1, 1, 1, 1, 1),
            (3, 3, 2, 1, 1),
            (5, 5, 3, 2, 1),
            (7, 7, 5, 3, 1),
            (8, 8, 6, 4, 2),
            (1170, 1170, 877, 585, 292),
            (u32::MAX, u32::MAX, 3_221_225_471, 2_147_483_647, 1_073_741_823),
        ];

        for &(dim, full, tq, half, qtr) in cases {
            let nz = NonZeroU32::new(dim).unwrap();
            assert_eq!(ScalePreset::Full.output_dim(nz).get(), full);
            assert_eq!(ScalePreset::ThreeQuarters.output_dim(nz).get(), tq);
            assert_eq!(ScalePreset::Half.output_dim(nz).get(), half);
            assert_eq!(ScalePreset::Quarter.output_dim(nz).get(), qtr);
        }

        let (sw, sh) = ScalePreset::Half.output_dims(1170, 2532).unwrap();
        assert_eq!((sw.get(), sh.get()), (585, 1266));

        // Zero inputs rejected by output_dims.
        assert_eq!(
            ScalePreset::Half.output_dims(0, 100),
            Err(StitchError::InvalidDimension {
                width: 0,
                height: 100
            })
        );
        assert_eq!(
            ScalePreset::Half.output_dims(100, 0),
            Err(StitchError::InvalidDimension {
                width: 100,
                height: 0
            })
        );
    }

    #[test]
    fn jpeg_quality_and_export_format_boundaries() {
        assert_eq!(
            JpegQuality::new(0),
            Err(StitchError::InvalidJpegQuality { quality: 0 })
        );
        assert_eq!(JpegQuality::new(1).unwrap().get(), 1);
        assert_eq!(JpegQuality::new(100).unwrap().get(), 100);
        assert_eq!(
            JpegQuality::new(101),
            Err(StitchError::InvalidJpegQuality { quality: 101 })
        );

        let jpeg = ExportFormat::Jpeg {
            quality: JpegQuality::DEFAULT,
        };
        assert_eq!(jpeg.mime_type(), "image/jpeg");
        assert_eq!(jpeg.file_extension(), "jpg");
        assert_eq!(ExportFormat::Png.mime_type(), "image/png");
        assert_eq!(ExportFormat::Png.file_extension(), "png");

        // Zero dimensions rejected for both PNG and JPEG.
        assert!(matches!(
            ExportFormat::Png.validate_dimensions(0, 10),
            Err(StitchError::InvalidDimension { .. })
        ));
        assert!(matches!(
            jpeg.validate_dimensions(10, 0),
            Err(StitchError::InvalidDimension { .. })
        ));

        // Exact JPEG_MAX_DIMENSION (65_535) passes.
        assert_eq!(
            jpeg.validate_dimensions(JPEG_MAX_DIMENSION, JPEG_MAX_DIMENSION),
            Ok(())
        );

        // 65_536 fails on either width or height for JPEG, passes for PNG.
        assert_eq!(
            jpeg.validate_dimensions(JPEG_MAX_DIMENSION + 1, 100),
            Err(StitchError::JpegDimensionLimitExceeded {
                width: JPEG_MAX_DIMENSION + 1,
                height: 100,
                max_dimension: JPEG_MAX_DIMENSION,
            })
        );
        assert_eq!(
            jpeg.validate_dimensions(100, JPEG_MAX_DIMENSION + 1),
            Err(StitchError::JpegDimensionLimitExceeded {
                width: 100,
                height: JPEG_MAX_DIMENSION + 1,
                max_dimension: JPEG_MAX_DIMENSION,
            })
        );
        assert_eq!(
            ExportFormat::Png.validate_dimensions(1170, MAX_STITCHED_HEIGHT_PX),
            Ok(())
        );
    }

    #[test]
    fn store_error_maps_to_distinct_stitch_error_codes() {
        let quota: StitchError = StoreError::QuotaExceeded.into();
        assert_eq!(quota, StitchError::StorageQuotaExceeded);
        assert_eq!(quota.error_code(), "STORAGE_QUOTA_EXCEEDED");

        let eof: StitchError = StoreError::UnexpectedEof.into();
        assert_eq!(eof, StitchError::StorageIoError(StoreError::UnexpectedEof));
        assert_eq!(eof.error_code(), "STORAGE_IO_ERROR");
        assert!(eof.source().is_some());
    }

    #[test]
    fn background_mode_parse_and_error_codes() {
        assert_eq!(BackgroundMode::default(), BackgroundMode::Crossfade);
        assert_eq!(BackgroundMode::Crossfade.as_str(), "crossfade");
        assert_eq!(BackgroundMode::Mirror.as_str(), "mirror");
        assert_eq!(BackgroundMode::Solid.as_str(), "solid");

        assert_eq!(BackgroundMode::parse_str("crossfade"), Ok(BackgroundMode::Crossfade));
        assert_eq!(BackgroundMode::parse_str("mirror"), Ok(BackgroundMode::Mirror));
        assert_eq!(BackgroundMode::parse_str("solid"), Ok(BackgroundMode::Solid));

        for invalid in ["", "Crossfade", "CROSSFADE", "blur", "auto", "mirror "] {
            let err = BackgroundMode::parse_str(invalid).expect_err("invalid mode must fail fast");
            assert!(matches!(err, StitchError::InvalidConfig(_)));
            assert_eq!(err.error_code(), "INVALID_CONFIG");
        }

        let insuf = StitchError::InsufficientMovingFramesForBackground {
            found: 2,
            required: 3,
        };
        assert_eq!(insuf.error_code(), "INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND");
        assert!(insuf.to_string().contains("found 2"));
        assert!(insuf.to_string().contains("required at least 3"));

        assert_eq!(TrimReason::default(), TrimReason::None);
        assert_eq!(TrimReason::None.as_str(), "none");
        assert_eq!(TrimReason::GlobalDimming.as_str(), "globalDimming");
        assert_eq!(TrimReason::BorderChange.as_str(), "borderChange");
        assert_eq!(TrimReason::BothBordersChanged.as_str(), "bothBordersChanged");
    }

    #[test]
    fn roi_horizontal_layout_edge_widths_and_matcher_parity() {
        assert_eq!(
            RoiHorizontalLayout::for_width(0),
            Err(StitchError::InvalidDimension {
                width: 0,
                height: 0
            })
        );

        let cases: &[(u32, u32, u32, u32)] = &[
            // (source_width, margin, roi_width, ds_width)
            (1, 0, 1, 1),
            (3, 0, 3, 1),
            (4, 0, 4, 1),
            (39, 0, 39, 9),
            (40, 2, 36, 9),
            (160, 8, 144, 36),
            (1206, 60, 1086, 271),
            (1320, 66, 1188, 297),
        ];

        for &(src_w, margin, roi_w, ds_w) in cases {
            let layout = RoiHorizontalLayout::for_width(src_w).unwrap();
            assert_eq!(layout.source_width(), src_w);
            assert_eq!(layout.margin(), margin);
            assert_eq!(layout.roi_start(), margin);
            assert_eq!(layout.roi_width(), roi_w);
            assert_eq!(layout.ds_width(), ds_w);
            assert_eq!(layout.luma_len(100).unwrap(), (ds_w as usize) * 100);

            // Verify 1-to-1 width parity with DownscaledBand.
            let rgb = vec![128u8; (src_w as usize) * 8 * 3];
            let band = crate::matcher::DownscaledBand::from_rgb24(&rgb, src_w, 8).unwrap();
            assert_eq!(band.width(), layout.ds_width());
        }
    }
}
