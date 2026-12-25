#![deny(warnings)]

use std::num::NonZeroU32;

use serde::Serialize;
use stitch_core::chrome::{detect_chrome, rgba_to_luma};
use stitch_core::encoder::{EncodeProgress, EncodeSummary, PngStreamEncoder, encode_jpeg};
use stitch_core::matcher::{PatchStats, patch_stats, patch_stats_scalar};
use stitch_core::scaler::render_preview_tile_rgba;
use stitch_core::stitcher::{
    FrameAction, FrameTraceSample, ScrollStitcher, StitchResult, StitcherConfig,
};
use stitch_core::store::{ByteStore, RgbStripStore};
use stitch_core::types::{
    CropBand, FrameDims, JpegQuality, ScalePreset, SeamKind, SeamRecord, StitchError, StitchStats,
    StoreError, StripLimits,
};
use wasm_bindgen::prelude::*;

/// Maximum safe integer representable losslessly in IEEE-754 `f64` (`2^53 - 1`).
const MAX_SAFE_INTEGER_U64: u64 = 9_007_199_254_740_991;
const MAX_SAFE_INTEGER_I64: i64 = 9_007_199_254_740_991;

/// Fixed 64 KiB transfer chunk owned by [`JsSyncStore`], avoiding WASM heap growth while a
/// synchronous `js_sys::Uint8Array` view is borrowed by JS `SyncAccessHandle.read/write`.
const IO_CHUNK_BYTES: usize = 65_536;

#[wasm_bindgen(typescript_custom_section)]
const TS_SYNC_ACCESS_HANDLE_LIKE: &str = r#"
export interface SyncAccessHandleLike {
  read(buffer: Uint8Array, options?: { at?: number }): number;
  write(buffer: Uint8Array, options?: { at?: number }): number;
  getSize(): number;
  truncate(newSize: number): void;
  flush(): void;
}
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "SyncAccessHandleLike")]
    pub type SyncAccessHandleLike;

    #[wasm_bindgen(method, catch)]
    fn read(
        this: &SyncAccessHandleLike,
        buffer: &js_sys::Uint8Array,
        options: &JsValue,
    ) -> Result<f64, JsValue>;

    #[wasm_bindgen(method, catch)]
    fn write(
        this: &SyncAccessHandleLike,
        buffer: &js_sys::Uint8Array,
        options: &JsValue,
    ) -> Result<f64, JsValue>;

    #[wasm_bindgen(method, catch, js_name = getSize)]
    fn get_size(this: &SyncAccessHandleLike) -> Result<f64, JsValue>;

    #[wasm_bindgen(method, catch)]
    fn truncate(this: &SyncAccessHandleLike, new_size: f64) -> Result<(), JsValue>;

    #[wasm_bindgen(method, catch)]
    fn flush(this: &SyncAccessHandleLike) -> Result<(), JsValue>;
}

/// Validates and converts an IEEE-754 `f64` to a safe non-negative integer `u64`
/// (`0 <= val <= Number.MAX_SAFE_INTEGER`, finite, zero fractional part).
fn f64_to_safe_u64(val: f64) -> Result<u64, StoreError> {
    if !val.is_finite() || val < 0.0 || val > (MAX_SAFE_INTEGER_U64 as f64) || val.fract() != 0.0 {
        return Err(StoreError::OffsetOverflow);
    }
    Ok(val as u64)
}

/// Converts a `u64` to an exact lossless JS `number` (`f64`), rejecting values above
/// `Number.MAX_SAFE_INTEGER` so `BigInt` never crosses the WASM boundary.
fn u64_to_safe_f64(val: u64) -> Result<f64, StoreError> {
    if val > MAX_SAFE_INTEGER_U64 {
        return Err(StoreError::OffsetOverflow);
    }
    Ok(val as f64)
}

/// Converts an `i64` to an exact lossless JS `number` (`f64`).
fn i64_to_safe_f64(val: i64) -> Result<f64, StoreError> {
    if !(-MAX_SAFE_INTEGER_I64..=MAX_SAFE_INTEGER_I64).contains(&val) {
        return Err(StoreError::OffsetOverflow);
    }
    Ok(val as f64)
}

fn parse_scale_preset(raw: &str) -> Result<ScalePreset, StitchError> {
    match raw {
        "full" | "1.0" | "1" => Ok(ScalePreset::Full),
        "threeQuarters" | "0.75" => Ok(ScalePreset::ThreeQuarters),
        "half" | "0.5" => Ok(ScalePreset::Half),
        "quarter" | "0.25" => Ok(ScalePreset::Quarter),
        other => Err(StitchError::EncodeError(format!(
            "unsupported scale preset '{other}'; expected full, threeQuarters, half, or quarter"
        ))),
    }
}

fn stitch_err_to_js(err: StitchError) -> JsValue {
    let js_err = js_sys::Error::new(&err.to_string());
    let _ = js_sys::Reflect::set(
        &js_err,
        &JsValue::from_str("code"),
        &JsValue::from_str(err.error_code()),
    );
    js_err.into()
}

fn to_js_value<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    let serializer = serde_wasm_bindgen::Serializer::new().serialize_maps_as_objects(true);
    value
        .serialize(&serializer)
        .map_err(|e| stitch_err_to_js(StitchError::EncodeError(e.to_string())))
}

fn js_err_to_store_err(err: JsValue) -> StoreError {
    if let Ok(name_val) = js_sys::Reflect::get(&err, &JsValue::from_str("name"))
        && let Some(name) = name_val.as_string()
        && name == "QuotaExceededError"
    {
        return StoreError::QuotaExceeded;
    }
    let msg = js_sys::Reflect::get(&err, &JsValue::from_str("message"))
        .ok()
        .and_then(|v| v.as_string())
        .or_else(|| err.as_string())
        .unwrap_or_else(|| format!("{err:?}"));
    StoreError::Io(msg)
}

/// [`ByteStore`] implementation over a JS `FileSystemSyncAccessHandle`-compatible object.
///
/// Uses a dedicated fixed-size 64 KiB heap buffer and loops partial synchronous reads/writes.
/// All JS views into WASM linear memory are strictly scoped to a single synchronous host call
/// with zero Rust allocations while the view is alive.
struct JsSyncStore {
    handle: SyncAccessHandleLike,
    chunk_buf: Box<[u8; IO_CHUNK_BYTES]>,
    opts_obj: js_sys::Object,
    at_key: JsValue,
}

impl JsSyncStore {
    fn new(handle: SyncAccessHandleLike) -> Self {
        Self {
            handle,
            chunk_buf: Box::new([0u8; IO_CHUNK_BYTES]),
            opts_obj: js_sys::Object::new(),
            at_key: JsValue::from_str("at"),
        }
    }

    fn set_at_option(&self, offset: u64) -> Result<(), StoreError> {
        let at_f64 = u64_to_safe_f64(offset)?;
        js_sys::Reflect::set(&self.opts_obj, &self.at_key, &JsValue::from_f64(at_f64))
            .map_err(js_err_to_store_err)?;
        Ok(())
    }

    fn parse_transfer_count(raw: f64, max_len: usize) -> Result<usize, StoreError> {
        let count_u64 = f64_to_safe_u64(raw)
            .map_err(|_| StoreError::Io(format!("invalid JS transfer byte count: {raw}")))?;
        let count = usize::try_from(count_u64)
            .map_err(|_| StoreError::Io(format!("transfer byte count out of range: {count_u64}")))?;
        if count > max_len {
            return Err(StoreError::Io(format!(
                "JS transfer returned {count} bytes exceeding chunk size {max_len}"
            )));
        }
        Ok(count)
    }
}

impl ByteStore for JsSyncStore {
    fn read_exact_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<(), StoreError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(StoreError::OffsetOverflow)?;
        u64_to_safe_f64(end)?;
        if buf.is_empty() {
            return Ok(());
        }

        let mut done = 0usize;
        let mut cur_offset = offset;
        while done < buf.len() {
            let chunk_len = (buf.len() - done).min(IO_CHUNK_BYTES);
            // Prepare JS `{ at }` option BEFORE creating the WASM memory view.
            self.set_at_option(cur_offset)?;

            let raw_read = {
                // SAFETY: `self.chunk_buf` is uniquely borrowed (`&mut self`), `chunk_len <= IO_CHUNK_BYTES`,
                // zero Rust allocations occur while `view` is alive, and `handle.read` is a synchronous
                // host call that does not re-enter WASM. `view_mut_raw` provides mutable provenance for
                // host writes into the fixed chunk buffer.
                let view =
                    unsafe { js_sys::Uint8Array::view_mut_raw(self.chunk_buf.as_mut_ptr(), chunk_len) };
                self.handle.read(&view, &self.opts_obj)
            }
            .map_err(js_err_to_store_err)?;

            let n = Self::parse_transfer_count(raw_read, chunk_len)?;
            if n == 0 {
                return Err(StoreError::UnexpectedEof);
            }

            buf[done..done + n].copy_from_slice(&self.chunk_buf[..n]);
            done += n;
            cur_offset = cur_offset
                .checked_add(n as u64)
                .ok_or(StoreError::OffsetOverflow)?;
        }

        Ok(())
    }

    fn write_all_at(&mut self, offset: u64, buf: &[u8]) -> Result<(), StoreError> {
        let end = offset
            .checked_add(buf.len() as u64)
            .ok_or(StoreError::OffsetOverflow)?;
        u64_to_safe_f64(end)?;
        if buf.is_empty() {
            return Ok(());
        }

        let mut done = 0usize;
        let mut cur_offset = offset;
        while done < buf.len() {
            let chunk_len = (buf.len() - done).min(IO_CHUNK_BYTES);
            self.chunk_buf[..chunk_len].copy_from_slice(&buf[done..done + chunk_len]);
            // Prepare JS `{ at }` option BEFORE creating the WASM memory view.
            self.set_at_option(cur_offset)?;

            let raw_written = {
                // SAFETY: `self.chunk_buf[..chunk_len]` is valid for reads, zero Rust allocations
                // occur while `view` is alive, and `handle.write` is a synchronous read-only host call.
                let view = unsafe { js_sys::Uint8Array::view(&self.chunk_buf[..chunk_len]) };
                self.handle.write(&view, &self.opts_obj)
            }
            .map_err(js_err_to_store_err)?;

            let n = Self::parse_transfer_count(raw_written, chunk_len)?;
            if n == 0 {
                return Err(StoreError::WriteZero);
            }

            done += n;
            cur_offset = cur_offset
                .checked_add(n as u64)
                .ok_or(StoreError::OffsetOverflow)?;
        }

        Ok(())
    }

    fn len(&mut self) -> Result<u64, StoreError> {
        let size = self.handle.get_size().map_err(js_err_to_store_err)?;
        f64_to_safe_u64(size)
    }

    fn truncate(&mut self, len: u64) -> Result<(), StoreError> {
        let size_f64 = u64_to_safe_f64(len)?;
        self.handle.truncate(size_f64).map_err(js_err_to_store_err)
    }

    fn flush(&mut self) -> Result<(), StoreError> {
        self.handle.flush().map_err(js_err_to_store_err)
    }
}

// ---------------------------------------------------------------------------
// JSON-safe DTOs (strictly f64/u32/i32/bool/String — never u64/i64/BigInt)
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ChromeDetectionDto {
    crop_top: u32,
    crop_bottom: u32,
    frame_height: u32,
    moving_pairs: u32,
    total_pairs: u32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct SeamRecordDto {
    output_y: u32,
    frame_index: u32,
    timestamp_us: f64,
    dy: i32,
    confidence: f32,
    kind: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct FrameTraceSampleDto {
    frame_index: u32,
    timestamp_us: f64,
    dy: i32,
    virtual_y: f64,
    committed_max_y: f64,
    confidence: f32,
    action: &'static str,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StitchStatsDto {
    frames_processed: u32,
    frames_skipped: u32,
    confident_matches: u32,
    gap_count: u32,
    upward_corrections: u32,
    output_width: u32,
    output_height: u32,
    strip_bytes_written: f64,
    mean_confidence: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StitchResultDto {
    stitched_width: u32,
    stitched_height: u32,
    seams: Vec<SeamRecordDto>,
    trace: Vec<FrameTraceSampleDto>,
    stats: StitchStatsDto,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct EncodeProgressDto {
    rows_written: u32,
    total_rows: u32,
    done: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct EncodeSummaryDto {
    width: u32,
    height: u32,
    bytes_written: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PatchStatsDto {
    count: f64,
    sum_a: f64,
    sum_b: f64,
    sum_aa: f64,
    sum_bb: f64,
    sum_ab: f64,
    sum_abs_diff: f64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct PatchStatsParityDto {
    simd128_enabled: bool,
    exact_match: bool,
    scalar: PatchStatsDto,
    simd: PatchStatsDto,
}

fn frame_action_str(action: FrameAction) -> &'static str {
    match action {
        FrameAction::Initial => "Initial",
        FrameAction::SkippedStatic => "SkippedStatic",
        FrameAction::SkippedSubThreshold => "SkippedSubThreshold",
        FrameAction::SkippedReverse => "SkippedReverse",
        FrameAction::ReanchoredUpward => "ReanchoredUpward",
        FrameAction::Committed => "Committed",
        FrameAction::LowConfidenceGap => "LowConfidenceGap",
    }
}

fn seam_kind_str(kind: SeamKind) -> &'static str {
    match kind {
        SeamKind::Confident => "Confident",
        SeamKind::LowConfidenceGap => "LowConfidenceGap",
    }
}

fn convert_seam(seam: &SeamRecord) -> Result<SeamRecordDto, StitchError> {
    Ok(SeamRecordDto {
        output_y: seam.output_y,
        frame_index: seam.frame_index,
        timestamp_us: u64_to_safe_f64(seam.timestamp_us)?,
        dy: seam.dy,
        confidence: seam.confidence,
        kind: seam_kind_str(seam.kind),
    })
}

fn convert_trace(sample: &FrameTraceSample) -> Result<FrameTraceSampleDto, StitchError> {
    Ok(FrameTraceSampleDto {
        frame_index: sample.frame_index,
        timestamp_us: u64_to_safe_f64(sample.timestamp_us)?,
        dy: sample.dy,
        virtual_y: i64_to_safe_f64(sample.virtual_y)?,
        committed_max_y: i64_to_safe_f64(sample.committed_max_y)?,
        confidence: sample.confidence,
        action: frame_action_str(sample.action),
    })
}

fn convert_stats(stats: &StitchStats) -> Result<StitchStatsDto, StitchError> {
    Ok(StitchStatsDto {
        frames_processed: stats.frames_processed,
        frames_skipped: stats.frames_skipped,
        confident_matches: stats.confident_matches,
        gap_count: stats.gap_count,
        upward_corrections: stats.upward_corrections,
        output_width: stats.output_width,
        output_height: stats.output_height,
        strip_bytes_written: u64_to_safe_f64(stats.strip_bytes_written)?,
        mean_confidence: stats.mean_confidence,
    })
}

fn convert_stitch_result(res: &StitchResult) -> Result<StitchResultDto, StitchError> {
    let mut seams = Vec::with_capacity(res.seams.len());
    for s in &res.seams {
        seams.push(convert_seam(s)?);
    }
    let mut trace = Vec::with_capacity(res.trace.len());
    for t in &res.trace {
        trace.push(convert_trace(t)?);
    }
    Ok(StitchResultDto {
        stitched_width: res.stitched_width,
        stitched_height: res.stitched_height,
        seams,
        trace,
        stats: convert_stats(&res.stats)?,
    })
}

fn convert_patch_stats(ps: PatchStats) -> Result<PatchStatsDto, StitchError> {
    Ok(PatchStatsDto {
        count: u64_to_safe_f64(ps.count)?,
        sum_a: u64_to_safe_f64(ps.sum_a)?,
        sum_b: u64_to_safe_f64(ps.sum_b)?,
        sum_aa: u64_to_safe_f64(ps.sum_aa)?,
        sum_bb: u64_to_safe_f64(ps.sum_bb)?,
        sum_ab: u64_to_safe_f64(ps.sum_ab)?,
        sum_abs_diff: u64_to_safe_f64(ps.sum_abs_diff)?,
    })
}

// ---------------------------------------------------------------------------
// Exported WASM API
// ---------------------------------------------------------------------------

/// Returns the `stitch-core` crate version across the WASM boundary.
#[wasm_bindgen]
pub fn core_version() -> String {
    stitch_core::crate_version().to_owned()
}

/// Returns the current WASM linear memory size in bytes (`0` on non-wasm32 targets).
#[wasm_bindgen]
pub fn wasm_memory_bytes() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        (core::arch::wasm32::memory_size(0) as f64) * 65_536.0
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        0.0
    }
}

/// Evaluates both `patch_stats_scalar` and `patch_stats` (which dispatches to `simd128` when
/// compiled with `+simd128`) on the given byte slices to verify bit-for-bit integer parity.
#[wasm_bindgen]
pub fn debug_patch_stats_parity(a: &[u8], b: &[u8]) -> Result<JsValue, JsValue> {
    if a.len() != b.len() {
        return Err(stitch_err_to_js(StitchError::InvalidBufferLength {
            expected: a.len() as u64,
            actual: b.len() as u64,
        }));
    }

    let scalar = patch_stats_scalar(a, b);
    let simd = patch_stats(a, b);
    let simd128_enabled = cfg!(all(target_arch = "wasm32", target_feature = "simd128"));

    let dto = PatchStatsParityDto {
        simd128_enabled,
        exact_match: scalar == simd,
        scalar: convert_patch_stats(scalar).map_err(stitch_err_to_js)?,
        simd: convert_patch_stats(simd).map_err(stitch_err_to_js)?,
    };
    to_js_value(&dto)
}

/// Sparse-probe static top/bottom UI chrome detector.
///
/// Immediately converts each pushed RGBA32 frame into compact 1-byte-per-pixel grayscale luma
/// so full RGBA frames are never retained in WASM memory.
#[wasm_bindgen]
pub struct WasmChromeProbe {
    dims: FrameDims,
    luma_frames: Vec<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmChromeProbe {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Result<WasmChromeProbe, JsValue> {
        let dims = FrameDims::new(width, height).map_err(stitch_err_to_js)?;
        Ok(Self {
            dims,
            luma_frames: Vec::new(),
        })
    }

    #[wasm_bindgen(js_name = pushFrameRgba)]
    pub fn push_frame_rgba(&mut self, rgba: &[u8]) -> Result<(), JsValue> {
        let luma = rgba_to_luma(rgba, self.dims).map_err(stitch_err_to_js)?;
        self.luma_frames.push(luma);
        Ok(())
    }

    pub fn detect(&self) -> Result<JsValue, JsValue> {
        let refs: Vec<&[u8]> = self.luma_frames.iter().map(Vec::as_slice).collect();
        let det = detect_chrome(self.dims, &refs).map_err(stitch_err_to_js)?;
        let dto = ChromeDetectionDto {
            crop_top: det.crop.top(),
            crop_bottom: det.crop.bottom(),
            frame_height: det.crop.frame_height(),
            moving_pairs: det.moving_pairs as u32,
            total_pairs: det.total_pairs as u32,
        };
        to_js_value(&dto)
    }
}

/// Stateful Stage 1 vertical scroll stitcher spilling RGB24 rows to an OPFS `SyncAccessHandle`.
#[wasm_bindgen]
pub struct WasmStitchSession {
    inner: Option<ScrollStitcher<JsSyncStore>>,
}

#[wasm_bindgen]
impl WasmStitchSession {
    #[wasm_bindgen(constructor)]
    pub fn new(
        strip_handle: SyncAccessHandleLike,
        width: u32,
        height: u32,
        crop_top: u32,
        crop_bottom: u32,
        max_height_px: u32,
        max_opfs_bytes: f64,
    ) -> Result<WasmStitchSession, JsValue> {
        let dims = FrameDims::new(width, height).map_err(stitch_err_to_js)?;
        let crop = CropBand::new(crop_top, crop_bottom, height).map_err(stitch_err_to_js)?;
        let max_bytes = f64_to_safe_u64(max_opfs_bytes)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;

        let config = StitcherConfig {
            limits: StripLimits {
                max_height_px,
                max_bytes,
            },
            ..StitcherConfig::default()
        };

        let store = JsSyncStore::new(strip_handle);
        let stitcher = ScrollStitcher::new(store, dims, crop, config).map_err(stitch_err_to_js)?;
        Ok(Self {
            inner: Some(stitcher),
        })
    }

    #[wasm_bindgen(js_name = pushInitialFrameRgba)]
    pub fn push_initial_frame_rgba(
        &mut self,
        rgba: &[u8],
        timestamp_us: f64,
    ) -> Result<(), JsValue> {
        let ts = f64_to_safe_u64(timestamp_us)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let stitcher = self
            .inner
            .as_mut()
            .ok_or_else(|| stitch_err_to_js(StitchError::StoreAlreadyFinalized))?;
        stitcher
            .push_initial_frame_rgba(rgba, ts)
            .map_err(stitch_err_to_js)
    }

    #[wasm_bindgen(js_name = pushActiveBandRgba)]
    pub fn push_active_band_rgba(
        &mut self,
        rgba: &[u8],
        timestamp_us: f64,
    ) -> Result<String, JsValue> {
        let ts = f64_to_safe_u64(timestamp_us)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let stitcher = self
            .inner
            .as_mut()
            .ok_or_else(|| stitch_err_to_js(StitchError::StoreAlreadyFinalized))?;
        let action = stitcher
            .push_active_band_rgba(rgba, ts)
            .map_err(stitch_err_to_js)?;
        Ok(frame_action_str(action).to_owned())
    }

    #[wasm_bindgen(js_name = currentOutputHeight)]
    pub fn current_output_height(&self) -> u32 {
        self.inner
            .as_ref()
            .map_or(0, ScrollStitcher::current_output_height)
    }

    #[wasm_bindgen(js_name = finalizeRgba)]
    pub fn finalize_rgba(&mut self, bottom_chrome_rgba: Option<Vec<u8>>) -> Result<JsValue, JsValue> {
        let stitcher = self
            .inner
            .take()
            .ok_or_else(|| stitch_err_to_js(StitchError::StoreAlreadyFinalized))?;
        let (_, result) = stitcher
            .finalize_rgba(bottom_chrome_rgba.as_deref())
            .map_err(stitch_err_to_js)?;
        let dto = convert_stitch_result(&result).map_err(stitch_err_to_js)?;
        to_js_value(&dto)
    }
}

/// Chunked, cancellable Stage 2 streaming PNG encoder reading from a finalized OPFS strip handle
/// and writing into an OPFS output handle.
#[wasm_bindgen]
pub struct WasmPngEncodeJob {
    inner: Option<PngStreamEncoder<JsSyncStore, JsSyncStore>>,
}

#[wasm_bindgen]
impl WasmPngEncodeJob {
    #[wasm_bindgen(constructor)]
    pub fn new(
        strip_handle: SyncAccessHandleLike,
        out_handle: SyncAccessHandleLike,
        scale_preset: &str,
        max_output_bytes: f64,
    ) -> Result<WasmPngEncodeJob, JsValue> {
        let scale = parse_scale_preset(scale_preset).map_err(stitch_err_to_js)?;
        let max_bytes = f64_to_safe_u64(max_output_bytes)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;

        let strip_store =
            RgbStripStore::open_finalized(JsSyncStore::new(strip_handle)).map_err(stitch_err_to_js)?;
        let out_store = JsSyncStore::new(out_handle);
        let encoder = PngStreamEncoder::new(strip_store, out_store, scale, max_bytes)
            .map_err(stitch_err_to_js)?;

        Ok(Self {
            inner: Some(encoder),
        })
    }

    pub fn step(&mut self, max_rows: u32) -> Result<JsValue, JsValue> {
        let enc = self
            .inner
            .as_mut()
            .ok_or_else(|| stitch_err_to_js(StitchError::Cancelled))?;
        let EncodeProgress {
            rows_written,
            total_rows,
            done,
        } = enc.step(max_rows).map_err(stitch_err_to_js)?;
        let dto = EncodeProgressDto {
            rows_written,
            total_rows,
            done,
        };
        to_js_value(&dto)
    }

    pub fn finish(&mut self) -> Result<JsValue, JsValue> {
        let enc = self
            .inner
            .take()
            .ok_or_else(|| stitch_err_to_js(StitchError::Cancelled))?;
        let (_, _, EncodeSummary {
            width,
            height,
            bytes_written,
        }) = enc.finish().map_err(stitch_err_to_js)?;
        let bytes_f64 =
            u64_to_safe_f64(bytes_written).map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let dto = EncodeSummaryDto {
            width,
            height,
            bytes_written: bytes_f64,
        };
        to_js_value(&dto)
    }

    pub fn abort(&mut self) {
        if let Some(enc) = self.inner.take() {
            let _ = enc.abort();
        }
    }
}

impl Drop for WasmPngEncodeJob {
    fn drop(&mut self) {
        self.abort();
    }
}

/// Fail-closed streaming JPEG encoder reading from a finalized OPFS strip handle and writing
/// into an OPFS output handle, with throttled JS progress callbacks.
#[wasm_bindgen]
pub fn encode_jpeg_sync(
    strip_handle: SyncAccessHandleLike,
    out_handle: SyncAccessHandleLike,
    scale_preset: &str,
    quality: u8,
    max_output_bytes: f64,
    on_progress: Option<js_sys::Function>,
) -> Result<JsValue, JsValue> {
    let scale = parse_scale_preset(scale_preset).map_err(stitch_err_to_js)?;
    let jpeg_quality = JpegQuality::new(quality).map_err(stitch_err_to_js)?;
    let max_bytes = f64_to_safe_u64(max_output_bytes)
        .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;

    let mut strip_store =
        RgbStripStore::open_finalized(JsSyncStore::new(strip_handle)).map_err(stitch_err_to_js)?;
    let out_store = JsSyncStore::new(out_handle);

    let (_, summary) = encode_jpeg(
        &mut strip_store,
        out_store,
        scale,
        jpeg_quality,
        max_bytes,
        |rows_done, total_rows| {
            if let Some(ref cb) = on_progress {
                let _ = cb.call2(
                    &JsValue::NULL,
                    &JsValue::from(rows_done),
                    &JsValue::from(total_rows),
                );
            }
        },
    )
    .map_err(stitch_err_to_js)?;

    let bytes_f64 = u64_to_safe_f64(summary.bytes_written)
        .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
    let dto = EncodeSummaryDto {
        width: summary.width,
        height: summary.height,
        bytes_written: bytes_f64,
    };
    to_js_value(&dto)
}

/// Renders a single virtualized preview tile directly from a finalized OPFS strip handle,
/// returning `{ width, height, startRow, sourceRows, rgba: Uint8Array }`.
#[wasm_bindgen]
pub fn render_preview_tile(
    strip_handle: SyncAccessHandleLike,
    start_row: u32,
    row_count: u32,
    target_width: u32,
) -> Result<JsValue, JsValue> {
    let target_w_nz = NonZeroU32::new(target_width).ok_or_else(|| {
        stitch_err_to_js(StitchError::InvalidDimension {
            width: target_width,
            height: row_count,
        })
    })?;

    let mut strip_store =
        RgbStripStore::open_finalized(JsSyncStore::new(strip_handle)).map_err(stitch_err_to_js)?;
    let tile = render_preview_tile_rgba(&mut strip_store, start_row, row_count, target_w_nz)
        .map_err(stitch_err_to_js)?;

    let obj = js_sys::Object::new();
    let rgba_view = js_sys::Uint8Array::from(tile.rgba.as_slice());
    let set_prop = |k: &str, v: JsValue| -> Result<(), JsValue> {
        js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v).map(|_| ())
    };
    set_prop("width", JsValue::from(tile.width))?;
    set_prop("height", JsValue::from(tile.height))?;
    set_prop("startRow", JsValue::from(tile.start_row))?;
    set_prop("sourceRows", JsValue::from(tile.source_rows))?;
    set_prop("rgba", rgba_view.into())?;

    Ok(obj.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_f64_conversions_enforce_bounds_and_integer_check() {
        assert_eq!(f64_to_safe_u64(0.0), Ok(0));
        assert_eq!(
            f64_to_safe_u64(MAX_SAFE_INTEGER_U64 as f64),
            Ok(MAX_SAFE_INTEGER_U64)
        );
        assert_eq!(f64_to_safe_u64(-1.0), Err(StoreError::OffsetOverflow));
        assert_eq!(f64_to_safe_u64(1.5), Err(StoreError::OffsetOverflow));
        assert_eq!(f64_to_safe_u64(f64::NAN), Err(StoreError::OffsetOverflow));
        assert_eq!(
            f64_to_safe_u64(f64::INFINITY),
            Err(StoreError::OffsetOverflow)
        );
        assert_eq!(
            f64_to_safe_u64((MAX_SAFE_INTEGER_U64 + 2) as f64),
            Err(StoreError::OffsetOverflow)
        );

        assert_eq!(u64_to_safe_f64(MAX_SAFE_INTEGER_U64), Ok(MAX_SAFE_INTEGER_U64 as f64));
        assert_eq!(
            u64_to_safe_f64(MAX_SAFE_INTEGER_U64 + 1),
            Err(StoreError::OffsetOverflow)
        );

        assert_eq!(
            i64_to_safe_f64(-MAX_SAFE_INTEGER_I64),
            Ok((-MAX_SAFE_INTEGER_I64) as f64)
        );
        assert_eq!(
            i64_to_safe_f64(MAX_SAFE_INTEGER_I64 + 1),
            Err(StoreError::OffsetOverflow)
        );
        assert_eq!(
            i64_to_safe_f64(-MAX_SAFE_INTEGER_I64 - 1),
            Err(StoreError::OffsetOverflow)
        );
    }

    #[test]
    fn scale_preset_parser_accepts_canonical_values_and_rejects_unknown() {
        assert_eq!(parse_scale_preset("full"), Ok(ScalePreset::Full));
        assert_eq!(parse_scale_preset("1.0"), Ok(ScalePreset::Full));
        assert_eq!(
            parse_scale_preset("threeQuarters"),
            Ok(ScalePreset::ThreeQuarters)
        );
        assert_eq!(parse_scale_preset("0.75"), Ok(ScalePreset::ThreeQuarters));
        assert_eq!(parse_scale_preset("half"), Ok(ScalePreset::Half));
        assert_eq!(parse_scale_preset("0.5"), Ok(ScalePreset::Half));
        assert_eq!(parse_scale_preset("quarter"), Ok(ScalePreset::Quarter));
        assert_eq!(parse_scale_preset("0.25"), Ok(ScalePreset::Quarter));
        assert!(matches!(
            parse_scale_preset("2.0"),
            Err(StitchError::EncodeError(_))
        ));
    }
}
