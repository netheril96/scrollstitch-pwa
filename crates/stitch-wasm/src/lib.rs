#![deny(warnings)]

use std::num::NonZeroU32;

use serde::Serialize;
use stitch_core::background::{
    BackgroundCompositor, BgMedianResult, MIN_MOVING_FRAMES_FOR_BG_MEDIAN, StaticBgLuma,
    build_rgb_median_background,
};
use stitch_core::chrome::{
    ChromePairMetrics, PAIR_MOTION_THRESHOLD, ProbeLumaFrame, compute_chrome_pair_metrics,
    detect_auto_trim, detect_chrome_from_pairs, expand_collapsing_chrome_envelope,
    rgba_to_full_roi_luma_into, rgba_to_roi_downscaled_luma, roi_central_band_mad,
};
use stitch_core::encoder::{EncodeProgress, EncodeSummary, PngStreamEncoder, encode_jpeg};
use stitch_core::matcher::{PatchStats, patch_stats, patch_stats_scalar};
use stitch_core::scaler::render_preview_tile_rgba;
use stitch_core::stitcher::{
    FrameAction, FrameTraceSample, ScrollStitcher, StitchBackground, StitchResult, StitcherConfig,
};
use stitch_core::store::{ByteStore, RgbStripStore};
use stitch_core::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, BackgroundMode, ChromeStopReason, CropBand,
    FrameDims, JpegQuality, MIN_ACTIVE_BAND_PX, ProbePairMetrics, RoiHorizontalLayout, ScalePreset,
    SeamKind, SeamRecord, StaticBgSummary, StitchError, StitchStats, StoreError, StripLimits,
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
struct ChromeStopReasonDto {
    y: u32,
    pixel_mad: f32,
    static_pixel_fraction: f32,
    edge_mad: f32,
    edge_energy: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProbePairMetricsDto {
    t0_us: f64,
    t1_us: f64,
    central_mad: f32,
    top_mad: f32,
    bottom_mad: f32,
    luma_shift: f32,
    is_scene_cut: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct StaticBgSummaryDto {
    detected: bool,
    coverage_fraction: f32,
    bg_spatial_std: f32,
    foreground_fraction: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ProbeV2ResultDto {
    crop_top: u32,
    crop_bottom: u32,
    frame_height: u32,
    moving_pairs: u32,
    total_pairs: u32,
    auto_trim_start_us: f64,
    auto_trim_end_us: f64,
    trim_start_reason: &'static str,
    trim_end_reason: &'static str,
    chrome_top_stop_reason: Option<ChromeStopReasonDto>,
    chrome_bottom_stop_reason: Option<ChromeStopReasonDto>,
    probe_pairs: Vec<ProbePairMetricsDto>,
    static_bg: StaticBgSummaryDto,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct ManualTrimProbeDto {
    crop_top: u32,
    crop_bottom: u32,
    base_crop_top: u32,
    base_crop_bottom: u32,
    envelope_expanded: bool,
    frame_height: u32,
    moving_pairs: u32,
    total_pairs: u32,
    chrome_top_stop_reason: Option<ChromeStopReasonDto>,
    chrome_bottom_stop_reason: Option<ChromeStopReasonDto>,
    static_bg: StaticBgSummaryDto,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct BgMedianResultDto {
    width: u32,
    height: u32,
    frame_count: u32,
    solid_color_rgb: [u8; 3],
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
    seam_source_y: u32,
    feather_rows: u32,
    seam_jump_ratio: f32,
    runner_up_confidence: f32,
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
    repeat_count: u32,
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

fn convert_stop_reason(reason: ChromeStopReason) -> ChromeStopReasonDto {
    ChromeStopReasonDto {
        y: reason.y,
        pixel_mad: reason.pixel_mad,
        static_pixel_fraction: reason.static_pixel_fraction,
        edge_mad: reason.edge_mad,
        edge_energy: reason.edge_energy,
    }
}

fn convert_probe_pair(pair: &ProbePairMetrics) -> Result<ProbePairMetricsDto, StitchError> {
    Ok(ProbePairMetricsDto {
        t0_us: u64_to_safe_f64(pair.t0_us)?,
        t1_us: u64_to_safe_f64(pair.t1_us)?,
        central_mad: pair.central_mad,
        top_mad: pair.top_mad,
        bottom_mad: pair.bottom_mad,
        luma_shift: pair.luma_shift,
        is_scene_cut: pair.is_scene_cut,
    })
}

fn convert_static_bg_summary(summary: StaticBgSummary) -> StaticBgSummaryDto {
    StaticBgSummaryDto {
        detected: summary.detected,
        coverage_fraction: summary.coverage_fraction,
        bg_spatial_std: summary.bg_spatial_std,
        foreground_fraction: summary.foreground_fraction,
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
        seam_source_y: seam.seam_source_y,
        feather_rows: seam.feather_rows,
        seam_jump_ratio: seam.seam_jump_ratio,
        runner_up_confidence: seam.runner_up_confidence,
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
        repeat_count: sample.repeat_count,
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

/// Sparse-probe auto-trim, static/frosted chrome, and static-background detector.
///
/// Streams full-width ROI consecutive pair metrics while retaining at most one previous
/// full-width ROI luma buffer alongside compact `4×`-horizontally-downscaled ROI frames
/// for auto-trim and static-background modeling.
#[wasm_bindgen]
pub struct WasmChromeProbe {
    dims: FrameDims,
    layout: RoiHorizontalLayout,
    frames: Vec<(u64, Vec<u8>)>,
    prev_full_roi_luma: Vec<u8>,
    curr_full_roi_luma: Vec<u8>,
    has_prev_full_roi: bool,
    full_width_pairs: Vec<ChromePairMetrics>,
    last_static_bg: Option<StaticBgLuma>,
}

#[wasm_bindgen]
impl WasmChromeProbe {
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Result<WasmChromeProbe, JsValue> {
        let dims = FrameDims::new(width, height).map_err(stitch_err_to_js)?;
        let layout = RoiHorizontalLayout::for_width(dims.width()).map_err(stitch_err_to_js)?;
        Ok(Self {
            dims,
            layout,
            frames: Vec::new(),
            prev_full_roi_luma: Vec::new(),
            curr_full_roi_luma: Vec::new(),
            has_prev_full_roi: false,
            full_width_pairs: Vec::new(),
            last_static_bg: None,
        })
    }

    #[wasm_bindgen(js_name = pushFrameRgbaAt)]
    pub fn push_frame_rgba_at(&mut self, rgba: &[u8], timestamp_us: f64) -> Result<(), JsValue> {
        let ts = f64_to_safe_u64(timestamp_us)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        if let Some(&(last_ts, _)) = self.frames.last()
            && ts < last_ts
        {
            return Err(stitch_err_to_js(StitchError::InvalidConfig(format!(
                "probe frame timestamp ({ts}us) precedes previous frame ({last_ts}us)"
            ))));
        }

        let (ds_layout, ds_luma) =
            rgba_to_roi_downscaled_luma(rgba, self.dims).map_err(stitch_err_to_js)?;
        debug_assert_eq!(ds_layout, self.layout);

        let full_layout =
            rgba_to_full_roi_luma_into(rgba, self.dims, &mut self.curr_full_roi_luma)
                .map_err(stitch_err_to_js)?;
        debug_assert_eq!(full_layout, self.layout);

        let pair = if self.has_prev_full_roi {
            Some(
                compute_chrome_pair_metrics(
                    &self.prev_full_roi_luma,
                    &self.curr_full_roi_luma,
                    self.layout.roi_width(),
                    self.dims.height(),
                )
                .map_err(stitch_err_to_js)?,
            )
        } else {
            None
        };

        // Commit state updates atomically only after every fallible step succeeds.
        self.frames.push((ts, ds_luma));
        if let Some(pair_metrics) = pair {
            self.full_width_pairs.push(pair_metrics);
        }
        std::mem::swap(&mut self.prev_full_roi_luma, &mut self.curr_full_roi_luma);
        self.has_prev_full_roi = true;
        self.last_static_bg = None;
        Ok(())
    }

    #[wasm_bindgen(js_name = pushFrameRgba)]
    pub fn push_frame_rgba(&mut self, rgba: &[u8]) -> Result<(), JsValue> {
        let synthetic_ts = (self.frames.len() as u64).saturating_mul(500_000);
        let ts_f64 = u64_to_safe_f64(synthetic_ts)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        self.push_frame_rgba_at(rgba, ts_f64)
    }

    pub fn detect(&self) -> Result<JsValue, JsValue> {
        let h = self.dims.height();
        if h < MIN_ACTIVE_BAND_PX {
            return Err(stitch_err_to_js(StitchError::InvalidCropBand {
                top: 0,
                bottom: h,
                frame_height: h,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            }));
        }
        if self.frames.len() < 2 {
            return Err(stitch_err_to_js(
                StitchError::InsufficientFramesInTrimRange {
                    frame_count: self.frames.len() as u32,
                },
            ));
        }

        let det = detect_chrome_from_pairs(h, &self.full_width_pairs).map_err(stitch_err_to_js)?;
        let dto = ChromeDetectionDto {
            crop_top: det.crop.top(),
            crop_bottom: det.crop.bottom(),
            frame_height: det.crop.frame_height(),
            moving_pairs: det.moving_pairs as u32,
            total_pairs: det.total_pairs as u32,
        };
        to_js_value(&dto)
    }

    /// Runs v2 auto-trim scene-cut detection, clean-window full-width chrome detection, and
    /// full-height static-background modeling in a single call, returning JSON-safe telemetry.
    #[wasm_bindgen(js_name = detectV2)]
    pub fn detect_v2(&mut self, first_ts_us: f64, duration_us: f64) -> Result<JsValue, JsValue> {
        self.last_static_bg = None;
        let first_us = f64_to_safe_u64(first_ts_us)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let dur_us = f64_to_safe_u64(duration_us)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;

        let probe_frames: Vec<ProbeLumaFrame<'_>> = self
            .frames
            .iter()
            .map(|(ts, buf)| ProbeLumaFrame {
                timestamp_us: *ts,
                luma: buf.as_slice(),
            })
            .collect();

        let trim = detect_auto_trim(
            self.layout,
            self.dims.height(),
            &probe_frames,
            first_us,
            dur_us,
        )
        .map_err(stitch_err_to_js)?;

        let clean_pairs = &self.full_width_pairs[trim.clean_start_idx..trim.clean_end_idx - 1];
        let det =
            detect_chrome_from_pairs(self.dims.height(), clean_pairs).map_err(stitch_err_to_js)?;

        let clean_refs: Vec<&[u8]> = self.frames[trim.clean_start_idx..trim.clean_end_idx]
            .iter()
            .map(|(_, buf)| buf.as_slice())
            .collect();

        let static_bg = StaticBgLuma::from_probe_frames(
            self.layout,
            self.dims.height(),
            &clean_refs,
            det.moving_pairs,
        )
        .map_err(stitch_err_to_js)?;
        let bg_summary = static_bg
            .analyze_crop_band(det.crop)
            .map_err(stitch_err_to_js)?;
        self.last_static_bg = Some(static_bg);

        let mut probe_pairs = Vec::with_capacity(trim.pairs.len());
        for p in &trim.pairs {
            probe_pairs.push(convert_probe_pair(p).map_err(stitch_err_to_js)?);
        }

        let dto = ProbeV2ResultDto {
            crop_top: det.crop.top(),
            crop_bottom: det.crop.bottom(),
            frame_height: det.crop.frame_height(),
            moving_pairs: det.moving_pairs as u32,
            total_pairs: det.total_pairs as u32,
            auto_trim_start_us: u64_to_safe_f64(trim.trim_start_us)
                .map_err(|e| stitch_err_to_js(StitchError::from(e)))?,
            auto_trim_end_us: u64_to_safe_f64(trim.trim_end_us)
                .map_err(|e| stitch_err_to_js(StitchError::from(e)))?,
            trim_start_reason: trim.start_reason.as_str(),
            trim_end_reason: trim.end_reason.as_str(),
            chrome_top_stop_reason: det.top_stop_reason.map(convert_stop_reason),
            chrome_bottom_stop_reason: det.bottom_stop_reason.map(convert_stop_reason),
            probe_pairs,
            static_bg: convert_static_bg_summary(bg_summary),
        };
        to_js_value(&dto)
    }

    /// Runs full-width chrome detection and full-height static-background modeling across ALL
    /// pushed probe frames without invoking `detect_auto_trim`, for manual trim-range re-probing.
    ///
    /// When `collapsing_bars` is `Some(true)`, runs the opt-in collapsing-chrome safe-envelope
    /// post-pass on top of `detect_chrome_from_pairs` and re-evaluates static background on the
    /// resulting envelope. Defaults to `false` when omitted (`None`) for backward compatibility.
    #[wasm_bindgen(js_name = detectForManualTrim)]
    pub fn detect_for_manual_trim(
        &mut self,
        collapsing_bars: Option<bool>,
    ) -> Result<JsValue, JsValue> {
        self.last_static_bg = None;
        let h = self.dims.height();
        if h < MIN_ACTIVE_BAND_PX {
            return Err(stitch_err_to_js(StitchError::InvalidCropBand {
                top: 0,
                bottom: h,
                frame_height: h,
                min_active_band_px: MIN_ACTIVE_BAND_PX,
            }));
        }
        if self.frames.len() < 2 {
            return Err(stitch_err_to_js(
                StitchError::InsufficientFramesInTrimRange {
                    frame_count: self.frames.len() as u32,
                },
            ));
        }

        let det = detect_chrome_from_pairs(h, &self.full_width_pairs).map_err(stitch_err_to_js)?;

        let all_refs: Vec<&[u8]> = self.frames.iter().map(|(_, buf)| buf.as_slice()).collect();
        let static_bg = StaticBgLuma::from_probe_frames(
            self.layout,
            self.dims.height(),
            &all_refs,
            det.moving_pairs,
        )
        .map_err(stitch_err_to_js)?;

        let (final_crop, envelope_expanded) = if collapsing_bars.unwrap_or(false) {
            let env = expand_collapsing_chrome_envelope(
                self.layout,
                self.dims.height(),
                &all_refs,
                det.crop,
                Some(&static_bg),
            )
            .map_err(stitch_err_to_js)?;
            (env.crop, env.expanded())
        } else {
            (det.crop, false)
        };

        let bg_summary = static_bg
            .analyze_crop_band(final_crop)
            .map_err(stitch_err_to_js)?;
        self.last_static_bg = Some(static_bg);

        let dto = ManualTrimProbeDto {
            crop_top: final_crop.top(),
            crop_bottom: final_crop.bottom(),
            base_crop_top: det.crop.top(),
            base_crop_bottom: det.crop.bottom(),
            envelope_expanded,
            frame_height: final_crop.frame_height(),
            moving_pairs: det.moving_pairs as u32,
            total_pairs: det.total_pairs as u32,
            chrome_top_stop_reason: det.top_stop_reason.map(convert_stop_reason),
            chrome_bottom_stop_reason: det.bottom_stop_reason.map(convert_stop_reason),
            static_bg: convert_static_bg_summary(bg_summary),
        };
        to_js_value(&dto)
    }

    /// Exports the private full-height [`StaticBgLuma`] built during `detectV2` or
    /// `detectForManualTrim` for worker-private caching across manual crop edits and Stage 1
    /// stitching.
    #[wasm_bindgen(js_name = exportStaticBgLuma)]
    pub fn export_static_bg_luma(&self) -> Result<JsValue, JsValue> {
        let Some(ref bg) = self.last_static_bg else {
            return Err(stitch_err_to_js(StitchError::InvalidConfig(
                "detectV2 or detectForManualTrim must be called before exportStaticBgLuma"
                    .to_owned(),
            )));
        };

        let obj = js_sys::Object::new();
        let bg_luma = js_sys::Uint8Array::from(bg.bg_luma());
        let inlier_mask = js_sys::Uint8Array::from(bg.inlier_mask());
        let set_prop = |k: &str, v: JsValue| -> Result<(), JsValue> {
            js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v).map(|_| ())
        };
        set_prop("sourceWidth", JsValue::from(bg.layout().source_width()))?;
        set_prop("dsWidth", JsValue::from(bg.layout().ds_width()))?;
        set_prop("height", JsValue::from(bg.height()))?;
        set_prop("movingPairs", JsValue::from(bg.moving_pairs() as u32))?;
        set_prop("bgLuma", bg_luma.into())?;
        set_prop("inlierMask", inlier_mask.into())?;
        Ok(obj.into())
    }
}

/// Evaluates static-background summary metrics on a manually edited `[cropTop .. cropBottom)` band
/// using the cached full-height `StaticBgLuma` bytes.
#[wasm_bindgen(js_name = analyzeStaticBgCrop)]
pub fn analyze_static_bg_crop(
    bg_luma_bytes: &[u8],
    inlier_mask_bytes: &[u8],
    source_width: u32,
    frame_height: u32,
    moving_pairs: u32,
    crop_top: u32,
    crop_bottom: u32,
) -> Result<JsValue, JsValue> {
    let layout = RoiHorizontalLayout::for_width(source_width).map_err(stitch_err_to_js)?;
    let crop = CropBand::new(crop_top, crop_bottom, frame_height).map_err(stitch_err_to_js)?;
    let bg = StaticBgLuma::from_raw(
        layout,
        frame_height,
        bg_luma_bytes.to_vec(),
        inlier_mask_bytes.to_vec(),
        moving_pairs as usize,
    )
    .map_err(stitch_err_to_js)?;
    let summary = bg.analyze_crop_band(crop).map_err(stitch_err_to_js)?;
    to_js_value(&convert_static_bg_summary(summary))
}

/// Filters candidate active-band RGBA frames to distinct moving frames, spills accepted RGB24
/// bands into a temporary OPFS `probe_bg.rgb` handle, and streams 64 rows at a time into a
/// finalized `bg_median.rgb` handle.
#[wasm_bindgen]
pub struct WasmBgMedianBuilder {
    probe_store: Option<RgbStripStore<JsSyncStore>>,
    dims: FrameDims,
    layout: RoiHorizontalLayout,
    max_frames: u32,
    accepted_frames: u32,
    last_accepted_roi_luma: Option<Vec<u8>>,
    rgb_scratch: Vec<u8>,
}

#[wasm_bindgen]
impl WasmBgMedianBuilder {
    #[wasm_bindgen(constructor)]
    pub fn new(
        probe_bg_handle: SyncAccessHandleLike,
        width: u32,
        band_height: u32,
        max_frames: u32,
        max_opfs_bytes: f64,
    ) -> Result<WasmBgMedianBuilder, JsValue> {
        let dims = FrameDims::new(width, band_height).map_err(stitch_err_to_js)?;
        if max_frames < MIN_MOVING_FRAMES_FOR_BG_MEDIAN {
            return Err(stitch_err_to_js(StitchError::InvalidConfig(format!(
                "max_frames ({max_frames}) must be at least {MIN_MOVING_FRAMES_FOR_BG_MEDIAN}"
            ))));
        }
        let max_bytes = f64_to_safe_u64(max_opfs_bytes)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let max_height_px = band_height
            .checked_mul(max_frames)
            .ok_or_else(|| {
                stitch_err_to_js(StitchError::InvalidDimension {
                    width,
                    height: band_height,
                })
            })?;
        let layout = RoiHorizontalLayout::for_width(width).map_err(stitch_err_to_js)?;

        let rgb_len = usize::try_from(dims.rgb_frame_bytes()).map_err(|_| {
            stitch_err_to_js(StitchError::InvalidDimension {
                width,
                height: band_height,
            })
        })?;
        let probe_store = RgbStripStore::create(
            JsSyncStore::new(probe_bg_handle),
            dims.width_nz(),
            StripLimits {
                max_height_px,
                max_bytes,
            },
        )
        .map_err(stitch_err_to_js)?;

        Ok(Self {
            probe_store: Some(probe_store),
            dims,
            layout,
            max_frames,
            accepted_frames: 0,
            last_accepted_roi_luma: None,
            rgb_scratch: vec![0u8; rgb_len],
        })
    }

    #[wasm_bindgen(js_name = pushCandidateFrameRgba)]
    pub fn push_candidate_frame_rgba(&mut self, rgba: &[u8]) -> Result<bool, JsValue> {
        let probe_store = self
            .probe_store
            .as_mut()
            .ok_or_else(|| stitch_err_to_js(StitchError::StoreAlreadyFinalized))?;

        let expected = self.dims.rgba_frame_bytes();
        let actual = rgba.len() as u64;
        if actual != expected {
            return Err(stitch_err_to_js(StitchError::InvalidBufferLength {
                expected,
                actual,
            }));
        }

        if self.accepted_frames >= self.max_frames {
            return Ok(false);
        }

        let (_, curr_luma) =
            rgba_to_roi_downscaled_luma(rgba, self.dims).map_err(stitch_err_to_js)?;
        if let Some(ref prev_luma) = self.last_accepted_roi_luma {
            let mad = roi_central_band_mad(prev_luma, &curr_luma, self.layout, self.dims.height())
                .map_err(stitch_err_to_js)?;
            if mad < PAIR_MOTION_THRESHOLD {
                return Ok(false);
            }
        }

        for (px_in, px_out) in rgba
            .as_chunks::<{ BYTES_PER_RGBA_PIXEL as usize }>()
            .0
            .iter()
            .zip(
                self.rgb_scratch
                    .as_chunks_mut::<{ BYTES_PER_RGB_PIXEL as usize }>()
                    .0
                    .iter_mut(),
            )
        {
            px_out[0] = px_in[0];
            px_out[1] = px_in[1];
            px_out[2] = px_in[2];
        }

        probe_store
            .append_rows(&self.rgb_scratch)
            .map_err(stitch_err_to_js)?;
        self.last_accepted_roi_luma = Some(curr_luma);
        self.accepted_frames += 1;
        Ok(true)
    }

    #[wasm_bindgen(js_name = acceptedFrames)]
    pub fn accepted_frames(&self) -> u32 {
        self.accepted_frames
    }

    #[wasm_bindgen(js_name = buildMedian)]
    pub fn build_median(
        &mut self,
        bg_median_handle: SyncAccessHandleLike,
    ) -> Result<JsValue, JsValue> {
        let mut probe_store = self
            .probe_store
            .take()
            .ok_or_else(|| stitch_err_to_js(StitchError::StoreAlreadyFinalized))?;

        if self.accepted_frames < MIN_MOVING_FRAMES_FOR_BG_MEDIAN {
            return Err(stitch_err_to_js(
                StitchError::InsufficientMovingFramesForBackground {
                    found: self.accepted_frames,
                    required: MIN_MOVING_FRAMES_FOR_BG_MEDIAN,
                },
            ));
        }

        probe_store.finalize().map_err(stitch_err_to_js)?;
        let (_, BgMedianResult {
            width,
            height,
            frame_count,
            solid_color_rgb,
        }) = build_rgb_median_background(
            &mut probe_store,
            JsSyncStore::new(bg_median_handle),
            self.dims.height(),
            self.accepted_frames,
        )
        .map_err(stitch_err_to_js)?;

        self.last_accepted_roi_luma = None;
        self.rgb_scratch.clear();

        let dto = BgMedianResultDto {
            width,
            height,
            frame_count,
            solid_color_rgb,
        };
        to_js_value(&dto)
    }
}

/// Stateful Stage 1 vertical scroll stitcher spilling RGB24 rows to an OPFS `SyncAccessHandle`.
#[wasm_bindgen]
pub struct WasmStitchSession {
    inner: Option<ScrollStitcher<JsSyncStore, JsSyncStore>>,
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
        Self::new_with_background(
            strip_handle,
            width,
            height,
            crop_top,
            crop_bottom,
            max_height_px,
            max_opfs_bytes,
            BackgroundMode::Crossfade.as_str(),
            None,
            None,
            0,
            None,
            None,
        )
    }

    #[wasm_bindgen(js_name = newWithBackground)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_background(
        strip_handle: SyncAccessHandleLike,
        width: u32,
        height: u32,
        crop_top: u32,
        crop_bottom: u32,
        max_height_px: u32,
        max_opfs_bytes: f64,
        background_mode: &str,
        static_bg_luma: Option<Vec<u8>>,
        static_bg_inlier_mask: Option<Vec<u8>>,
        static_bg_moving_pairs: u32,
        bg_median_handle: Option<SyncAccessHandleLike>,
        solid_rgb: Option<Vec<u8>>,
    ) -> Result<WasmStitchSession, JsValue> {
        let dims = FrameDims::new(width, height).map_err(stitch_err_to_js)?;
        let crop = CropBand::new(crop_top, crop_bottom, height).map_err(stitch_err_to_js)?;
        let max_bytes = f64_to_safe_u64(max_opfs_bytes)
            .map_err(|e| stitch_err_to_js(StitchError::from(e)))?;
        let mode = BackgroundMode::parse_str(background_mode).map_err(stitch_err_to_js)?;

        let static_bg = match (static_bg_luma, static_bg_inlier_mask) {
            (Some(luma), Some(mask)) => {
                let layout =
                    RoiHorizontalLayout::for_width(dims.width()).map_err(stitch_err_to_js)?;
                let full_bg = StaticBgLuma::from_raw(
                    layout,
                    dims.height(),
                    luma,
                    mask,
                    static_bg_moving_pairs as usize,
                )
                .map_err(stitch_err_to_js)?;
                Some(full_bg.slice_crop_band(crop).map_err(stitch_err_to_js)?)
            }
            (None, None) => None,
            _ => {
                return Err(stitch_err_to_js(StitchError::InvalidConfig(
                    "staticBgLuma and staticBgInlierMask must both be provided or both omitted"
                        .to_owned(),
                )));
            }
        };

        let background = match mode {
            BackgroundMode::Crossfade => StitchBackground::Crossfade,
            BackgroundMode::Mirror => {
                let handle = bg_median_handle.ok_or_else(|| {
                    stitch_err_to_js(StitchError::InvalidConfig(
                        "bgMedianHandle is required for mirror background mode".to_owned(),
                    ))
                })?;
                let bg_store = RgbStripStore::open_finalized(JsSyncStore::new(handle))
                    .map_err(stitch_err_to_js)?;
                let compositor = BackgroundCompositor::new(dims.width(), crop.active_height())
                    .map_err(stitch_err_to_js)?;
                StitchBackground::Mirror {
                    bg_store,
                    compositor,
                }
            }
            BackgroundMode::Solid => {
                let handle = bg_median_handle.ok_or_else(|| {
                    stitch_err_to_js(StitchError::InvalidConfig(
                        "bgMedianHandle is required for solid background mode".to_owned(),
                    ))
                })?;
                let rgb_vec = solid_rgb.ok_or_else(|| {
                    stitch_err_to_js(StitchError::InvalidConfig(
                        "solidRgb ([r, g, b]) is required for solid background mode".to_owned(),
                    ))
                })?;
                let solid_arr: [u8; 3] = rgb_vec.try_into().map_err(|_| {
                    stitch_err_to_js(StitchError::InvalidConfig(
                        "solidRgb must have exact length 3".to_owned(),
                    ))
                })?;
                let bg_store = RgbStripStore::open_finalized(JsSyncStore::new(handle))
                    .map_err(stitch_err_to_js)?;
                let compositor = BackgroundCompositor::new(dims.width(), crop.active_height())
                    .map_err(stitch_err_to_js)?;
                StitchBackground::Solid {
                    bg_store,
                    compositor,
                    solid_rgb: solid_arr,
                }
            }
        };

        let config = StitcherConfig {
            limits: StripLimits {
                max_height_px,
                max_bytes,
            },
            ..StitcherConfig::default()
        };

        let store = JsSyncStore::new(strip_handle);
        let stitcher = ScrollStitcher::new_with_background(
            store, dims, crop, config, static_bg, background,
        )
        .map_err(stitch_err_to_js)?;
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

    #[wasm_bindgen(js_name = peakFrameIndex)]
    pub fn peak_frame_index(&self) -> u32 {
        self.inner
            .as_ref()
            .map_or(0, ScrollStitcher::peak_frame_index)
    }

    #[wasm_bindgen(js_name = endedAtPeak)]
    pub fn ended_at_peak(&self) -> bool {
        self.inner
            .as_ref()
            .is_none_or(ScrollStitcher::ended_at_peak)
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
