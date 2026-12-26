import {
  MAX_FRAME_PIXELS,
  MAX_OPFS_BYTES,
  MAX_STITCHED_HEIGHT_PX,
  MIN_ACTIVE_BAND_PX,
  PipelineError,
  getErrorMessage,
  getErrorName,
  isBackgroundMode,
  normalizePipelineError,
  type BackgroundMode,
  type ChromeStopReason,
  type EncodeCompleteEvent,
  type ExportFormat,
  type FrameTraceSample,
  type OutputMimeType,
  type PipelineStage,
  type PreviewTileEvent,
  type ProbePairMetrics,
  type ProbeResultEvent,
  type ProgressEvent,
  type ReprobeTrimResultEvent,
  type ScalePreset,
  type SeamRecord,
  type StaticBgSummary,
  type StitchBreakdownMs,
  type StitchCompleteEvent,
  type StitchStats,
  type TrimReason,
} from '../protocol.ts';
import type { OpfsJobManager, SyncAccessHandleLike } from './opfs.ts';

export const MAX_PROBE_SAMPLES = 24;
export const MAX_REPROBE_SAMPLES = 20;
export const MAX_COLLAPSING_REPROBE_SAMPLES = 22;
export const DEFAULT_PREVIEW_MAX_WIDTH = 480;
export const DEFAULT_PNG_STEP_ROWS = 256;
export const BG_MEDIAN_MAX_CANDIDATES = 15;
export const BG_MEDIAN_MAX_FRAMES = 9;
const MIN_PROBE_SAMPLE_GAP_SEC = 0.08;
const MIN_REPROBE_SAMPLE_GAP_SEC = 0.04;
const PROBE_END_SAFETY_MARGIN_SEC = 0.02;
const COLLAPSING_LEAD_OFFSETS = [0, 0.1, 0.22, 0.38, 0.62, 1.0] as const;
const COLLAPSING_TRAIL_SEGMENTS = 16;

export function yieldToMacrotask(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

export function wrapDecodeError(
  err: unknown,
  stage: PipelineStage,
  isUnsupportedFormat?: (value: unknown) => boolean,
): PipelineError {
  if (isUnsupportedFormat?.(err) || getErrorName(err) === 'UnsupportedInputFormatError') {
    return new PipelineError('UNSUPPORTED_MEDIA', stage, getErrorMessage(err), {
      cause: err,
    });
  }
  return normalizePipelineError(err, stage, 'DECODE_ERROR');
}

export interface CropBandSelection {
  readonly top: number;
  readonly bottom: number;
}

export interface DecodedFrameChunk {
  readonly frameIndex: number;
  readonly timestampSec: number;
  readonly timestampUs: number;
  readonly isInitial: boolean;
  /** Full frame RGBA for frame 0; active-band RGBA for subsequent frames. */
  readonly rgba: Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface StreamFramesResult {
  readonly frameCount: number;
  /** Bottom chrome RGBA from the final valid frame when cropBottom < frameHeight; null otherwise. */
  readonly bottomChromeRgba: Uint8Array | null;
  readonly decodeDrawMs: number;
  readonly getImageDataMs: number;
}

export interface PreviewFrame {
  readonly rgba: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly timestampSec: number;
}

export interface MediaDecoder {
  readonly width: number;
  readonly height: number;
  readonly durationSec: number;
  readonly firstTimestampSec: number;

  probeSamples(
    timestampsSec: readonly number[],
    onSample: (rgba: Uint8Array, index: number, timestampSec: number) => void,
    isCancelled: () => boolean,
  ): Promise<number>;

  sampleActiveBandsAt(
    timestampsSec: readonly number[],
    cropBand: CropBandSelection,
    onBand: (rgba: Uint8Array, index: number, timestampSec: number) => boolean | void,
    isCancelled: () => boolean,
  ): Promise<number>;

  sampleAt(timestampSec: number, maxPreviewWidth?: number): Promise<PreviewFrame>;

  sampleBottomChromeAt(timestampSec: number, cropBottom: number): Promise<Uint8Array | null>;

  streamFrames(
    trimStartSec: number,
    trimEndSec: number,
    cropBand: CropBandSelection,
    onFrame: (frame: DecodedFrameChunk) => Promise<void> | void,
    isCancelled: () => boolean,
  ): Promise<StreamFramesResult>;

  dispose(): void;
}

export type DecoderFactory = (file: File) => Promise<MediaDecoder>;

export interface WasmChromeDetectionResult {
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly frameHeight: number;
  readonly movingPairs: number;
  readonly totalPairs: number;
}

export interface WasmProbeV2Result {
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly frameHeight: number;
  readonly movingPairs: number;
  readonly totalPairs: number;
  readonly autoTrimStartUs: number;
  readonly autoTrimEndUs: number;
  readonly trimStartReason: TrimReason;
  readonly trimEndReason: TrimReason;
  readonly chromeTopStopReason: ChromeStopReason | null | undefined;
  readonly chromeBottomStopReason: ChromeStopReason | null | undefined;
  readonly probePairs: ProbePairMetrics[];
  readonly staticBg: StaticBgSummary;
}

export interface WasmManualTrimProbeResult {
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly baseCropTop: number;
  readonly baseCropBottom: number;
  readonly envelopeExpanded: boolean;
  readonly frameHeight: number;
  readonly movingPairs: number;
  readonly totalPairs: number;
  readonly chromeTopStopReason: ChromeStopReason | null | undefined;
  readonly chromeBottomStopReason: ChromeStopReason | null | undefined;
  readonly staticBg: StaticBgSummary;
}

export interface CachedStaticBgLuma {
  readonly sourceWidth: number;
  readonly dsWidth: number;
  readonly height: number;
  readonly movingPairs: number;
  readonly bgLuma: Uint8Array;
  readonly inlierMask: Uint8Array;
}

export interface WasmChromeProbeLike {
  pushFrameRgbaAt(rgba: Uint8Array, timestampUs: number): void;
  pushFrameRgba(rgba: Uint8Array): void;
  detect(): WasmChromeDetectionResult;
  detectV2(firstTsUs: number, durationUs: number): WasmProbeV2Result;
  detectForManualTrim(collapsingBars?: boolean): WasmManualTrimProbeResult;
  exportStaticBgLuma(): CachedStaticBgLuma;
  free(): void;
}

export interface WasmBgMedianResult {
  readonly width: number;
  readonly height: number;
  readonly frameCount: number;
  readonly solidColorRgb: number[];
}

export interface WasmBgMedianBuilderLike {
  pushCandidateFrameRgba(rgba: Uint8Array): boolean;
  acceptedFrames(): number;
  buildMedian(bgMedianHandle: SyncAccessHandleLike): WasmBgMedianResult;
  free(): void;
}

export interface WasmStitchFinalizeResult {
  readonly stitchedWidth: number;
  readonly stitchedHeight: number;
  readonly seams: SeamRecord[];
  readonly trace: FrameTraceSample[];
  readonly stats: StitchStats;
}

export interface WasmStitchSessionLike {
  pushInitialFrameRgba(rgba: Uint8Array, timestampUs: number): void;
  pushActiveBandRgba(rgba: Uint8Array, timestampUs: number): string;
  currentOutputHeight(): number;
  peakFrameIndex(): number;
  endedAtPeak(): boolean;
  finalizeRgba(bottomChromeRgba: Uint8Array | null): WasmStitchFinalizeResult;
  free(): void;
}

export interface WasmPngEncodeStepProgress {
  readonly rowsWritten: number;
  readonly totalRows: number;
  readonly done: boolean;
}

export interface WasmEncodeSummary {
  readonly width: number;
  readonly height: number;
  readonly bytesWritten: number;
}

export interface WasmPngEncodeJobLike {
  step(maxRows: number): WasmPngEncodeStepProgress;
  finish(): WasmEncodeSummary;
  abort(): void;
  free(): void;
}

export interface WasmPreviewTileResult {
  readonly width: number;
  readonly height: number;
  readonly startRow: number;
  readonly sourceRows: number;
  readonly rgba: Uint8Array;
}

export interface WasmBackend {
  createChromeProbe(width: number, height: number): WasmChromeProbeLike;
  analyzeStaticBgCrop(
    bgLuma: Uint8Array,
    inlierMask: Uint8Array,
    sourceWidth: number,
    frameHeight: number,
    movingPairs: number,
    cropTop: number,
    cropBottom: number,
  ): StaticBgSummary;
  createBgMedianBuilder(
    probeBgHandle: SyncAccessHandleLike,
    width: number,
    bandHeight: number,
    maxFrames: number,
    maxOpfsBytes: number,
  ): WasmBgMedianBuilderLike;
  createStitchSession(
    stripHandle: SyncAccessHandleLike,
    width: number,
    height: number,
    cropTop: number,
    cropBottom: number,
    maxHeightPx: number,
    maxOpfsBytes: number,
    backgroundMode: BackgroundMode,
    staticBg: CachedStaticBgLuma | null,
    bgMedianHandle: SyncAccessHandleLike | null,
    solidRgb: Uint8Array | null,
  ): WasmStitchSessionLike;
  createPngEncodeJob(
    stripHandle: SyncAccessHandleLike,
    outHandle: SyncAccessHandleLike,
    scalePreset: ScalePreset,
    maxOutputBytes: number,
  ): WasmPngEncodeJobLike;
  encodeJpegSync(
    stripHandle: SyncAccessHandleLike,
    outHandle: SyncAccessHandleLike,
    scalePreset: ScalePreset,
    quality: number,
    maxOutputBytes: number,
    onProgress?: (rowsDone: number, totalRows: number) => void,
  ): WasmEncodeSummary;
  renderPreviewTile(
    stripHandle: SyncAccessHandleLike,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ): WasmPreviewTileResult;
  wasmMemoryBytes(): number;
}

/** Structural contract matching the generated `stitch_wasm.js` module exports. */
export interface WasmModuleExportsLike {
  readonly WasmChromeProbe: new (width: number, height: number) => WasmChromeProbeLike;
  readonly analyzeStaticBgCrop: (
    bgLumaBytes: Uint8Array,
    inlierMaskBytes: Uint8Array,
    sourceWidth: number,
    frameHeight: number,
    movingPairs: number,
    cropTop: number,
    cropBottom: number,
  ) => StaticBgSummary;
  readonly WasmBgMedianBuilder: new (
    probeBgHandle: SyncAccessHandleLike,
    width: number,
    bandHeight: number,
    maxFrames: number,
    maxOpfsBytes: number,
  ) => WasmBgMedianBuilderLike;
  readonly WasmStitchSession: {
    new (
      stripHandle: SyncAccessHandleLike,
      width: number,
      height: number,
      cropTop: number,
      cropBottom: number,
      maxHeightPx: number,
      maxOpfsBytes: number,
    ): WasmStitchSessionLike;
    newWithBackground(
      stripHandle: SyncAccessHandleLike,
      width: number,
      height: number,
      cropTop: number,
      cropBottom: number,
      maxHeightPx: number,
      maxOpfsBytes: number,
      backgroundMode: string,
      staticBgLuma: Uint8Array | null | undefined,
      staticBgInlierMask: Uint8Array | null | undefined,
      staticBgMovingPairs: number,
      bgMedianHandle?: SyncAccessHandleLike | null,
      solidRgb?: Uint8Array | null,
    ): WasmStitchSessionLike;
  };
  readonly WasmPngEncodeJob: new (
    stripHandle: SyncAccessHandleLike,
    outHandle: SyncAccessHandleLike,
    scalePreset: string,
    maxOutputBytes: number,
  ) => WasmPngEncodeJobLike;
  readonly encode_jpeg_sync: (
    stripHandle: SyncAccessHandleLike,
    outHandle: SyncAccessHandleLike,
    scalePreset: string,
    quality: number,
    maxOutputBytes: number,
    onProgress?: ((rowsDone: number, totalRows: number) => void) | null,
  ) => WasmEncodeSummary;
  readonly render_preview_tile: (
    stripHandle: SyncAccessHandleLike,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ) => WasmPreviewTileResult;
  readonly wasm_memory_bytes: () => number;
}

export function createRealWasmBackend(mod: WasmModuleExportsLike): WasmBackend {
  return {
    createChromeProbe: (width, height) => new mod.WasmChromeProbe(width, height),
    analyzeStaticBgCrop: (
      bgLuma,
      inlierMask,
      sourceWidth,
      frameHeight,
      movingPairs,
      cropTop,
      cropBottom,
    ) =>
      mod.analyzeStaticBgCrop(
        bgLuma,
        inlierMask,
        sourceWidth,
        frameHeight,
        movingPairs,
        cropTop,
        cropBottom,
      ),
    createBgMedianBuilder: (probeBgHandle, width, bandHeight, maxFrames, maxOpfsBytes) =>
      new mod.WasmBgMedianBuilder(probeBgHandle, width, bandHeight, maxFrames, maxOpfsBytes),
    createStitchSession: (
      stripHandle,
      width,
      height,
      cropTop,
      cropBottom,
      maxHeightPx,
      maxOpfsBytes,
      backgroundMode,
      staticBg,
      bgMedianHandle,
      solidRgb,
    ) =>
      mod.WasmStitchSession.newWithBackground(
        stripHandle,
        width,
        height,
        cropTop,
        cropBottom,
        maxHeightPx,
        maxOpfsBytes,
        backgroundMode,
        staticBg?.bgLuma ?? null,
        staticBg?.inlierMask ?? null,
        staticBg?.movingPairs ?? 0,
        bgMedianHandle,
        solidRgb,
      ),
    createPngEncodeJob: (stripHandle, outHandle, scalePreset, maxOutputBytes) =>
      new mod.WasmPngEncodeJob(stripHandle, outHandle, scalePreset, maxOutputBytes),
    encodeJpegSync: (
      stripHandle,
      outHandle,
      scalePreset,
      quality,
      maxOutputBytes,
      onProgress,
    ) =>
      mod.encode_jpeg_sync(
        stripHandle,
        outHandle,
        scalePreset,
        quality,
        maxOutputBytes,
        onProgress ?? null,
      ),
    renderPreviewTile: (stripHandle, startRow, rowCount, targetWidth) =>
      mod.render_preview_tile(stripHandle, startRow, rowCount, targetWidth),
    wasmMemoryBytes: () => mod.wasm_memory_bytes(),
  };
}

export interface StitchParams {
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly trimStartSec: number;
  readonly trimEndSec: number;
  readonly exportFormat: ExportFormat;
  readonly jpegQuality: number;
  readonly scalePreset: ScalePreset;
  readonly backgroundMode: BackgroundMode;
}

export interface EncodeParams {
  readonly exportFormat: ExportFormat;
  readonly jpegQuality: number;
  readonly scalePreset: ScalePreset;
}

export type ProgressCallback = (event: ProgressEvent) => void;

export interface StitchPipelineDeps {
  readonly opfs: OpfsJobManager;
  readonly openDecoder: DecoderFactory;
  readonly wasm: WasmBackend;
  readonly nowMs?: () => number;
  readonly maxStitchedHeightPx?: number;
  readonly maxOpfsBytes?: number;
  readonly pngStepRows?: number;
  readonly yieldFn?: () => Promise<void>;
}

export interface StitchRunResult {
  readonly stitch: StitchCompleteEvent;
  readonly encode: EncodeCompleteEvent;
}

class TimedSyncAccessHandle implements SyncAccessHandleLike {
  private readonly inner: SyncAccessHandleLike;
  private readonly nowMs: () => number;
  private readonly onElapsed: (ms: number) => void;

  constructor(
    inner: SyncAccessHandleLike,
    nowMs: () => number,
    onElapsed: (ms: number) => void,
  ) {
    this.inner = inner;
    this.nowMs = nowMs;
    this.onElapsed = onElapsed;
  }

  read(buffer: Uint8Array, options?: { at?: number }): number {
    const t0 = this.nowMs();
    try {
      return this.inner.read(buffer, options);
    } finally {
      this.onElapsed(Math.max(0, this.nowMs() - t0));
    }
  }

  write(buffer: Uint8Array, options?: { at?: number }): number {
    const t0 = this.nowMs();
    try {
      return this.inner.write(buffer, options);
    } finally {
      this.onElapsed(Math.max(0, this.nowMs() - t0));
    }
  }

  getSize(): number {
    const t0 = this.nowMs();
    try {
      return this.inner.getSize();
    } finally {
      this.onElapsed(Math.max(0, this.nowMs() - t0));
    }
  }

  truncate(newSize: number): void {
    const t0 = this.nowMs();
    try {
      this.inner.truncate(newSize);
    } finally {
      this.onElapsed(Math.max(0, this.nowMs() - t0));
    }
  }

  flush(): void {
    const t0 = this.nowMs();
    try {
      this.inner.flush();
    } finally {
      this.onElapsed(Math.max(0, this.nowMs() - t0));
    }
  }

  close(): void {
    this.inner.close();
  }
}

function defaultNowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function toSafeMicrosecondTimestamp(timestampSec: number): number {
  if (!Number.isFinite(timestampSec) || timestampSec <= 0) {
    return 0;
  }
  const us = Math.round(timestampSec * 1_000_000);
  if (!Number.isSafeInteger(us) || us < 0) {
    return 0;
  }
  return us;
}

/**
 * Generates denser start/end probe timestamps anchored at `firstTimestampSec` and strictly
 * `< durationSec` (up to 6 leading, 10 middle, 8 trailing; sorted, deduplicated `>= 0.08s`,
 * capped at 24 samples).
 */
export function buildProbeTimestamps(firstTimestampSec: number, durationSec: number): number[] {
  if (!Number.isFinite(firstTimestampSec) || !Number.isFinite(durationSec)) {
    throw new PipelineError(
      'UNSUPPORTED_MEDIA',
      'probe',
      'Video has non-finite timestamps or duration',
    );
  }
  const start = Math.max(0, firstTimestampSec);
  const span = durationSec - start;
  if (!Number.isFinite(span) || span <= 0) {
    throw new PipelineError(
      'UNSUPPORTED_MEDIA',
      'probe',
      'Video has zero or invalid duration',
    );
  }

  const end = Math.max(start, durationSec - PROBE_END_SAFETY_MARGIN_SEC);
  if (end <= start) {
    return [start, start + span * 0.5];
  }

  const effSpan = end - start;
  const leadSpan = Math.min(2.0, effSpan * 0.25);
  const leadEnd = start + leadSpan;
  const trailSpan = Math.min(2.5, effSpan * 0.25);
  const trailStart = end - trailSpan;

  const raw: number[] = [];
  // Up to 6 leading samples in [start, leadEnd]
  for (let i = 0; i < 6; i++) {
    raw.push(start + (leadSpan * i) / 5);
  }
  // Up to 10 middle samples strictly inside (leadEnd, trailStart)
  if (trailStart > leadEnd) {
    const midSpan = trailStart - leadEnd;
    for (let i = 1; i <= 10; i++) {
      raw.push(leadEnd + (midSpan * i) / 11);
    }
  }
  // Up to 8 trailing samples in [trailStart, end]
  for (let i = 0; i < 8; i++) {
    raw.push(trailStart + (trailSpan * i) / 7);
  }

  raw.sort((a, b) => a - b);

  const deduped: number[] = [start];
  for (const ts of raw) {
    if (ts < start || ts >= durationSec) {
      continue;
    }
    const prev = deduped[deduped.length - 1]!;
    if (ts - prev >= MIN_PROBE_SAMPLE_GAP_SEC - 1e-9) {
      deduped.push(ts);
    }
  }

  if (deduped.length < 2) {
    deduped.push(end);
  } else if (end > deduped[deduped.length - 1]!) {
    deduped[deduped.length - 1] = end;
  }

  return deduped.slice(0, MAX_PROBE_SAMPLES);
}

/**
 * Generates strictly increasing timestamps inside a user's manual `[startSec .. endSec]` trim
 * window (clamped against `firstTimestampSec` and EOF safety margin).
 *
 * When `collapsingBars === false`, produces up to `MAX_REPROBE_SAMPLES` (20) uniform samples
 * (bit-for-bit identical to Wave 1). When `collapsingBars === true`, front-loads 6 geometric
 * leading samples across `min(0.6, span * 0.25)` plus 16 uniform samples across the remainder
 * (deduplicated `>= 0.04s`, guaranteed `>= 2` endpoints, capped at `MAX_COLLAPSING_REPROBE_SAMPLES`).
 */
export function buildTrimRangeProbeTimestamps(
  firstTimestampSec: number,
  startSec: number,
  endSec: number,
  durationSec: number,
  collapsingBars = false,
): number[] {
  if (
    !Number.isFinite(firstTimestampSec) ||
    !Number.isFinite(startSec) ||
    !Number.isFinite(endSec) ||
    !Number.isFinite(durationSec) ||
    durationSec <= 0
  ) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      'reprobe',
      'Trim range timestamps and duration must be finite positive values',
    );
  }

  const safeFirst = Math.max(0, firstTimestampSec);
  const safeStart = Math.max(startSec, safeFirst);
  if (safeStart >= endSec) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      'reprobe',
      `Trim range [${startSec}s..${endSec}s] does not overlap decodable media starting at ${safeFirst}s`,
    );
  }

  const safeEnd =
    endSec >= durationSec - PROBE_END_SAFETY_MARGIN_SEC
      ? Math.max(safeStart, durationSec - PROBE_END_SAFETY_MARGIN_SEC)
      : endSec;

  if (safeEnd <= safeStart) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      'reprobe',
      `Trim range [${startSec}s..${endSec}s] is too narrow to re-probe`,
    );
  }

  const span = safeEnd - safeStart;
  if (!collapsingBars) {
    const rawCount = Math.min(
      MAX_REPROBE_SAMPLES,
      Math.max(2, Math.floor(span / MIN_REPROBE_SAMPLE_GAP_SEC) + 1),
    );
    const deduped: number[] = [safeStart];
    for (let i = 1; i < rawCount - 1; i++) {
      const ts = safeStart + (span * i) / (rawCount - 1);
      const prev = deduped[deduped.length - 1]!;
      if (ts - prev >= MIN_REPROBE_SAMPLE_GAP_SEC - 1e-9 && ts < safeEnd) {
        deduped.push(ts);
      }
    }
    if (safeEnd > deduped[deduped.length - 1]!) {
      deduped.push(safeEnd);
    }
    return deduped.slice(0, MAX_REPROBE_SAMPLES);
  }

  const leadSpan = Math.min(0.6, span * 0.25);
  const leadEnd = safeStart + leadSpan;
  const remSpan = safeEnd - leadEnd;

  const raw: number[] = [];
  for (const offset of COLLAPSING_LEAD_OFFSETS) {
    raw.push(safeStart + leadSpan * offset);
  }
  for (let i = 1; i < COLLAPSING_TRAIL_SEGMENTS; i++) {
    raw.push(leadEnd + (remSpan * i) / COLLAPSING_TRAIL_SEGMENTS);
  }

  const deduped: number[] = [safeStart];
  for (const ts of raw) {
    if (ts <= safeStart || ts >= safeEnd) {
      continue;
    }
    const prev = deduped[deduped.length - 1]!;
    if (ts - prev >= MIN_REPROBE_SAMPLE_GAP_SEC - 1e-9) {
      deduped.push(ts);
    }
  }

  if (deduped.length < 2) {
    deduped.push(safeEnd);
  } else {
    const last = deduped[deduped.length - 1]!;
    if (
      safeEnd - last >= MIN_REPROBE_SAMPLE_GAP_SEC - 1e-9 &&
      deduped.length < MAX_COLLAPSING_REPROBE_SAMPLES
    ) {
      deduped.push(safeEnd);
    } else if (safeEnd > last) {
      deduped[deduped.length - 1] = safeEnd;
    }
  }

  return deduped.slice(0, MAX_COLLAPSING_REPROBE_SAMPLES);
}

function buildBgCandidateTimestamps(
  firstTimestampSec: number,
  trimStartSec: number,
  trimEndSec: number,
  durationSec: number,
): number[] {
  const safeEnd =
    trimEndSec >= durationSec - PROBE_END_SAFETY_MARGIN_SEC
      ? Math.max(trimStartSec, durationSec - PROBE_END_SAFETY_MARGIN_SEC)
      : trimEndSec;
  const safeStart = Math.min(safeEnd, Math.max(trimStartSec, firstTimestampSec));
  if (safeEnd <= safeStart) {
    return [safeStart];
  }
  const timestamps: number[] = [];
  const count = BG_MEDIAN_MAX_CANDIDATES;
  for (let i = 0; i < count; i++) {
    timestamps.push(safeStart + ((safeEnd - safeStart) * i) / (count - 1));
  }
  return timestamps;
}

function validateCropBand(cropTop: number, cropBottom: number, frameHeight: number): void {
  if (
    !Number.isInteger(cropTop) ||
    !Number.isInteger(cropBottom) ||
    cropTop < 0 ||
    cropTop >= cropBottom ||
    cropBottom > frameHeight ||
    cropBottom - cropTop < MIN_ACTIVE_BAND_PX
  ) {
    throw new PipelineError(
      'INVALID_CROP_BAND',
      'stitch',
      `Invalid crop band [${cropTop}..${cropBottom}] for frame height ${frameHeight} (minimum active band ${MIN_ACTIVE_BAND_PX}px)`,
    );
  }
}

export function validateAndClampTrimRange(
  trimStartSec: number,
  trimEndSec: number,
  durationSec: number,
  stage: PipelineStage = 'stitch',
): { startSec: number; endSec: number } {
  if (!Number.isFinite(trimStartSec) || !Number.isFinite(trimEndSec)) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      stage,
      'Trim start and end timestamps must be finite numbers',
    );
  }
  if (trimStartSec < 0) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      stage,
      `Trim start (${trimStartSec}s) cannot be negative`,
    );
  }
  // Allow tiny UI slider rounding (<= 1ms) above duration and clamp cleanly to durationSec.
  let endSec = trimEndSec;
  if (endSec > durationSec && endSec - durationSec <= 1e-3) {
    endSec = durationSec;
  }
  if (endSec > durationSec || trimStartSec >= endSec) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      stage,
      `Invalid trim range [${trimStartSec}s..${trimEndSec}s] for duration ${durationSec}s`,
    );
  }
  return { startSec: trimStartSec, endSec };
}

function validateExportParams(params: EncodeParams, stage: 'stitch' | 'encode'): void {
  if (params.exportFormat === 'jpeg') {
    if (
      !Number.isInteger(params.jpegQuality) ||
      params.jpegQuality < 1 ||
      params.jpegQuality > 100
    ) {
      throw new PipelineError(
        'INVALID_JPEG_QUALITY',
        stage,
        `Invalid JPEG quality ${params.jpegQuality}; expected integer 1..=100`,
      );
    }
  }
}

export class StitchPipeline {
  private readonly opfs: OpfsJobManager;
  private readonly openDecoder: DecoderFactory;
  private readonly wasm: WasmBackend;
  private readonly nowMs: () => number;
  private readonly maxStitchedHeightPx: number;
  private readonly maxOpfsBytes: number;
  private readonly pngStepRows: number;
  private readonly yieldFn: () => Promise<void>;

  private retainedFile: File | null = null;
  private decoder: MediaDecoder | null = null;
  private cachedStaticBg: CachedStaticBgLuma | null = null;
  private lastProbeMs = 0;
  private hasFinalizedStrip = false;
  private disposed = false;

  constructor(deps: StitchPipelineDeps) {
    this.opfs = deps.opfs;
    this.openDecoder = deps.openDecoder;
    this.wasm = deps.wasm;
    this.nowMs = deps.nowMs ?? defaultNowMs;
    this.maxStitchedHeightPx = deps.maxStitchedHeightPx ?? MAX_STITCHED_HEIGHT_PX;
    this.maxOpfsBytes = deps.maxOpfsBytes ?? MAX_OPFS_BYTES;
    this.pngStepRows = deps.pngStepRows ?? DEFAULT_PNG_STEP_ROWS;
    this.yieldFn = deps.yieldFn ?? yieldToMacrotask;
  }

  hasRetainedMedia(): boolean {
    return this.retainedFile !== null;
  }

  hasFinalizedResult(): boolean {
    return this.hasFinalizedStrip;
  }

  async probe(
    file: File,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
  ): Promise<ProbeResultEvent> {
    this.assertNotDisposed('probe');
    const t0 = this.nowMs();

    this.disposeDecoderOnly();
    this.retainedFile = null;
    this.cachedStaticBg = null;
    this.hasFinalizedStrip = false;

    let decoder: MediaDecoder | null = null;
    try {
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      decoder = await this.openDecoder(file);
      this.validateMediaGeometry(decoder.width, decoder.height, decoder.durationSec, 'probe');

      const timestamps = buildProbeTimestamps(decoder.firstTimestampSec, decoder.durationSec);
      const firstTsUs = toSafeMicrosecondTimestamp(decoder.firstTimestampSec);
      const durationUs = Math.max(
        firstTsUs + 1,
        toSafeMicrosecondTimestamp(decoder.durationSec),
      );

      const chromeProbe = this.wasm.createChromeProbe(decoder.width, decoder.height);
      let det: WasmProbeV2Result;
      let exportedStaticBg: CachedStaticBgLuma;
      try {
        let lastSampleTsUs = firstTsUs;
        const sampleCount = await decoder.probeSamples(
          timestamps,
          (rgba, idx, timestampSec) => {
            const clampedTsUs = Math.max(
              firstTsUs,
              Math.min(durationUs, toSafeMicrosecondTimestamp(timestampSec)),
            );
            const sampleTsUs = Math.max(lastSampleTsUs, clampedTsUs);
            lastSampleTsUs = sampleTsUs;
            chromeProbe.pushFrameRgbaAt(rgba, sampleTsUs);
            onProgress?.({
              type: 'progress',
              stage: 'probe',
              current: idx + 1,
              total: timestamps.length,
            });
          },
          isCancelled,
        );

        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
        }
        if (sampleCount < 2) {
          throw new PipelineError(
            'UNSUPPORTED_MEDIA',
            'probe',
            `Video yielded only ${sampleCount} decodable probe frame(s); at least 2 are required`,
          );
        }

        det = chromeProbe.detectV2(firstTsUs, durationUs);
        exportedStaticBg = chromeProbe.exportStaticBgLuma();
      } finally {
        chromeProbe.free();
      }

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      const autoTrimStartSec =
        det.autoTrimStartUs === firstTsUs
          ? Math.max(0, decoder.firstTimestampSec)
          : Math.max(0, Math.min(decoder.durationSec, det.autoTrimStartUs / 1_000_000));
      const autoTrimEndSec =
        det.autoTrimEndUs === durationUs
          ? decoder.durationSec
          : Math.max(autoTrimStartSec, Math.min(decoder.durationSec, det.autoTrimEndUs / 1_000_000));

      // Sample initial CropEditor preview frame at autoTrimStartSec so leading Control Center isn't shown.
      const preview = await decoder.sampleAt(autoTrimStartSec, DEFAULT_PREVIEW_MAX_WIDTH);

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      this.retainedFile = file;
      this.decoder = decoder;
      decoder = null;
      this.cachedStaticBg = exportedStaticBg;
      this.lastProbeMs = Math.max(0, this.nowMs() - t0);

      return {
        type: 'probeResult',
        width: this.decoder.width,
        height: this.decoder.height,
        durationSec: this.decoder.durationSec,
        firstTimestampSec: Math.max(0, this.decoder.firstTimestampSec),
        autoCropTop: det.cropTop,
        autoCropBottom: det.cropBottom,
        movingPairs: det.movingPairs,
        totalPairs: det.totalPairs,
        autoTrimStartSec,
        autoTrimEndSec,
        trimStartReason: det.trimStartReason,
        trimEndReason: det.trimEndReason,
        chromeTopStopReason: det.chromeTopStopReason ?? null,
        chromeBottomStopReason: det.chromeBottomStopReason ?? null,
        probePairs: det.probePairs,
        staticBackground: det.staticBg,
        previewRgba: preview.rgba,
        previewWidth: preview.width,
        previewHeight: preview.height,
      };
    } catch (err) {
      this.cachedStaticBg = null;
      if (decoder !== null) {
        decoder.dispose();
      }
      throw normalizePipelineError(err, 'probe', 'DECODE_ERROR');
    }
  }

  async reprobeTrimRange(
    requestId: number,
    trimStartSec: number,
    trimEndSec: number,
    collapsingBars: boolean,
    isCancelled: () => boolean,
  ): Promise<ReprobeTrimResultEvent> {
    this.assertNotDisposed('reprobe');
    if (this.decoder === null) {
      throw new PipelineError(
        'UNSUPPORTED_MEDIA',
        'reprobe',
        'No open video decoder is available for trim-range re-probing',
      );
    }

    const decoder = this.decoder;
    const { startSec, endSec } = validateAndClampTrimRange(
      trimStartSec,
      trimEndSec,
      decoder.durationSec,
      'reprobe',
    );
    const timestamps = buildTrimRangeProbeTimestamps(
      decoder.firstTimestampSec,
      startSec,
      endSec,
      decoder.durationSec,
      collapsingBars,
    );

    if (isCancelled()) {
      throw new PipelineError('CANCELLED', 'reprobe', 'Trim re-probe cancelled');
    }

    const firstTsUs = toSafeMicrosecondTimestamp(Math.max(0, decoder.firstTimestampSec));
    const durationUs = Math.max(
      firstTsUs + 1,
      toSafeMicrosecondTimestamp(decoder.durationSec),
    );

    const chromeProbe = this.wasm.createChromeProbe(decoder.width, decoder.height);
    try {
      let lastSampleTsUs = firstTsUs;
      const sampleCount = await decoder.probeSamples(
        timestamps,
        (rgba, _idx, timestampSec) => {
          const clampedTsUs = Math.max(
            firstTsUs,
            Math.min(durationUs, toSafeMicrosecondTimestamp(timestampSec)),
          );
          const sampleTsUs = Math.max(lastSampleTsUs, clampedTsUs);
          lastSampleTsUs = sampleTsUs;
          chromeProbe.pushFrameRgbaAt(rgba, sampleTsUs);
        },
        isCancelled,
      );

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'reprobe', 'Trim re-probe cancelled');
      }
      if (sampleCount < 2) {
        throw new PipelineError(
          'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
          'reprobe',
          `Selected trim range yielded only ${sampleCount} decodable frame(s); at least 2 are required`,
        );
      }

      const det = chromeProbe.detectForManualTrim(collapsingBars);
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'reprobe', 'Trim re-probe cancelled');
      }

      if (det.movingPairs > 0) {
        this.cachedStaticBg = chromeProbe.exportStaticBgLuma();
      }

      return {
        type: 'reprobeTrimResult',
        requestId,
        trimStartSec: startSec,
        trimEndSec: endSec,
        collapsingBars,
        autoCropTop: det.cropTop,
        autoCropBottom: det.cropBottom,
        baseCropTop: det.baseCropTop,
        baseCropBottom: det.baseCropBottom,
        envelopeExpanded: det.envelopeExpanded,
        movingPairs: det.movingPairs,
        totalPairs: det.totalPairs,
        chromeTopStopReason: det.chromeTopStopReason ?? null,
        chromeBottomStopReason: det.chromeBottomStopReason ?? null,
        staticBackground: det.staticBg,
      };
    } catch (err) {
      if (err instanceof PipelineError) {
        if (err.stage !== 'reprobe') {
          throw new PipelineError(err.code, 'reprobe', err.message, { cause: err });
        }
        throw err;
      }
      throw normalizePipelineError(err, 'reprobe', 'DECODE_ERROR');
    } finally {
      chromeProbe.free();
    }
  }

  async previewTrimFrame(timestampSec: number): Promise<PreviewFrame> {
    this.assertNotDisposed('preview');
    if (!Number.isFinite(timestampSec) || timestampSec < 0) {
      throw new PipelineError(
        'INVALID_TRIM_RANGE',
        'preview',
        `Invalid preview timestamp ${timestampSec}s`,
      );
    }

    try {
      const decoder = await this.ensureDecoder('preview');
      return await decoder.sampleAt(timestampSec, DEFAULT_PREVIEW_MAX_WIDTH);
    } catch (err) {
      throw normalizePipelineError(err, 'preview', 'DECODE_ERROR');
    }
  }

  async stitch(
    params: StitchParams,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
    onStitchComplete?: (event: StitchCompleteEvent) => void,
  ): Promise<StitchRunResult> {
    this.assertNotDisposed('stitch');

    const decoder = await this.ensureDecoder('stitch');
    this.validateMediaGeometry(decoder.width, decoder.height, decoder.durationSec, 'stitch');
    validateCropBand(params.cropTop, params.cropBottom, decoder.height);
    const { startSec, endSec } = validateAndClampTrimRange(
      params.trimStartSec,
      params.trimEndSec,
      decoder.durationSec,
    );
    validateExportParams(params, 'stitch');
    if (!isBackgroundMode(params.backgroundMode)) {
      throw new PipelineError(
        'INVALID_CONFIG',
        'stitch',
        `Unsupported background mode '${String(params.backgroundMode)}'`,
      );
    }
    if (isCancelled()) {
      throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
    }

    // Purge any prior job artifacts before re-stitching.
    this.hasFinalizedStrip = false;
    await this.opfs.purgeJobFiles();

    const stitchStartMs = this.nowMs();
    const trimDurationUs = Math.max(1, Math.round((endSec - startSec) * 1_000_000));
    const startUs = Math.max(0, Math.round(startSec * 1_000_000));

    const matchingStaticBg =
      this.cachedStaticBg !== null &&
      this.cachedStaticBg.sourceWidth === decoder.width &&
      this.cachedStaticBg.height === decoder.height
        ? this.cachedStaticBg
        : null;

    const needsBgMedian = params.backgroundMode === 'mirror' || params.backgroundMode === 'solid';
    let staticBackground: StaticBgSummary;
    let solidColorRgb: Uint8Array | null = null;
    let finalizeResult: WasmStitchFinalizeResult;
    let decodeDrawMs = 0;
    let getImageDataMs = 0;
    let opfsWriteMs = 0;
    let totalWasmMs = 0;

    try {
      // Evaluate static-background summary on the user's chosen [cropTop..cropBottom) band.
      staticBackground =
        matchingStaticBg !== null
          ? this.wasm.analyzeStaticBgCrop(
              matchingStaticBg.bgLuma,
              matchingStaticBg.inlierMask,
              matchingStaticBg.sourceWidth,
              matchingStaticBg.height,
              matchingStaticBg.movingPairs,
              params.cropTop,
              params.cropBottom,
            )
          : {
              detected: false,
              coverageFraction: 0,
              bgSpatialStd: 0,
              foregroundFraction: 0,
            };

      if (needsBgMedian) {
        const bandHeight = params.cropBottom - params.cropTop;
        const candidateTs = buildBgCandidateTimestamps(
          decoder.firstTimestampSec,
          startSec,
          endSec,
          decoder.durationSec,
        );
        const probeBgHandle = await this.opfs.openBgProbeHandle();
        let builder: WasmBgMedianBuilderLike | null = null;
        try {
          builder = this.wasm.createBgMedianBuilder(
            probeBgHandle,
            decoder.width,
            bandHeight,
            BG_MEDIAN_MAX_FRAMES,
            this.maxOpfsBytes,
          );
          await decoder.sampleActiveBandsAt(
            candidateTs,
            { top: params.cropTop, bottom: params.cropBottom },
            (rgba) => {
              if (isCancelled()) {
                throw new PipelineError('CANCELLED', 'stitch', 'Background sampling cancelled');
              }
              builder!.pushCandidateFrameRgba(rgba);
              if (builder!.acceptedFrames() >= BG_MEDIAN_MAX_FRAMES) {
                return false;
              }
              return true;
            },
            isCancelled,
          );

          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'stitch', 'Background extraction cancelled');
          }

          const bgMedianWriteHandle = await this.opfs.openBgMedianHandle({ create: true });
          try {
            const medRes = builder.buildMedian(bgMedianWriteHandle);
            bgMedianWriteHandle.flush();
            solidColorRgb = new Uint8Array(medRes.solidColorRgb);
          } finally {
            this.opfs.closeBgMedianHandle();
          }
        } catch (err) {
          await this.opfs.closeAndDeleteBgMedian('stitch').catch(() => {});
          throw err;
        } finally {
          builder?.free();
          // Always close and delete temporary probe_bg.rgb immediately after median build.
          await this.opfs.closeAndDeleteBgProbe('stitch').catch(() => {});
        }
      }

      const addOpfsMs = (ms: number): void => {
        opfsWriteMs += ms;
      };

      try {
        const stripHandle = await this.opfs.openStripHandle({ create: true });
        const bgMedianReadHandle = needsBgMedian
          ? await this.opfs.openBgMedianHandle({ create: false })
          : null;
        const timedStripHandle = new TimedSyncAccessHandle(stripHandle, this.nowMs, addOpfsMs);
        const timedBgMedianHandle =
          bgMedianReadHandle !== null
            ? new TimedSyncAccessHandle(bgMedianReadHandle, this.nowMs, addOpfsMs)
            : null;

        const tInit0 = this.nowMs();
        const session = this.wasm.createStitchSession(
          timedStripHandle,
          decoder.width,
          decoder.height,
          params.cropTop,
          params.cropBottom,
          this.maxStitchedHeightPx,
          this.maxOpfsBytes,
          params.backgroundMode,
          matchingStaticBg,
          timedBgMedianHandle,
          params.backgroundMode === 'solid' ? solidColorRgb : null,
        );
        totalWasmMs += Math.max(0, this.nowMs() - tInit0);

        try {
          let processedFrames = 0;
          let lastPeakFrameIndex = -1;
          let peakTimestampSec: number | null = null;
          const streamRes = await decoder.streamFrames(
            startSec,
            endSec,
            { top: params.cropTop, bottom: params.cropBottom },
            (frame) => {
              if (isCancelled()) {
                throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
              }

              const tWasm0 = this.nowMs();
              if (frame.isInitial) {
                session.pushInitialFrameRgba(frame.rgba, frame.timestampUs);
              } else {
                session.pushActiveBandRgba(frame.rgba, frame.timestampUs);
              }
              const peakIdx = session.peakFrameIndex();
              totalWasmMs += Math.max(0, this.nowMs() - tWasm0);

              if (peakIdx !== lastPeakFrameIndex) {
                lastPeakFrameIndex = peakIdx;
                peakTimestampSec = frame.timestampSec;
              }

              processedFrames += 1;
              const elapsedMs = this.nowMs() - stitchStartMs;
              const progressCurrent = Math.min(
                trimDurationUs,
                Math.max(0, frame.timestampUs - startUs),
              );
              const fps = elapsedMs > 0 ? (processedFrames * 1000) / elapsedMs : undefined;
              onProgress?.({
                type: 'progress',
                stage: 'stitch',
                current: progressCurrent,
                total: trimDurationUs,
                ...(fps !== undefined && Number.isFinite(fps) ? { fps } : {}),
              });
            },
            isCancelled,
          );

          decodeDrawMs = Math.max(0, streamRes.decodeDrawMs);
          getImageDataMs = Math.max(0, streamRes.getImageDataMs);

          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
          }
          if (streamRes.frameCount < 2) {
            throw new PipelineError(
              'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
              'stitch',
              `Trimmed range yielded only ${streamRes.frameCount} decodable frame(s); at least 2 are required`,
            );
          }

          let bottomChromeRgba = streamRes.bottomChromeRgba;
          if (
            params.cropBottom < decoder.height &&
            !session.endedAtPeak() &&
            peakTimestampSec !== null
          ) {
            const peakBottom = await decoder.sampleBottomChromeAt(
              peakTimestampSec,
              params.cropBottom,
            );
            if (isCancelled()) {
              throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
            }
            if (peakBottom !== null) {
              bottomChromeRgba = peakBottom;
            }
          }

          const tFin0 = this.nowMs();
          finalizeResult = session.finalizeRgba(bottomChromeRgba);
          totalWasmMs += Math.max(0, this.nowMs() - tFin0);
        } finally {
          session.free();
        }
      } finally {
        this.opfs.closeStripHandle();
        // Always close and delete bg_median.rgb before Stage 2 encode (reencode only reads strips.rgb).
        await this.opfs.closeAndDeleteBgMedian('stitch').catch(() => {});
      }
    } catch (err) {
      // Fail-closed cleanup: handles are guaranteed closed above; remove partial strips.rgb & temp bg files.
      await this.opfs.purgeJobFiles().catch(() => {});
      this.hasFinalizedStrip = false;
      throw normalizePipelineError(err, 'stitch', 'DECODE_ERROR');
    }

    const stitchMs = Math.max(0, this.nowMs() - stitchStartMs);
    // `stitchBreakdown` measures the main Stage 1 stitch pass (`decodeDrawMs`, `getImageDataMs`,
    // `wasmMatchMs`, `opfsWriteMs`), whereas `stitchMs` covers total Stage 1 wall time (including
    // any `Mirror`/`Solid` background-median extraction pre-pass).
    const stitchBreakdown: StitchBreakdownMs = {
      decodeDrawMs: Number.isFinite(decodeDrawMs) ? Math.max(0, decodeDrawMs) : 0,
      getImageDataMs: Number.isFinite(getImageDataMs) ? Math.max(0, getImageDataMs) : 0,
      wasmMatchMs: Number.isFinite(totalWasmMs - opfsWriteMs)
        ? Math.max(0, totalWasmMs - opfsWriteMs)
        : 0,
      opfsWriteMs: Number.isFinite(opfsWriteMs) ? Math.max(0, opfsWriteMs) : 0,
    };

    this.hasFinalizedStrip = true;
    const usage = await this.opfs.measureStripAndOutputBytes('stitch');

    if (isCancelled()) {
      await this.opfs.purgeJobFiles().catch(() => {});
      this.hasFinalizedStrip = false;
      throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
    }

    const stitchEvent: StitchCompleteEvent = {
      type: 'stitchComplete',
      stitchedWidth: finalizeResult.stitchedWidth,
      stitchedHeight: finalizeResult.stitchedHeight,
      seams: finalizeResult.seams,
      trace: finalizeResult.trace,
      stats: finalizeResult.stats,
      staticBackground,
      backgroundMode: params.backgroundMode,
      stitchBreakdown,
      opfsStripBytes: usage.stripBytes,
      wasmMemoryBytes: this.wasm.wasmMemoryBytes(),
      probeMs: this.lastProbeMs,
      stitchMs,
    };

    onStitchComplete?.(stitchEvent);

    const encodeEvent = await this.encode(
      {
        exportFormat: params.exportFormat,
        jpegQuality: params.jpegQuality,
        scalePreset: params.scalePreset,
      },
      isCancelled,
      onProgress,
    );

    return { stitch: stitchEvent, encode: encodeEvent };
  }

  /**
   * Stage 2 encoding strictly from finalized OPFS `strips.rgb` to an immutable generation-numbered
   * `output-<gen>.<ext>` file. Never touches or invokes the video decoder.
   */
  async encode(
    params: EncodeParams,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
  ): Promise<EncodeCompleteEvent> {
    this.assertNotDisposed('encode');
    if (!this.hasFinalizedStrip) {
      throw new PipelineError(
        'CORRUPT_STRIP_STORE',
        'encode',
        'Cannot encode before a stitch strip has been finalized',
      );
    }
    validateExportParams(params, 'encode');

    if (isCancelled()) {
      throw new PipelineError('CANCELLED', 'encode', 'Encode cancelled');
    }

    const ext: 'png' | 'jpg' = params.exportFormat === 'png' ? 'png' : 'jpg';
    const mimeType: OutputMimeType = params.exportFormat === 'png' ? 'image/png' : 'image/jpeg';

    const encodeStartMs = this.nowMs();
    const outAlloc = await this.opfs.allocateOutputGeneration(ext);
    let summary: WasmEncodeSummary;

    try {
      const stripHandle = await this.opfs.openStripHandle({ create: false });
      try {
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'encode', 'Encode cancelled');
        }

        if (params.exportFormat === 'png') {
          const job = this.wasm.createPngEncodeJob(
            stripHandle,
            outAlloc.handle,
            params.scalePreset,
            this.maxOpfsBytes,
          );
          try {
            while (true) {
              if (isCancelled()) {
                job.abort();
                throw new PipelineError('CANCELLED', 'encode', 'PNG encode cancelled');
              }
              const stepProg = job.step(this.pngStepRows);
              onProgress?.({
                type: 'progress',
                stage: 'encode',
                current: stepProg.rowsWritten,
                total: stepProg.totalRows,
              });
              if (stepProg.done) {
                break;
              }
              await this.yieldFn();
            }

            if (isCancelled()) {
              job.abort();
              throw new PipelineError('CANCELLED', 'encode', 'PNG encode cancelled');
            }
            summary = job.finish();
          } finally {
            job.free();
          }
        } else {
          summary = this.wasm.encodeJpegSync(
            stripHandle,
            outAlloc.handle,
            params.scalePreset,
            params.jpegQuality,
            this.maxOpfsBytes,
            (rowsDone, totalRows) => {
              onProgress?.({
                type: 'progress',
                stage: 'encode',
                current: rowsDone,
                total: totalRows,
              });
            },
          );
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'encode', 'JPEG encode cancelled');
          }
        }

        outAlloc.handle.flush();
      } finally {
        this.opfs.closeStripHandle();
        this.opfs.closeOutputHandle(outAlloc.filename);
      }

      // After synchronous JPEG encode, yield one macrotask (with handles closed) so any
      // queued out-of-band `cancel` message is observed before publishing the new output.
      if (params.exportFormat === 'jpeg') {
        await this.yieldFn();
      }

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'encode', 'Encode cancelled');
      }

      // Output SyncAccessHandle is guaranteed closed above before committing/publishing.
      await this.opfs.commitOutputGeneration(outAlloc.generation, outAlloc.filename);
    } catch (err) {
      this.opfs.closeStripHandle();
      this.opfs.closeOutputHandle(outAlloc.filename);
      await this.opfs.discardOutputGeneration(outAlloc.filename).catch(() => {});
      throw normalizePipelineError(err, 'encode', 'ENCODE_ERROR');
    }

    const encodeMs = Math.max(0, this.nowMs() - encodeStartMs);
    const usage = await this.opfs.measureStripAndOutputBytes('encode');
    const suggestedName = `scrollstitch-${summary.width}x${summary.height}.${ext}`;

    return {
      type: 'encodeComplete',
      jobId: this.opfs.getJobId(),
      generation: outAlloc.generation,
      opfsFilename: outAlloc.filename,
      suggestedName,
      mimeType,
      width: summary.width,
      height: summary.height,
      bytesWritten: summary.bytesWritten,
      encodeMs,
      opfsOutputBytes: usage.outputBytes,
      wasmMemoryBytes: this.wasm.wasmMemoryBytes(),
    };
  }

  async renderPreviewTile(
    tileIndex: number,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ): Promise<PreviewTileEvent> {
    this.assertNotDisposed('tile');
    if (!this.hasFinalizedStrip) {
      throw new PipelineError(
        'CORRUPT_STRIP_STORE',
        'tile',
        'Cannot render preview tile before a stitch strip has been finalized',
      );
    }

    try {
      const tile = await this.opfs.withStripHandle({ create: false }, (stripHandle) =>
        this.wasm.renderPreviewTile(stripHandle, startRow, rowCount, targetWidth),
      );
      return {
        type: 'previewTile',
        tileIndex,
        width: tile.width,
        height: tile.height,
        rgba: tile.rgba,
      };
    } catch (err) {
      throw normalizePipelineError(err, 'tile', 'STORAGE_IO_ERROR');
    }
  }

  async dispose(): Promise<void> {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.disposeDecoderOnly();
    this.retainedFile = null;
    this.cachedStaticBg = null;
    this.hasFinalizedStrip = false;
    await this.opfs.dispose();
  }

  private disposeDecoderOnly(): void {
    if (this.decoder !== null) {
      this.decoder.dispose();
      this.decoder = null;
    }
  }

  private async ensureDecoder(stage: 'preview' | 'stitch'): Promise<MediaDecoder> {
    if (this.decoder !== null) {
      return this.decoder;
    }
    if (this.retainedFile === null) {
      throw new PipelineError('UNSUPPORTED_MEDIA', stage, 'No media file has been loaded');
    }
    this.decoder = await this.openDecoder(this.retainedFile);
    return this.decoder;
  }

  private validateMediaGeometry(
    width: number,
    height: number,
    durationSec: number,
    stage: 'probe' | 'stitch',
  ): void {
    if (
      !Number.isInteger(width) ||
      !Number.isInteger(height) ||
      width <= 0 ||
      height <= 0 ||
      width * height > MAX_FRAME_PIXELS
    ) {
      throw new PipelineError(
        'FRAME_DIMENSIONS_UNSUPPORTED',
        stage,
        `Unsupported frame dimensions ${width}x${height} (max pixels: ${MAX_FRAME_PIXELS})`,
      );
    }
    if (!Number.isFinite(durationSec) || durationSec <= 0) {
      throw new PipelineError(
        'UNSUPPORTED_MEDIA',
        stage,
        `Video has zero or invalid duration (${durationSec}s)`,
      );
    }
  }

  private assertNotDisposed(
    stage: 'probe' | 'reprobe' | 'preview' | 'stitch' | 'encode' | 'tile',
  ): void {
    if (this.disposed) {
      throw new PipelineError('STORAGE_UNAVAILABLE', stage, 'StitchPipeline has been disposed');
    }
  }
}
