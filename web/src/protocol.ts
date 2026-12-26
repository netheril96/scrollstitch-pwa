export const MAX_FRAME_PIXELS = 16_000_000;
export const MIN_ACTIVE_BAND_PX = 64;
export const MAX_STITCHED_HEIGHT_PX = 200_000;
export const MAX_OPFS_BYTES = 1024 * 1024 * 1024;
export const JPEG_MAX_DIMENSION = 65_535;
export const DEFAULT_JPEG_QUALITY = 85;
export const OPFS_JOBS_DIR = 'jobs';
export const OPFS_STRIP_FILENAME = 'strips.rgb';
export const OPFS_BG_PROBE_FILENAME = 'probe_bg.rgb';
export const OPFS_BG_MEDIAN_FILENAME = 'bg_median.rgb';
export const OPFS_JOB_LOCK_PREFIX = 'scrollstitch-job-';

export const ERROR_CODES = [
  'UNSUPPORTED_BROWSER',
  'STORAGE_UNAVAILABLE',
  'UNSUPPORTED_MEDIA',
  'FRAME_DIMENSIONS_UNSUPPORTED',
  'RESOLUTION_CHANGED_MID_STREAM',
  'DECODE_ERROR',
  'INVALID_CROP_BAND',
  'INVALID_TRIM_RANGE',
  'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
  'INVALID_JPEG_QUALITY',
  'INVALID_DIMENSION',
  'NO_SCROLL_DETECTED',
  'UNMATCHABLE_VIDEO',
  'JPEG_DIMENSION_LIMIT_EXCEEDED',
  'OUTPUT_LIMIT_EXCEEDED',
  'STORAGE_QUOTA_EXCEEDED',
  'STORAGE_IO_ERROR',
  'CORRUPT_STRIP_STORE',
  'INVALID_BUFFER_LENGTH',
  'INVALID_ROW_RANGE',
  'STORE_ALREADY_FINALIZED',
  'ENCODE_ERROR',
  'INVALID_CONFIG',
  'INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND',
  'CANCELLED',
  'INTERNAL_ERROR',
] as const;

export type ErrorCode = (typeof ERROR_CODES)[number];

const ERROR_CODE_SET: ReadonlySet<string> = new Set(ERROR_CODES);

export function isErrorCode(value: unknown): value is ErrorCode {
  return typeof value === 'string' && ERROR_CODE_SET.has(value);
}

export type PipelineStage =
  | 'init'
  | 'probe'
  | 'reprobe'
  | 'preview'
  | 'stitch'
  | 'encode'
  | 'tile'
  | 'dispose';

export type ProgressStage = 'probe' | 'stitch' | 'encode';

export type ScalePreset = 'full' | 'threeQuarters' | 'half' | 'quarter';

export type ExportFormat = 'png' | 'jpeg';

export type OutputMimeType = 'image/png' | 'image/jpeg';

export const BACKGROUND_MODES = ['crossfade', 'mirror', 'solid'] as const;

export type BackgroundMode = (typeof BACKGROUND_MODES)[number];

const BACKGROUND_MODE_SET: ReadonlySet<string> = new Set(BACKGROUND_MODES);

export function isBackgroundMode(value: unknown): value is BackgroundMode {
  return typeof value === 'string' && BACKGROUND_MODE_SET.has(value);
}

export type TrimReason = 'none' | 'globalDimming' | 'borderChange' | 'bothBordersChanged';

export interface ProbePairMetrics {
  readonly t0Us: number;
  readonly t1Us: number;
  readonly centralMad: number;
  readonly topMad: number;
  readonly bottomMad: number;
  readonly lumaShift: number;
  readonly isSceneCut: boolean;
}

export interface ChromeStopReason {
  readonly y: number;
  readonly pixelMad: number;
  readonly staticPixelFraction: number;
  readonly edgeMad: number;
  readonly edgeEnergy: number;
}

export interface StaticBgSummary {
  readonly detected: boolean;
  readonly coverageFraction: number;
  readonly bgSpatialStd: number;
  readonly foregroundFraction: number;
}

export interface StitchBreakdownMs {
  readonly decodeDrawMs: number;
  readonly getImageDataMs: number;
  readonly wasmMatchMs: number;
  readonly opfsWriteMs: number;
}

export type SeamKind = 'Confident' | 'LowConfidenceGap';

export interface SeamRecord {
  readonly outputY: number;
  readonly frameIndex: number;
  readonly timestampUs: number;
  readonly dy: number;
  readonly confidence: number;
  readonly kind: SeamKind;
  readonly seamSourceY: number;
  readonly featherRows: number;
  readonly seamJumpRatio: number;
  readonly runnerUpConfidence: number;
}

export type FrameAction =
  | 'Initial'
  | 'SkippedStatic'
  | 'SkippedSubThreshold'
  | 'SkippedReverse'
  | 'ReanchoredUpward'
  | 'Committed'
  | 'LowConfidenceGap';

export interface FrameTraceSample {
  readonly frameIndex: number;
  readonly timestampUs: number;
  readonly dy: number;
  readonly virtualY: number;
  readonly committedMaxY: number;
  readonly confidence: number;
  readonly action: FrameAction;
  readonly repeatCount: number;
}

export interface StitchStats {
  readonly framesProcessed: number;
  readonly framesSkipped: number;
  readonly confidentMatches: number;
  readonly gapCount: number;
  readonly upwardCorrections: number;
  readonly outputWidth: number;
  readonly outputHeight: number;
  readonly stripBytesWritten: number;
  readonly meanConfidence: number;
}

export interface StitchRequest {
  readonly type: 'stitch';
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly trimStartSec: number;
  readonly trimEndSec: number;
  readonly exportFormat: ExportFormat;
  readonly jpegQuality: number;
  readonly scalePreset: ScalePreset;
  readonly backgroundMode: BackgroundMode;
}

export type WorkerRequest =
  | { readonly type: 'init' }
  | { readonly type: 'probe'; readonly file: File }
  | {
      readonly type: 'reprobeTrimRange';
      readonly requestId: number;
      readonly trimStartSec: number;
      readonly trimEndSec: number;
      readonly collapsingBars: boolean;
    }
  | { readonly type: 'previewTrimFrame'; readonly timestampSec: number }
  | StitchRequest
  | {
      readonly type: 'reencode';
      readonly exportFormat: ExportFormat;
      readonly jpegQuality: number;
      readonly scalePreset: ScalePreset;
    }
  | {
      readonly type: 'renderPreviewTile';
      readonly tileIndex: number;
      readonly startRow: number;
      readonly rowCount: number;
      readonly targetWidth: number;
    }
  | { readonly type: 'cancel' }
  | { readonly type: 'dispose' };

export interface ProbeResultEvent {
  readonly type: 'probeResult';
  readonly width: number;
  readonly height: number;
  readonly durationSec: number;
  readonly firstTimestampSec: number;
  readonly autoCropTop: number;
  readonly autoCropBottom: number;
  readonly movingPairs: number;
  readonly totalPairs: number;
  readonly autoTrimStartSec: number;
  readonly autoTrimEndSec: number;
  readonly trimStartReason: TrimReason;
  readonly trimEndReason: TrimReason;
  readonly chromeTopStopReason: ChromeStopReason | null;
  readonly chromeBottomStopReason: ChromeStopReason | null;
  readonly probePairs: ProbePairMetrics[];
  readonly staticBackground: StaticBgSummary;
  readonly previewRgba: Uint8Array;
  readonly previewWidth: number;
  readonly previewHeight: number;
}

export interface CollapsingEnvelopeTelemetry {
  readonly enabled: boolean;
  readonly baseCropTop: number;
  readonly baseCropBottom: number;
  readonly expanded: boolean;
}

export interface ReprobeTrimResultEvent {
  readonly type: 'reprobeTrimResult';
  readonly requestId: number;
  readonly trimStartSec: number;
  readonly trimEndSec: number;
  readonly collapsingBars: boolean;
  readonly autoCropTop: number;
  readonly autoCropBottom: number;
  readonly baseCropTop: number;
  readonly baseCropBottom: number;
  readonly envelopeExpanded: boolean;
  readonly movingPairs: number;
  readonly totalPairs: number;
  readonly chromeTopStopReason: ChromeStopReason | null;
  readonly chromeBottomStopReason: ChromeStopReason | null;
  readonly staticBackground: StaticBgSummary;
}

export interface TrimFramePreviewEvent {
  readonly type: 'trimFramePreview';
  readonly timestampSec: number;
  readonly rgba: Uint8Array;
  readonly width: number;
  readonly height: number;
}

export interface ProgressEvent {
  readonly type: 'progress';
  readonly stage: ProgressStage;
  readonly current: number;
  readonly total: number;
  readonly fps?: number;
}

export interface StitchCompleteEvent {
  readonly type: 'stitchComplete';
  readonly stitchedWidth: number;
  readonly stitchedHeight: number;
  readonly seams: SeamRecord[];
  readonly trace: FrameTraceSample[];
  readonly stats: StitchStats;
  readonly staticBackground: StaticBgSummary;
  readonly backgroundMode: BackgroundMode;
  readonly stitchBreakdown: StitchBreakdownMs;
  readonly opfsStripBytes: number;
  readonly wasmMemoryBytes: number;
  readonly probeMs: number;
  readonly stitchMs: number;
}

export interface EncodeCompleteEvent {
  readonly type: 'encodeComplete';
  readonly jobId: string;
  readonly generation: number;
  readonly opfsFilename: string;
  readonly suggestedName: string;
  readonly mimeType: OutputMimeType;
  readonly width: number;
  readonly height: number;
  readonly bytesWritten: number;
  readonly encodeMs: number;
  readonly opfsOutputBytes: number;
  readonly wasmMemoryBytes: number;
}

export interface PreviewTileEvent {
  readonly type: 'previewTile';
  readonly tileIndex: number;
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
}

export interface WorkerErrorEvent {
  readonly type: 'error';
  readonly code: ErrorCode;
  readonly message: string;
  readonly stage: PipelineStage;
  readonly requestId?: number;
}

export type WorkerEvent =
  | { readonly type: 'ready' }
  | ProbeResultEvent
  | ReprobeTrimResultEvent
  | TrimFramePreviewEvent
  | ProgressEvent
  | StitchCompleteEvent
  | EncodeCompleteEvent
  | PreviewTileEvent
  | { readonly type: 'cancelled' }
  | WorkerErrorEvent;

export const DIAGNOSTIC_BUNDLE_VERSION = 2 as const;

export interface DiagnosticBundle {
  readonly schemaVersion: typeof DIAGNOSTIC_BUNDLE_VERSION;
  readonly exportedAtIso: string;
  readonly appVersion: string;
  readonly source: {
    readonly width: number;
    readonly height: number;
    readonly durationSec: number;
    readonly autoCropTop: number;
    readonly autoCropBottom: number;
    readonly movingPairs: number;
    readonly totalPairs: number;
    /** Omitted by default; only populated if the user explicitly opts in. */
    readonly filename?: string;
  };
  readonly probe: {
    readonly autoTrimStartSec: number;
    readonly autoTrimEndSec: number;
    readonly trimStartReason: TrimReason;
    readonly trimEndReason: TrimReason;
    readonly chromeTopStopReason: ChromeStopReason | null;
    readonly chromeBottomStopReason: ChromeStopReason | null;
    readonly pairs: readonly ProbePairMetrics[];
    readonly collapsingEnvelope: CollapsingEnvelopeTelemetry;
  };
  readonly staticBackground: {
    readonly detected: boolean;
    readonly coverageFraction: number;
    readonly bgSpatialStd: number;
    readonly foregroundFraction: number;
    readonly mode: BackgroundMode;
  };
  readonly settings: {
    readonly cropTop: number;
    readonly cropBottom: number;
    readonly trimStartSec: number;
    readonly trimEndSec: number;
    readonly exportFormat: ExportFormat;
    readonly jpegQuality: number;
    readonly scalePreset: ScalePreset;
    readonly backgroundMode: BackgroundMode;
    readonly collapsingBars: boolean;
  };
  readonly output: {
    readonly stitchedWidth: number;
    readonly stitchedHeight: number;
    readonly encodedWidth: number;
    readonly encodedHeight: number;
    readonly mimeType: OutputMimeType;
    readonly bytesWritten: number;
  };
  readonly timingsMs: {
    readonly probeMs: number;
    readonly stitchMs: number;
    readonly encodeMs: number;
    readonly stitchBreakdown: StitchBreakdownMs;
  };
  readonly storage: {
    readonly opfsStripBytes: number;
    readonly opfsOutputBytes: number;
    readonly wasmMemoryBytes: number;
  };
  readonly stats: StitchStats;
  readonly seams: readonly SeamRecord[];
  readonly trace: readonly FrameTraceSample[];
}

export class PipelineError extends Error {
  readonly code: ErrorCode;
  readonly stage: PipelineStage;

  constructor(
    code: ErrorCode,
    stage: PipelineStage,
    message: string,
    options?: ErrorOptions,
  ) {
    super(message, options);
    this.name = 'PipelineError';
    this.code = code;
    this.stage = stage;
  }
}

export function getErrorName(err: unknown): string | undefined {
  if (typeof err === 'object' && err !== null && 'name' in err) {
    const name = (err as { name: unknown }).name;
    if (typeof name === 'string') {
      return name;
    }
  }
  return undefined;
}

export function getErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message.length > 0) {
    return err.message;
  }
  if (typeof err === 'object' && err !== null && 'message' in err) {
    const msg = (err as { message: unknown }).message;
    if (typeof msg === 'string' && msg.length > 0) {
      return msg;
    }
  }
  return String(err);
}

export function normalizePipelineError(
  err: unknown,
  stage: PipelineStage,
  fallbackCode: ErrorCode = 'INTERNAL_ERROR',
): PipelineError {
  if (err instanceof PipelineError) {
    return err;
  }

  if (typeof err === 'object' && err !== null && 'code' in err) {
    const rawCode = (err as { code: unknown }).code;
    if (isErrorCode(rawCode)) {
      return new PipelineError(rawCode, stage, getErrorMessage(err), { cause: err });
    }
  }

  const name = getErrorName(err);
  if (name === 'QuotaExceededError') {
    return new PipelineError('STORAGE_QUOTA_EXCEEDED', stage, getErrorMessage(err), {
      cause: err,
    });
  }
  if (name === 'SecurityError' || name === 'NotAllowedError') {
    return new PipelineError('STORAGE_UNAVAILABLE', stage, getErrorMessage(err), {
      cause: err,
    });
  }

  return new PipelineError(fallbackCode, stage, getErrorMessage(err), { cause: err });
}
