import {
  DEFAULT_JPEG_QUALITY,
  type BackgroundMode,
  type CollapsingEnvelopeTelemetry,
  type EncodeCompleteEvent,
  type ExportFormat,
  type OutputMimeType,
  type PreviewTileEvent,
  type ProbeResultEvent,
  type ProgressEvent,
  type ReprobeTrimResultEvent,
  type ScalePreset,
  type StaticBgSummary,
  type StitchCompleteEvent,
  type TrimFramePreviewEvent,
  type TrimReason,
  type WorkerEvent,
  type WorkerRequest,
} from '../protocol.ts';
import { formatBytes, formatErrorMessage } from './format.ts';
import { loadOutputFileFromOpfs } from './share.ts';
import { computeScaledOutputDims } from './tile-math.ts';

export interface CropTrimValues {
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly trimStartSec: number;
  readonly trimEndSec: number;
}

export type AppView = 'picker' | 'review' | 'busy' | 'result';
export type ActiveOperation = 'idle' | 'probe' | 'stitch' | 'reencode';

export interface StitchWorkerLike {
  postMessage(message: WorkerRequest): void;
  addEventListener(type: 'message', listener: (event: { readonly data: WorkerEvent }) => void): void;
  addEventListener(type: 'error', listener: (event: { readonly message?: string }) => void): void;
  terminate(): void;
}

export type LoadOutputFileFn = (
  jobId: string,
  opfsFilename: string,
  suggestedName: string,
  mimeType: OutputMimeType,
) => Promise<File>;

export interface ProgressState {
  readonly stageLabel: string;
  readonly detailText: string;
  readonly pct: number;
}

export interface AutoTrimSummary {
  readonly startSec: number;
  readonly endSec: number;
  readonly startReason: TrimReason;
  readonly endReason: TrimReason;
  readonly wasTrimmed: boolean;
}

export interface UiSessionSnapshot {
  readonly view: AppView;
  readonly activeOp: ActiveOperation;
  readonly isEncoding: boolean;
  readonly isReprobing: boolean;
  readonly exportFormat: ExportFormat;
  readonly jpegQuality: number;
  readonly scalePreset: ScalePreset;
  readonly backgroundMode: BackgroundMode;
  readonly collapsingBars: boolean;
  readonly collapsingEnvelope: CollapsingEnvelopeTelemetry | null;
  readonly staticBackground: StaticBgSummary | null;
  readonly autoTrim: AutoTrimSummary | null;
  readonly outputMetaText: string;
  readonly errorMessage: string | null;
  readonly progress: ProgressState;
  readonly selectedFilename: string | undefined;
  readonly probeResult: ProbeResultEvent | null;
  readonly lastCropTrim: CropTrimValues | null;
  readonly stitchResult: StitchCompleteEvent | null;
  readonly encodeResult: EncodeCompleteEvent | null;
  readonly readyOutputFile: File | null;
  readonly canExport: boolean;
}

export interface UiSessionCallbacks {
  readonly onStateChange?: (snapshot: UiSessionSnapshot) => void;
  readonly onProbeReady?: (event: ProbeResultEvent, cropTrim: CropTrimValues) => void;
  readonly onTrimFramePreview?: (event: TrimFramePreviewEvent) => void;
  readonly onTrimReprobeResult?: (event: ReprobeTrimResultEvent) => void;
  readonly onMountPreview?: (event: StitchCompleteEvent) => void;
  readonly onClearPreview?: () => void;
  readonly onPreviewTile?: (event: PreviewTileEvent) => void;
}

export interface UiSessionDeps {
  readonly createWorker: () => StitchWorkerLike;
  readonly loadOutputFile?: LoadOutputFileFn;
  readonly callbacks?: UiSessionCallbacks;
}

export class UiSessionController {
  private readonly createWorker: () => StitchWorkerLike;
  private readonly loadOutputFile: LoadOutputFileFn;
  private readonly callbacks: UiSessionCallbacks;

  private worker: StitchWorkerLike | null = null;
  private workerReady = false;
  private pendingAfterInit: WorkerRequest[] = [];

  private view: AppView = 'picker';
  private activeOp: ActiveOperation = 'idle';
  private isEncoding = false;
  private isReprobing = false;
  private latestReprobeRequestId = 0;
  private supersededInFlight = false;
  private userCancelPending = false;
  private opfsLoadToken = 0;

  private exportFormat: ExportFormat = 'png';
  private jpegQuality = DEFAULT_JPEG_QUALITY;
  private scalePreset: ScalePreset = 'full';
  private backgroundMode: BackgroundMode = 'crossfade';
  private collapsingBars = false;
  private collapsingEnvelope: CollapsingEnvelopeTelemetry | null = null;
  private outputMetaText = 'Encoding…';
  private errorMessage: string | null = null;
  private progress: ProgressState = { stageLabel: 'Preparing…', detailText: '', pct: 0 };

  private selectedFilename: string | undefined = undefined;
  private probeResult: ProbeResultEvent | null = null;
  private lastCropTrim: CropTrimValues | null = null;
  private stitchResult: StitchCompleteEvent | null = null;
  private encodeResult: EncodeCompleteEvent | null = null;
  private readyOutputFile: File | null = null;

  constructor(deps: UiSessionDeps) {
    this.createWorker = deps.createWorker;
    this.loadOutputFile = deps.loadOutputFile ?? loadOutputFileFromOpfs;
    this.callbacks = deps.callbacks ?? {};
  }

  getSnapshot(): UiSessionSnapshot {
    const staticBackground =
      this.stitchResult?.staticBackground ?? this.probeResult?.staticBackground ?? null;
    const autoTrim: AutoTrimSummary | null = this.probeResult
      ? {
          startSec: this.probeResult.autoTrimStartSec,
          endSec: this.probeResult.autoTrimEndSec,
          startReason: this.probeResult.trimStartReason,
          endReason: this.probeResult.trimEndReason,
          wasTrimmed:
            this.probeResult.trimStartReason !== 'none' ||
            this.probeResult.trimEndReason !== 'none',
        }
      : null;

    return {
      view: this.view,
      activeOp: this.activeOp,
      isEncoding: this.isEncoding,
      isReprobing: this.isReprobing,
      exportFormat: this.exportFormat,
      jpegQuality: this.jpegQuality,
      scalePreset: this.scalePreset,
      backgroundMode: this.backgroundMode,
      collapsingBars: this.collapsingBars,
      collapsingEnvelope: this.collapsingEnvelope,
      staticBackground,
      autoTrim,
      outputMetaText: this.outputMetaText,
      errorMessage: this.errorMessage,
      progress: this.progress,
      selectedFilename: this.selectedFilename,
      probeResult: this.probeResult,
      lastCropTrim: this.lastCropTrim,
      stitchResult: this.stitchResult,
      encodeResult: this.encodeResult,
      readyOutputFile: this.readyOutputFile,
      canExport: !this.isEncoding && this.readyOutputFile !== null,
    };
  }

  getOpfsLoadToken(): number {
    return this.opfsLoadToken;
  }

  startProbe(file: File): void {
    this.interruptForTransition();
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.isReprobing = false;
    this.errorMessage = null;
    this.backgroundMode = 'crossfade';
    this.collapsingBars = false;
    this.collapsingEnvelope = null;
    this.selectedFilename = file.name;
    this.probeResult = null;
    this.lastCropTrim = null;
    this.stitchResult = null;
    this.encodeResult = null;
    this.readyOutputFile = null;
    this.isEncoding = false;
    this.activeOp = 'probe';
    this.view = 'busy';
    this.progress = {
      stageLabel: 'Analyzing recording…',
      detailText: 'Detecting static bars',
      pct: 0,
    };
    this.callbacks.onClearPreview?.();
    this.notifyState();
    this.sendToWorker({ type: 'probe', file });
  }

  requestTrimPreview(timestampSec: number): void {
    if (this.view !== 'review' || !this.probeResult) {
      return;
    }
    this.sendToWorker({ type: 'previewTrimFrame', timestampSec });
  }

  requestTrimReprobe(trimStartSec: number, trimEndSec: number): void {
    if (this.view !== 'review' || !this.probeResult) {
      return;
    }
    const requestId = ++this.latestReprobeRequestId;
    this.isReprobing = true;
    this.errorMessage = null;
    this.notifyState();
    this.sendToWorker({
      type: 'reprobeTrimRange',
      requestId,
      trimStartSec,
      trimEndSec,
      collapsingBars: this.collapsingBars,
    });
  }

  setCollapsingBars(enabled: boolean, trimStartSec: number, trimEndSec: number): void {
    if (this.view !== 'review' || !this.probeResult) {
      return;
    }
    this.collapsingBars = enabled;
    this.collapsingEnvelope = null;
    this.requestTrimReprobe(trimStartSec, trimEndSec);
  }

  startStitch(cropTrim: CropTrimValues): void {
    if (!this.probeResult) {
      return;
    }
    this.interruptForTransition();
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.isReprobing = false;
    this.errorMessage = null;
    this.lastCropTrim = cropTrim;
    this.stitchResult = null;
    this.encodeResult = null;
    this.readyOutputFile = null;
    this.isEncoding = false;
    this.activeOp = 'stitch';
    this.view = 'busy';
    this.progress = {
      stageLabel: 'Stitching frames…',
      detailText: '0%',
      pct: 0,
    };
    this.callbacks.onClearPreview?.();
    this.notifyState();

    this.sendToWorker({
      type: 'stitch',
      cropTop: cropTrim.cropTop,
      cropBottom: cropTrim.cropBottom,
      trimStartSec: cropTrim.trimStartSec,
      trimEndSec: cropTrim.trimEndSec,
      exportFormat: this.exportFormat,
      jpegQuality: this.jpegQuality,
      scalePreset: this.scalePreset,
      backgroundMode: this.backgroundMode,
    });
  }

  setBackgroundMode(mode: BackgroundMode): void {
    if (this.backgroundMode === mode) {
      return;
    }
    this.backgroundMode = mode;
    if (this.view === 'result' && this.probeResult) {
      const cropTrim: CropTrimValues = this.lastCropTrim ?? {
        cropTop: this.probeResult.autoCropTop,
        cropBottom: this.probeResult.autoCropBottom,
        trimStartSec: this.probeResult.autoTrimStartSec,
        trimEndSec: this.probeResult.autoTrimEndSec,
      };
      this.startStitch(cropTrim);
    } else {
      this.notifyState();
    }
  }

  setExportFormat(format: ExportFormat): void {
    if (this.exportFormat === format) {
      return;
    }
    this.exportFormat = format;
    if (this.view === 'result' && this.stitchResult) {
      this.requestReencode();
    } else {
      this.notifyState();
    }
  }

  setScalePreset(preset: ScalePreset): void {
    if (this.scalePreset === preset) {
      return;
    }
    this.scalePreset = preset;
    if (this.view === 'result' && this.stitchResult) {
      this.requestReencode();
    } else {
      this.notifyState();
    }
  }

  setJpegQuality(quality: number, triggerReencode = true): void {
    const clamped = Math.max(1, Math.min(100, Math.round(quality)));
    this.jpegQuality = clamped;
    if (triggerReencode && this.exportFormat === 'jpeg' && this.view === 'result' && this.stitchResult) {
      this.requestReencode();
    } else {
      this.notifyState();
    }
  }

  requestReencode(): void {
    if (this.view !== 'result' || !this.stitchResult) {
      return;
    }
    this.errorMessage = null;
    this.opfsLoadToken += 1;
    this.readyOutputFile = null;

    if (this.isEncoding || this.activeOp === 'reencode') {
      this.supersededInFlight = true;
      this.userCancelPending = false;
      this.sendToWorker({ type: 'cancel' });
    }

    this.isEncoding = true;
    this.activeOp = 'reencode';
    this.outputMetaText = `Encoding ${this.exportFormat.toUpperCase()}…`;
    this.notifyState();

    this.sendToWorker({
      type: 'reencode',
      exportFormat: this.exportFormat,
      jpegQuality: this.jpegQuality,
      scalePreset: this.scalePreset,
    });
  }

  requestPreviewTile(
    tileIndex: number,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ): void {
    if (this.view !== 'result' || !this.stitchResult) {
      return;
    }
    this.sendToWorker({
      type: 'renderPreviewTile',
      tileIndex,
      startRow,
      rowCount,
      targetWidth,
    });
  }

  cancelActiveWork(): void {
    this.pendingAfterInit = [];
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.isReprobing = false;
    this.userCancelPending = true;
    this.supersededInFlight = false;
    this.sendToWorker({ type: 'cancel' });
  }

  reopenCropEditor(): void {
    if (!this.probeResult) {
      this.resetToPicker();
      return;
    }
    this.interruptForTransition();
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.isReprobing = false;
    this.errorMessage = null;
    this.isEncoding = false;
    this.activeOp = 'idle';
    this.readyOutputFile = null;
    this.view = 'review';

    const values: CropTrimValues = this.lastCropTrim ?? {
      cropTop: this.probeResult.autoCropTop,
      cropBottom: this.probeResult.autoCropBottom,
      trimStartSec: this.probeResult.autoTrimStartSec,
      trimEndSec: this.probeResult.autoTrimEndSec,
    };
    this.notifyState();
    this.callbacks.onProbeReady?.(this.probeResult, values);
  }

  resetToPicker(): void {
    this.interruptForTransition();
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.isReprobing = false;
    this.errorMessage = null;
    this.backgroundMode = 'crossfade';
    this.collapsingBars = false;
    this.collapsingEnvelope = null;
    this.selectedFilename = undefined;
    this.probeResult = null;
    this.lastCropTrim = null;
    this.stitchResult = null;
    this.encodeResult = null;
    this.readyOutputFile = null;
    this.isEncoding = false;
    this.activeOp = 'idle';
    this.view = 'picker';
    this.callbacks.onClearPreview?.();
    this.notifyState();
  }

  clearError(): void {
    if (this.errorMessage === null) {
      return;
    }
    this.errorMessage = null;
    this.notifyState();
  }

  showError(message: string): void {
    this.errorMessage = message;
    this.notifyState();
  }

  handlePageHide(persisted: boolean): void {
    if (persisted) {
      // Preserve active worker & OPFS files across iOS Safari BFCache navigation.
      return;
    }
    this.dispose();
  }

  dispose(): void {
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.pendingAfterInit = [];
    this.isEncoding = false;
    this.isReprobing = false;
    this.collapsingBars = false;
    this.collapsingEnvelope = null;
    this.activeOp = 'idle';
    this.supersededInFlight = false;
    this.userCancelPending = false;
    this.readyOutputFile = null;
    this.callbacks.onClearPreview?.();

    if (this.worker !== null) {
      const current = this.worker;
      this.worker = null;
      this.workerReady = false;
      try {
        current.postMessage({ type: 'dispose' });
      } catch {
        // Best-effort cleanup during teardown.
      }
    }
  }

  private interruptForTransition(): void {
    this.pendingAfterInit = [];
    if (
      this.worker !== null &&
      (this.isEncoding || this.isReprobing || this.activeOp !== 'idle')
    ) {
      this.supersededInFlight = true;
      this.userCancelPending = false;
      try {
        this.worker.postMessage({ type: 'cancel' });
      } catch {
        // Ignore send errors on transition.
      }
    }
  }

  private ensureWorker(): void {
    if (this.worker !== null) {
      return;
    }

    const w = this.createWorker();
    w.addEventListener('message', (event) => {
      if (w !== this.worker) {
        return;
      }
      this.handleWorkerEvent(event.data);
    });
    w.addEventListener('error', (event) => {
      if (w !== this.worker) {
        return;
      }
      this.resetBrokenWorker();
      this.errorMessage = formatErrorMessage(
        'INTERNAL_ERROR',
        event.message || 'Worker runtime error',
      );
      this.view = this.probeResult ? 'review' : 'picker';
      this.notifyState();
    });

    this.worker = w;
    this.workerReady = false;
    w.postMessage({ type: 'init' });
  }

  private resetBrokenWorker(): void {
    this.opfsLoadToken += 1;
    this.latestReprobeRequestId += 1;
    this.pendingAfterInit = [];
    this.isEncoding = false;
    this.isReprobing = false;
    this.collapsingBars = false;
    this.collapsingEnvelope = null;
    this.activeOp = 'idle';
    this.supersededInFlight = false;
    this.userCancelPending = false;
    this.readyOutputFile = null;

    if (this.worker !== null) {
      const broken = this.worker;
      this.worker = null;
      this.workerReady = false;
      try {
        broken.terminate();
      } catch {
        // Ignore termination failure on already-dead worker.
      }
    }
  }

  private sendToWorker(req: WorkerRequest): void {
    this.ensureWorker();
    if (req.type === 'cancel') {
      this.worker?.postMessage(req);
      return;
    }
    if (!this.workerReady) {
      this.pendingAfterInit.push(req);
      return;
    }
    this.worker?.postMessage(req);
  }

  private handleWorkerEvent(event: WorkerEvent): void {
    switch (event.type) {
      case 'ready': {
        this.workerReady = true;
        const queued = this.pendingAfterInit;
        this.pendingAfterInit = [];
        for (const req of queued) {
          this.worker?.postMessage(req);
        }
        return;
      }

      case 'probeResult': {
        if (this.activeOp !== 'probe' || this.view !== 'busy') {
          return;
        }
        this.supersededInFlight = false;
        this.activeOp = 'idle';
        this.probeResult = event;
        this.lastCropTrim = {
          cropTop: event.autoCropTop,
          cropBottom: event.autoCropBottom,
          trimStartSec: event.autoTrimStartSec,
          trimEndSec: event.autoTrimEndSec,
        };
        this.view = 'review';
        this.notifyState();
        this.callbacks.onProbeReady?.(event, this.lastCropTrim);
        return;
      }

      case 'reprobeTrimResult': {
        if (
          event.requestId !== this.latestReprobeRequestId ||
          this.view !== 'review' ||
          !this.probeResult
        ) {
          return;
        }
        this.isReprobing = false;
        if (event.movingPairs > 0) {
          this.probeResult = {
            ...this.probeResult,
            autoCropTop: event.autoCropTop,
            autoCropBottom: event.autoCropBottom,
            movingPairs: event.movingPairs,
            totalPairs: event.totalPairs,
            chromeTopStopReason: event.chromeTopStopReason,
            chromeBottomStopReason: event.chromeBottomStopReason,
            staticBackground: event.staticBackground,
          };
          this.collapsingEnvelope = event.collapsingBars
            ? {
                enabled: true,
                baseCropTop: event.baseCropTop,
                baseCropBottom: event.baseCropBottom,
                expanded: event.envelopeExpanded,
              }
            : null;
        } else {
          this.collapsingEnvelope = null;
        }
        this.callbacks.onTrimReprobeResult?.(event);
        this.notifyState();
        return;
      }

      case 'trimFramePreview': {
        if (this.view !== 'review') {
          return;
        }
        this.callbacks.onTrimFramePreview?.(event);
        return;
      }

      case 'progress': {
        this.handleProgress(event);
        return;
      }

      case 'stitchComplete': {
        if (this.activeOp !== 'stitch' || this.view !== 'busy') {
          return;
        }
        this.supersededInFlight = false;
        this.stitchResult = event;
        this.encodeResult = null;
        this.readyOutputFile = null;
        this.isEncoding = true;
        this.activeOp = 'reencode';
        this.view = 'result';
        this.outputMetaText = `${event.stitchedWidth}×${event.stitchedHeight} · Encoding ${this.exportFormat.toUpperCase()}…`;
        this.notifyState();
        this.callbacks.onMountPreview?.(event);
        return;
      }

      case 'encodeComplete': {
        if (this.view !== 'result' || !this.stitchResult) {
          return;
        }
        if (this.supersededInFlight) {
          return;
        }
        const expectedMime: OutputMimeType =
          this.exportFormat === 'png' ? 'image/png' : 'image/jpeg';
        const expectedDims = computeScaledOutputDims(
          this.stitchResult.stitchedWidth,
          this.stitchResult.stitchedHeight,
          this.scalePreset,
        );
        if (
          event.mimeType !== expectedMime ||
          event.width !== expectedDims.width ||
          event.height !== expectedDims.height
        ) {
          return;
        }

        this.encodeResult = event;
        this.isEncoding = false;
        this.activeOp = 'idle';
        this.outputMetaText = `${event.width}×${event.height} · ${event.mimeType === 'image/png' ? 'PNG' : 'JPEG'} · ${formatBytes(event.bytesWritten)}`;
        this.notifyState();
        this.preloadReadyOutputFile(event);
        return;
      }

      case 'previewTile': {
        if (this.view !== 'result' || !this.stitchResult) {
          return;
        }
        this.callbacks.onPreviewTile?.(event);
        return;
      }

      case 'cancelled': {
        if (!this.userCancelPending) {
          // Acknowledges an internal supersede or view-transition cancel; do not disturb active state.
          this.supersededInFlight = false;
          return;
        }

        this.userCancelPending = false;
        this.supersededInFlight = false;
        const prevOp = this.activeOp;
        this.activeOp = 'idle';
        this.isEncoding = false;

        if (this.view === 'busy') {
          this.view = prevOp === 'stitch' && this.probeResult ? 'review' : 'picker';
          this.notifyState();
        } else if (this.view === 'result') {
          this.notifyState();
          if (this.encodeResult) {
            this.preloadReadyOutputFile(this.encodeResult);
          }
        }
        return;
      }

      case 'error': {
        if (event.stage === 'init') {
          this.resetBrokenWorker();
          this.errorMessage = formatErrorMessage(event.code, event.message);
          this.view = 'picker';
          this.notifyState();
          return;
        }

        if (event.stage === 'tile') {
          // Preview tile errors must NOT clobber an in-flight encode or output metadata!
          if (this.view === 'result') {
            this.errorMessage = formatErrorMessage(event.code, event.message);
            this.notifyState();
          }
          return;
        }

        if (event.stage === 'encode') {
          if (this.view !== 'result' || !this.stitchResult || this.supersededInFlight) {
            return;
          }
          this.isEncoding = false;
          this.activeOp = 'idle';
          this.readyOutputFile = null;
          this.outputMetaText = 'Encode failed — adjust format or scale';
          this.errorMessage = formatErrorMessage(event.code, event.message);
          this.notifyState();
          return;
        }

        if (event.stage === 'stitch') {
          if (this.activeOp !== 'stitch' || this.view !== 'busy') {
            return;
          }
          this.supersededInFlight = false;
          this.activeOp = 'idle';
          this.isEncoding = false;
          this.errorMessage = formatErrorMessage(event.code, event.message);
          this.view = this.probeResult ? 'review' : 'picker';
          this.notifyState();
          return;
        }

        if (event.stage === 'reprobe') {
          if (
            this.view !== 'review' ||
            (event.requestId !== undefined && event.requestId !== this.latestReprobeRequestId)
          ) {
            return;
          }
          this.isReprobing = false;
          this.collapsingEnvelope = null;
          this.errorMessage = formatErrorMessage(event.code, event.message);
          this.notifyState();
          return;
        }

        if (event.stage === 'probe') {
          if (this.activeOp !== 'probe' || this.view !== 'busy') {
            return;
          }
          this.supersededInFlight = false;
          this.activeOp = 'idle';
          this.errorMessage = formatErrorMessage(event.code, event.message);
          this.view = 'picker';
          this.notifyState();
          return;
        }

        this.errorMessage = formatErrorMessage(event.code, event.message);
        this.notifyState();
        return;
      }
    }
  }

  private handleProgress(event: ProgressEvent): void {
    const pct =
      event.total > 0 ? Math.max(0, Math.min(100, (event.current / event.total) * 100)) : 0;

    if (event.stage === 'probe') {
      if (this.activeOp !== 'probe' || this.view !== 'busy') return;
      this.progress = {
        stageLabel: 'Analyzing recording…',
        detailText: `Sample ${event.current}/${event.total}`,
        pct,
      };
      this.notifyState();
      return;
    }

    if (event.stage === 'stitch') {
      if (this.activeOp !== 'stitch' || this.view !== 'busy') return;
      const fpsPart = event.fps !== undefined ? ` · ${event.fps.toFixed(1)} fps` : '';
      this.progress = {
        stageLabel: 'Stitching frames…',
        detailText: `${Math.round(pct)}%${fpsPart}`,
        pct,
      };
      this.notifyState();
      return;
    }

    if (this.view === 'result' && this.isEncoding && !this.supersededInFlight) {
      this.outputMetaText = `Encoding ${this.exportFormat.toUpperCase()}… ${Math.round(pct)}% (${event.current}/${event.total} rows)`;
      this.notifyState();
    }
  }

  private preloadReadyOutputFile(event: EncodeCompleteEvent): void {
    const token = ++this.opfsLoadToken;
    this.readyOutputFile = null;
    this.notifyState();

    void this.loadOutputFile(
      event.jobId,
      event.opfsFilename,
      event.suggestedName,
      event.mimeType,
    )
      .then((file) => {
        if (token !== this.opfsLoadToken) {
          return;
        }
        this.readyOutputFile = file;
        this.notifyState();
      })
      .catch((err: unknown) => {
        if (token !== this.opfsLoadToken) {
          return;
        }
        this.errorMessage = formatErrorMessage(
          'STORAGE_IO_ERROR',
          err instanceof Error ? err.message : String(err),
        );
        this.notifyState();
      });
  }

  private notifyState(): void {
    this.callbacks.onStateChange?.(this.getSnapshot());
  }
}
