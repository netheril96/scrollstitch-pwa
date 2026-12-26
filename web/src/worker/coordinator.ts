import {
  PipelineError,
  normalizePipelineError,
  type EncodeCompleteEvent,
  type PipelineStage,
  type PreviewTileEvent,
  type ProbeResultEvent,
  type ReprobeTrimResultEvent,
  type StitchCompleteEvent,
  type WorkerEvent,
  type WorkerRequest,
} from '../protocol.ts';
import type {
  EncodeParams,
  PreviewFrame,
  ProgressCallback,
  StitchParams,
  StitchRunResult,
} from './pipeline.ts';

export interface LinearMemoryLike {
  readonly buffer: ArrayBufferLike;
}

export interface WorkerPipelineLike {
  probe(
    file: File,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
  ): Promise<ProbeResultEvent>;
  reprobeTrimRange(
    requestId: number,
    trimStartSec: number,
    trimEndSec: number,
    collapsingBars: boolean,
    isCancelled: () => boolean,
  ): Promise<ReprobeTrimResultEvent>;
  previewTrimFrame(timestampSec: number): Promise<PreviewFrame>;
  stitch(
    params: StitchParams,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
    onStitchComplete?: (event: StitchCompleteEvent) => void,
  ): Promise<StitchRunResult>;
  encode(
    params: EncodeParams,
    isCancelled: () => boolean,
    onProgress?: ProgressCallback,
  ): Promise<EncodeCompleteEvent>;
  renderPreviewTile(
    tileIndex: number,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ): Promise<PreviewTileEvent>;
  dispose(): Promise<void>;
}

export interface WorkerCoordinatorDeps {
  readonly initPipeline: () => Promise<WorkerPipelineLike>;
  readonly getWasmMemory?: () => LinearMemoryLike | null;
  readonly postMessage: (event: WorkerEvent, transfer?: ArrayBuffer[]) => void;
}

/**
 * Prepares a `Uint8Array` for safe zero-copy `postMessage` transfer.
 *
 * Dynamically checks the live `wasmMemory.buffer` at transfer time (safe across
 * `WebAssembly.Memory.grow()`) and clones whenever the buffer is shared, sliced,
 * or backed by WASM linear memory so WASM memory is never detached.
 */
export function toOwnedTransferable(
  bytes: Uint8Array,
  wasmMemory?: LinearMemoryLike | null,
): { readonly view: Uint8Array; readonly transfer: ArrayBuffer[] } {
  const liveWasmBuffer = wasmMemory?.buffer ?? null;
  const isWholeOwnedArrayBuffer =
    bytes.buffer instanceof ArrayBuffer &&
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer !== liveWasmBuffer;

  if (isWholeOwnedArrayBuffer) {
    return { view: bytes, transfer: [bytes.buffer] };
  }

  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return { view: copy, transfer: [copy.buffer] };
}

function stageForRequest(req: WorkerRequest): PipelineStage {
  switch (req.type) {
    case 'init':
      return 'init';
    case 'probe':
      return 'probe';
    case 'reprobeTrimRange':
      return 'reprobe';
    case 'previewTrimFrame':
      return 'preview';
    case 'stitch':
      return 'stitch';
    case 'reencode':
      return 'encode';
    case 'renderPreviewTile':
      return 'tile';
    case 'dispose':
      return 'dispose';
    case 'cancel':
      return 'stitch';
  }
}

export class WorkerCoordinator {
  private readonly deps: WorkerCoordinatorDeps;

  private pipeline: WorkerPipelineLike | null = null;
  private wasDisposed = false;
  private interruptSeq = 0;
  private latestReprobeRequestId = 0;
  private pendingCancelAck = false;
  private activeRunning = false;
  private queueChain: Promise<void> = Promise.resolve();

  constructor(deps: WorkerCoordinatorDeps) {
    this.deps = deps;
  }

  handleMessage(req: WorkerRequest): void {
    if (!req || typeof req !== 'object' || typeof req.type !== 'string') {
      return;
    }

    // Handle cancellation immediately out-of-band so in-flight work sees it on the next check/yield.
    if (req.type === 'cancel') {
      this.interruptSeq += 1;
      if (!this.activeRunning) {
        this.pendingCancelAck = false;
        this.emit({ type: 'cancelled' });
      } else {
        this.pendingCancelAck = true;
      }
      return;
    }

    // Dispose interrupts any active task (without requesting a `cancelled` ack of its own)
    // and then runs in the serialized queue after active handles have closed.
    if (req.type === 'dispose') {
      this.interruptSeq += 1;
    }

    // Supersede stale manual-trim re-probes out-of-band without bumping `interruptSeq`
    // so interleaved `previewTrimFrame` requests are never dropped.
    if (req.type === 'reprobeTrimRange') {
      this.latestReprobeRequestId = req.requestId;
    }

    const enqueuedInterruptSeq = this.interruptSeq;
    this.queueChain = this.queueChain.then(async () => {
      if (
        req.type !== 'init' &&
        req.type !== 'dispose' &&
        enqueuedInterruptSeq !== this.interruptSeq
      ) {
        return;
      }

      this.activeRunning = true;
      let emittedCancelled = false;
      const isCancelled = (): boolean => this.interruptSeq !== enqueuedInterruptSeq;

      try {
        await this.executeRequest(req, isCancelled);
      } catch (err) {
        const normalized = normalizePipelineError(err, stageForRequest(req));
        if (normalized.code === 'CANCELLED') {
          if (this.pendingCancelAck) {
            this.pendingCancelAck = false;
            emittedCancelled = true;
            this.emit({ type: 'cancelled' });
          }
        } else {
          if (
            req.type === 'reprobeTrimRange' &&
            req.requestId !== this.latestReprobeRequestId
          ) {
            return;
          }
          this.emit({
            type: 'error',
            code: normalized.code,
            message: normalized.message,
            stage: normalized.stage,
            ...(req.type === 'reprobeTrimRange' ? { requestId: req.requestId } : {}),
          });
        }
      } finally {
        this.activeRunning = false;
        if (this.pendingCancelAck && !emittedCancelled) {
          this.pendingCancelAck = false;
          this.emit({ type: 'cancelled' });
        }
      }
    });
  }

  whenIdle(): Promise<void> {
    return this.queueChain;
  }

  private emit(event: WorkerEvent): void {
    const wasmMem = this.deps.getWasmMemory?.() ?? null;
    switch (event.type) {
      case 'probeResult': {
        const { view, transfer } = toOwnedTransferable(event.previewRgba, wasmMem);
        this.deps.postMessage({ ...event, previewRgba: view }, transfer);
        return;
      }
      case 'trimFramePreview': {
        const { view, transfer } = toOwnedTransferable(event.rgba, wasmMem);
        this.deps.postMessage({ ...event, rgba: view }, transfer);
        return;
      }
      case 'previewTile': {
        const { view, transfer } = toOwnedTransferable(event.rgba, wasmMem);
        this.deps.postMessage({ ...event, rgba: view }, transfer);
        return;
      }
      case 'ready':
      case 'reprobeTrimResult':
      case 'progress':
      case 'stitchComplete':
      case 'encodeComplete':
      case 'cancelled':
      case 'error': {
        this.deps.postMessage(event);
        return;
      }
    }
  }

  private requirePipeline(stage: PipelineStage): WorkerPipelineLike {
    if (this.pipeline === null) {
      if (this.wasDisposed) {
        throw new PipelineError(
          'STORAGE_UNAVAILABLE',
          stage,
          'Stitch worker has been disposed',
        );
      }
      throw new PipelineError(
        'INTERNAL_ERROR',
        stage,
        'Stitch worker has not been initialized',
      );
    }
    return this.pipeline;
  }

  private async executeRequest(
    req: Exclude<WorkerRequest, { readonly type: 'cancel' }>,
    isCancelled: () => boolean,
  ): Promise<void> {
    switch (req.type) {
      case 'init': {
        if (this.pipeline !== null) {
          this.emit({ type: 'ready' });
          return;
        }
        const created = await this.deps.initPipeline();
        this.pipeline = created;
        this.wasDisposed = false;
        this.emit({ type: 'ready' });
        return;
      }

      case 'probe': {
        const p = this.requirePipeline('probe');
        const result = await p.probe(req.file, isCancelled, (progress) => {
          if (!isCancelled()) {
            this.emit(progress);
          }
        });
        if (isCancelled()) {
          return;
        }
        this.emit(result);
        return;
      }

      case 'reprobeTrimRange': {
        if (req.requestId !== this.latestReprobeRequestId) {
          return;
        }
        const p = this.requirePipeline('reprobe');
        const reprobeCancelled = (): boolean =>
          isCancelled() || req.requestId !== this.latestReprobeRequestId;
        const result = await p.reprobeTrimRange(
          req.requestId,
          req.trimStartSec,
          req.trimEndSec,
          req.collapsingBars,
          reprobeCancelled,
        );
        if (reprobeCancelled()) {
          return;
        }
        this.emit(result);
        return;
      }

      case 'previewTrimFrame': {
        const p = this.requirePipeline('preview');
        const frame = await p.previewTrimFrame(req.timestampSec);
        if (isCancelled()) {
          return;
        }
        this.emit({
          type: 'trimFramePreview',
          timestampSec: frame.timestampSec,
          rgba: frame.rgba,
          width: frame.width,
          height: frame.height,
        });
        return;
      }

      case 'stitch': {
        const p = this.requirePipeline('stitch');
        const { encode } = await p.stitch(
          {
            cropTop: req.cropTop,
            cropBottom: req.cropBottom,
            trimStartSec: req.trimStartSec,
            trimEndSec: req.trimEndSec,
            exportFormat: req.exportFormat,
            jpegQuality: req.jpegQuality,
            scalePreset: req.scalePreset,
            backgroundMode: req.backgroundMode,
          },
          isCancelled,
          (progress) => {
            if (!isCancelled()) {
              this.emit(progress);
            }
          },
          (stitchEvent) => {
            if (!isCancelled()) {
              this.emit(stitchEvent);
            }
          },
        );
        if (isCancelled()) {
          return;
        }
        this.emit(encode);
        return;
      }

      case 'reencode': {
        const p = this.requirePipeline('encode');
        const encodeEvent = await p.encode(
          {
            exportFormat: req.exportFormat,
            jpegQuality: req.jpegQuality,
            scalePreset: req.scalePreset,
          },
          isCancelled,
          (progress) => {
            if (!isCancelled()) {
              this.emit(progress);
            }
          },
        );
        if (isCancelled()) {
          return;
        }
        this.emit(encodeEvent);
        return;
      }

      case 'renderPreviewTile': {
        const p = this.requirePipeline('tile');
        const tileEvent = await p.renderPreviewTile(
          req.tileIndex,
          req.startRow,
          req.rowCount,
          req.targetWidth,
        );
        if (isCancelled()) {
          return;
        }
        this.emit(tileEvent);
        return;
      }

      case 'dispose': {
        this.wasDisposed = true;
        if (this.pipeline !== null) {
          const current = this.pipeline;
          this.pipeline = null;
          await current.dispose();
        }
        return;
      }
    }
  }
}
