import {
  MAX_FRAME_PIXELS,
  MAX_OPFS_BYTES,
  MAX_STITCHED_HEIGHT_PX,
  MIN_ACTIVE_BAND_PX,
  PipelineError,
  getErrorMessage,
  getErrorName,
  normalizePipelineError,
  type EncodeCompleteEvent,
  type ExportFormat,
  type FrameTraceSample,
  type OutputMimeType,
  type PipelineStage,
  type PreviewTileEvent,
  type ProbeResultEvent,
  type ProgressEvent,
  type ScalePreset,
  type SeamRecord,
  type StitchCompleteEvent,
  type StitchStats,
} from '../protocol.ts';
import type { OpfsJobManager, SyncAccessHandleLike } from './opfs.ts';

export const DEFAULT_PROBE_SAMPLE_COUNT = 12;
export const DEFAULT_PREVIEW_MAX_WIDTH = 480;
export const DEFAULT_PNG_STEP_ROWS = 256;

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

  sampleAt(timestampSec: number, maxPreviewWidth?: number): Promise<PreviewFrame>;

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

export interface WasmChromeProbeLike {
  pushFrameRgba(rgba: Uint8Array): void;
  detect(): WasmChromeDetectionResult;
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
  createStitchSession(
    stripHandle: SyncAccessHandleLike,
    width: number,
    height: number,
    cropTop: number,
    cropBottom: number,
    maxHeightPx: number,
    maxOpfsBytes: number,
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
  readonly WasmStitchSession: new (
    stripHandle: SyncAccessHandleLike,
    width: number,
    height: number,
    cropTop: number,
    cropBottom: number,
    maxHeightPx: number,
    maxOpfsBytes: number,
  ) => WasmStitchSessionLike;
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
    createStitchSession: (
      stripHandle,
      width,
      height,
      cropTop,
      cropBottom,
      maxHeightPx,
      maxOpfsBytes,
    ) =>
      new mod.WasmStitchSession(
        stripHandle,
        width,
        height,
        cropTop,
        cropBottom,
        maxHeightPx,
        maxOpfsBytes,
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
  readonly probeSampleCount?: number;
  readonly yieldFn?: () => Promise<void>;
}

export interface StitchRunResult {
  readonly stitch: StitchCompleteEvent;
  readonly encode: EncodeCompleteEvent;
}

function defaultNowMs(): number {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function buildProbeTimestamps(
  firstTimestampSec: number,
  durationSec: number,
  sampleCount: number,
): number[] {
  const start = Math.max(0, firstTimestampSec);
  const span = durationSec - start;
  if (!Number.isFinite(span) || span <= 0) {
    throw new PipelineError(
      'UNSUPPORTED_MEDIA',
      'probe',
      'Video has zero or invalid duration',
    );
  }
  const count = Math.max(2, Math.floor(sampleCount));
  const timestamps: number[] = [];
  for (let i = 0; i < count; i++) {
    timestamps.push(start + (span * i) / count);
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
): { startSec: number; endSec: number } {
  if (!Number.isFinite(trimStartSec) || !Number.isFinite(trimEndSec)) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      'stitch',
      'Trim start and end timestamps must be finite numbers',
    );
  }
  if (trimStartSec < 0) {
    throw new PipelineError(
      'INVALID_TRIM_RANGE',
      'stitch',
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
      'stitch',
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
  private readonly probeSampleCount: number;
  private readonly yieldFn: () => Promise<void>;

  private retainedFile: File | null = null;
  private decoder: MediaDecoder | null = null;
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
    this.probeSampleCount = deps.probeSampleCount ?? DEFAULT_PROBE_SAMPLE_COUNT;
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
    this.hasFinalizedStrip = false;

    let decoder: MediaDecoder | null = null;
    try {
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      decoder = await this.openDecoder(file);
      this.validateMediaGeometry(decoder.width, decoder.height, decoder.durationSec, 'probe');

      const timestamps = buildProbeTimestamps(
        decoder.firstTimestampSec,
        decoder.durationSec,
        this.probeSampleCount,
      );

      const chromeProbe = this.wasm.createChromeProbe(decoder.width, decoder.height);
      let det: WasmChromeDetectionResult;
      try {
        const sampleCount = await decoder.probeSamples(
          timestamps,
          (rgba, idx) => {
            chromeProbe.pushFrameRgba(rgba);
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

        det = chromeProbe.detect();
      } finally {
        chromeProbe.free();
      }

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      const preview = await decoder.sampleAt(
        Math.max(0, decoder.firstTimestampSec),
        DEFAULT_PREVIEW_MAX_WIDTH,
      );

      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }

      this.retainedFile = file;
      this.decoder = decoder;
      decoder = null;
      this.lastProbeMs = Math.max(0, this.nowMs() - t0);

      return {
        type: 'probeResult',
        width: this.decoder.width,
        height: this.decoder.height,
        durationSec: this.decoder.durationSec,
        autoCropTop: det.cropTop,
        autoCropBottom: det.cropBottom,
        movingPairs: det.movingPairs,
        totalPairs: det.totalPairs,
        previewRgba: preview.rgba,
        previewWidth: preview.width,
        previewHeight: preview.height,
      };
    } catch (err) {
      if (decoder !== null) {
        decoder.dispose();
      }
      throw normalizePipelineError(err, 'probe', 'DECODE_ERROR');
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

    // Purge any prior job artifacts before re-stitching.
    this.hasFinalizedStrip = false;
    await this.opfs.purgeJobFiles();

    const stitchStartMs = this.nowMs();
    const trimDurationUs = Math.max(1, Math.round((endSec - startSec) * 1_000_000));
    const startUs = Math.max(0, Math.round(startSec * 1_000_000));

    let finalizeResult: WasmStitchFinalizeResult;
    try {
      const stripHandle = await this.opfs.openStripHandle({ create: true });
      try {
        const session = this.wasm.createStitchSession(
          stripHandle,
          decoder.width,
          decoder.height,
          params.cropTop,
          params.cropBottom,
          this.maxStitchedHeightPx,
          this.maxOpfsBytes,
        );
        try {
          let processedFrames = 0;
          const streamRes = await decoder.streamFrames(
            startSec,
            endSec,
            { top: params.cropTop, bottom: params.cropBottom },
            (frame) => {
              if (isCancelled()) {
                throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
              }

              if (frame.isInitial) {
                session.pushInitialFrameRgba(frame.rgba, frame.timestampUs);
              } else {
                session.pushActiveBandRgba(frame.rgba, frame.timestampUs);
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

          finalizeResult = session.finalizeRgba(streamRes.bottomChromeRgba);
        } finally {
          session.free();
        }
      } finally {
        this.opfs.closeStripHandle();
      }
    } catch (err) {
      // Fail-closed cleanup: handles are guaranteed closed above; remove partial strips.rgb.
      await this.opfs.purgeJobFiles().catch(() => {});
      this.hasFinalizedStrip = false;
      throw normalizePipelineError(err, 'stitch', 'DECODE_ERROR');
    }

    const stitchMs = Math.max(0, this.nowMs() - stitchStartMs);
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

  private assertNotDisposed(stage: 'probe' | 'preview' | 'stitch' | 'encode' | 'tile'): void {
    if (this.disposed) {
      throw new PipelineError('STORAGE_UNAVAILABLE', stage, 'StitchPipeline has been disposed');
    }
  }
}
