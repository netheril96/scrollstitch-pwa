import {
  BlobSource,
  Input,
  MP4,
  QTFF,
  UnsupportedInputFormatError,
  VideoSampleSink,
  type VideoSample,
} from 'mediabunny';

import {
  MAX_FRAME_PIXELS,
  PipelineError,
  getErrorMessage,
  normalizePipelineError,
  type PipelineStage,
} from '../protocol.ts';
import {
  DEFAULT_PREVIEW_MAX_WIDTH,
  wrapDecodeError as wrapPipelineDecodeError,
  yieldToMacrotask,
  type CropBandSelection,
  type DecodedFrameChunk,
  type MediaDecoder,
  type PreviewFrame,
  type StreamFramesResult,
} from './pipeline.ts';

const YIELD_FRAME_INTERVAL = 4;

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

function computePreviewDims(
  srcWidth: number,
  srcHeight: number,
  maxPreviewWidth: number,
): { width: number; height: number } {
  const cap = Math.max(1, Math.floor(maxPreviewWidth));
  if (srcWidth <= cap) {
    return { width: srcWidth, height: srcHeight };
  }
  const scale = cap / srcWidth;
  return {
    width: cap,
    height: Math.max(1, Math.round(srcHeight * scale)),
  };
}

function getSrgb2dContext(
  canvas: OffscreenCanvas,
  stage: PipelineStage,
): OffscreenCanvasRenderingContext2D {
  const ctx = canvas.getContext('2d', {
    willReadFrequently: true,
    colorSpace: 'srgb',
  });
  if (!ctx) {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      stage,
      'Failed to acquire 2D sRGB rendering context on OffscreenCanvas',
    );
  }
  ctx.globalCompositeOperation = 'copy';
  return ctx;
}

function wrapDecodeError(err: unknown, stage: PipelineStage): PipelineError {
  return wrapPipelineDecodeError(err, stage, (value) => value instanceof UnsupportedInputFormatError);
}

export class MediabunnyDecoderSession implements MediaDecoder {
  readonly width: number;
  readonly height: number;
  readonly durationSec: number;
  readonly firstTimestampSec: number;

  private readonly input: Input<BlobSource>;
  private readonly sink: VideoSampleSink;
  private readonly canvas: OffscreenCanvas;
  private readonly ctx: OffscreenCanvasRenderingContext2D;
  private readonly nowMs: () => number;
  private previewCanvas: OffscreenCanvas | null = null;
  private previewCtx: OffscreenCanvasRenderingContext2D | null = null;
  private disposed = false;

  private constructor(
    input: Input<BlobSource>,
    sink: VideoSampleSink,
    canvas: OffscreenCanvas,
    ctx: OffscreenCanvasRenderingContext2D,
    width: number,
    height: number,
    durationSec: number,
    firstTimestampSec: number,
    nowMs: () => number,
  ) {
    this.input = input;
    this.sink = sink;
    this.canvas = canvas;
    this.ctx = ctx;
    this.width = width;
    this.height = height;
    this.durationSec = durationSec;
    this.firstTimestampSec = firstTimestampSec;
    this.nowMs = nowMs;
  }

  static async open(
    file: File,
    nowMs: () => number = defaultNowMs,
  ): Promise<MediabunnyDecoderSession> {
    if (typeof OffscreenCanvas === 'undefined') {
      throw new PipelineError(
        'UNSUPPORTED_BROWSER',
        'probe',
        'OffscreenCanvas is not supported in this browser/worker',
      );
    }

    const input = new Input({
      formats: [MP4, QTFF],
      source: new BlobSource(file),
    });

    let canvas: OffscreenCanvas | null = null;
    try {
      const videoTrack = await input.getPrimaryVideoTrack();
      if (!videoTrack) {
        throw new PipelineError(
          'UNSUPPORTED_MEDIA',
          'probe',
          'No video track found in selected file',
        );
      }

      const canDecode = await videoTrack.canDecode();
      if (!canDecode) {
        throw new PipelineError(
          'UNSUPPORTED_MEDIA',
          'probe',
          'Selected video codec is not decodable via WebCodecs in this browser',
        );
      }

      const [durationSec, firstTimestampSec, displayWidth, displayHeight] = await Promise.all([
        videoTrack.computeDuration(),
        videoTrack.getFirstTimestamp(),
        videoTrack.getDisplayWidth(),
        videoTrack.getDisplayHeight(),
      ]);

      if (!Number.isFinite(durationSec) || durationSec <= 0) {
        throw new PipelineError(
          'UNSUPPORTED_MEDIA',
          'probe',
          `Video has zero or invalid duration (${durationSec}s)`,
        );
      }

      const width = Math.round(displayWidth);
      const height = Math.round(displayHeight);
      if (
        !Number.isFinite(displayWidth) ||
        !Number.isFinite(displayHeight) ||
        width <= 0 ||
        height <= 0 ||
        width * height > MAX_FRAME_PIXELS
      ) {
        throw new PipelineError(
          'FRAME_DIMENSIONS_UNSUPPORTED',
          'probe',
          `Unsupported video frame dimensions ${displayWidth}x${displayHeight} (max pixels: ${MAX_FRAME_PIXELS})`,
        );
      }

      canvas = new OffscreenCanvas(width, height);
      const ctx = getSrgb2dContext(canvas, 'probe');
      const sink = new VideoSampleSink(videoTrack);

      return new MediabunnyDecoderSession(
        input,
        sink,
        canvas,
        ctx,
        width,
        height,
        durationSec,
        Number.isFinite(firstTimestampSec) ? Math.max(0, firstTimestampSec) : 0,
        nowMs,
      );
    } catch (err) {
      if (canvas !== null) {
        canvas.width = 0;
        canvas.height = 0;
      }
      input.dispose();
      if (err instanceof UnsupportedInputFormatError) {
        throw new PipelineError('UNSUPPORTED_MEDIA', 'probe', getErrorMessage(err), {
          cause: err,
        });
      }
      throw normalizePipelineError(err, 'probe', 'UNSUPPORTED_MEDIA');
    }
  }

  async probeSamples(
    timestampsSec: readonly number[],
    onSample: (rgba: Uint8Array, index: number, timestampSec: number) => void,
    isCancelled: () => boolean,
  ): Promise<number> {
    this.assertNotDisposed('probe');

    const iter = this.sink.samplesAtTimestamps(timestampsSec);
    let sampleCount = 0;

    try {
      while (true) {
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
        }

        const next = await iter.next();
        if (next.done) {
          break;
        }

        const sample = next.value;
        if (sample === null) {
          continue;
        }

        try {
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
          }
          this.assertSampleDimensions(sample, 'probe');
          sample.draw(this.ctx, 0, 0, this.width, this.height);
          const imageData = this.ctx.getImageData(0, 0, this.width, this.height);
          const rgba = new Uint8Array(
            imageData.data.buffer,
            imageData.data.byteOffset,
            imageData.data.byteLength,
          );
          onSample(rgba, sampleCount, sample.timestamp);
          sampleCount += 1;
        } finally {
          sample.close();
        }

        if (sampleCount % YIELD_FRAME_INTERVAL === 0) {
          await yieldToMacrotask();
        }
      }
    } catch (err) {
      throw wrapDecodeError(err, 'probe');
    } finally {
      await iter.return?.().catch(() => {});
    }

    return sampleCount;
  }

  async sampleActiveBandsAt(
    timestampsSec: readonly number[],
    cropBand: CropBandSelection,
    onBand: (rgba: Uint8Array, index: number, timestampSec: number) => boolean | void,
    isCancelled: () => boolean,
  ): Promise<number> {
    this.assertNotDisposed('stitch');

    const activeBandHeight = cropBand.bottom - cropBand.top;
    const iter = this.sink.samplesAtTimestamps(timestampsSec);
    let sampleCount = 0;

    try {
      while (true) {
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'stitch', 'Background sampling cancelled');
        }

        const next = await iter.next();
        if (next.done) {
          break;
        }

        const sample = next.value;
        if (sample === null) {
          continue;
        }

        let keepGoing = true;
        try {
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'stitch', 'Background sampling cancelled');
          }
          this.assertSampleDimensions(sample, 'stitch');
          sample.draw(this.ctx, 0, 0, this.width, this.height);
          const bandImg = this.ctx.getImageData(0, cropBand.top, this.width, activeBandHeight);
          const rgba = new Uint8Array(
            bandImg.data.buffer,
            bandImg.data.byteOffset,
            bandImg.data.byteLength,
          );
          const decision = onBand(rgba, sampleCount, sample.timestamp);
          if (decision === false) {
            keepGoing = false;
          }
          sampleCount += 1;
        } finally {
          sample.close();
        }

        if (!keepGoing) {
          break;
        }

        if (sampleCount % YIELD_FRAME_INTERVAL === 0) {
          await yieldToMacrotask();
        }
      }
    } catch (err) {
      throw wrapDecodeError(err, 'stitch');
    } finally {
      await iter.return?.().catch(() => {});
    }

    return sampleCount;
  }

  async sampleAt(
    timestampSec: number,
    maxPreviewWidth: number = DEFAULT_PREVIEW_MAX_WIDTH,
  ): Promise<PreviewFrame> {
    this.assertNotDisposed('preview');

    const clamped = Math.max(this.firstTimestampSec, Math.min(timestampSec, this.durationSec));
    let sample: VideoSample | null = null;
    try {
      sample = await this.sink.getSample(clamped);
      if (sample === null && clamped > this.firstTimestampSec) {
        sample = await this.sink.getSample(this.firstTimestampSec);
      }
      if (sample === null) {
        throw new PipelineError(
          'DECODE_ERROR',
          'preview',
          `No decodable video sample available at ${timestampSec.toFixed(2)}s`,
        );
      }

      this.assertSampleDimensions(sample, 'preview');
      const previewDims = computePreviewDims(this.width, this.height, maxPreviewWidth);
      const previewCtx = this.ensurePreviewContext(previewDims.width, previewDims.height);
      sample.draw(previewCtx, 0, 0, previewDims.width, previewDims.height);
      const imageData = previewCtx.getImageData(0, 0, previewDims.width, previewDims.height);
      // Copy into an owned ArrayBuffer-backed Uint8Array so it can be transferred safely.
      const rgba = new Uint8Array(imageData.data.length);
      rgba.set(imageData.data);

      return {
        rgba,
        width: previewDims.width,
        height: previewDims.height,
        timestampSec: sample.timestamp,
      };
    } catch (err) {
      throw wrapDecodeError(err, 'preview');
    } finally {
      sample?.close();
    }
  }

  async sampleBottomChromeAt(
    timestampSec: number,
    cropBottom: number,
  ): Promise<Uint8Array | null> {
    this.assertNotDisposed('stitch');
    if (!Number.isFinite(timestampSec)) {
      throw new PipelineError(
        'INVALID_TRIM_RANGE',
        'stitch',
        `Invalid bottom-chrome timestamp ${timestampSec}s`,
      );
    }
    if (!Number.isInteger(cropBottom) || cropBottom < 0 || cropBottom >= this.height) {
      throw new PipelineError(
        'INVALID_CROP_BAND',
        'stitch',
        `Invalid cropBottom ${cropBottom} for frame height ${this.height}`,
      );
    }

    try {
      const sample = await this.sink.getSample(timestampSec);
      if (sample === null) {
        return null;
      }

      try {
        this.assertSampleDimensions(sample, 'stitch');
        sample.draw(this.ctx, 0, 0, this.width, this.height);
        const bottomImg = this.ctx.getImageData(0, cropBottom, this.width, this.height - cropBottom);
        return new Uint8Array(
          bottomImg.data.buffer,
          bottomImg.data.byteOffset,
          bottomImg.data.byteLength,
        );
      } finally {
        sample.close();
      }
    } catch (err) {
      throw wrapDecodeError(err, 'stitch');
    }
  }

  async streamFrames(
    trimStartSec: number,
    trimEndSec: number,
    cropBand: CropBandSelection,
    onFrame: (frame: DecodedFrameChunk) => Promise<void> | void,
    isCancelled: () => boolean,
  ): Promise<StreamFramesResult> {
    this.assertNotDisposed('stitch');

    const activeBandHeight = cropBand.bottom - cropBand.top;
    // VideoSampleSink.samples endTimestamp is exclusive; pass undefined when streaming to full duration
    // so the terminal frame is never clipped due to floating-point rounding.
    const endArg = trimEndSec >= this.durationSec - 1e-6 ? undefined : trimEndSec;
    const iter = this.sink.samples(trimStartSec, endArg);
    let frameCount = 0;
    let decodeDrawMs = 0;
    let getImageDataMs = 0;

    try {
      while (true) {
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
        }

        const tNext0 = this.nowMs();
        const next = await iter.next();
        decodeDrawMs += Math.max(0, this.nowMs() - tNext0);
        if (next.done) {
          break;
        }

        const sample = next.value;
        let rgba: Uint8Array;
        let frameHeight: number;
        let timestampSec: number;
        let timestampUs: number;
        let isInitial: boolean;

        try {
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
          }

          this.assertSampleDimensions(sample, 'stitch');
          const tDraw0 = this.nowMs();
          sample.draw(this.ctx, 0, 0, this.width, this.height);
          decodeDrawMs += Math.max(0, this.nowMs() - tDraw0);

          isInitial = frameCount === 0;
          const tRead0 = this.nowMs();
          if (isInitial) {
            const fullImg = this.ctx.getImageData(0, 0, this.width, this.height);
            rgba = new Uint8Array(
              fullImg.data.buffer,
              fullImg.data.byteOffset,
              fullImg.data.byteLength,
            );
            frameHeight = this.height;
          } else {
            const bandImg = this.ctx.getImageData(0, cropBand.top, this.width, activeBandHeight);
            rgba = new Uint8Array(
              bandImg.data.buffer,
              bandImg.data.byteOffset,
              bandImg.data.byteLength,
            );
            frameHeight = activeBandHeight;
          }
          getImageDataMs += Math.max(0, this.nowMs() - tRead0);

          timestampSec = sample.timestamp;
          timestampUs = toSafeMicrosecondTimestamp(sample.timestamp);
        } finally {
          sample.close();
        }

        const chunk: DecodedFrameChunk = {
          frameIndex: frameCount,
          timestampSec,
          timestampUs,
          isInitial,
          rgba,
          width: this.width,
          height: frameHeight,
        };
        frameCount += 1;

        await onFrame(chunk);

        if (frameCount % YIELD_FRAME_INTERVAL === 0) {
          await yieldToMacrotask();
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
          }
        }
      }

      // The reusable OffscreenCanvas still holds the last valid drawn frame; read bottom chrome once.
      let bottomChromeRgba: Uint8Array | null = null;
      if (frameCount >= 2 && cropBand.bottom < this.height) {
        const bottomHeight = this.height - cropBand.bottom;
        const tBot0 = this.nowMs();
        const bottomImg = this.ctx.getImageData(0, cropBand.bottom, this.width, bottomHeight);
        getImageDataMs += Math.max(0, this.nowMs() - tBot0);
        bottomChromeRgba = new Uint8Array(
          bottomImg.data.buffer,
          bottomImg.data.byteOffset,
          bottomImg.data.byteLength,
        );
      }

      return { frameCount, bottomChromeRgba, decodeDrawMs, getImageDataMs };
    } catch (err) {
      throw wrapDecodeError(err, 'stitch');
    } finally {
      await iter.return?.().catch(() => {});
    }
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.input.dispose();
    this.canvas.width = 0;
    this.canvas.height = 0;
    if (this.previewCanvas !== null) {
      this.previewCanvas.width = 0;
      this.previewCanvas.height = 0;
      this.previewCanvas = null;
      this.previewCtx = null;
    }
  }

  private ensurePreviewContext(width: number, height: number): OffscreenCanvasRenderingContext2D {
    if (this.previewCanvas === null) {
      this.previewCanvas = new OffscreenCanvas(width, height);
      this.previewCtx = getSrgb2dContext(this.previewCanvas, 'preview');
      return this.previewCtx;
    }
    if (this.previewCanvas.width !== width || this.previewCanvas.height !== height) {
      this.previewCanvas.width = width;
      this.previewCanvas.height = height;
      if (this.previewCtx !== null) {
        this.previewCtx.globalCompositeOperation = 'copy';
      }
    }
    if (this.previewCtx === null) {
      this.previewCtx = getSrgb2dContext(this.previewCanvas, 'preview');
    }
    return this.previewCtx;
  }

  private assertSampleDimensions(sample: VideoSample, stage: PipelineStage): void {
    const actualWidth = Math.round(sample.displayWidth);
    const actualHeight = Math.round(sample.displayHeight);
    if (actualWidth !== this.width || actualHeight !== this.height) {
      throw new PipelineError(
        'RESOLUTION_CHANGED_MID_STREAM',
        stage,
        `Video resolution changed mid-stream from ${this.width}x${this.height} to ${actualWidth}x${actualHeight}`,
      );
    }
  }

  private assertNotDisposed(stage: PipelineStage): void {
    if (this.disposed) {
      throw new PipelineError('DECODE_ERROR', stage, 'Video decoder session has been disposed');
    }
  }
}
