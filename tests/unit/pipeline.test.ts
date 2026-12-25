import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';

import {
  PipelineError,
  type ProgressEvent,
  type StitchCompleteEvent,
} from '../../web/src/protocol.ts';
import { OpfsJobManager } from '../../web/src/worker/opfs.ts';
import {
  StitchPipeline,
  createRealWasmBackend,
  validateAndClampTrimRange,
  wrapDecodeError,
  type CropBandSelection,
  type DecodedFrameChunk,
  type MediaDecoder,
  type PreviewFrame,
  type StreamFramesResult,
} from '../../web/src/worker/pipeline.ts';
import * as wasmModule from '../../web/src/wasm-pkg/stitch_wasm.js';
import { FakeOpfsSystem } from './fake-opfs.ts';

const thisDir = path.dirname(fileURLToPath(import.meta.url));
const wasmBinaryPath = path.resolve(
  thisDir,
  '../../web/src/wasm-pkg/stitch_wasm_bg.wasm',
);

beforeAll(() => {
  const wasmBytes = fs.readFileSync(wasmBinaryPath);
  wasmModule.initSync({ module: wasmBytes });
});

function makeTexturedPageRgba(width: number, pageHeight: number): Uint8Array {
  const page = new Uint8Array(width * pageHeight * 4);
  const tile = 8;
  let state = 0x13572468;
  const nextByte = (): number => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state & 0xff;
  };

  for (let ty = 0; ty < Math.ceil(pageHeight / tile); ty++) {
    const y0 = ty * tile;
    const y1 = Math.min(pageHeight, y0 + tile);
    for (let tx = 0; tx < Math.ceil(width / tile); tx++) {
      const x0 = tx * tile;
      const x1 = Math.min(width, x0 + tile);
      const r = nextByte();
      const g = nextByte();
      const b = nextByte();
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * 4;
          page[idx] = r;
          page[idx + 1] = g;
          page[idx + 2] = b;
          page[idx + 3] = 255;
        }
      }
    }
  }
  return page;
}

function makeSolidChromeRgba(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
  }
  return out;
}

function sliceBandRgba(
  page: Uint8Array,
  width: number,
  scrollY: number,
  bandHeight: number,
): Uint8Array {
  const stride = width * 4;
  return page.slice(scrollY * stride, (scrollY + bandHeight) * stride);
}

function composeFullFrameRgba(
  topChrome: Uint8Array,
  activeBand: Uint8Array,
  bottomChrome: Uint8Array,
): Uint8Array {
  const out = new Uint8Array(topChrome.length + activeBand.length + bottomChrome.length);
  out.set(topChrome, 0);
  out.set(activeBand, topChrome.length);
  out.set(bottomChrome, topChrome.length + activeBand.length);
  return out;
}

interface FakeFrameSpec {
  readonly timestampSec: number;
  readonly scrollY: number;
}

interface FakeDecoderFaults {
  throwOnAnyCall?: Error | undefined;
  throwOnStreamFrameIndex?: { readonly index: number; readonly error: Error } | undefined;
  overrideStreamFrames?: readonly FakeFrameSpec[] | undefined;
  cancelOnStreamFrameIndex?: { readonly index: number; readonly onTrigger: () => void } | undefined;
  overrideProbeSampleCount?: number | undefined;
  cancelOnProbeSampleIndex?: { readonly index: number; readonly onTrigger: () => void } | undefined;
  overrideDims?: { readonly width: number; readonly height: number } | undefined;
}

class FakeScrollingDecoder implements MediaDecoder {
  readonly width: number;
  readonly height: number;
  readonly topChromeH: number;
  readonly bottomChromeH: number;
  readonly activeBandH: number;
  readonly durationSec: number;
  readonly firstTimestampSec = 0;

  private readonly page: Uint8Array;
  private readonly topChrome: Uint8Array;
  private readonly bottomChrome: Uint8Array;
  private readonly frames: readonly FakeFrameSpec[];
  readonly faults: FakeDecoderFaults;

  probeCallCount = 0;
  sampleAtCallCount = 0;
  streamFramesCallCount = 0;
  disposed = false;

  constructor(options?: {
    width?: number;
    topChromeH?: number;
    activeBandH?: number;
    bottomChromeH?: number;
    frames?: readonly FakeFrameSpec[];
    faults?: FakeDecoderFaults;
  }) {
    this.width = options?.faults?.overrideDims?.width ?? options?.width ?? 120;
    this.topChromeH = options?.topChromeH ?? 32;
    this.activeBandH = options?.activeBandH ?? 184;
    this.bottomChromeH = options?.bottomChromeH ?? 24;
    this.height =
      options?.faults?.overrideDims?.height ??
      this.topChromeH + this.activeBandH + this.bottomChromeH;
    this.frames = options?.frames ?? [
      { timestampSec: 0.0, scrollY: 0 },
      { timestampSec: 0.25, scrollY: 40 },
      { timestampSec: 0.5, scrollY: 80 },
      { timestampSec: 0.75, scrollY: 120 },
      { timestampSec: 1.0, scrollY: 160 },
      { timestampSec: 1.25, scrollY: 200 },
    ];
    this.durationSec =
      this.frames.length > 0 ? this.frames[this.frames.length - 1]!.timestampSec + 0.25 : 0;
    this.page =
      options?.faults?.overrideDims ? new Uint8Array(0) : makeTexturedPageRgba(this.width, 1200);
    this.topChrome =
      options?.faults?.overrideDims
        ? new Uint8Array(0)
        : makeSolidChromeRgba(this.width, this.topChromeH, 16, 24, 40);
    this.bottomChrome =
      options?.faults?.overrideDims
        ? new Uint8Array(0)
        : makeSolidChromeRgba(this.width, this.bottomChromeH, 48, 56, 72);
    this.faults = options?.faults ?? {};
  }

  private assertNotPoisoned(): void {
    if (this.faults.throwOnAnyCall) {
      throw this.faults.throwOnAnyCall;
    }
  }

  private renderFullFrame(scrollY: number): Uint8Array {
    return composeFullFrameRgba(
      this.topChrome,
      sliceBandRgba(this.page, this.width, scrollY, this.activeBandH),
      this.bottomChrome,
    );
  }

  private renderCropSlice(scrollY: number, crop: CropBandSelection): Uint8Array {
    const full = this.renderFullFrame(scrollY);
    const stride = this.width * 4;
    return full.slice(crop.top * stride, crop.bottom * stride);
  }

  private nearestFrameAt(timestampSec: number): FakeFrameSpec {
    let best = this.frames[0]!;
    for (const f of this.frames) {
      if (f.timestampSec <= timestampSec + 1e-6) {
        best = f;
      } else {
        break;
      }
    }
    return best;
  }

  async probeSamples(
    timestampsSec: readonly number[],
    onSample: (rgba: Uint8Array, index: number, timestampSec: number) => void,
    isCancelled: () => boolean,
  ): Promise<number> {
    this.assertNotPoisoned();
    this.probeCallCount += 1;
    const limit = this.faults.overrideProbeSampleCount ?? timestampsSec.length;
    let count = 0;
    for (let i = 0; i < Math.min(timestampsSec.length, limit); i++) {
      if (this.faults.cancelOnProbeSampleIndex?.index === i) {
        this.faults.cancelOnProbeSampleIndex.onTrigger();
      }
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'probe', 'Probe cancelled');
      }
      const ts = timestampsSec[i]!;
      const spec = this.nearestFrameAt(ts);
      onSample(this.renderFullFrame(spec.scrollY), count, spec.timestampSec);
      count += 1;
    }
    return count;
  }

  async sampleAt(timestampSec: number): Promise<PreviewFrame> {
    this.assertNotPoisoned();
    this.sampleAtCallCount += 1;
    const spec = this.nearestFrameAt(timestampSec);
    return {
      rgba: this.renderFullFrame(spec.scrollY),
      width: this.width,
      height: this.height,
      timestampSec: spec.timestampSec,
    };
  }

  async streamFrames(
    trimStartSec: number,
    trimEndSec: number,
    cropBand: CropBandSelection,
    onFrame: (frame: DecodedFrameChunk) => Promise<void> | void,
    isCancelled: () => boolean,
  ): Promise<StreamFramesResult> {
    this.assertNotPoisoned();
    this.streamFramesCallCount += 1;

    const sourceFrames = this.faults.overrideStreamFrames ?? this.frames;
    const selected = sourceFrames.filter(
      (f) => f.timestampSec >= trimStartSec - 1e-6 && f.timestampSec <= trimEndSec + 1e-6,
    );

    let frameCount = 0;
    let lastScrollY = 0;
    for (let i = 0; i < selected.length; i++) {
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'stitch', 'Stitch cancelled');
      }
      if (this.faults.cancelOnStreamFrameIndex?.index === i) {
        this.faults.cancelOnStreamFrameIndex.onTrigger();
      }
      if (this.faults.throwOnStreamFrameIndex?.index === i) {
        throw this.faults.throwOnStreamFrameIndex.error;
      }

      const spec = selected[i]!;
      lastScrollY = spec.scrollY;
      const isInitial = i === 0;
      const rgba = isInitial
        ? this.renderFullFrame(spec.scrollY)
        : this.renderCropSlice(spec.scrollY, cropBand);

      await onFrame({
        frameIndex: i,
        timestampUs: Math.round(spec.timestampSec * 1_000_000),
        isInitial,
        rgba,
        width: this.width,
        height: isInitial ? this.height : cropBand.bottom - cropBand.top,
      });
      frameCount += 1;
    }

    let bottomChromeRgba: Uint8Array | null = null;
    if (frameCount >= 2 && cropBand.bottom < this.height) {
      const fullLast = this.renderFullFrame(lastScrollY);
      const stride = this.width * 4;
      bottomChromeRgba = fullLast.slice(cropBand.bottom * stride, this.height * stride);
    }

    return { frameCount, bottomChromeRgba };
  }

  dispose(): void {
    this.disposed = true;
  }
}

function readPngDims(bytes: Uint8Array): { width: number; height: number } {
  expect(Array.from(bytes.subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
  const view = new DataView(bytes.buffer, bytes.byteOffset + 16, 8);
  return { width: view.getUint32(0, false), height: view.getUint32(4, false) };
}

function assertValidJpeg(bytes: Uint8Array): void {
  expect(bytes.length).toBeGreaterThan(64);
  expect(bytes[0]).toBe(0xff);
  expect(bytes[1]).toBe(0xd8);
  expect(bytes[bytes.length - 2]).toBe(0xff);
  expect(bytes[bytes.length - 1]).toBe(0xd9);
}

async function expectPipelineError(
  promise: Promise<unknown>,
  expectedCode: string,
): Promise<PipelineError> {
  try {
    await promise;
  } catch (err) {
    expect(err).toBeInstanceOf(PipelineError);
    const pErr = err as PipelineError;
    expect(pErr.code).toBe(expectedCode);
    return pErr;
  }
  throw new Error(`Expected PipelineError(${expectedCode}), but promise resolved`);
}

describe('StitchPipeline (with real compiled stitch-wasm + FakeOpfs + FakeDecoder)', () => {
  it('proves re-encode across formats & scales NEVER invokes the decoder (throwing-fake-decoder proof)', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'reencode-proof' }));
    const decoder = new FakeScrollingDecoder();
    let openDecoderCalls = 0;
    let factoryPoisoned = false;
    let fakeClock = 1000;

    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => {
        if (factoryPoisoned) {
          throw new Error('BUG: openDecoder must NEVER be called during re-encode!');
        }
        openDecoderCalls += 1;
        return decoder;
      },
      wasm: createRealWasmBackend(wasmModule),
      nowMs: () => {
        fakeClock += 10;
        return fakeClock;
      },
      pngStepRows: 64,
      yieldFn: async () => {},
    });

    try {
      const dummyFile = new File([new Uint8Array([0, 1, 2, 3])], 'recording.mov', {
        type: 'video/quicktime',
      });

      // 1. Probe
      const probeRes = await pipeline.probe(dummyFile, () => false);
      expect(probeRes.width).toBe(120);
      expect(probeRes.height).toBe(240);
      expect(probeRes.autoCropTop).toBe(32);
      expect(probeRes.autoCropBottom).toBe(216);
      expect(probeRes.movingPairs).toBeGreaterThan(0);
      expect(openDecoderCalls).toBe(1);
      expect(decoder.probeCallCount).toBe(1);

      // 2. Debounced trim preview
      const trimPrev = await pipeline.previewTrimFrame(0.5);
      expect(trimPrev.width).toBe(120);
      expect(trimPrev.height).toBe(240);
      expect(decoder.sampleAtCallCount).toBe(2); // 1 during probe + 1 for trim preview

      // 3. Stitch + automatic PNG encode
      const stitchEvents: StitchCompleteEvent[] = [];
      const progressEvents: ProgressEvent[] = [];
      const run = await pipeline.stitch(
        {
          cropTop: probeRes.autoCropTop,
          cropBottom: probeRes.autoCropBottom,
          trimStartSec: 0,
          trimEndSec: probeRes.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
        },
        () => false,
        (p) => progressEvents.push(p),
        (s) => stitchEvents.push(s),
      );

      expect(stitchEvents).toHaveLength(1);
      expect(run.stitch.stitchedWidth).toBe(120);
      expect(run.stitch.stitchedHeight).toBe(240 + 200); // 440
      expect(run.stitch.opfsStripBytes).toBe(32 + 120 * 440 * 3);
      expect(run.stitch.wasmMemoryBytes).toBeGreaterThan(0);
      expect(run.encode.generation).toBe(1);
      expect(run.encode.opfsFilename).toBe('output-1.png');
      expect(run.encode.mimeType).toBe('image/png');
      expect(run.encode.width).toBe(120);
      expect(run.encode.height).toBe(440);
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);

      // Main-thread getFile() works immediately because output-1.png handle is closed.
      const out1Fh = await sys.openFileHandle('jobs/reencode-proof/output-1.png');
      const out1Bytes = new Uint8Array(await (await out1Fh.getFile()).arrayBuffer());
      expect(readPngDims(out1Bytes)).toEqual({ width: 120, height: 440 });

      // 4. POISON BOTH THE DECODER AND FACTORY — ANY DECODER CALL WILL THROW!
      factoryPoisoned = true;
      decoder.faults.throwOnAnyCall = new Error(
        'BUG: decoder was invoked during Stage 2 re-encode or preview tile render!',
      );
      const streamCallsAfterStitch = decoder.streamFramesCallCount;
      expect(streamCallsAfterStitch).toBe(1);

      // Preview tile renders strictly from finalized OPFS strips.rgb without touching decoder.
      const tile = await pipeline.renderPreviewTile(0, 0, 200, 60);
      expect(tile.tileIndex).toBe(0);
      expect(tile.width).toBe(60);
      expect(tile.height).toBe(100);
      expect(tile.rgba.length).toBe(60 * 100 * 4);

      // Re-encode #1: JPEG full quality 90 -> output-2.jpg (replaces output-1.png)
      const jpgFull = await pipeline.encode(
        { exportFormat: 'jpeg', jpegQuality: 90, scalePreset: 'full' },
        () => false,
      );
      expect(jpgFull.generation).toBe(2);
      expect(jpgFull.opfsFilename).toBe('output-2.jpg');
      expect(jpgFull.mimeType).toBe('image/jpeg');
      expect(jpgFull.width).toBe(120);
      expect(jpgFull.height).toBe(440);
      expect(sys.listDir('jobs/reencode-proof')).toEqual(['output-2.jpg', 'strips.rgb']);
      assertValidJpeg(sys.readFileBytes('jobs/reencode-proof/output-2.jpg')!);

      // Re-encode #2: PNG half scale -> output-3.png (replaces output-2.jpg)
      const pngHalf = await pipeline.encode(
        { exportFormat: 'png', jpegQuality: 85, scalePreset: 'half' },
        () => false,
      );
      expect(pngHalf.generation).toBe(3);
      expect(pngHalf.opfsFilename).toBe('output-3.png');
      expect(pngHalf.width).toBe(60);
      expect(pngHalf.height).toBe(220);
      expect(sys.listDir('jobs/reencode-proof')).toEqual(['output-3.png', 'strips.rgb']);
      expect(readPngDims(sys.readFileBytes('jobs/reencode-proof/output-3.png')!)).toEqual({
        width: 60,
        height: 220,
      });

      // Re-encode #3: JPEG quarter scale quality 80 -> output-4.jpg (replaces output-3.png)
      const jpgQuarter = await pipeline.encode(
        { exportFormat: 'jpeg', jpegQuality: 80, scalePreset: 'quarter' },
        () => false,
      );
      expect(jpgQuarter.generation).toBe(4);
      expect(jpgQuarter.opfsFilename).toBe('output-4.jpg');
      expect(jpgQuarter.width).toBe(30);
      expect(jpgQuarter.height).toBe(110);
      expect(sys.listDir('jobs/reencode-proof')).toEqual(['output-4.jpg', 'strips.rgb']);
      assertValidJpeg(sys.readFileBytes('jobs/reencode-proof/output-4.jpg')!);

      // Decoder was NEVER touched again!
      expect(openDecoderCalls).toBe(1);
      expect(decoder.streamFramesCallCount).toBe(1);
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
    } finally {
      await pipeline.dispose();
    }
  });

  it('fails fast on ResolutionChangedMidStream and cleans up partial strips.rgb', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'res-change' }));
    const decoder = new FakeScrollingDecoder({
      faults: {
        throwOnStreamFrameIndex: {
          index: 2,
          error: new PipelineError(
            'RESOLUTION_CHANGED_MID_STREAM',
            'stitch',
            'Resolution changed from 120x240 to 240x120',
          ),
        },
      },
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'RESOLUTION_CHANGED_MID_STREAM',
      );

      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/res-change')).toEqual([]);
      expect(pipeline.hasFinalizedResult()).toBe(false);
    } finally {
      await pipeline.dispose();
    }
  });

  it('fails closed on mid-stream decode error and deletes partial OPFS files', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'decode-err' }));
    const decoder = new FakeScrollingDecoder({
      faults: {
        throwOnStreamFrameIndex: {
          index: 3,
          error: new Error('Hardware VideoDecoder reset mid-bitstream'),
        },
      },
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'DECODE_ERROR',
      );

      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/decode-err')).toEqual([]);
      expect(pipeline.hasFinalizedResult()).toBe(false);
    } finally {
      await pipeline.dispose();
    }
  });

  it('fails fast with INSUFFICIENT_FRAMES_IN_TRIM_RANGE when trim yields < 2 frames', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'few-frames' }));
    const decoder = new FakeScrollingDecoder();
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);

      // Trim window containing only 1 frame (t=0.0).
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0.0,
            trimEndSec: 0.1,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
      );
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/few-frames')).toEqual([]);

      // Trim window containing 0 frames (between t=0.05 and t=0.20).
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0.05,
            trimEndSec: 0.2,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
      );
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/few-frames')).toEqual([]);
    } finally {
      await pipeline.dispose();
    }
  });

  it('aborts cleanly on cancellation during Phase 1 stitch and Phase 2 chunked PNG & JPEG encode without stray files', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'cancel-test' }));
    let cancelled = false;
    const decoder = new FakeScrollingDecoder({
      faults: {
        cancelOnStreamFrameIndex: {
          index: 2,
          onTrigger: () => {
            cancelled = true;
          },
        },
      },
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      pngStepRows: 16,
      yieldFn: async () => {},
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);

      // 1. Cancel during Phase 1 stitch -> cleans up partial strips.rgb.
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => cancelled,
        ),
        'CANCELLED',
      );
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/cancel-test')).toEqual([]);

      // 2. Run a clean stitch + encode so output-1.png is committed.
      cancelled = false;
      decoder.faults.cancelOnStreamFrameIndex = undefined;
      const clean = await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 0,
          trimEndSec: decoder.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
        },
        () => false,
      );
      expect(clean.encode.opfsFilename).toBe('output-1.png');

      // 3. Cancel mid-way through chunked PNG re-encode -> output-2.png deleted, output-1.png & strips.rgb preserved!
      let pngCancel = false;
      let pngChunks = 0;
      await expectPipelineError(
        pipeline.encode(
          { exportFormat: 'png', jpegQuality: 85, scalePreset: 'full' },
          () => pngCancel,
          (prog) => {
            if (prog.stage === 'encode') {
              pngChunks += 1;
              if (pngChunks === 2) {
                pngCancel = true;
              }
            }
          },
        ),
        'CANCELLED',
      );
      expect(pngChunks).toBe(2);
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/cancel-test')).toEqual(['output-1.png', 'strips.rgb']);
    } finally {
      await pipeline.dispose();
    }
  });

  it('discards JPEG output when cancellation arrives during the post-encode macrotask yield', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'jpeg-yield-cancel' }));
    const decoder = new FakeScrollingDecoder();
    let cancelFlag = false;
    let triggerCancelOnNextYield = false;

    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {
        if (triggerCancelOnNextYield) {
          cancelFlag = true;
        }
      },
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);
      const initial = await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 0,
          trimEndSec: decoder.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
        },
        () => false,
      );
      expect(initial.encode.opfsFilename).toBe('output-1.png');

      // Flip cancel inside the post-JPEG macrotask yield (simulating a queued worker cancel message).
      triggerCancelOnNextYield = true;
      await expectPipelineError(
        pipeline.encode(
          { exportFormat: 'jpeg', jpegQuality: 85, scalePreset: 'full' },
          () => cancelFlag,
        ),
        'CANCELLED',
      );
      expect(cancelFlag).toBe(true);
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/jpeg-yield-cancel')).toEqual(['output-1.png', 'strips.rgb']);
      expect(opfs.getActiveOutput()).toEqual({ generation: 1, filename: 'output-1.png' });
    } finally {
      await pipeline.dispose();
    }
  });

  it('purges prior strips.rgb and output-* files cleanly on post-stitch re-stitch with new crop/trim', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'restitch-1' }));
    const decoder = new FakeScrollingDecoder();
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);

      // First stitch: full duration (scroll 0..200 -> height 240 + 200 = 440).
      const first = await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 0,
          trimEndSec: decoder.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
        },
        () => false,
      );
      expect(first.stitch.stitchedHeight).toBe(440);
      expect(first.encode.opfsFilename).toBe('output-1.png');
      expect(sys.listDir('jobs/restitch-1')).toEqual(['output-1.png', 'strips.rgb']);

      // Post-stitch re-stitch with tighter trim [0.0..0.75] (scroll 0..120 -> height 240 + 120 = 360) and JPEG export.
      const second = await pipeline.stitch(
        {
          cropTop: 40,
          cropBottom: 208,
          trimStartSec: 0.0,
          trimEndSec: 0.75,
          exportFormat: 'jpeg',
          jpegQuality: 88,
          scalePreset: 'full',
        },
        () => false,
      );
      expect(second.stitch.stitchedHeight).toBe(360);
      expect(second.encode.opfsFilename).toBe('output-2.jpg');
      expect(sys.listDir('jobs/restitch-1')).toEqual(['output-2.jpg', 'strips.rgb']);
      expect(sys.readFileBytes('jobs/restitch-1/output-1.png')).toBeNull();
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
    } finally {
      await pipeline.dispose();
    }
  });

  it('rejects invalid crop/trim/quality parameters and recovers cleanly from QuotaExceededError during encode', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'validate-1' }));
    const decoder = new FakeScrollingDecoder();
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);

      // Crop band < MIN_ACTIVE_BAND_PX (64)
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 100,
            cropBottom: 163,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'INVALID_CROP_BAND',
      );

      // Trim range end <= start
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0.5,
            trimEndSec: 0.5,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'INVALID_TRIM_RANGE',
      );

      // Invalid JPEG quality
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'jpeg',
            jpegQuality: 0,
            scalePreset: 'full',
          },
          () => false,
        ),
        'INVALID_JPEG_QUALITY',
      );

      // Clean stitch + output-1.png
      await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 0,
          trimEndSec: decoder.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
        },
        () => false,
      );
      expect(sys.listDir('jobs/validate-1')).toEqual(['output-1.png', 'strips.rgb']);

      // Inject QuotaExceededError on output-2.jpg -> fails closed with STORAGE_QUOTA_EXCEEDED,
      // removes output-2.jpg, keeps output-1.png and strips.rgb intact!
      sys.faults.failWriteByFilename = new Map([
        ['output-2.jpg', new DOMException('OPFS quota exceeded', 'QuotaExceededError')],
      ]);
      await expectPipelineError(
        pipeline.encode(
          { exportFormat: 'jpeg', jpegQuality: 85, scalePreset: 'full' },
          () => false,
        ),
        'STORAGE_QUOTA_EXCEEDED',
      );
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      expect(sys.listDir('jobs/validate-1')).toEqual(['output-1.png', 'strips.rgb']);
    } finally {
      await pipeline.dispose();
    }
  });

  it('propagates OUTPUT_LIMIT_EXCEEDED and STORAGE_QUOTA_EXCEEDED intact during Stage 1 stitch and wrapDecodeError', async () => {
    // Direct wrapDecodeError contract verification.
    const wasmLimitErr = Object.assign(new Error('height limit reached'), {
      code: 'OUTPUT_LIMIT_EXCEEDED',
    });
    expect(wrapDecodeError(wasmLimitErr, 'stitch').code).toBe('OUTPUT_LIMIT_EXCEEDED');
    expect(
      wrapDecodeError(new DOMException('quota full', 'QuotaExceededError'), 'stitch').code,
    ).toBe('STORAGE_QUOTA_EXCEEDED');
    expect(
      wrapDecodeError(new DOMException('no opfs', 'SecurityError'), 'stitch').code,
    ).toBe('STORAGE_UNAVAILABLE');
    const unsupportedFormatErr = Object.assign(new Error('bad container'), {
      name: 'UnsupportedInputFormatError',
    });
    expect(wrapDecodeError(unsupportedFormatErr, 'probe').code).toBe('UNSUPPORTED_MEDIA');
    expect(wrapDecodeError(new Error('corrupt bitstream'), 'stitch').code).toBe('DECODE_ERROR');

    // Stage 1 OUTPUT_LIMIT_EXCEEDED (maxStitchedHeightPx=300 < 440 output height).
    const limitSys = new FakeOpfsSystem();
    const limitOpfs = await OpfsJobManager.create(
      limitSys.createEnvironment({ jobId: 'stage1-limit' }),
    );
    const limitDecoder = new FakeScrollingDecoder();
    const limitPipeline = new StitchPipeline({
      opfs: limitOpfs,
      openDecoder: async () => limitDecoder,
      wasm: createRealWasmBackend(wasmModule),
      maxStitchedHeightPx: 300,
    });
    try {
      await limitPipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);
      await expectPipelineError(
        limitPipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: limitDecoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'OUTPUT_LIMIT_EXCEEDED',
      );
      expect(limitSys.hasAnyOpenSyncHandles()).toBe(false);
      expect(limitSys.listDir('jobs/stage1-limit')).toEqual([]);
    } finally {
      await limitPipeline.dispose();
    }

    // Stage 1 STORAGE_QUOTA_EXCEEDED on strips.rgb write.
    const quotaSys = new FakeOpfsSystem({
      failWriteByFilename: new Map([
        ['strips.rgb', new DOMException('OPFS quota exceeded', 'QuotaExceededError')],
      ]),
    });
    const quotaOpfs = await OpfsJobManager.create(
      quotaSys.createEnvironment({ jobId: 'stage1-quota' }),
    );
    const quotaDecoder = new FakeScrollingDecoder();
    const quotaPipeline = new StitchPipeline({
      opfs: quotaOpfs,
      openDecoder: async () => quotaDecoder,
      wasm: createRealWasmBackend(wasmModule),
    });
    try {
      await quotaPipeline.probe(new File([new Uint8Array([1])], 'v.mp4'), () => false);
      await expectPipelineError(
        quotaPipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: quotaDecoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
          },
          () => false,
        ),
        'STORAGE_QUOTA_EXCEEDED',
      );
      expect(quotaSys.hasAnyOpenSyncHandles()).toBe(false);
      expect(quotaSys.listDir('jobs/stage1-quota')).toEqual([]);
    } finally {
      await quotaPipeline.dispose();
    }
  });

  it('clears retainedFile and disposes decoder on probe() failures, validates trim range boundaries, and rejects unfinalized encode/tile calls', async () => {
    // validateAndClampTrimRange exact boundaries.
    expect(() => validateAndClampTrimRange(-0.001, 1.0, 2.0)).toThrow(PipelineError);
    expect(validateAndClampTrimRange(0, 2.0009, 2.0)).toEqual({ startSec: 0, endSec: 2.0 });
    expect(() => validateAndClampTrimRange(0, 2.002, 2.0)).toThrow(PipelineError);

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'probe-fail' }));

    let activeDecoder: FakeScrollingDecoder | null = null;
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => activeDecoder!,
      wasm: createRealWasmBackend(wasmModule),
    });

    try {
      // encode() and renderPreviewTile() before stitch finalized fail fast with CORRUPT_STRIP_STORE.
      await expectPipelineError(
        pipeline.encode(
          { exportFormat: 'png', jpegQuality: 85, scalePreset: 'full' },
          () => false,
        ),
        'CORRUPT_STRIP_STORE',
      );
      await expectPipelineError(
        pipeline.renderPreviewTile(0, 0, 100, 60),
        'CORRUPT_STRIP_STORE',
      );

      // 1. < 2 probe samples -> UNSUPPORTED_MEDIA, retainedFile cleared, decoder disposed.
      const fewSamplesDecoder = new FakeScrollingDecoder({
        faults: { overrideProbeSampleCount: 1 },
      });
      activeDecoder = fewSamplesDecoder;
      await expectPipelineError(
        pipeline.probe(new File([new Uint8Array([1])], 'short.mp4'), () => false),
        'UNSUPPORTED_MEDIA',
      );
      expect(pipeline.hasRetainedMedia()).toBe(false);
      expect(fewSamplesDecoder.disposed).toBe(true);

      // 2. Mid-probe cancel -> CANCELLED, retainedFile cleared, decoder disposed.
      let probeCancelled = false;
      const cancelProbeDecoder = new FakeScrollingDecoder({
        faults: {
          cancelOnProbeSampleIndex: {
            index: 2,
            onTrigger: () => {
              probeCancelled = true;
            },
          },
        },
      });
      activeDecoder = cancelProbeDecoder;
      await expectPipelineError(
        pipeline.probe(new File([new Uint8Array([1])], 'mid-cancel.mp4'), () => probeCancelled),
        'CANCELLED',
      );
      expect(pipeline.hasRetainedMedia()).toBe(false);
      expect(cancelProbeDecoder.disposed).toBe(true);

      // 3. Oversized dimensions (> 16M px) -> FRAME_DIMENSIONS_UNSUPPORTED, retainedFile cleared, decoder disposed.
      const hugeDecoder = new FakeScrollingDecoder({
        faults: { overrideDims: { width: 4001, height: 4001 } },
      });
      activeDecoder = hugeDecoder;
      await expectPipelineError(
        pipeline.probe(new File([new Uint8Array([1])], 'huge.mp4'), () => false),
        'FRAME_DIMENSIONS_UNSUPPORTED',
      );
      expect(pipeline.hasRetainedMedia()).toBe(false);
      expect(hugeDecoder.disposed).toBe(true);
    } finally {
      await pipeline.dispose();
    }
  });
});
