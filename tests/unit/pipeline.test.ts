import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';

import {
  OPFS_BG_MEDIAN_FILENAME,
  OPFS_BG_PROBE_FILENAME,
  PipelineError,
  type BackgroundMode,
  type ProgressEvent,
  type StitchCompleteEvent,
} from '../../web/src/protocol.ts';
import { OpfsJobManager } from '../../web/src/worker/opfs.ts';
import {
  MAX_COLLAPSING_REPROBE_SAMPLES,
  MAX_PROBE_SAMPLES,
  MAX_REPROBE_SAMPLES,
  StitchPipeline,
  buildProbeTimestamps,
  buildTrimRangeProbeTimestamps,
  createRealWasmBackend,
  validateAndClampTrimRange,
  wrapDecodeError,
  type CropBandSelection,
  type DecodedFrameChunk,
  type MediaDecoder,
  type PreviewFrame,
  type StreamFramesResult,
  type WasmBackend,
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
  readonly dimFactor?: number;
  readonly bottomSheet?: boolean;
  readonly topOverlay?: boolean;
  readonly bottomChromeRgb?: readonly [number, number, number];
}

interface FakeDecoderFaults {
  throwOnAnyCall?: Error | undefined;
  throwOnStreamFrameIndex?: { readonly index: number; readonly error: Error } | undefined;
  overrideStreamFrames?: readonly FakeFrameSpec[] | undefined;
  cancelOnStreamFrameIndex?: { readonly index: number; readonly onTrigger: () => void } | undefined;
  cancelOnSampleActiveBandsIndex?:
    | { readonly index: number; readonly onTrigger: () => void }
    | undefined;
  overrideProbeSampleCount?: number | undefined;
  cancelOnProbeSampleIndex?: { readonly index: number; readonly onTrigger: () => void } | undefined;
  overrideDims?: { readonly width: number; readonly height: number } | undefined;
  overrideStreamTimingsMs?: { readonly decodeDrawMs: number; readonly getImageDataMs: number } | undefined;
  throwOnSampleBottomChromeAt?: Error | undefined;
  returnNullOnSampleBottomChromeAt?: boolean | undefined;
  onSampleBottomChromeAt?: (() => Promise<void> | void) | undefined;
}

class FakeScrollingDecoder implements MediaDecoder {
  readonly width: number;
  readonly height: number;
  readonly topChromeH: number;
  readonly bottomChromeH: number;
  readonly activeBandH: number;
  readonly durationSec: number;
  readonly firstTimestampSec: number;

  private readonly page: Uint8Array;
  private readonly topChrome: Uint8Array;
  private readonly bottomChrome: Uint8Array;
  private readonly frames: readonly FakeFrameSpec[];
  private readonly renderBandOverride:
    | ((scrollY: number, spec: FakeFrameSpec) => Uint8Array)
    | undefined;
  readonly faults: FakeDecoderFaults;

  probeCallCount = 0;
  lastProbeTimestamps: number[] = [];
  sampleActiveBandsCallCount = 0;
  lastBgCandidateTimestamps: number[] = [];
  sampleAtCallCount = 0;
  sampleAtTimestamps: number[] = [];
  sampleBottomChromeAtCallCount = 0;
  sampleBottomChromeAtArgs: Array<{ readonly timestampSec: number; readonly cropBottom: number }> = [];
  streamFramesCallCount = 0;
  disposed = false;

  constructor(options?: {
    width?: number;
    topChromeH?: number;
    activeBandH?: number;
    bottomChromeH?: number;
    frames?: readonly FakeFrameSpec[];
    firstTimestampSec?: number;
    durationSec?: number;
    renderBandOverride?: (scrollY: number, spec: FakeFrameSpec) => Uint8Array;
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
    this.firstTimestampSec = options?.firstTimestampSec ?? 0;
    this.durationSec =
      options?.durationSec ??
      (this.frames.length > 0 ? this.frames[this.frames.length - 1]!.timestampSec + 0.25 : 0);
    this.renderBandOverride = options?.renderBandOverride;
    this.page =
      options?.faults?.overrideDims || options?.renderBandOverride
        ? new Uint8Array(0)
        : makeTexturedPageRgba(this.width, 1200);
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

  private renderFullFrame(spec: FakeFrameSpec): Uint8Array {
    const band = this.renderBandOverride
      ? this.renderBandOverride(spec.scrollY, spec)
      : sliceBandRgba(this.page, this.width, spec.scrollY, this.activeBandH);
    const bottom =
      spec.bottomChromeRgb !== undefined
        ? makeSolidChromeRgba(
            this.width,
            this.bottomChromeH,
            spec.bottomChromeRgb[0],
            spec.bottomChromeRgb[1],
            spec.bottomChromeRgb[2],
          )
        : this.bottomChrome;
    const out = composeFullFrameRgba(this.topChrome, band, bottom);
    if (spec.dimFactor !== undefined) {
      for (let p = 0; p < out.length; p += 4) {
        out[p] = Math.floor(out[p]! * spec.dimFactor);
        out[p + 1] = Math.floor(out[p + 1]! * spec.dimFactor);
        out[p + 2] = Math.floor(out[p + 2]! * spec.dimFactor);
      }
    }
    if (spec.topOverlay) {
      const topEnd = Math.floor(this.height * 0.35) * this.width * 4;
      for (let p = 0; p < topEnd; p += 4) {
        out[p] = 18;
        out[p + 1] = 18;
        out[p + 2] = 22;
      }
    }
    if (spec.bottomSheet) {
      const sheetStart = Math.floor(this.height * 0.72) * this.width * 4;
      for (let p = sheetStart; p < out.length; p += 4) {
        out[p] = 24;
        out[p + 1] = 24;
        out[p + 2] = 28;
      }
    }
    return out;
  }

  private renderCropSlice(spec: FakeFrameSpec, crop: CropBandSelection): Uint8Array {
    const full = this.renderFullFrame(spec);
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
    this.lastProbeTimestamps = [...timestampsSec];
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
      onSample(this.renderFullFrame(spec), count, ts);
      count += 1;
    }
    return count;
  }

  async sampleActiveBandsAt(
    timestampsSec: readonly number[],
    cropBand: CropBandSelection,
    onBand: (rgba: Uint8Array, index: number, timestampSec: number) => boolean | void,
    isCancelled: () => boolean,
  ): Promise<number> {
    this.assertNotPoisoned();
    this.sampleActiveBandsCallCount += 1;
    this.lastBgCandidateTimestamps = [...timestampsSec];
    let count = 0;
    for (let i = 0; i < timestampsSec.length; i++) {
      if (this.faults.cancelOnSampleActiveBandsIndex?.index === i) {
        this.faults.cancelOnSampleActiveBandsIndex.onTrigger();
      }
      if (isCancelled()) {
        throw new PipelineError('CANCELLED', 'stitch', 'Background sampling cancelled');
      }
      const ts = timestampsSec[i]!;
      const spec = this.nearestFrameAt(ts);
      const decision = onBand(this.renderCropSlice(spec, cropBand), count, ts);
      count += 1;
      if (decision === false) {
        break;
      }
    }
    return count;
  }

  async sampleAt(timestampSec: number): Promise<PreviewFrame> {
    this.assertNotPoisoned();
    this.sampleAtCallCount += 1;
    this.sampleAtTimestamps.push(timestampSec);
    const spec = this.nearestFrameAt(timestampSec);
    return {
      rgba: this.renderFullFrame(spec),
      width: this.width,
      height: this.height,
      timestampSec: spec.timestampSec,
    };
  }

  async sampleBottomChromeAt(
    timestampSec: number,
    cropBottom: number,
  ): Promise<Uint8Array | null> {
    this.assertNotPoisoned();
    this.sampleBottomChromeAtCallCount += 1;
    this.sampleBottomChromeAtArgs.push({ timestampSec, cropBottom });
    if (this.faults.onSampleBottomChromeAt) {
      await this.faults.onSampleBottomChromeAt();
    }
    if (this.faults.throwOnSampleBottomChromeAt) {
      throw this.faults.throwOnSampleBottomChromeAt;
    }
    if (this.faults.returnNullOnSampleBottomChromeAt) {
      return null;
    }
    const sourceFrames = this.faults.overrideStreamFrames ?? this.frames;
    let best = sourceFrames[0]!;
    for (const f of sourceFrames) {
      if (f.timestampSec <= timestampSec + 1e-6) {
        best = f;
      } else {
        break;
      }
    }
    const full = this.renderFullFrame(best);
    const stride = this.width * 4;
    return full.slice(cropBottom * stride, this.height * stride);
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
    let lastSpec: FakeFrameSpec = selected[0] ?? this.frames[0]!;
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
      lastSpec = spec;
      const isInitial = i === 0;
      const rgba = isInitial
        ? this.renderFullFrame(spec)
        : this.renderCropSlice(spec, cropBand);

      await onFrame({
        frameIndex: i,
        timestampSec: spec.timestampSec,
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
      const fullLast = this.renderFullFrame(lastSpec);
      const stride = this.width * 4;
      bottomChromeRgba = fullLast.slice(cropBand.bottom * stride, this.height * stride);
    }

    return {
      frameCount,
      bottomChromeRgba,
      decodeDrawMs: this.faults.overrideStreamTimingsMs?.decodeDrawMs ?? frameCount * 2.5,
      getImageDataMs: this.faults.overrideStreamTimingsMs?.getImageDataMs ?? frameCount * 1.25,
    };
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
          backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
          backgroundMode: 'crossfade',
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
          backgroundMode: 'crossfade',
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
          backgroundMode: 'crossfade',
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
          backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
          backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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
            backgroundMode: 'crossfade',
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

  it('generates sorted, deduplicated, dense start/end probe timestamps strictly within [firstTimestampSec, durationSec) and <= 24 samples', () => {
    // Rejects invalid / zero / negative spans.
    expect(() => buildProbeTimestamps(0, 0)).toThrow(PipelineError);
    expect(() => buildProbeTimestamps(2.0, 1.0)).toThrow(PipelineError);
    expect(() => buildProbeTimestamps(Number.NaN, 10)).toThrow(PipelineError);
    expect(() => buildProbeTimestamps(0, Number.POSITIVE_INFINITY)).toThrow(PipelineError);

    const cases: Array<{ label: string; first: number; duration: number; minGapCheck: boolean }> = [
      { label: 'ultra-short 0.015s', first: 0, duration: 0.015, minGapCheck: false },
      { label: 'short 0.5s', first: 0, duration: 0.5, minGapCheck: true },
      { label: 'short 1.5s', first: 0, duration: 1.5, minGapCheck: true },
      { label: 'normal 10.9s iPhone', first: 0, duration: 10.9, minGapCheck: true },
      { label: 'non-zero start 0.35..11.25s', first: 0.35, duration: 11.25, minGapCheck: true },
      { label: 'long 60s video', first: 0, duration: 60.0, minGapCheck: true },
    ];

    for (const tc of cases) {
      const ts = buildProbeTimestamps(tc.first, tc.duration);
      expect(ts.length, tc.label).toBeGreaterThanOrEqual(2);
      expect(ts.length, tc.label).toBeLessThanOrEqual(MAX_PROBE_SAMPLES);
      expect(ts[0], tc.label).toBe(tc.first);

      for (let i = 0; i < ts.length; i++) {
        expect(Number.isFinite(ts[i]!), tc.label).toBe(true);
        expect(ts[i]!, tc.label).toBeGreaterThanOrEqual(tc.first);
        expect(ts[i]!, tc.label).toBeLessThan(tc.duration);
        if (i > 0) {
          expect(ts[i]!, tc.label).toBeGreaterThan(ts[i - 1]!);
          if (tc.minGapCheck) {
            expect(ts[i]! - ts[i - 1]!, tc.label).toBeGreaterThanOrEqual(0.08 - 1e-6);
          }
        }
      }
    }

    // Verify 10.9s and 60s videos produce exact 24 samples with denser leading (6) and trailing (8) coverage.
    const ts109 = buildProbeTimestamps(0, 10.9);
    expect(ts109).toHaveLength(24);
    expect(ts109.filter((t) => t <= 2.0 + 1e-6)).toHaveLength(6);
    expect(ts109.filter((t) => t >= 10.88 - 2.5 - 1e-6)).toHaveLength(8);

    const ts60 = buildProbeTimestamps(0, 60.0);
    expect(ts60).toHaveLength(24);
    expect(ts60.filter((t) => t <= 2.0 + 1e-6)).toHaveLength(6);
    expect(ts60.filter((t) => t >= 59.98 - 2.5 - 1e-6)).toHaveLength(8);
  });

  it('runs v2 probe() with leading/trailing dimmed scenes, detects static photo bg, and samples preview at autoTrimStartSec', async () => {
    const width = 180;
    const topChromeH = 28;
    const activeBandH = 220;
    const bottomChromeH = 24;

    const wallpaper = new Uint8Array(width * activeBandH * 4);
    for (let y = 0; y < activeBandH; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const grad = Math.floor((y * 130) / activeBandH);
        const wave = ((x * 11 + y * 5) % 48) - 24;
        wallpaper[idx] = Math.max(20, Math.min(220, 65 + grad + wave));
        wallpaper[idx + 1] = Math.max(20, Math.min(220, 80 + grad - Math.floor(wave / 2)));
        wallpaper[idx + 2] = Math.max(20, Math.min(220, 105 + grad + Math.floor(wave / 3)));
        wallpaper[idx + 3] = 255;
      }
    }

    const renderPhotoBand = (scrollY: number): Uint8Array => {
      const band = new Uint8Array(wallpaper);
      const cardPitch = 110;
      const cardH = 38;
      for (let y = 0; y < activeBandH; y++) {
        const docY = scrollY + y;
        const cardId = Math.floor(docY / cardPitch);
        const localY = docY % cardPitch;
        if (localY >= cardH) continue;
        const cardW = Math.floor((width * (40 + ((cardId * 31) % 22))) / 100);
        const x0 = 20 + ((cardId * 23) % Math.max(1, width - cardW - 40));
        for (let x = x0; x < Math.min(width - 10, x0 + cardW); x++) {
          const idx = (y * width + x) * 4;
          const isText =
            localY >= 10 && localY <= 28 && (((Math.floor(x / 4) * 13) ^ (cardId * 41)) & 3) < 2;
          if (isText) {
            band[idx] = 16;
            band[idx + 1] = 20;
            band[idx + 2] = 26;
          } else {
            band[idx] = 248;
            band[idx + 1] = 248;
            band[idx + 2] = 252;
          }
          band[idx + 3] = 255;
        }
      }
      return band;
    };

    // 10.0s video: leading [0..0.9s) dimmed Control Center, clean scrolling [1.0..8.6s],
    // trailing [8.8..10.0s] dimmed "Stop Recording" sheet.
    const frames: FakeFrameSpec[] = [];
    for (let i = 0; i <= 25; i++) {
      const t = Number((i * 0.4).toFixed(2));
      const isLeading = t < 1.0;
      const isTrailing = t >= 8.8;
      frames.push({
        timestampSec: t,
        scrollY: Math.max(0, i - 2) * 35,
        ...(isLeading ? { dimFactor: 0.35, topOverlay: true } : {}),
        ...(isTrailing ? { dimFactor: 0.35, bottomSheet: true } : {}),
      });
    }

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'v2-probe-trim' }));
    const decoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      durationSec: 10.0,
      renderBandOverride: renderPhotoBand,
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      const probeRes = await pipeline.probe(new File([new Uint8Array([1])], 'iphone.mov'), () => false);

      expect(probeRes.autoTrimStartSec).toBeGreaterThan(0.5);
      expect(probeRes.autoTrimEndSec).toBeLessThan(9.0);
      expect(probeRes.trimStartReason).not.toBe('none');
      expect(probeRes.trimEndReason).toBe('globalDimming');
      expect(probeRes.autoCropTop).toBe(topChromeH);
      expect(probeRes.autoCropBottom).toBe(topChromeH + activeBandH);
      expect(probeRes.chromeTopStopReason?.y).toBe(topChromeH);
      expect(probeRes.chromeBottomStopReason?.y).toBe(topChromeH + activeBandH - 1);
      expect(probeRes.probePairs.some((p) => p.isSceneCut)).toBe(true);
      expect(probeRes.staticBackground.detected).toBe(true);
      expect(probeRes.staticBackground.bgSpatialStd).toBeGreaterThanOrEqual(6.0);

      // Initial CropEditor preview MUST be sampled at autoTrimStartSec (not 0)!
      expect(decoder.sampleAtTimestamps).toEqual([probeRes.autoTrimStartSec]);

      // ProbeResultEvent MUST NOT expose raw StaticBgLuma buffers.
      expect('bgLuma' in probeRes).toBe(false);
      expect('inlierMask' in probeRes).toBe(false);
      expect('bgLuma' in probeRes.staticBackground).toBe(false);
      expect('inlierMask' in probeRes.staticBackground).toBe(false);
    } finally {
      await pipeline.dispose();
    }
  });

  it('stitches Crossfade, Mirror, and Solid modes with OPFS bg cleanup, sub-timings, crop-aware staticBg, reencode isolation, and <3 moving frames fail-fast', async () => {
    const width = 160;
    const topChromeH = 24;
    const activeBandH = 220;
    const bottomChromeH = 20;

    const wallpaper = new Uint8Array(width * activeBandH * 4);
    for (let y = 0; y < activeBandH; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const grad = Math.floor((y * 130) / activeBandH);
        const wave = ((x * 11 + y * 5) % 48) - 24;
        wallpaper[idx] = Math.max(15, Math.min(215, 50 + grad + wave));
        wallpaper[idx + 1] = Math.max(15, Math.min(215, 65 + grad - Math.floor(wave / 2)));
        wallpaper[idx + 2] = Math.max(15, Math.min(215, 90 + grad + Math.floor(wave / 3)));
        wallpaper[idx + 3] = 255;
      }
    }

    const renderPhotoBand = (scrollY: number): Uint8Array => {
      const band = new Uint8Array(wallpaper);
      const cardPitch = 110;
      const cardH = 38;
      for (let y = 0; y < activeBandH; y++) {
        const docY = scrollY + y;
        const cardId = Math.floor(docY / cardPitch);
        const localY = docY % cardPitch;
        if (localY >= cardH) continue;
        const cardW = Math.floor((width * (40 + ((cardId * 31) % 22))) / 100);
        const x0 = 20 + ((cardId * 23) % Math.max(1, width - cardW - 40));
        for (let x = x0; x < Math.min(width - 10, x0 + cardW); x++) {
          const idx = (y * width + x) * 4;
          const isText =
            localY >= 10 && localY <= 28 && (((Math.floor(x / 4) * 13) ^ (cardId * 41)) & 3) < 2;
          if (isText) {
            band[idx] = 14;
            band[idx + 1] = 18;
            band[idx + 2] = 24;
          } else {
            band[idx] = 248;
            band[idx + 1] = 248;
            band[idx + 2] = 252;
          }
          band[idx + 3] = 255;
        }
      }
      return band;
    };

    const frames: FakeFrameSpec[] = [
      { timestampSec: 0.0, scrollY: 0 },
      { timestampSec: 0.25, scrollY: 0 },
      { timestampSec: 0.5, scrollY: 55 },
      { timestampSec: 0.75, scrollY: 110 },
      { timestampSec: 1.0, scrollY: 165 },
      { timestampSec: 1.25, scrollY: 220 },
      { timestampSec: 1.5, scrollY: 275 },
      { timestampSec: 1.75, scrollY: 330 },
    ];

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'bg-modes' }));
    const decoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      durationSec: 2.0,
      renderBandOverride: renderPhotoBand,
    });
    let fakeClock = 100;
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      nowMs: () => {
        fakeClock += 1;
        return fakeClock;
      },
      yieldFn: async () => {},
    });

    try {
      const probeRes = await pipeline.probe(new File([new Uint8Array([1])], 'bg.mov'), () => false);
      expect(probeRes.staticBackground.detected).toBe(true);

      // Invalid backgroundMode fails fast with INVALID_CONFIG.
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: probeRes.autoCropTop,
            cropBottom: probeRes.autoCropBottom,
            trimStartSec: 0,
            trimEndSec: 2.0,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'invalid' as unknown as BackgroundMode,
          },
          () => false,
        ),
        'INVALID_CONFIG',
      );

      for (const mode of ['crossfade', 'mirror', 'solid'] as const) {
        const res = await pipeline.stitch(
          {
            cropTop: topChromeH + 8, // manual crop edit tested against analyzeStaticBgCrop
            cropBottom: topChromeH + activeBandH - 8,
            trimStartSec: 0,
            trimEndSec: 2.0,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: mode,
          },
          () => false,
        );

        expect(res.stitch.backgroundMode).toBe(mode);
        expect(res.stitch.staticBackground.detected).toBe(true);
        expect(res.stitch.stitchedWidth).toBe(width);
        expect(res.stitch.stitchedHeight).toBe(topChromeH + activeBandH + bottomChromeH + 330);
        expect(res.stitch.stats.gapCount).toBe(0);

        // Sub-timings must all be finite and non-negative, with opfsWriteMs > 0 via TimedSyncAccessHandle!
        const bd = res.stitch.stitchBreakdown;
        expect(Number.isFinite(bd.decodeDrawMs) && bd.decodeDrawMs >= 0).toBe(true);
        expect(Number.isFinite(bd.getImageDataMs) && bd.getImageDataMs >= 0).toBe(true);
        expect(Number.isFinite(bd.wasmMatchMs) && bd.wasmMatchMs >= 0).toBe(true);
        expect(Number.isFinite(bd.opfsWriteMs) && bd.opfsWriteMs > 0).toBe(true);

        // Both probe_bg.rgb and bg_median.rgb MUST be deleted after Stage 1 (only strips.rgb + output-* remain)!
        expect(sys.hasAnyOpenSyncHandles()).toBe(false);
        expect(sys.readFileBytes(`jobs/bg-modes/${OPFS_BG_PROBE_FILENAME}`)).toBeNull();
        expect(sys.readFileBytes(`jobs/bg-modes/${OPFS_BG_MEDIAN_FILENAME}`)).toBeNull();
        expect(sys.listDir('jobs/bg-modes')).toEqual([res.encode.opfsFilename, 'strips.rgb']);
      }

      // After Solid mode stitch, poison decoder and prove reencode() STILL never touches the decoder!
      decoder.faults.throwOnAnyCall = new Error(
        'BUG: decoder was invoked during reencode after Solid stitch!',
      );
      const jpgOut = await pipeline.encode(
        { exportFormat: 'jpeg', jpegQuality: 88, scalePreset: 'half' },
        () => false,
      );
      expect(jpgOut.mimeType).toBe('image/jpeg');
      expect(sys.hasAnyOpenSyncHandles()).toBe(false);
      decoder.faults.throwOnAnyCall = undefined;

      // QuotaExceededError during probe_bg.rgb / bg_median.rgb write fails fast with zero stray OPFS files!
      for (const failFilename of [OPFS_BG_PROBE_FILENAME, OPFS_BG_MEDIAN_FILENAME]) {
        sys.faults.failWriteByFilename = new Map([
          [failFilename, new DOMException('OPFS quota full', 'QuotaExceededError')],
        ]);
        await expectPipelineError(
          pipeline.stitch(
            {
              cropTop: topChromeH,
              cropBottom: topChromeH + activeBandH,
              trimStartSec: 0,
              trimEndSec: 2.0,
              exportFormat: 'png',
              jpegQuality: 85,
              scalePreset: 'full',
              backgroundMode: 'mirror',
            },
            () => false,
          ),
          'STORAGE_QUOTA_EXCEEDED',
        );
        expect(sys.hasAnyOpenSyncHandles()).toBe(false);
        expect(sys.listDir('jobs/bg-modes')).toEqual([]);
      }
      sys.faults.failWriteByFilename = undefined;
    } finally {
      await pipeline.dispose();
    }

    // Separate video with only 2 distinct moving positions -> Mirror & Solid fail fast with
    // INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND and leave zero stray OPFS files!
    const fewSys = new FakeOpfsSystem();
    const fewOpfs = await OpfsJobManager.create(
      fewSys.createEnvironment({ jobId: 'bg-few-moving' }),
    );
    const fewDecoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames: [
        { timestampSec: 0.0, scrollY: 0 },
        { timestampSec: 0.5, scrollY: 0 },
        { timestampSec: 1.0, scrollY: 90 },
        { timestampSec: 1.5, scrollY: 90 },
      ],
      durationSec: 2.0,
      renderBandOverride: renderPhotoBand,
    });
    const fewPipeline = new StitchPipeline({
      opfs: fewOpfs,
      openDecoder: async () => fewDecoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      await fewPipeline.probe(new File([new Uint8Array([1])], 'few.mov'), () => false);
      for (const mode of ['mirror', 'solid'] as const) {
        await expectPipelineError(
          fewPipeline.stitch(
            {
              cropTop: topChromeH,
              cropBottom: topChromeH + activeBandH,
              trimStartSec: 0,
              trimEndSec: 2.0,
              exportFormat: 'png',
              jpegQuality: 85,
              scalePreset: 'full',
              backgroundMode: mode,
            },
            () => false,
          ),
          'INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND',
        );
        expect(fewSys.hasAnyOpenSyncHandles()).toBe(false);
        expect(fewSys.listDir('jobs/bg-few-moving')).toEqual([]);
      }
    } finally {
      await fewPipeline.dispose();
    }
  });

  it('cleans up probe_bg.rgb on mid-sampleActiveBandsAt cancellation and clamps bg candidate timestamps to firstTimestampSec', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'bg-cancel-offset' }));
    let cancelled = false;

    const decoder = new FakeScrollingDecoder({
      firstTimestampSec: 0.6,
      durationSec: 2.6,
      frames: [
        { timestampSec: 0.6, scrollY: 0 },
        { timestampSec: 1.0, scrollY: 40 },
        { timestampSec: 1.4, scrollY: 80 },
        { timestampSec: 1.8, scrollY: 120 },
        { timestampSec: 2.2, scrollY: 160 },
      ],
      faults: {
        cancelOnSampleActiveBandsIndex: {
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
      yieldFn: async () => {},
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'offset.mov'), () => false);

      // 1. Mid-sampleActiveBandsAt cancellation in Mirror & Solid deletes probe_bg.rgb with zero leaked handles.
      for (const mode of ['mirror', 'solid'] as const) {
        cancelled = false;
        await expectPipelineError(
          pipeline.stitch(
            {
              cropTop: 32,
              cropBottom: 216,
              trimStartSec: 0.0, // earlier than firstTimestampSec=0.6
              trimEndSec: 2.6,
              exportFormat: 'png',
              jpegQuality: 85,
              scalePreset: 'full',
              backgroundMode: mode,
            },
            () => cancelled,
          ),
          'CANCELLED',
        );
        expect(sys.hasAnyOpenSyncHandles()).toBe(false);
        expect(sys.listDir('jobs/bg-cancel-offset')).toEqual([]);
        expect(decoder.lastBgCandidateTimestamps.length).toBeGreaterThan(0);
        for (const ts of decoder.lastBgCandidateTimestamps) {
          expect(ts).toBeGreaterThanOrEqual(0.6);
          expect(ts).toBeLessThan(2.6);
        }
      }
    } finally {
      await pipeline.dispose();
    }
  });

  it('invalidates cached StaticBgLuma when probing a second non-static video or when a subsequent probe fails', async () => {
    const width = 160;
    const topChromeH = 24;
    const activeBandH = 220;
    const bottomChromeH = 20;

    const wallpaper = new Uint8Array(width * activeBandH * 4);
    for (let y = 0; y < activeBandH; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const grad = Math.floor((y * 130) / activeBandH);
        const wave = ((x * 11 + y * 5) % 48) - 24;
        wallpaper[idx] = Math.max(15, Math.min(215, 50 + grad + wave));
        wallpaper[idx + 1] = Math.max(15, Math.min(215, 65 + grad - Math.floor(wave / 2)));
        wallpaper[idx + 2] = Math.max(15, Math.min(215, 90 + grad + Math.floor(wave / 3)));
        wallpaper[idx + 3] = 255;
      }
    }

    const renderPhotoBand = (scrollY: number): Uint8Array => {
      const band = new Uint8Array(wallpaper);
      for (let y = 0; y < activeBandH; y++) {
        const docY = scrollY + y;
        if (docY % 110 >= 36) continue;
        for (let x = 24; x < width - 24; x++) {
          const idx = (y * width + x) * 4;
          band[idx] = 248;
          band[idx + 1] = 248;
          band[idx + 2] = 252;
          band[idx + 3] = 255;
        }
      }
      return band;
    };

    const frames: FakeFrameSpec[] = [
      { timestampSec: 0.0, scrollY: 0 },
      { timestampSec: 0.25, scrollY: 45 },
      { timestampSec: 0.5, scrollY: 90 },
      { timestampSec: 0.75, scrollY: 135 },
      { timestampSec: 1.0, scrollY: 180 },
      { timestampSec: 1.25, scrollY: 225 },
    ];

    const staticPhotoDecoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      durationSec: 1.5,
      renderBandOverride: renderPhotoBand,
    });
    const normalScrollingDecoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      durationSec: 1.5,
    });
    const failingProbeDecoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      durationSec: 1.5,
      faults: { overrideProbeSampleCount: 1 },
    });

    let activeDecoder: FakeScrollingDecoder = staticPhotoDecoder;
    let analyzeCropCalls = 0;
    const realWasm = createRealWasmBackend(wasmModule);
    const spyWasm: WasmBackend = {
      ...realWasm,
      analyzeStaticBgCrop: (...args) => {
        analyzeCropCalls += 1;
        return realWasm.analyzeStaticBgCrop(...args);
      },
    };

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'bg-cache-inval' }));
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => activeDecoder,
      wasm: spyWasm,
      yieldFn: async () => {},
    });

    try {
      // 1. Probe static photo bg video -> detected === true.
      const p1 = await pipeline.probe(new File([new Uint8Array([1])], 'photo.mov'), () => false);
      expect(p1.staticBackground.detected).toBe(true);
      const s1 = await pipeline.stitch(
        {
          cropTop: topChromeH,
          cropBottom: topChromeH + activeBandH,
          trimStartSec: 0,
          trimEndSec: 1.5,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
          backgroundMode: 'crossfade',
        },
        () => false,
      );
      expect(s1.stitch.staticBackground.detected).toBe(true);
      expect(analyzeCropCalls).toBe(1);

      // 2. Probe a second normal scrolling video of identical dimensions -> cache replaced, detected === false!
      activeDecoder = normalScrollingDecoder;
      const p2 = await pipeline.probe(new File([new Uint8Array([2])], 'normal.mov'), () => false);
      expect(p2.staticBackground.detected).toBe(false);
      const s2 = await pipeline.stitch(
        {
          cropTop: topChromeH,
          cropBottom: topChromeH + activeBandH,
          trimStartSec: 0,
          trimEndSec: 1.5,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
          backgroundMode: 'crossfade',
        },
        () => false,
      );
      expect(s2.stitch.staticBackground.detected).toBe(false);
      expect(analyzeCropCalls).toBe(2);

      // 3. Re-probe static photo bg video, then run a failing probe -> cachedStaticBg & retainedFile cleared!
      activeDecoder = staticPhotoDecoder;
      const p3 = await pipeline.probe(new File([new Uint8Array([3])], 'photo2.mov'), () => false);
      expect(p3.staticBackground.detected).toBe(true);

      activeDecoder = failingProbeDecoder;
      await expectPipelineError(
        pipeline.probe(new File([new Uint8Array([4])], 'broken.mov'), () => false),
        'UNSUPPORTED_MEDIA',
      );
      expect(pipeline.hasRetainedMedia()).toBe(false);
      await expectPipelineError(
        pipeline.stitch(
          {
            cropTop: topChromeH,
            cropBottom: topChromeH + activeBandH,
            trimStartSec: 0,
            trimEndSec: 1.5,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        ),
        'UNSUPPORTED_MEDIA',
      );
    } finally {
      await pipeline.dispose();
    }
  });

  it('computes exact deterministic stitchBreakdown sub-timings via TimedSyncAccessHandle', async () => {
    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'exact-timings' }));

    let clockMs = 0;
    const decoder = new FakeScrollingDecoder({
      frames: [
        { timestampSec: 0.0, scrollY: 0 },
        { timestampSec: 0.25, scrollY: 40 },
        { timestampSec: 0.5, scrollY: 80 },
      ],
      faults: {
        overrideStreamTimingsMs: {
          decodeDrawMs: 42.5,
          getImageDataMs: 17.25,
        },
      },
    });

    // Wrap real backend's probe/encode while using a deterministic timed stitch session to verify
    // exact wasmMatchMs = max(0, totalWasmMs - opfsWriteMs) arithmetic.
    const realWasm = createRealWasmBackend(wasmModule);
    const timedWasm: WasmBackend = {
      ...realWasm,
      createStitchSession: (stripHandle) => {
        // createStitchSession: 5ms compute + 1 OPFS write (4ms)
        clockMs += 5;
        stripHandle.write(new Uint8Array([1, 2, 3, 4]), { at: 0 });
        return {
          pushInitialFrameRgba: () => {
            clockMs += 10; // 10ms pure WASM compute
            stripHandle.write(new Uint8Array([5, 6]), { at: 4 });
          },
          pushActiveBandRgba: () => {
            clockMs += 15; // 15ms pure WASM compute per frame (2 frames -> 30ms)
            stripHandle.write(new Uint8Array([7, 8]), { at: 6 });
            return 'Committed';
          },
          currentOutputHeight: () => 320,
          peakFrameIndex: () => 2,
          endedAtPeak: () => true,
          finalizeRgba: () => {
            clockMs += 8; // 8ms pure WASM compute
            stripHandle.flush();
            return {
              stitchedWidth: 120,
              stitchedHeight: 320,
              seams: [],
              trace: [],
              stats: {
                framesProcessed: 3,
                framesSkipped: 0,
                confidentMatches: 2,
                gapCount: 0,
                upwardCorrections: 0,
                outputWidth: 120,
                outputHeight: 320,
                stripBytesWritten: 8,
                meanConfidence: 0.99,
              },
            };
          },
          free: () => {},
        };
      },
      createPngEncodeJob: () => ({
        step: () => ({ rowsWritten: 320, totalRows: 320, done: true }),
        finish: () => ({ width: 120, height: 320, bytesWritten: 64 }),
        abort: () => {},
        free: () => {},
      }),
    };

    // Advance fake clock by exactly 4ms on every underlying SyncAccessHandle write/flush!
    const origOpenStrip = opfs.openStripHandle.bind(opfs);
    opfs.openStripHandle = async (opts) => {
      const h = await origOpenStrip(opts);
      const rawWrite = h.write.bind(h);
      const rawFlush = h.flush.bind(h);
      h.write = (buf, o) => {
        clockMs += 4;
        return rawWrite(buf, o);
      };
      h.flush = () => {
        clockMs += 2;
        return rawFlush();
      };
      return h;
    };

    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: timedWasm,
      nowMs: () => clockMs,
      yieldFn: async () => {},
    });

    try {
      await pipeline.probe(new File([new Uint8Array([1])], 'timed.mov'), () => false);
      const run = await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 0,
          trimEndSec: decoder.durationSec,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
          backgroundMode: 'crossfade',
        },
        () => false,
      );

      // Exact expected accounting:
      // - 4 writes × 4ms = 16ms + 1 flush × 2ms = 2ms => opfsWriteMs === 18
      // - Pure WASM compute: 5 (init) + 10 (frame0) + 2*15 (frame1..2) + 8 (finalize) = 53ms
      // - totalWasmMs = 53 + 18 = 71ms => wasmMatchMs = 71 - 18 = 53ms!
      expect(run.stitch.stitchBreakdown).toEqual({
        decodeDrawMs: 42.5,
        getImageDataMs: 17.25,
        opfsWriteMs: 18,
        wasmMatchMs: 53,
      });
    } finally {
      await pipeline.dispose();
    }
  });

  it('skips sampleBottomChromeAt on normal peak-ending scroll and captures exact peak-frame bottomChrome on trailing bounce', async () => {
    const readBottomRowRgb = (stripBytes: Uint8Array, width: number, height: number): number[] => {
      const lastRowStart = 32 + (height - 1) * width * 3;
      return Array.from(stripBytes.subarray(lastRowStart, lastRowStart + 3));
    };

    // 1. Normal monotonic downward scroll (endedAtPeak() === true) -> ZERO extra seeks!
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-end-normal' }));
      const decoder = new FakeScrollingDecoder({
        frames: [
          { timestampSec: 0.0, scrollY: 0, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: 0.25, scrollY: 50, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: 0.5, scrollY: 100, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: 0.75, scrollY: 150, bottomChromeRgb: [30, 180, 90] },
        ],
        durationSec: 1.0,
      });
      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: createRealWasmBackend(wasmModule),
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'normal.mov'), () => false);
        const run = await pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        );

        expect(decoder.sampleBottomChromeAtCallCount).toBe(0);
        const stripBytes = sys.readFileBytes('jobs/peak-end-normal/strips.rgb')!;
        expect(
          readBottomRowRgb(stripBytes, run.stitch.stitchedWidth, run.stitch.stitchedHeight),
        ).toEqual([30, 180, 90]);
      } finally {
        await pipeline.dispose();
      }
    }

    // 2. Trailing upward bounce (endedAtPeak() === false, peak at frame 3) -> single seek at exact peak timestampSec!
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-bounce' }));
      const peakTs = 0.7512345;
      const decoder = new FakeScrollingDecoder({
        frames: [
          { timestampSec: 0.0, scrollY: 0, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: 0.25, scrollY: 60, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: 0.5, scrollY: 120, bottomChromeRgb: [40, 40, 40] },
          { timestampSec: peakTs, scrollY: 180, bottomChromeRgb: [20, 200, 60] }, // peak!
          { timestampSec: 1.0, scrollY: 150, bottomChromeRgb: [220, 30, 30] }, // bounced up
          { timestampSec: 1.25, scrollY: 120, bottomChromeRgb: [220, 30, 30] }, // bounced up further
        ],
        durationSec: 1.5,
      });
      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: createRealWasmBackend(wasmModule),
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'bounce.mov'), () => false);
        const run = await pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        );

        expect(decoder.sampleBottomChromeAtCallCount).toBe(1);
        expect(decoder.sampleBottomChromeAtArgs).toEqual([
          { timestampSec: peakTs, cropBottom: 216 },
        ]);
        const stripBytes = sys.readFileBytes('jobs/peak-bounce/strips.rgb')!;
        expect(
          readBottomRowRgb(stripBytes, run.stitch.stitchedWidth, run.stitch.stitchedHeight),
        ).toEqual([20, 200, 60]);

        // Re-stitching with cropBottom === height (zero bottom chrome) must NEVER call sampleBottomChromeAt.
        decoder.sampleBottomChromeAtCallCount = 0;
        decoder.sampleBottomChromeAtArgs.length = 0;
        await pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: decoder.height,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        );
        expect(decoder.sampleBottomChromeAtCallCount).toBe(0);
      } finally {
        await pipeline.dispose();
      }
    }

    // 3. Frame 0 peak case (verifies lastPeakFrameIndex starts at -1 so frame 0 timestampSec is still recorded).
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-frame0' }));
      const frame0Ts = 0.1234567;
      const decoder = new FakeScrollingDecoder({
        frames: [
          { timestampSec: frame0Ts, scrollY: 0, bottomChromeRgb: [15, 90, 230] },
          { timestampSec: 0.4, scrollY: 40, bottomChromeRgb: [220, 30, 30] },
          { timestampSec: 0.7, scrollY: 80, bottomChromeRgb: [220, 30, 30] },
        ],
        firstTimestampSec: frame0Ts,
        durationSec: 1.0,
      });

      const realWasm = createRealWasmBackend(wasmModule);
      let receivedBottomChrome: Uint8Array | null = null;
      const mockWasm: WasmBackend = {
        ...realWasm,
        createStitchSession: () => ({
          pushInitialFrameRgba: () => {},
          pushActiveBandRgba: () => 'SkippedReverse',
          currentOutputHeight: () => 240,
          peakFrameIndex: () => 0,
          endedAtPeak: () => false,
          finalizeRgba: (bottomChromeRgba) => {
            receivedBottomChrome = bottomChromeRgba;
            return {
              stitchedWidth: 120,
              stitchedHeight: 240,
              seams: [],
              trace: [],
              stats: {
                framesProcessed: 3,
                framesSkipped: 2,
                confidentMatches: 0,
                gapCount: 0,
                upwardCorrections: 2,
                outputWidth: 120,
                outputHeight: 240,
                stripBytesWritten: 32 + 120 * 240 * 3,
                meanConfidence: 1,
              },
            };
          },
          free: () => {},
        }),
        createPngEncodeJob: () => ({
          step: () => ({ rowsWritten: 240, totalRows: 240, done: true }),
          finish: () => ({ width: 120, height: 240, bytesWritten: 64 }),
          abort: () => {},
          free: () => {},
        }),
      };

      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: mockWasm,
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'frame0-peak.mov'), () => false);
        await pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: frame0Ts,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        );

        expect(decoder.sampleBottomChromeAtCallCount).toBe(1);
        expect(decoder.sampleBottomChromeAtArgs).toEqual([
          { timestampSec: frame0Ts, cropBottom: 216 },
        ]);
        expect(receivedBottomChrome).not.toBeNull();
        expect(Array.from(receivedBottomChrome!.subarray(0, 3))).toEqual([15, 90, 230]);
      } finally {
        await pipeline.dispose();
      }
    }
  });

  it('handles cancellation, RESOLUTION_CHANGED_MID_STREAM, and null fallback from sampleBottomChromeAt', async () => {
    const bounceFrames: FakeFrameSpec[] = [
      { timestampSec: 0.0, scrollY: 0, bottomChromeRgb: [40, 40, 40] },
      { timestampSec: 0.25, scrollY: 60, bottomChromeRgb: [40, 40, 40] },
      { timestampSec: 0.5, scrollY: 120, bottomChromeRgb: [40, 40, 40] },
      { timestampSec: 0.75, scrollY: 180, bottomChromeRgb: [20, 200, 60] },
      { timestampSec: 1.0, scrollY: 150, bottomChromeRgb: [220, 30, 30] },
      { timestampSec: 1.25, scrollY: 120, bottomChromeRgb: [220, 30, 30] },
    ];

    // 1. Cancellation triggered while sampleBottomChromeAt is awaiting -> CANCELLED without finalizeRgba + OPFS cleanup.
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-cancel' }));
      let cancelled = false;
      const decoder = new FakeScrollingDecoder({
        frames: bounceFrames,
        durationSec: 1.5,
        faults: {
          onSampleBottomChromeAt: async () => {
            await Promise.resolve();
            cancelled = true;
          },
        },
      });
      const realWasm = createRealWasmBackend(wasmModule);
      let finalizeCallCount = 0;
      const spyWasm: WasmBackend = {
        ...realWasm,
        createStitchSession: (...args) => {
          const inner = realWasm.createStitchSession(...args);
          return {
            pushInitialFrameRgba: (rgba, ts) => inner.pushInitialFrameRgba(rgba, ts),
            pushActiveBandRgba: (rgba, ts) => inner.pushActiveBandRgba(rgba, ts),
            currentOutputHeight: () => inner.currentOutputHeight(),
            peakFrameIndex: () => inner.peakFrameIndex(),
            endedAtPeak: () => inner.endedAtPeak(),
            finalizeRgba: (bottom) => {
              finalizeCallCount += 1;
              return inner.finalizeRgba(bottom);
            },
            free: () => inner.free(),
          };
        },
      };
      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: spyWasm,
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'cancel-peak.mov'), () => false);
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
              backgroundMode: 'crossfade',
            },
            () => cancelled,
          ),
          'CANCELLED',
        );
        expect(decoder.sampleBottomChromeAtCallCount).toBe(1);
        expect(finalizeCallCount).toBe(0);
        expect(pipeline.hasFinalizedResult()).toBe(false);
        expect(sys.hasAnyOpenSyncHandles()).toBe(false);
        expect(sys.listDir('jobs/peak-cancel')).toEqual([]);
      } finally {
        await pipeline.dispose();
      }
    }

    // 2. RESOLUTION_CHANGED_MID_STREAM from sampleBottomChromeAt -> propagates fail-closed with OPFS cleanup.
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-res-change' }));
      const decoder = new FakeScrollingDecoder({
        frames: bounceFrames,
        durationSec: 1.5,
        faults: {
          throwOnSampleBottomChromeAt: new PipelineError(
            'RESOLUTION_CHANGED_MID_STREAM',
            'stitch',
            'Video resolution changed on peak seek',
          ),
        },
      });
      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: createRealWasmBackend(wasmModule),
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'res-peak.mov'), () => false);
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
              backgroundMode: 'crossfade',
            },
            () => false,
          ),
          'RESOLUTION_CHANGED_MID_STREAM',
        );
        expect(decoder.sampleBottomChromeAtCallCount).toBe(1);
        expect(pipeline.hasFinalizedResult()).toBe(false);
        expect(sys.hasAnyOpenSyncHandles()).toBe(false);
        expect(sys.listDir('jobs/peak-res-change')).toEqual([]);
      } finally {
        await pipeline.dispose();
      }
    }

    // 3. Exotic container returning null from sampleBottomChromeAt -> safely falls back to streamRes.bottomChromeRgba.
    {
      const sys = new FakeOpfsSystem();
      const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'peak-null-fallback' }));
      const decoder = new FakeScrollingDecoder({
        frames: bounceFrames,
        durationSec: 1.5,
        faults: {
          returnNullOnSampleBottomChromeAt: true,
        },
      });
      const pipeline = new StitchPipeline({
        opfs,
        openDecoder: async () => decoder,
        wasm: createRealWasmBackend(wasmModule),
        yieldFn: async () => {},
      });

      try {
        await pipeline.probe(new File([new Uint8Array([1])], 'null-peak.mov'), () => false);
        const run = await pipeline.stitch(
          {
            cropTop: 32,
            cropBottom: 216,
            trimStartSec: 0,
            trimEndSec: decoder.durationSec,
            exportFormat: 'png',
            jpegQuality: 85,
            scalePreset: 'full',
            backgroundMode: 'crossfade',
          },
          () => false,
        );

        expect(decoder.sampleBottomChromeAtCallCount).toBe(1);
        const stripBytes = sys.readFileBytes('jobs/peak-null-fallback/strips.rgb')!;
        const lastRowStart = 32 + (run.stitch.stitchedHeight - 1) * run.stitch.stitchedWidth * 3;
        expect(Array.from(stripBytes.subarray(lastRowStart, lastRowStart + 3))).toEqual([
          220, 30, 30,
        ]);
      } finally {
        await pipeline.dispose();
      }
    }
  });

  it('builds strictly increasing manual trim-range probe timestamps and fails fast on invalid windows', () => {
    // 1. Standard range capped at MAX_REPROBE_SAMPLES (20) with >= 0.04s spacing.
    const normal = buildTrimRangeProbeTimestamps(0, 1.0, 9.0, 10.0);
    expect(normal.length).toBe(MAX_REPROBE_SAMPLES);
    expect(normal[0]).toBeCloseTo(1.0, 6);
    expect(normal[normal.length - 1]).toBeCloseTo(9.0, 6);
    for (let i = 1; i < normal.length; i++) {
      expect(normal[i]! - normal[i - 1]!).toBeGreaterThanOrEqual(0.04 - 1e-6);
    }

    // 2. Non-zero firstTimestampSec clamps safeStart and EOF margin clamps safeEnd.
    const clamped = buildTrimRangeProbeTimestamps(0.4, 0.1, 2.0, 2.0);
    expect(clamped.length).toBeGreaterThanOrEqual(2);
    expect(clamped.length).toBeLessThanOrEqual(MAX_REPROBE_SAMPLES);
    expect(clamped[0]).toBeCloseTo(0.4, 6);
    expect(clamped[clamped.length - 1]).toBeCloseTo(1.98, 6);
    for (let i = 1; i < clamped.length; i++) {
      expect(clamped[i]!).toBeGreaterThan(clamped[i - 1]!);
    }

    // 3. Narrow window guarantees >= 2 endpoints.
    const narrow = buildTrimRangeProbeTimestamps(0, 1.0, 1.05, 5.0);
    expect(narrow).toEqual([1.0, 1.05]);

    // 4. Fail-fast with stage === 'reprobe' when safeStart >= endSec or safeEnd <= safeStart.
    try {
      buildTrimRangeProbeTimestamps(0.5, 0.0, 0.4, 5.0);
      expect.unreachable('expected INVALID_TRIM_RANGE');
    } catch (err) {
      expect(err).toBeInstanceOf(PipelineError);
      expect((err as PipelineError).code).toBe('INVALID_TRIM_RANGE');
      expect((err as PipelineError).stage).toBe('reprobe');
    }

    try {
      buildTrimRangeProbeTimestamps(0, 1.99, 2.0, 2.0);
      expect.unreachable('expected INVALID_TRIM_RANGE');
    } catch (err) {
      expect(err).toBeInstanceOf(PipelineError);
      expect((err as PipelineError).code).toBe('INVALID_TRIM_RANGE');
      expect((err as PipelineError).stage).toBe('reprobe');
    }

    // validateAndClampTrimRange tags errors with caller's exact stage.
    try {
      validateAndClampTrimRange(2.0, 1.0, 5.0, 'reprobe');
      expect.unreachable('expected INVALID_TRIM_RANGE');
    } catch (err) {
      expect(err).toBeInstanceOf(PipelineError);
      expect((err as PipelineError).code).toBe('INVALID_TRIM_RANGE');
      expect((err as PipelineError).stage).toBe('reprobe');
    }
  });

  it('reprobes manual trim ranges, updates cachedStaticBg when moving, preserves cachedStaticBg when stationary, and enforces reprobe error/cancel stages', async () => {
    const width = 120;
    const topChromeH = 32;
    const activeBandH = 184;
    const bottomChromeH = 24;
    const fullPage = makeTexturedPageRgba(width, 1600);

    // Static photo wallpaper background (high spatial texture) with moving foreground cards for segment B.
    const staticWallpaper = makeTexturedPageRgba(width, activeBandH);
    const renderMixedBand = (scrollY: number, spec: FakeFrameSpec): Uint8Array => {
      if (spec.timestampSec < 2.0) {
        // Segment A [0.4..2.0): full-frame scrolling textured page (no static wallpaper) + extra 16px static top header.
        const band = sliceBandRgba(fullPage, width, scrollY, activeBandH);
        const extraHeader = makeSolidChromeRgba(width, 16, 200, 200, 210);
        band.set(extraHeader, 0);
        return band;
      }
      // Segment B [2.0..4.0): static wallpaper with narrow scrolling foreground pill (detected static background!).
      const out = new Uint8Array(staticWallpaper);
      const pillW = Math.floor(width * 0.35);
      const pillX0 = Math.floor((width - pillW) / 2);
      const pillH = 28;
      for (let card = 0; card < 6; card++) {
        const y0 = card * 90 - (scrollY % 240);
        for (let dy = 0; dy < pillH; dy++) {
          const y = y0 + dy;
          if (y < 0 || y >= activeBandH) continue;
          for (let x = pillX0; x < pillX0 + pillW; x++) {
            const idx = (y * width + x) * 4;
            out[idx] = 245;
            out[idx + 1] = 245;
            out[idx + 2] = 250;
            out[idx + 3] = 255;
          }
        }
      }
      return out;
    };

    const frames: FakeFrameSpec[] = [
      // Segment A [0.4..1.9]: moving scroll with extra 16px top header (autoCropTop = 48)
      { timestampSec: 0.4, scrollY: 0 },
      { timestampSec: 0.7, scrollY: 50 },
      { timestampSec: 1.0, scrollY: 100 },
      { timestampSec: 1.3, scrollY: 150 },
      { timestampSec: 1.6, scrollY: 200 },
      // Segment B [2.0..3.6]: static wallpaper + moving foreground pills, normal 32px top header
      { timestampSec: 2.0, scrollY: 0 },
      { timestampSec: 2.3, scrollY: 36 },
      { timestampSec: 2.6, scrollY: 72 },
      { timestampSec: 2.9, scrollY: 108 },
      { timestampSec: 3.2, scrollY: 144 },
      { timestampSec: 3.5, scrollY: 180 },
      // Segment C [3.8..4.6]: purely stationary pause (scrollY constant = 180)
      { timestampSec: 3.8, scrollY: 180 },
      { timestampSec: 4.1, scrollY: 180 },
      { timestampSec: 4.4, scrollY: 180 },
    ];

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'reprobe-trim' }));
    const decoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames,
      firstTimestampSec: 0.4,
      durationSec: 4.8,
      renderBandOverride: renderMixedBand,
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      // 1. Fail-fast before probe (no open decoder) with stage === 'reprobe'.
      const noDecoderErr = await expectPipelineError(
        pipeline.reprobeTrimRange(1, 0.4, 2.0, false, () => false),
        'UNSUPPORTED_MEDIA',
      );
      expect(noDecoderErr.stage).toBe('reprobe');

      // 2. Initial probe exposes firstTimestampSec === 0.4.
      const probeRes = await pipeline.probe(new File([new Uint8Array([1])], 'seg.mov'), () => false);
      expect(probeRes.firstTimestampSec).toBeCloseTo(0.4, 6);

      // 3. Reprobe Segment A [0.4..1.8]: movingPairs > 0, detects taller 48px top chrome, no static bg.
      const reprobeA = await pipeline.reprobeTrimRange(2, 0.4, 1.8, false, () => false);
      expect(reprobeA.type).toBe('reprobeTrimResult');
      expect(reprobeA.requestId).toBe(2);
      expect(reprobeA.collapsingBars).toBe(false);
      expect(reprobeA.movingPairs).toBeGreaterThan(0);
      expect(reprobeA.autoCropTop).toBe(48);
      expect(reprobeA.autoCropBottom).toBe(216);
      expect(reprobeA.baseCropTop).toBe(48);
      expect(reprobeA.baseCropBottom).toBe(216);
      expect(reprobeA.envelopeExpanded).toBe(false);
      expect(reprobeA.staticBackground.detected).toBe(false);

      // 4. Reprobe Segment B [2.0..3.6]: movingPairs > 0, detects 32px top chrome AND static wallpaper,
      //    updating cachedStaticBg in the pipeline!
      const reprobeB = await pipeline.reprobeTrimRange(3, 2.0, 3.6, false, () => false);
      expect(reprobeB.requestId).toBe(3);
      expect(reprobeB.collapsingBars).toBe(false);
      expect(reprobeB.movingPairs).toBeGreaterThan(0);
      expect(reprobeB.autoCropTop).toBe(32);
      expect(reprobeB.autoCropBottom).toBe(216);
      expect(reprobeB.baseCropTop).toBe(32);
      expect(reprobeB.baseCropBottom).toBe(216);
      expect(reprobeB.envelopeExpanded).toBe(false);
      expect(reprobeB.staticBackground.detected).toBe(true);

      // 5. Reprobe Segment C [3.8..4.6] (stationary): movingPairs === 0, MUST preserve Segment B's cachedStaticBg!
      const reprobeC = await pipeline.reprobeTrimRange(4, 3.8, 4.6, false, () => false);
      expect(reprobeC.requestId).toBe(4);
      expect(reprobeC.movingPairs).toBe(0);

      // Verify Segment B's cachedStaticBg was preserved by stitching Segment B and checking staticBackground.detected === true.
      const stitchAfterStationary = await pipeline.stitch(
        {
          cropTop: 32,
          cropBottom: 216,
          trimStartSec: 2.0,
          trimEndSec: 3.6,
          exportFormat: 'png',
          jpegQuality: 85,
          scalePreset: 'full',
          backgroundMode: 'crossfade',
        },
        () => false,
      );
      expect(stitchAfterStationary.stitch.staticBackground.detected).toBe(true);

      // 6. Insufficient frames (< 2) fails fast with INSUFFICIENT_FRAMES_IN_TRIM_RANGE at stage 'reprobe'.
      decoder.faults.overrideProbeSampleCount = 1;
      const fewErr = await expectPipelineError(
        pipeline.reprobeTrimRange(5, 2.0, 3.6, false, () => false),
        'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
      );
      expect(fewErr.stage).toBe('reprobe');
      decoder.faults.overrideProbeSampleCount = undefined;

      // 7. Mid-reprobe cancellation re-tags decoder 'probe' stage to 'reprobe'.
      let cancelFlag = false;
      decoder.faults.cancelOnProbeSampleIndex = {
        index: 1,
        onTrigger: () => {
          cancelFlag = true;
        },
      };
      const cancelErr = await expectPipelineError(
        pipeline.reprobeTrimRange(6, 2.0, 3.6, false, () => cancelFlag),
        'CANCELLED',
      );
      expect(cancelErr.stage).toBe('reprobe');
      decoder.faults.cancelOnProbeSampleIndex = undefined;

      // 8. Disposed pipeline fails fast with STORAGE_UNAVAILABLE at stage 'reprobe'.
      await pipeline.dispose();
      const disposedErr = await expectPipelineError(
        pipeline.reprobeTrimRange(7, 2.0, 3.6, false, () => false),
        'STORAGE_UNAVAILABLE',
      );
      expect(disposedErr.stage).toBe('reprobe');
    } finally {
      await pipeline.dispose();
    }
  });

  it('generates front-loaded geometric probe timestamps for collapsingBars=true while keeping collapsingBars=false identical to Wave 1', () => {
    // 1. collapsingBars=false is bit-for-bit identical to omitted parameter.
    const omitted = buildTrimRangeProbeTimestamps(0, 1.0, 9.0, 10.0);
    const explicitFalse = buildTrimRangeProbeTimestamps(0, 1.0, 9.0, 10.0, false);
    expect(explicitFalse).toEqual(omitted);
    expect(explicitFalse).toHaveLength(MAX_REPROBE_SAMPLES);

    // 2. Standard 4.0s window with collapsingBars=true -> 6 geometric leading samples over leadSpan=0.6s + 16 uniform trailing = 22 samples.
    const collapsing4s = buildTrimRangeProbeTimestamps(0, 0.0, 4.0, 5.0, true);
    expect(collapsing4s).toHaveLength(MAX_COLLAPSING_REPROBE_SAMPLES);
    expect(collapsing4s[0]).toBeCloseTo(0.0, 6);
    expect(collapsing4s[1]).toBeCloseTo(0.06, 6);
    expect(collapsing4s[2]).toBeCloseTo(0.132, 6);
    expect(collapsing4s[3]).toBeCloseTo(0.228, 6);
    expect(collapsing4s[4]).toBeCloseTo(0.372, 6);
    expect(collapsing4s[5]).toBeCloseTo(0.6, 6);
    expect(collapsing4s[collapsing4s.length - 1]).toBeCloseTo(4.0, 6);
    // Remaining 16 segments are uniform across [0.6 .. 4.0] with step 3.4 / 16 = 0.2125.
    for (let i = 6; i < collapsing4s.length; i++) {
      expect(collapsing4s[i]! - collapsing4s[i - 1]!).toBeCloseTo(3.4 / 16, 6);
    }
    for (let i = 1; i < collapsing4s.length; i++) {
      expect(collapsing4s[i]! - collapsing4s[i - 1]!).toBeGreaterThanOrEqual(0.04 - 1e-6);
    }

    // 3. Shorter window (span=1.0s, leadSpan=0.25s) deduplicates >= 0.04s, preserves exact endpoints, stays <= 22.
    const collapsing1s = buildTrimRangeProbeTimestamps(0, 0.5, 1.5, 2.0, true);
    expect(collapsing1s.length).toBeGreaterThanOrEqual(2);
    expect(collapsing1s.length).toBeLessThanOrEqual(MAX_COLLAPSING_REPROBE_SAMPLES);
    expect(collapsing1s[0]).toBeCloseTo(0.5, 6);
    expect(collapsing1s[collapsing1s.length - 1]).toBeCloseTo(1.5, 6);
    for (let i = 1; i < collapsing1s.length; i++) {
      expect(collapsing1s[i]! - collapsing1s[i - 1]!).toBeGreaterThanOrEqual(0.04 - 1e-6);
    }

    // 4. Narrow windows (0.05s and 0.02s) guarantee >= 2 exact endpoints.
    expect(buildTrimRangeProbeTimestamps(0, 1.0, 1.05, 5.0, true)).toEqual([1.0, 1.05]);
    expect(buildTrimRangeProbeTimestamps(0, 1.0, 1.02, 5.0, true)).toEqual([1.0, 1.02]);

    // 5. Non-zero firstTimestampSec and EOF safety margin clamping work for collapsingBars=true.
    const clamped = buildTrimRangeProbeTimestamps(0.4, 0.1, 2.0, 2.0, true);
    expect(clamped[0]).toBeCloseTo(0.4, 6);
    expect(clamped[clamped.length - 1]).toBeCloseTo(1.98, 6);
    expect(clamped.length).toBeLessThanOrEqual(MAX_COLLAPSING_REPROBE_SAMPLES);
    for (let i = 1; i < clamped.length; i++) {
      expect(clamped[i]!).toBeGreaterThan(clamped[i - 1]!);
    }
  });

  it('reprobes collapsing top/bottom bars via real compiled stitch-wasm when collapsingBars=true while keeping initial probe and collapsingBars=false unchanged', async () => {
    const width = 200;
    const topChromeH = 36;
    const activeBandH = 444;
    const bottomChromeH = 0;
    const height = topChromeH + activeBandH + bottomChromeH; // 480
    const fullPage = makeTexturedPageRgba(width, 2000);

    // Safari-like collapsing header (extra 36px below 36px compact bar -> 72px expanded) and
    // auto-hiding bottom toolbar (44px -> 0px) that collapse quickly after t=0 and re-expand on mid-scroll upward nudge.
    const collapsingSchedule: Array<{
      readonly timestampSec: number;
      readonly scrollY: number;
      readonly barProgress: number; // 1 = expanded, 0 = collapsed
    }> = [
      { timestampSec: 0.0, scrollY: 0, barProgress: 1.0 },
      { timestampSec: 0.06, scrollY: 16, barProgress: 0.7 },
      { timestampSec: 0.13, scrollY: 36, barProgress: 0.35 },
      { timestampSec: 0.23, scrollY: 64, barProgress: 0.0 },
      { timestampSec: 0.4, scrollY: 112, barProgress: 0.0 },
      { timestampSec: 0.7, scrollY: 176, barProgress: 0.0 },
      { timestampSec: 1.1, scrollY: 240, barProgress: 0.0 },
      { timestampSec: 1.5, scrollY: 304, barProgress: 0.0 },
      { timestampSec: 1.9, scrollY: 280, barProgress: 1.0 }, // upward nudge re-expands both bars!
      { timestampSec: 2.3, scrollY: 344, barProgress: 0.0 },
      { timestampSec: 2.8, scrollY: 416, barProgress: 0.0 },
      { timestampSec: 3.3, scrollY: 488, barProgress: 0.0 },
      { timestampSec: 3.8, scrollY: 560, barProgress: 0.0 },
    ];

    const renderCollapsingBand = (scrollY: number, spec: FakeFrameSpec): Uint8Array => {
      const band = sliceBandRgba(fullPage, width, scrollY, activeBandH);
      const entry =
        collapsingSchedule.find((e) => Math.abs(e.timestampSec - spec.timestampSec) < 1e-6) ??
        collapsingSchedule[0]!;
      const extraTopPx = Math.round(36 * entry.barProgress);
      const bottomBarPx = Math.round(44 * entry.barProgress);

      if (extraTopPx > 0) {
        const bar = makeSolidChromeRgba(width, extraTopPx, 232, 236, 244);
        band.set(bar, 0);
      }
      if (bottomBarPx > 0) {
        const bar = makeSolidChromeRgba(width, bottomBarPx, 226, 232, 240);
        band.set(bar, (activeBandH - bottomBarPx) * width * 4);
      }
      return band;
    };

    const sys = new FakeOpfsSystem();
    const opfs = await OpfsJobManager.create(sys.createEnvironment({ jobId: 'collapsing-wasm' }));
    const decoder = new FakeScrollingDecoder({
      width,
      topChromeH,
      activeBandH,
      bottomChromeH,
      frames: collapsingSchedule.map((e) => ({
        timestampSec: e.timestampSec,
        scrollY: e.scrollY,
      })),
      firstTimestampSec: 0,
      durationSec: 4.0,
      renderBandOverride: renderCollapsingBand,
    });
    const pipeline = new StitchPipeline({
      opfs,
      openDecoder: async () => decoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      // 1. Initial probe stays strictly at collapsingBars=false (compact base crop).
      const probeRes = await pipeline.probe(
        new File([new Uint8Array([1])], 'safari-collapsing.mov'),
        () => false,
      );
      expect(probeRes.autoCropTop).toBeLessThanOrEqual(42);
      expect(probeRes.autoCropBottom).toBeGreaterThanOrEqual(height - 6);

      // 2. Manual reprobe with collapsingBars=false -> uniform timestamps, envelopeExpanded=false.
      const reprobeOff = await pipeline.reprobeTrimRange(1, 0, 3.8, false, () => false);
      expect(reprobeOff.collapsingBars).toBe(false);
      expect(reprobeOff.envelopeExpanded).toBe(false);
      expect(reprobeOff.autoCropTop).toBe(reprobeOff.baseCropTop);
      expect(reprobeOff.autoCropBottom).toBe(reprobeOff.baseCropBottom);
      expect(decoder.lastProbeTimestamps).toHaveLength(MAX_REPROBE_SAMPLES);

      // 3. Manual reprobe with collapsingBars=true -> front-loaded timestamps & expanded safe envelope!
      const reprobeOn = await pipeline.reprobeTrimRange(2, 0, 3.8, true, () => false);
      expect(reprobeOn.collapsingBars).toBe(true);
      expect(reprobeOn.movingPairs).toBeGreaterThan(0);
      expect(reprobeOn.envelopeExpanded).toBe(true);
      expect(reprobeOn.baseCropTop).toBe(reprobeOff.baseCropTop);
      expect(reprobeOn.baseCropBottom).toBe(reprobeOff.baseCropBottom);
      expect(reprobeOn.autoCropTop).toBeGreaterThan(reprobeOn.baseCropTop);
      expect(reprobeOn.autoCropTop).toBeGreaterThanOrEqual(66);
      expect(reprobeOn.autoCropBottom).toBeLessThan(reprobeOn.baseCropBottom);
      expect(reprobeOn.autoCropBottom).toBeLessThanOrEqual(height - 38);
      expect(decoder.lastProbeTimestamps).toHaveLength(MAX_COLLAPSING_REPROBE_SAMPLES);
      expect(decoder.lastProbeTimestamps[1]).toBeCloseTo(0.06, 6);
    } finally {
      await pipeline.dispose();
    }

    // 4. Negative guardrail: fixed-chrome non-collapsing recording with collapsingBars=true -> envelopeExpanded=false.
    const fixedSys = new FakeOpfsSystem();
    const fixedOpfs = await OpfsJobManager.create(
      fixedSys.createEnvironment({ jobId: 'fixed-chrome-collapsing-noop' }),
    );
    const fixedDecoder = new FakeScrollingDecoder({
      width: 200,
      topChromeH: 36,
      activeBandH: 400,
      bottomChromeH: 44,
      frames: [
        { timestampSec: 0.0, scrollY: 0 },
        { timestampSec: 0.1, scrollY: 20 },
        { timestampSec: 0.25, scrollY: 50 },
        { timestampSec: 0.5, scrollY: 100 },
        { timestampSec: 1.0, scrollY: 200 },
        { timestampSec: 1.5, scrollY: 300 },
        { timestampSec: 2.0, scrollY: 400 },
      ],
      durationSec: 2.2,
    });
    const fixedPipeline = new StitchPipeline({
      opfs: fixedOpfs,
      openDecoder: async () => fixedDecoder,
      wasm: createRealWasmBackend(wasmModule),
      yieldFn: async () => {},
    });

    try {
      await fixedPipeline.probe(new File([new Uint8Array([1])], 'fixed.mov'), () => false);
      const fixedOn = await fixedPipeline.reprobeTrimRange(1, 0, 2.0, true, () => false);
      expect(fixedOn.collapsingBars).toBe(true);
      expect(fixedOn.envelopeExpanded).toBe(false);
      expect(fixedOn.autoCropTop).toBe(fixedOn.baseCropTop);
      expect(fixedOn.autoCropBottom).toBe(fixedOn.baseCropBottom);
    } finally {
      await fixedPipeline.dispose();
    }
  });
});
