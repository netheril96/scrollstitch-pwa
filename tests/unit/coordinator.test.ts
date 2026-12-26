import { describe, expect, it } from 'vitest';

import {
  PipelineError,
  type EncodeCompleteEvent,
  type PreviewTileEvent,
  type ProbeResultEvent,
  type ReprobeTrimResultEvent,
  type StitchCompleteEvent,
  type WorkerEvent,
} from '../../web/src/protocol.ts';
import {
  WorkerCoordinator,
  toOwnedTransferable,
  type WorkerPipelineLike,
} from '../../web/src/worker/coordinator.ts';
import type { PreviewFrame, StitchRunResult } from '../../web/src/worker/pipeline.ts';

interface Deferred<T> {
  readonly promise: Promise<T>;
  readonly resolve: (value: T) => void;
  readonly reject: (err: unknown) => void;
}

function createDeferred<T = void>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeDummyEncodeComplete(generation = 1): EncodeCompleteEvent {
  return {
    type: 'encodeComplete',
    jobId: 'job-1',
    generation,
    opfsFilename: `output-${generation}.png`,
    suggestedName: 'scrollstitch-120x440.png',
    mimeType: 'image/png',
    width: 120,
    height: 440,
    bytesWritten: 1024,
    encodeMs: 12,
    opfsOutputBytes: 1024,
    wasmMemoryBytes: 65536,
  };
}

function makeDummyStitchComplete(): StitchCompleteEvent {
  return {
    type: 'stitchComplete',
    stitchedWidth: 120,
    stitchedHeight: 440,
    seams: [],
    trace: [],
    stats: {
      framesProcessed: 5,
      framesSkipped: 0,
      confidentMatches: 4,
      gapCount: 0,
      upwardCorrections: 0,
      outputWidth: 120,
      outputHeight: 440,
      stripBytesWritten: 158432,
      meanConfidence: 0.99,
    },
    staticBackground: {
      detected: false,
      coverageFraction: 0,
      bgSpatialStd: 0,
      foregroundFraction: 1,
    },
    backgroundMode: 'crossfade',
    stitchBreakdown: {
      decodeDrawMs: 8,
      getImageDataMs: 3,
      wasmMatchMs: 6,
      opfsWriteMs: 3,
    },
    opfsStripBytes: 158432,
    wasmMemoryBytes: 65536,
    probeMs: 5,
    stitchMs: 20,
  };
}

function makeFakePipeline(overrides: Partial<WorkerPipelineLike> = {}): WorkerPipelineLike {
  return {
    probe: async (): Promise<ProbeResultEvent> => ({
      type: 'probeResult',
      width: 120,
      height: 240,
      durationSec: 1.5,
      firstTimestampSec: 0,
      autoCropTop: 32,
      autoCropBottom: 216,
      movingPairs: 5,
      totalPairs: 5,
      autoTrimStartSec: 0,
      autoTrimEndSec: 1.5,
      trimStartReason: 'none',
      trimEndReason: 'none',
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      probePairs: [],
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
      previewRgba: new Uint8Array([1, 2, 3, 255]),
      previewWidth: 1,
      previewHeight: 1,
    }),
    reprobeTrimRange: async (
      requestId: number,
      trimStartSec: number,
      trimEndSec: number,
      collapsingBars: boolean,
    ): Promise<ReprobeTrimResultEvent> => ({
      type: 'reprobeTrimResult',
      requestId,
      trimStartSec,
      trimEndSec,
      collapsingBars,
      autoCropTop: 32,
      autoCropBottom: 216,
      baseCropTop: 32,
      baseCropBottom: 216,
      envelopeExpanded: false,
      movingPairs: 4,
      totalPairs: 5,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
    }),
    previewTrimFrame: async (timestampSec: number): Promise<PreviewFrame> => ({
      rgba: new Uint8Array([10, 20, 30, 255]),
      width: 1,
      height: 1,
      timestampSec,
    }),
    stitch: async (_params, _isCancelled, _onProgress, onStitchComplete): Promise<StitchRunResult> => {
      const stitch = makeDummyStitchComplete();
      onStitchComplete?.(stitch);
      return { stitch, encode: makeDummyEncodeComplete(1) };
    },
    encode: async (): Promise<EncodeCompleteEvent> => makeDummyEncodeComplete(2),
    renderPreviewTile: async (tileIndex: number): Promise<PreviewTileEvent> => ({
      type: 'previewTile',
      tileIndex,
      width: 1,
      height: 1,
      rgba: new Uint8Array([99, 88, 77, 255]),
    }),
    dispose: async () => {},
    ...overrides,
  };
}

describe('WorkerCoordinator', () => {
  it('serializes queued commands without concurrent overlap and supports retryable init', async () => {
    const events: WorkerEvent[] = [];
    const order: string[] = [];
    let inFlight = 0;
    let maxConcurrency = 0;
    let initAttempts = 0;

    const firstTileGate = createDeferred<void>();
    const fakePipeline = makeFakePipeline({
      renderPreviewTile: async (tileIndex) => {
        inFlight += 1;
        maxConcurrency = Math.max(maxConcurrency, inFlight);
        order.push(`tile-${tileIndex}-start`);
        if (tileIndex === 0) {
          await firstTileGate.promise;
        }
        order.push(`tile-${tileIndex}-end`);
        inFlight -= 1;
        return {
          type: 'previewTile',
          tileIndex,
          width: 1,
          height: 1,
          rgba: new Uint8Array([tileIndex, 0, 0, 255]),
        };
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => {
        initAttempts += 1;
        if (initAttempts === 1) {
          throw new Error('transient wasm fetch failure');
        }
        return fakePipeline;
      },
      postMessage: (ev) => events.push(ev),
    });

    // Request before init fails with INTERNAL_ERROR (not UNSUPPORTED_BROWSER).
    coordinator.handleMessage({ type: 'previewTrimFrame', timestampSec: 0.5 });
    await coordinator.whenIdle();
    expect(events[0]).toMatchObject({
      type: 'error',
      code: 'INTERNAL_ERROR',
      stage: 'preview',
    });

    // Transient init failure -> retry succeeds.
    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    expect(events[1]).toMatchObject({ type: 'error', stage: 'init' });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    expect(events[2]).toEqual({ type: 'ready' });
    expect(initAttempts).toBe(2);

    // Enqueue two tiles back-to-back: tile 1 must wait for tile 0 to finish.
    coordinator.handleMessage({
      type: 'renderPreviewTile',
      tileIndex: 0,
      startRow: 0,
      rowCount: 100,
      targetWidth: 60,
    });
    coordinator.handleMessage({
      type: 'renderPreviewTile',
      tileIndex: 1,
      startRow: 100,
      rowCount: 100,
      targetWidth: 60,
    });

    firstTileGate.resolve();
    await coordinator.whenIdle();

    expect(maxConcurrency).toBe(1);
    expect(order).toEqual(['tile-0-start', 'tile-0-end', 'tile-1-start', 'tile-1-end']);
  });

  it('drops stale queued commands on cancel and runs new commands queued after cancel', async () => {
    const events: WorkerEvent[] = [];
    const stitchStarted = createDeferred<void>();
    const stitchGate = createDeferred<void>();
    let droppedEncodeRan = false;
    let freshEncodeRan = false;

    const fakePipeline = makeFakePipeline({
      stitch: async (_params, isCancelled) => {
        stitchStarted.resolve();
        await stitchGate.promise;
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'stitch', 'cancelled');
        }
        return { stitch: makeDummyStitchComplete(), encode: makeDummyEncodeComplete(1) };
      },
      encode: async (params) => {
        if (params.exportFormat === 'jpeg') {
          droppedEncodeRan = true;
          return makeDummyEncodeComplete(2);
        }
        freshEncodeRan = true;
        return makeDummyEncodeComplete(3);
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => fakePipeline,
      postMessage: (ev) => events.push(ev),
    });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    events.length = 0;

    // 1. Start stitch, enqueue a stale jpeg reencode, THEN cancel, THEN enqueue a fresh png reencode.
    coordinator.handleMessage({
      type: 'stitch',
      cropTop: 32,
      cropBottom: 216,
      trimStartSec: 0,
      trimEndSec: 1.5,
      exportFormat: 'png',
      jpegQuality: 85,
      scalePreset: 'full',
      backgroundMode: 'crossfade',
    });
    await stitchStarted.promise;

    coordinator.handleMessage({
      type: 'reencode',
      exportFormat: 'jpeg',
      jpegQuality: 85,
      scalePreset: 'full',
    });
    coordinator.handleMessage({ type: 'cancel' });
    coordinator.handleMessage({
      type: 'reencode',
      exportFormat: 'png',
      jpegQuality: 85,
      scalePreset: 'half',
    });

    stitchGate.resolve();
    await coordinator.whenIdle();

    expect(droppedEncodeRan).toBe(false);
    expect(freshEncodeRan).toBe(true);
    expect(events.map((e) => e.type)).toEqual(['cancelled', 'encodeComplete']);
  });

  it('always emits cancelled and suppresses stale results when cancel arrives during init, previewTrimFrame, or renderPreviewTile', async () => {
    const events: WorkerEvent[] = [];
    const initStarted = createDeferred<void>();
    const initGate = createDeferred<void>();
    const previewStarted = createDeferred<void>();
    const previewGate = createDeferred<void>();
    const tileStarted = createDeferred<void>();
    const tileGate = createDeferred<void>();

    const fakePipeline = makeFakePipeline({
      previewTrimFrame: async (ts) => {
        previewStarted.resolve();
        await previewGate.promise;
        return { rgba: new Uint8Array([1, 2, 3, 255]), width: 1, height: 1, timestampSec: ts };
      },
      renderPreviewTile: async (tileIndex) => {
        tileStarted.resolve();
        await tileGate.promise;
        return { type: 'previewTile', tileIndex, width: 1, height: 1, rgba: new Uint8Array(4) };
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => {
        initStarted.resolve();
        await initGate.promise;
        return fakePipeline;
      },
      postMessage: (ev) => events.push(ev),
    });

    // 1. Cancel while init is in-flight -> ready followed by guaranteed cancelled ack.
    coordinator.handleMessage({ type: 'init' });
    await initStarted.promise;
    coordinator.handleMessage({ type: 'cancel' });
    initGate.resolve();
    await coordinator.whenIdle();
    expect(events.map((e) => e.type)).toEqual(['ready', 'cancelled']);
    events.length = 0;

    // 2. Cancel while previewTrimFrame is awaiting -> suppresses stale trimFramePreview and emits cancelled!
    coordinator.handleMessage({ type: 'previewTrimFrame', timestampSec: 0.5 });
    await previewStarted.promise;
    coordinator.handleMessage({ type: 'cancel' });
    previewGate.resolve();
    await coordinator.whenIdle();
    expect(events.map((e) => e.type)).toEqual(['cancelled']);
    events.length = 0;

    // 3. Cancel while renderPreviewTile is awaiting -> suppresses stale previewTile and emits cancelled!
    coordinator.handleMessage({
      type: 'renderPreviewTile',
      tileIndex: 7,
      startRow: 0,
      rowCount: 100,
      targetWidth: 60,
    });
    await tileStarted.promise;
    coordinator.handleMessage({ type: 'cancel' });
    tileGate.resolve();
    await coordinator.whenIdle();
    expect(events.map((e) => e.type)).toEqual(['cancelled']);
    events.length = 0;

    // 4. Cancel while idle emits cancelled immediately.
    coordinator.handleMessage({ type: 'cancel' });
    expect(events.map((e) => e.type)).toEqual(['cancelled']);
  });

  it('interrupts active work on dispose without spurious cancelled event and returns STORAGE_UNAVAILABLE afterward', async () => {
    const events: WorkerEvent[] = [];
    const stitchStarted = createDeferred<void>();
    const stitchGate = createDeferred<void>();
    let disposed = false;

    const fakePipeline = makeFakePipeline({
      stitch: async (_params, isCancelled) => {
        stitchStarted.resolve();
        await stitchGate.promise;
        if (isCancelled()) {
          throw new PipelineError('CANCELLED', 'stitch', 'interrupted by dispose');
        }
        return { stitch: makeDummyStitchComplete(), encode: makeDummyEncodeComplete(1) };
      },
      dispose: async () => {
        disposed = true;
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => fakePipeline,
      postMessage: (ev) => events.push(ev),
    });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    events.length = 0;

    coordinator.handleMessage({
      type: 'stitch',
      cropTop: 32,
      cropBottom: 216,
      trimStartSec: 0,
      trimEndSec: 1.5,
      exportFormat: 'png',
      jpegQuality: 85,
      scalePreset: 'full',
      backgroundMode: 'mirror',
    });
    await stitchStarted.promise;

    coordinator.handleMessage({ type: 'dispose' });
    stitchGate.resolve();
    await coordinator.whenIdle();

    expect(disposed).toBe(true);
    expect(events).toEqual([]);

    // Post-dispose requests fail with STORAGE_UNAVAILABLE.
    coordinator.handleMessage({
      type: 'reencode',
      exportFormat: 'png',
      jpegQuality: 85,
      scalePreset: 'full',
    });
    await coordinator.whenIdle();
    expect(events[0]).toMatchObject({
      type: 'error',
      code: 'STORAGE_UNAVAILABLE',
      stage: 'encode',
    });
  });

  it('never transfers WASM linear memory buffers even after WebAssembly.Memory.grow()', () => {
    const WasmMemoryCtor = (
      globalThis as unknown as {
        WebAssembly: {
          Memory: new (desc: { initial: number; maximum?: number }) => {
            readonly buffer: ArrayBuffer;
            grow(delta: number): number;
          };
        };
      }
    ).WebAssembly.Memory;
    const wasmMem = new WasmMemoryCtor({ initial: 1, maximum: 4 });

    // 1. Owned standalone buffer transfers zero-copy.
    const owned = new Uint8Array([1, 2, 3, 4]);
    const ownedRes = toOwnedTransferable(owned, wasmMem);
    expect(ownedRes.view).toBe(owned);
    expect(ownedRes.transfer).toEqual([owned.buffer]);

    // 2. Subarray slice is cloned before transfer.
    const parent = new Uint8Array([10, 20, 30, 40]);
    const slice = parent.subarray(1, 3);
    const sliceRes = toOwnedTransferable(slice, wasmMem);
    expect(sliceRes.view).toEqual(new Uint8Array([20, 30]));
    expect(sliceRes.transfer[0]).not.toBe(parent.buffer);

    // 3. View over initial WASM linear memory is cloned (never transferred!).
    const preGrowView = new Uint8Array(wasmMem.buffer);
    preGrowView[0] = 0xab;
    const preGrowRes = toOwnedTransferable(preGrowView, wasmMem);
    expect(preGrowRes.transfer[0]).not.toBe(wasmMem.buffer);
    expect(preGrowRes.view[0]).toBe(0xab);

    // 4. Grow WASM linear memory (replacing wasmMem.buffer!) and re-verify live buffer check!
    const oldBuffer = wasmMem.buffer;
    wasmMem.grow(1);
    expect(wasmMem.buffer).not.toBe(oldBuffer);

    const postGrowView = new Uint8Array(wasmMem.buffer);
    postGrowView[0] = 0xcd;
    const postGrowRes = toOwnedTransferable(postGrowView, wasmMem);
    expect(postGrowRes.transfer[0]).not.toBe(wasmMem.buffer);
    expect(postGrowRes.view[0]).toBe(0xcd);
  });

  it('forwards backgroundMode in stitch requests to the underlying pipeline', async () => {
    const receivedModes: string[] = [];
    const events: WorkerEvent[] = [];

    const fakePipeline = makeFakePipeline({
      stitch: async (params, _isCancelled, _onProgress, onStitchComplete) => {
        receivedModes.push(params.backgroundMode);
        const stitch: StitchCompleteEvent = {
          ...makeDummyStitchComplete(),
          backgroundMode: params.backgroundMode,
        };
        onStitchComplete?.(stitch);
        return { stitch, encode: makeDummyEncodeComplete(1) };
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => fakePipeline,
      postMessage: (ev) => events.push(ev),
    });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();

    for (const mode of ['crossfade', 'mirror', 'solid'] as const) {
      coordinator.handleMessage({
        type: 'stitch',
        cropTop: 32,
        cropBottom: 216,
        trimStartSec: 0,
        trimEndSec: 1.5,
        exportFormat: 'png',
        jpegQuality: 85,
        scalePreset: 'full',
        backgroundMode: mode,
      });
    }
    await coordinator.whenIdle();

    expect(receivedModes).toEqual(['crossfade', 'mirror', 'solid']);
    const stitchCompletes = events.filter(
      (ev): ev is StitchCompleteEvent => ev.type === 'stitchComplete',
    );
    expect(stitchCompletes.map((e) => e.backgroundMode)).toEqual(['crossfade', 'mirror', 'solid']);
  });

  it('supersedes stale reprobeTrimRange requests without dropping interleaved previewTrimFrame, and tags reprobe errors with requestId', async () => {
    const events: WorkerEvent[] = [];
    const reprobe1Started = createDeferred<void>();
    const reprobe1Gate = createDeferred<void>();
    const startedReprobeIds: number[] = [];
    const previewTimestamps: number[] = [];

    const fakePipeline = makeFakePipeline({
      reprobeTrimRange: async (
        requestId,
        trimStartSec,
        trimEndSec,
        collapsingBars,
        isCancelled,
      ) => {
        startedReprobeIds.push(requestId);
        if (requestId === 1) {
          reprobe1Started.resolve();
          await reprobe1Gate.promise;
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'reprobe', 'superseded');
          }
        }
        if (requestId === 4) {
          throw new PipelineError('INVALID_TRIM_RANGE', 'reprobe', 'bad range');
        }
        return {
          type: 'reprobeTrimResult',
          requestId,
          trimStartSec,
          trimEndSec,
          collapsingBars,
          autoCropTop: 40,
          autoCropBottom: 210,
          baseCropTop: 40,
          baseCropBottom: 210,
          envelopeExpanded: false,
          movingPairs: 5,
          totalPairs: 6,
          chromeTopStopReason: null,
          chromeBottomStopReason: null,
          staticBackground: {
            detected: false,
            coverageFraction: 0,
            bgSpatialStd: 0,
            foregroundFraction: 1,
          },
        };
      },
      previewTrimFrame: async (timestampSec) => {
        previewTimestamps.push(timestampSec);
        return {
          rgba: new Uint8Array([1, 2, 3, 255]),
          width: 1,
          height: 1,
          timestampSec,
        };
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => fakePipeline,
      postMessage: (ev) => events.push(ev),
    });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    events.length = 0;

    // 1. Start reprobe #1, interleave previewTrimFrame(0.5), then supersede with #2 and #3.
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 1,
      trimStartSec: 0.1,
      trimEndSec: 1.4,
      collapsingBars: false,
    });
    await reprobe1Started.promise;

    coordinator.handleMessage({ type: 'previewTrimFrame', timestampSec: 0.5 });
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 2,
      trimStartSec: 0.2,
      trimEndSec: 1.4,
      collapsingBars: false,
    });
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 3,
      trimStartSec: 0.3,
      trimEndSec: 1.4,
      collapsingBars: false,
    });

    reprobe1Gate.resolve();
    await coordinator.whenIdle();

    // #1 was cancelled in-flight, #2 was skipped entirely, previewTrimFrame ran, and only #3 emitted a result!
    expect(startedReprobeIds).toEqual([1, 3]);
    expect(previewTimestamps).toEqual([0.5]);
    expect(events.map((e) => e.type)).toEqual(['trimFramePreview', 'reprobeTrimResult']);
    expect(events[1]).toMatchObject({
      type: 'reprobeTrimResult',
      requestId: 3,
      trimStartSec: 0.3,
      trimEndSec: 1.4,
      autoCropTop: 40,
      autoCropBottom: 210,
    });

    // 2. Non-CANCELLED reprobe error emits stage: 'reprobe' with exact requestId.
    events.length = 0;
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 4,
      trimStartSec: 0.5,
      trimEndSec: 1.2,
      collapsingBars: false,
    });
    await coordinator.whenIdle();
    expect(events).toEqual([
      {
        type: 'error',
        code: 'INVALID_TRIM_RANGE',
        message: 'bad range',
        stage: 'reprobe',
        requestId: 4,
      },
    ]);

    // 3. Explicit cancel while a reprobe is in-flight emits cancelled and suppresses stale result.
    events.length = 0;
    const cancelReprobeStarted = createDeferred<void>();
    const cancelReprobeGate = createDeferred<void>();
    const cancelPipeline = makeFakePipeline({
      reprobeTrimRange: async (requestId, trimStartSec, trimEndSec, collapsingBars) => {
        cancelReprobeStarted.resolve();
        await cancelReprobeGate.promise;
        return {
          type: 'reprobeTrimResult',
          requestId,
          trimStartSec,
          trimEndSec,
          collapsingBars,
          autoCropTop: 32,
          autoCropBottom: 216,
          baseCropTop: 32,
          baseCropBottom: 216,
          envelopeExpanded: false,
          movingPairs: 3,
          totalPairs: 4,
          chromeTopStopReason: null,
          chromeBottomStopReason: null,
          staticBackground: {
            detected: false,
            coverageFraction: 0,
            bgSpatialStd: 0,
            foregroundFraction: 1,
          },
        };
      },
    });
    const cancelCoord = new WorkerCoordinator({
      initPipeline: async () => cancelPipeline,
      postMessage: (ev) => events.push(ev),
    });
    cancelCoord.handleMessage({ type: 'init' });
    await cancelCoord.whenIdle();
    events.length = 0;

    cancelCoord.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 10,
      trimStartSec: 0.1,
      trimEndSec: 1.2,
      collapsingBars: true,
    });
    await cancelReprobeStarted.promise;
    cancelCoord.handleMessage({ type: 'cancel' });
    cancelReprobeGate.resolve();
    await cancelCoord.whenIdle();
    expect(events).toEqual([{ type: 'cancelled' }]);
  });

  it('forwards collapsingBars in reprobeTrimRange and supersedes rapid toggles without dropping previewTrimFrame', async () => {
    const events: WorkerEvent[] = [];
    const toggle1Started = createDeferred<void>();
    const toggle1Gate = createDeferred<void>();
    const receivedCalls: Array<{ readonly requestId: number; readonly collapsingBars: boolean }> =
      [];
    const previewTimestamps: number[] = [];

    const fakePipeline = makeFakePipeline({
      reprobeTrimRange: async (
        requestId,
        trimStartSec,
        trimEndSec,
        collapsingBars,
        isCancelled,
      ) => {
        receivedCalls.push({ requestId, collapsingBars });
        if (requestId === 1) {
          toggle1Started.resolve();
          await toggle1Gate.promise;
          if (isCancelled()) {
            throw new PipelineError('CANCELLED', 'reprobe', 'superseded toggle');
          }
        }
        return {
          type: 'reprobeTrimResult',
          requestId,
          trimStartSec,
          trimEndSec,
          collapsingBars,
          autoCropTop: collapsingBars ? 104 : 56,
          autoCropBottom: collapsingBars ? 790 : 874,
          baseCropTop: 56,
          baseCropBottom: 874,
          envelopeExpanded: collapsingBars,
          movingPairs: 8,
          totalPairs: 10,
          chromeTopStopReason: null,
          chromeBottomStopReason: null,
          staticBackground: {
            detected: false,
            coverageFraction: 0,
            bgSpatialStd: 0,
            foregroundFraction: 1,
          },
        };
      },
      previewTrimFrame: async (timestampSec) => {
        previewTimestamps.push(timestampSec);
        return {
          rgba: new Uint8Array([9, 8, 7, 255]),
          width: 1,
          height: 1,
          timestampSec,
        };
      },
    });

    const coordinator = new WorkerCoordinator({
      initPipeline: async () => fakePipeline,
      postMessage: (ev) => events.push(ev),
    });

    coordinator.handleMessage({ type: 'init' });
    await coordinator.whenIdle();
    events.length = 0;

    // Toggle ON (#1), interleave previewTrimFrame(0.75), rapidly toggle OFF (#2) then ON (#3).
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 1,
      trimStartSec: 0,
      trimEndSec: 4.0,
      collapsingBars: true,
    });
    await toggle1Started.promise;

    coordinator.handleMessage({ type: 'previewTrimFrame', timestampSec: 0.75 });
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 2,
      trimStartSec: 0,
      trimEndSec: 4.0,
      collapsingBars: false,
    });
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 3,
      trimStartSec: 0,
      trimEndSec: 4.0,
      collapsingBars: true,
    });

    toggle1Gate.resolve();
    await coordinator.whenIdle();

    expect(receivedCalls).toEqual([
      { requestId: 1, collapsingBars: true },
      { requestId: 3, collapsingBars: true },
    ]);
    expect(previewTimestamps).toEqual([0.75]);
    expect(events).toHaveLength(2);
    expect(events[0]?.type).toBe('trimFramePreview');
    expect(events[1]).toMatchObject({
      type: 'reprobeTrimResult',
      requestId: 3,
      collapsingBars: true,
      autoCropTop: 104,
      autoCropBottom: 790,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: true,
    });

    // Subsequent toggle OFF (#4) forwards collapsingBars: false cleanly.
    events.length = 0;
    coordinator.handleMessage({
      type: 'reprobeTrimRange',
      requestId: 4,
      trimStartSec: 0,
      trimEndSec: 4.0,
      collapsingBars: false,
    });
    await coordinator.whenIdle();
    expect(receivedCalls[receivedCalls.length - 1]).toEqual({
      requestId: 4,
      collapsingBars: false,
    });
    expect(events[0]).toMatchObject({
      type: 'reprobeTrimResult',
      requestId: 4,
      collapsingBars: false,
      autoCropTop: 56,
      autoCropBottom: 874,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: false,
    });
  });
});
