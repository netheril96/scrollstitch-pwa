import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

import {
  ERROR_CODES,
  type EncodeCompleteEvent,
  type ProbeResultEvent,
  type StitchCompleteEvent,
  type WorkerEvent,
  type WorkerRequest,
} from '../../web/src/protocol.ts';
import {
  formatBytes,
  formatDurationSec,
  formatErrorMessage,
  formatMs,
} from '../../web/src/ui/format.ts';
import {
  UiSessionController,
  type StitchWorkerLike,
} from '../../web/src/ui/session.ts';
import {
  downloadTextFile,
  loadOutputFileFromOpfs,
  shareOrDownloadFile,
  type DownloadAnchorLike,
  type ShareEnvironment,
} from '../../web/src/ui/share.ts';
import {
  DEFAULT_MAX_TILE_DEVICE_PX,
  MAX_TILE_DEVICE_PIXELS,
  computeTileLayout,
  computeVisibleTileRange,
  isTilePaintValid,
  mapSeamYToCssY,
  mapSeamYToTileCssY,
} from '../../web/src/ui/tile-math.ts';
import { FakeOpfsSystem } from './fake-opfs.ts';

const thisDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(thisDir, '../..');

describe('tile-math virtualization & coordinate mapping', () => {
  it('computes safe tile layouts for normal iPhone, 100k px ultra-tall, and 3x/4x DPR stress cases', () => {
    const cases: Array<{
      label: string;
      w: number;
      h: number;
      cssW: number;
      dpr: number;
    }> = [
      { label: 'normal iPhone 3x', w: 1170, h: 8_000, cssW: 390, dpr: 3 },
      { label: 'ultra-tall 100k px 3x', w: 1170, h: 100_000, cssW: 390, dpr: 3 },
      { label: '4k wide 4x DPR', w: 3840, h: 50_000, cssW: 1200, dpr: 4 },
      { label: 'tiny 64x64', w: 64, h: 64, cssW: 360, dpr: 2 },
      { label: 'single row 120x1', w: 120, h: 1, cssW: 360, dpr: 2 },
    ];

    for (const tc of cases) {
      const layout = computeTileLayout(tc.w, tc.h, tc.cssW, tc.dpr);
      expect(layout.tiles.length, tc.label).toBeGreaterThan(0);

      let expectedRow = 0;
      let cssAccum = 0;
      for (let i = 0; i < layout.tiles.length; i++) {
        const tile = layout.tiles[i]!;
        expect(tile.tileIndex, tc.label).toBe(i);
        expect(tile.startRow, tc.label).toBe(expectedRow);
        expect(tile.rowCount, tc.label).toBeGreaterThan(0);
        expect(tile.targetDeviceHeight, tc.label).toBeLessThanOrEqual(DEFAULT_MAX_TILE_DEVICE_PX);
        expect(tile.targetDeviceWidth * tile.targetDeviceHeight, tc.label).toBeLessThanOrEqual(
          MAX_TILE_DEVICE_PIXELS,
        );
        expect(Math.abs(tile.cssTop - cssAccum), tc.label).toBeLessThan(1e-6);

        expectedRow += tile.rowCount;
        cssAccum += tile.cssHeight;
      }

      expect(expectedRow, tc.label).toBe(tc.h);
      expect(Math.abs(cssAccum - layout.totalPreviewCssHeight), tc.label).toBeLessThan(1e-4);
    }

    // Zero / invalid dims fail open to empty layout.
    expect(computeTileLayout(0, 100, 360, 2).tiles).toEqual([]);
    expect(computeTileLayout(100, 0, 360, 2).tiles).toEqual([]);
  });

  it('maps full-res seam Y to exact global and per-tile CSS Y coordinates', () => {
    const layout = computeTileLayout(1170, 25_000, 390, 3);
    expect(layout.tiles.length).toBeGreaterThan(5);

    expect(mapSeamYToCssY(0, layout.stitchedHeight, layout.totalPreviewCssHeight)).toBe(0);
    expect(
      mapSeamYToCssY(layout.stitchedHeight, layout.stitchedHeight, layout.totalPreviewCssHeight),
    ).toBeCloseTo(layout.totalPreviewCssHeight, 6);
    expect(
      mapSeamYToCssY(layout.stitchedHeight / 2, layout.stitchedHeight, layout.totalPreviewCssHeight),
    ).toBeCloseTo(layout.totalPreviewCssHeight / 2, 6);

    // Every tile's local CSS Y plus tile.cssTop must match global mapSeamYToCssY!
    for (const tile of layout.tiles) {
      const midY = tile.startRow + tile.rowCount / 2;
      const localY = mapSeamYToTileCssY(midY, tile);
      expect(localY).not.toBeNull();
      const globalY = mapSeamYToCssY(midY, layout.stitchedHeight, layout.totalPreviewCssHeight);
      expect(tile.cssTop + localY!).toBeCloseTo(globalY, 5);

      // Out-of-tile coordinates return null.
      if (tile.startRow > 0) {
        expect(mapSeamYToTileCssY(tile.startRow - 1, tile)).toBeNull();
      }
      expect(mapSeamYToTileCssY(tile.startRow + tile.rowCount + 1, tile)).toBeNull();
    }
  });

  it('computes visible tile render and release sets with overscan clamped to [0, totalTiles - 1]', () => {
    expect(computeVisibleTileRange([], 5, 1)).toEqual({
      toRender: [],
      toRelease: [0, 1, 2, 3, 4],
    });
    expect(computeVisibleTileRange([0], 5, 1)).toEqual({
      toRender: [0, 1],
      toRelease: [2, 3, 4],
    });
    expect(computeVisibleTileRange([4], 5, 1)).toEqual({
      toRender: [3, 4],
      toRelease: [0, 1, 2],
    });
    expect(computeVisibleTileRange([4, 5], 10, 1)).toEqual({
      toRender: [3, 4, 5, 6],
      toRelease: [0, 1, 2, 7, 8, 9],
    });
    expect(computeVisibleTileRange([-1, 100, 2], 5, 1)).toEqual({
      toRender: [1, 2, 3],
      toRelease: [0, 4],
    });
    expect(computeVisibleTileRange([0], 0, 1)).toEqual({
      toRender: [],
      toRelease: [],
    });
  });

  it('rejects unrequested or dimension-mismatched tiles in isTilePaintValid', () => {
    const layout = computeTileLayout(1170, 8000, 390, 3);
    const slot = layout.tiles[0]!;

    expect(
      isTilePaintValid(slot, true, slot.targetDeviceWidth, slot.targetDeviceHeight),
    ).toBe(true);
    expect(
      isTilePaintValid(slot, false, slot.targetDeviceWidth, slot.targetDeviceHeight),
    ).toBe(false);
    expect(
      isTilePaintValid(undefined, true, slot.targetDeviceWidth, slot.targetDeviceHeight),
    ).toBe(false);
    expect(
      isTilePaintValid(slot, true, slot.targetDeviceWidth - 1, slot.targetDeviceHeight),
    ).toBe(false);
    expect(
      isTilePaintValid(slot, true, slot.targetDeviceWidth, slot.targetDeviceHeight + 1),
    ).toBe(false);
  });
});

describe('Web Share Level 2, OPFS typed File wrapper, and download fallback', () => {
  function createFakeDownloadEnv(): {
    readonly env: ShareEnvironment;
    readonly clicks: Array<{ href: string; download: string; removed: boolean }>;
    readonly revoked: string[];
  } {
    const clicks: Array<{ href: string; download: string; removed: boolean }> = [];
    const revoked: string[] = [];
    let nextUrlId = 1;

    const env: ShareEnvironment = {
      document: {
        body: {
          appendChild: () => {},
        },
        createElement: () => {
          const record = { href: '', download: '', removed: false };
          const anchor: DownloadAnchorLike = {
            get href() {
              return record.href;
            },
            set href(v: string) {
              record.href = v;
            },
            get download() {
              return record.download;
            },
            set download(v: string) {
              record.download = v;
            },
            click: () => {
              clicks.push(record);
            },
            remove: () => {
              record.removed = true;
            },
          };
          return anchor;
        },
      },
      urlApi: {
        createObjectURL: () => `blob:scrollstitch-${nextUrlId++}`,
        revokeObjectURL: (url: string) => {
          revoked.push(url);
        },
      },
      scheduleRevoke: (fn) => fn(),
    };

    return { env, clicks, revoked };
  }

  it('invokes navigator.share synchronously when canShare returns true, and swallows AbortError', async () => {
    const file = new File([new Uint8Array([137, 80, 78, 71])], 'scrollstitch-120x440.png', {
      type: 'image/png',
    });

    let shareInvokedSynchronously = false;
    let sharedFiles: File[] | undefined;
    const sharePromise = shareOrDownloadFile(file, {
      navigator: {
        canShare: (data) => Boolean(data?.files && data.files.length === 1),
        share: async (data) => {
          shareInvokedSynchronously = true;
          sharedFiles = data?.files;
        },
      },
    });
    // Must have entered navigator.share BEFORE awaiting the returned promise (iOS user activation!).
    expect(shareInvokedSynchronously).toBe(true);
    expect(await sharePromise).toEqual({ outcome: 'shared' });
    expect(sharedFiles).toEqual([file]);

    // User cancelling the share sheet throws AbortError -> cleanly returns { outcome: 'cancelled' }.
    const abortResult = await shareOrDownloadFile(file, {
      navigator: {
        canShare: () => true,
        share: async () => {
          throw new DOMException('User cancelled share', 'AbortError');
        },
      },
    });
    expect(abortResult).toEqual({ outcome: 'cancelled' });

    // Non-AbortError propagates so UI can inform the user.
    await expect(
      shareOrDownloadFile(file, {
        navigator: {
          canShare: () => true,
          share: async () => {
            throw new DOMException('Share denied', 'NotAllowedError');
          },
        },
      }),
    ).rejects.toMatchObject({ name: 'NotAllowedError' });
  });

  it('falls back to <a download> and revokes Object URL when canShare is false or unavailable', async () => {
    const file = new File([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], 'scrollstitch-120x440.jpg', {
      type: 'image/jpeg',
    });

    const { env, clicks, revoked } = createFakeDownloadEnv();
    const res = await shareOrDownloadFile(file, {
      ...env,
      navigator: {
        canShare: () => false,
        share: async () => {
          throw new Error('share must not be called when canShare returns false');
        },
      },
    });

    expect(res).toEqual({ outcome: 'downloaded' });
    expect(clicks).toHaveLength(1);
    expect(clicks[0]).toEqual({
      href: 'blob:scrollstitch-1',
      download: 'scrollstitch-120x440.jpg',
      removed: true,
    });
    expect(revoked).toEqual(['blob:scrollstitch-1']);

    // Text/JSON download helper works identically and revokes URL.
    downloadTextFile('scrollstitch-diagnostics.json', '{"schemaVersion":1}', 'application/json', env);
    expect(clicks).toHaveLength(2);
    expect(clicks[1]?.download).toBe('scrollstitch-diagnostics.json');
    expect(revoked).toEqual(['blob:scrollstitch-1', 'blob:scrollstitch-2']);
  });

  it('wraps empty-MIME OPFS File zero-copy with explicit MIME type and suggested filename', async () => {
    const sys = new FakeOpfsSystem();
    const payload = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3]);
    sys.seedFile('jobs/job-42/output-2.png', payload);

    const root = await sys.createEnvironment().getDirectory();
    const wrapped = await loadOutputFileFromOpfs(
      'job-42',
      'output-2.png',
      'scrollstitch-1170x8000.png',
      'image/png',
      root,
    );

    expect(wrapped.name).toBe('scrollstitch-1170x8000.png');
    expect(wrapped.type).toBe('image/png');
    expect(wrapped.size).toBe(payload.length);
    expect(new Uint8Array(await wrapped.arrayBuffer())).toEqual(payload);
  });
});

describe('formatters, exhaustive error mapping, and strict CSP style hygiene', () => {
  it('maps every ErrorCode exhaustively to actionable user messages', () => {
    for (const code of ERROR_CODES) {
      const msg = formatErrorMessage(code);
      expect(msg.length, `Missing message for ${code}`).toBeGreaterThan(10);
    }

    expect(formatErrorMessage('JPEG_DIMENSION_LIMIT_EXCEEDED')).toMatch(/PNG|scale/i);
    expect(formatErrorMessage('STORAGE_UNAVAILABLE')).toMatch(/Private Browsing/i);
    expect(formatErrorMessage('UNSUPPORTED_BROWSER')).toMatch(/iOS 16\.4/i);
    expect(formatErrorMessage('DECODE_ERROR', 'codec reset')).toContain('(codec reset)');

    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2.0 KB');
    expect(formatBytes(3 * 1024 * 1024)).toBe('3.00 MB');
    expect(formatDurationSec(12.34)).toBe('12.3s');
    expect(formatDurationSec(75.5)).toBe('1:15.5');
    expect(formatMs(42)).toBe('42 ms');
    expect(formatMs(1500)).toBe('1.50 s');
  });

  it('contains zero inline style attributes or setAttribute("style", ...) calls in web/src/ui/', async () => {
    const uiDir = path.resolve(repoRoot, 'web/src/ui');
    const entries = await fs.readdir(uiDir);
    for (const name of entries) {
      if (!name.endsWith('.ts')) continue;
      const source = await fs.readFile(path.join(uiDir, name), 'utf8');
      expect(source, `${name} must not call setAttribute('style', ...)`).not.toMatch(
        /setAttribute\s*\(\s*['"]style['"]/u,
      );
      expect(source, `${name} must not embed inline style="..." HTML`).not.toMatch(
        /\bstyle\s*=\s*["'][^"']+["']/u,
      );
    }
  });
});

class FakeWorker implements StitchWorkerLike {
  readonly posted: WorkerRequest[] = [];
  terminated = false;

  private messageListeners: Array<(event: { readonly data: WorkerEvent }) => void> = [];
  private errorListeners: Array<(event: { readonly message?: string }) => void> = [];

  postMessage(message: WorkerRequest): void {
    this.posted.push(message);
  }

  addEventListener(type: 'message', listener: (event: { readonly data: WorkerEvent }) => void): void;
  addEventListener(type: 'error', listener: (event: { readonly message?: string }) => void): void;
  addEventListener(
    type: 'message' | 'error',
    listener:
      | ((event: { readonly data: WorkerEvent }) => void)
      | ((event: { readonly message?: string }) => void),
  ): void {
    if (type === 'message') {
      this.messageListeners.push(listener as (event: { readonly data: WorkerEvent }) => void);
    } else {
      this.errorListeners.push(listener as (event: { readonly message?: string }) => void);
    }
  }

  terminate(): void {
    this.terminated = true;
  }

  emit(event: WorkerEvent): void {
    for (const l of this.messageListeners) {
      l({ data: event });
    }
  }

  emitError(message: string): void {
    for (const l of this.errorListeners) {
      l({ message });
    }
  }
}

function makeProbeEvent(): ProbeResultEvent {
  return {
    type: 'probeResult',
    width: 120,
    height: 240,
    durationSec: 2.0,
    autoCropTop: 32,
    autoCropBottom: 216,
    movingPairs: 5,
    totalPairs: 5,
    autoTrimStartSec: 0,
    autoTrimEndSec: 2.0,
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
    previewRgba: new Uint8Array(16),
    previewWidth: 2,
    previewHeight: 2,
  };
}

function makeStitchEvent(width = 120, height = 440): StitchCompleteEvent {
  return {
    type: 'stitchComplete',
    stitchedWidth: width,
    stitchedHeight: height,
    seams: [],
    trace: [],
    stats: {
      framesProcessed: 10,
      framesSkipped: 2,
      confidentMatches: 8,
      gapCount: 0,
      upwardCorrections: 0,
      outputWidth: width,
      outputHeight: height,
      stripBytesWritten: 32 + width * height * 3,
      meanConfidence: 0.96,
    },
    staticBackground: {
      detected: false,
      coverageFraction: 0,
      bgSpatialStd: 0,
      foregroundFraction: 1,
    },
    backgroundMode: 'crossfade',
    stitchBreakdown: {
      decodeDrawMs: 30,
      getImageDataMs: 12,
      wasmMatchMs: 25,
      opfsWriteMs: 13,
    },
    opfsStripBytes: 32 + width * height * 3,
    wasmMemoryBytes: 65536,
    probeMs: 20,
    stitchMs: 80,
  };
}

function makeEncodeEvent(
  gen: number,
  mimeType: 'image/png' | 'image/jpeg',
  width: number,
  height: number,
): EncodeCompleteEvent {
  const ext = mimeType === 'image/png' ? 'png' : 'jpg';
  return {
    type: 'encodeComplete',
    jobId: 'job-1',
    generation: gen,
    opfsFilename: `output-${gen}.${ext}`,
    suggestedName: `scrollstitch-${width}x${height}.${ext}`,
    mimeType,
    width,
    height,
    bytesWritten: 2048,
    encodeMs: 15,
    opfsOutputBytes: 2048,
    wasmMemoryBytes: 65536,
  };
}

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve();
  await Promise.resolve();
}

describe('UiSessionController headless state & race tests', () => {
  it('supersedes rapid re-encodes (JPEG -> Half -> PNG), ignores stale encodeComplete and stale OPFS loads, and only enables export for latest output', async () => {
    const workers: FakeWorker[] = [];
    const pendingLoads: Array<{
      filename: string;
      resolve: (file: File) => void;
    }> = [];

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async (_jobId, filename, suggestedName, mimeType) => {
        return await new Promise<File>((resolve) => {
          pendingLoads.push({
            filename,
            resolve: (f) => resolve(f),
          });
          void suggestedName;
          void mimeType;
        });
      },
    });

    // Probe -> Stitch -> initial PNG complete.
    controller.startProbe(new File([new Uint8Array([1])], 'rec.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit(makeProbeEvent());
    controller.startStitch({ cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 });
    w.emit(makeStitchEvent(120, 440));
    w.emit(makeEncodeEvent(1, 'image/png', 120, 440));
    expect(pendingLoads).toHaveLength(1);
    const stalePngLoad = pendingLoads[0]!;

    // Before initial PNG OPFS load resolves, user rapidly switches: JPEG -> Half -> PNG!
    w.posted.length = 0;
    controller.setExportFormat('jpeg');
    controller.setScalePreset('half');
    controller.setExportFormat('png');

    // Verify cancels were issued before superseded re-encodes.
    expect(w.posted.map((r) => r.type)).toEqual([
      'reencode',
      'cancel',
      'reencode',
      'cancel',
      'reencode',
    ]);
    expect(controller.getSnapshot().isEncoding).toBe(true);
    expect(controller.getSnapshot().canExport).toBe(false);

    // Late resolution of the initial PNG OPFS load must be ignored!
    stalePngLoad.resolve(new File([new Uint8Array([1])], 'stale.png', { type: 'image/png' }));
    await flushMicrotasks();
    expect(controller.getSnapshot().readyOutputFile).toBeNull();
    expect(controller.getSnapshot().canExport).toBe(false);

    // Stale JPEG full encodeComplete arriving before cancel ack must be ignored!
    w.emit(makeEncodeEvent(2, 'image/jpeg', 120, 440));
    expect(controller.getSnapshot().isEncoding).toBe(true);
    expect(pendingLoads).toHaveLength(1);

    // Cancel ack clears superseded flag while keeping isEncoding true for the active PNG half re-encode.
    w.emit({ type: 'cancelled' });
    expect(controller.getSnapshot().isEncoding).toBe(true);

    // Stale JPEG half encodeComplete still rejected by mimeType mismatch!
    w.emit(makeEncodeEvent(3, 'image/jpeg', 60, 220));
    expect(controller.getSnapshot().isEncoding).toBe(true);
    expect(pendingLoads).toHaveLength(1);

    // Final PNG half encodeComplete accepted!
    w.emit(makeEncodeEvent(4, 'image/png', 60, 220));
    expect(controller.getSnapshot().isEncoding).toBe(false);
    expect(pendingLoads).toHaveLength(2);

    const latestFile = new File([new Uint8Array([9, 9])], 'scrollstitch-60x220.png', {
      type: 'image/png',
    });
    pendingLoads[1]!.resolve(latestFile);
    await flushMicrotasks();
    expect(controller.getSnapshot().readyOutputFile).toBe(latestFile);
    expect(controller.getSnapshot().canExport).toBe(true);
  });

  it('leaving Result view while re-encode or OPFS load is in flight prevents stale view yanks or spurious errors', async () => {
    const workers: FakeWorker[] = [];
    let rejectPendingLoad: (err: Error) => void = () => {};

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async () =>
        await new Promise<File>((_res, rej) => {
          rejectPendingLoad = rej;
        }),
    });

    controller.startProbe(new File([new Uint8Array([1])], 'rec.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit(makeProbeEvent());
    controller.startStitch({ cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 });
    w.emit(makeStitchEvent(120, 440));
    w.emit(makeEncodeEvent(1, 'image/png', 120, 440));

    // Start a re-encode, then immediately reopen Crop Editor.
    controller.setExportFormat('jpeg');
    w.posted.length = 0;
    controller.reopenCropEditor();
    expect(controller.getSnapshot().view).toBe('review');
    expect(w.posted).toContainEqual({ type: 'cancel' });

    // Stale OPFS load rejection and stale encode error must NOT surface errors or yank view!
    rejectPendingLoad(new Error('File removed during purge'));
    await flushMicrotasks();
    w.emit({ type: 'error', code: 'ENCODE_ERROR', message: 'stale', stage: 'encode' });
    w.emit(makeEncodeEvent(2, 'image/jpeg', 120, 440));
    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().errorMessage).toBeNull();

    // Resetting to picker cancels cleanly and ignores late trim previews.
    controller.resetToPicker();
    expect(controller.getSnapshot().view).toBe('picker');
  });

  it('keeps Result view intact on JPEG_DIMENSION_LIMIT_EXCEEDED and recovers cleanly when switching to PNG or half scale', async () => {
    const workers: FakeWorker[] = [];
    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async (_jobId, _fn, name, mime) =>
        new File([new Uint8Array([1, 2, 3])], name, { type: mime }),
    });

    controller.startProbe(new File([new Uint8Array([1])], 'tall.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit(makeProbeEvent());
    controller.startStitch({ cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 });
    w.emit(makeStitchEvent(120, 70_000));
    w.emit(makeEncodeEvent(1, 'image/png', 120, 70_000));
    await flushMicrotasks();

    // Switch to JPEG at full scale -> worker reports JPEG_DIMENSION_LIMIT_EXCEEDED.
    controller.setExportFormat('jpeg');
    w.emit({
      type: 'error',
      code: 'JPEG_DIMENSION_LIMIT_EXCEEDED',
      message: '70000 > 65535',
      stage: 'encode',
    });

    expect(controller.getSnapshot().view).toBe('result');
    expect(controller.getSnapshot().stitchResult?.stitchedHeight).toBe(70_000);
    expect(controller.getSnapshot().isEncoding).toBe(false);
    expect(controller.getSnapshot().errorMessage).toMatch(/65,535|PNG|scale/i);

    // Recover by switching scale to half (35,000 <= 65,535).
    controller.setScalePreset('half');
    expect(controller.getSnapshot().errorMessage).toBeNull();
    w.emit(makeEncodeEvent(2, 'image/jpeg', 60, 35_000));
    await flushMicrotasks();
    expect(controller.getSnapshot().canExport).toBe(true);
    expect(controller.getSnapshot().readyOutputFile?.type).toBe('image/jpeg');
  });

  it('terminates broken worker on init failure or uncaught worker error and spawns a fresh worker on retry', () => {
    const workers: FakeWorker[] = [];
    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
    });

    // 1. Init error terminates worker #1.
    controller.startProbe(new File([new Uint8Array([1])], 'a.mov'));
    expect(workers).toHaveLength(1);
    workers[0]!.emit({
      type: 'error',
      code: 'STORAGE_UNAVAILABLE',
      message: 'private mode',
      stage: 'init',
    });
    expect(workers[0]!.terminated).toBe(true);
    expect(controller.getSnapshot().view).toBe('picker');

    // Next action spawns worker #2 and sends fresh init!
    controller.startProbe(new File([new Uint8Array([2])], 'b.mov'));
    expect(workers).toHaveLength(2);
    expect(workers[1]!.posted[0]).toEqual({ type: 'init' });

    // 2. Uncaught worker error terminates worker #2.
    workers[1]!.emitError('Out of memory');
    expect(workers[1]!.terminated).toBe(true);
    expect(controller.getSnapshot().errorMessage).toContain('Out of memory');

    // Retry spawns worker #3 cleanly!
    controller.startProbe(new File([new Uint8Array([3])], 'c.mov'));
    expect(workers).toHaveLength(3);
    workers[2]!.emit({ type: 'ready' });
    expect(workers[2]!.posted.map((r) => r.type)).toEqual(['init', 'probe']);
  });

  it('does not clear isEncoding or overwrite outputMetaText on a preview tile error while encoding', () => {
    const workers: FakeWorker[] = [];
    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
    });

    controller.startProbe(new File([new Uint8Array([1])], 'rec.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit(makeProbeEvent());
    controller.startStitch({ cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 });
    w.emit(makeStitchEvent(120, 440));

    const metaBefore = controller.getSnapshot().outputMetaText;
    expect(controller.getSnapshot().isEncoding).toBe(true);

    // Tile error arrives while Stage 2 PNG encode is still running.
    w.emit({
      type: 'error',
      code: 'STORAGE_IO_ERROR',
      message: 'tile read failed',
      stage: 'tile',
    });

    expect(controller.getSnapshot().errorMessage).toContain('tile read failed');
    expect(controller.getSnapshot().isEncoding).toBe(true);
    expect(controller.getSnapshot().outputMetaText).toBe(metaBefore);
  });

  it('preserves state on BFCache pagehide (persisted: true) and disposes cleanly on real teardown (persisted: false)', () => {
    const workers: FakeWorker[] = [];
    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
    });

    controller.startProbe(new File([new Uint8Array([1])], 'rec.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });

    const tokenBefore = controller.getOpfsLoadToken();
    controller.handlePageHide(true);
    expect(w.posted).not.toContainEqual({ type: 'dispose' });
    expect(controller.getOpfsLoadToken()).toBe(tokenBefore);

    controller.handlePageHide(false);
    expect(w.posted).toContainEqual({ type: 'dispose' });
    expect(controller.getOpfsLoadToken()).toBeGreaterThan(tokenBefore);
  });

  it('notifies state transition to review/result strictly before mounting CropEditor or TiledPreview', () => {
    const workers: FakeWorker[] = [];
    const callOrder: string[] = [];

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      callbacks: {
        onStateChange: (snap) => callOrder.push(`state:${snap.view}`),
        onProbeReady: () => callOrder.push('mount:crop'),
        onMountPreview: () => callOrder.push('mount:preview'),
      },
    });

    controller.startProbe(new File([new Uint8Array([1])], 'rec.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    callOrder.length = 0;

    w.emit(makeProbeEvent());
    expect(callOrder).toEqual(['state:review', 'mount:crop']);

    callOrder.length = 0;
    controller.startStitch({ cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 });
    callOrder.length = 0;

    w.emit(makeStitchEvent(120, 440));
    expect(callOrder).toEqual(['state:result', 'mount:preview']);

    callOrder.length = 0;
    controller.reopenCropEditor();
    expect(callOrder).toEqual(['state:review', 'mount:crop']);
  });
});
