import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';

import { buildDiagnosticBundle } from '../../web/src/debug.ts';
import {
  ERROR_CODES,
  type CollapsingEnvelopeTelemetry,
  type EncodeCompleteEvent,
  type FrameTraceSample,
  type ProbeResultEvent,
  type ReprobeTrimResultEvent,
  type SeamRecord,
  type StitchCompleteEvent,
  type WorkerEvent,
  type WorkerRequest,
} from '../../web/src/protocol.ts';
import {
  computeSparklineGeometry,
  summarizeSeamMetrics,
} from '../../web/src/ui/debug-math.ts';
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
      expect(Number.isInteger(layout.totalPreviewCssHeight), tc.label).toBe(true);
      expect(layout.totalPreviewCssHeight, tc.label).toBeGreaterThanOrEqual(0);
      for (let i = 0; i < layout.tiles.length; i++) {
        const tile = layout.tiles[i]!;
        expect(tile.tileIndex, tc.label).toBe(i);
        expect(tile.startRow, tc.label).toBe(expectedRow);
        expect(tile.rowCount, tc.label).toBeGreaterThan(0);
        expect(tile.targetDeviceHeight, tc.label).toBeLessThanOrEqual(DEFAULT_MAX_TILE_DEVICE_PX);
        expect(tile.targetDeviceWidth * tile.targetDeviceHeight, tc.label).toBeLessThanOrEqual(
          MAX_TILE_DEVICE_PIXELS,
        );
        expect(Number.isInteger(tile.cssTop), tc.label).toBe(true);
        expect(Number.isInteger(tile.cssHeight), tc.label).toBe(true);
        expect(tile.cssTop, tc.label).toBe(cssAccum);

        expectedRow += tile.rowCount;
        cssAccum += tile.cssHeight;
      }

      expect(expectedRow, tc.label).toBe(tc.h);
      expect(cssAccum, tc.label).toBe(layout.totalPreviewCssHeight);
    }

    // Zero / sub-pixel / invalid dims fail open to empty layout.
    expect(computeTileLayout(0, 100, 360, 2).tiles).toEqual([]);
    expect(computeTileLayout(100, 0, 360, 2).tiles).toEqual([]);
    expect(computeTileLayout(0.5, 100, 360, 2).tiles).toEqual([]);
    expect(computeTileLayout(100, 0.5, 360, 2).tiles).toEqual([]);
    expect(computeTileLayout(Number.NaN, 100, 360, 2).tiles).toEqual([]);
  });

  it('guarantees exact integer shared CSS tile edges across exhaustive (w, h, cssWidth, dpr) sweeps', () => {
    const assertIntegerSharedEdges = (
      w: number,
      h: number,
      cssW: number,
      dpr: number,
      maxTileDevicePx?: number,
    ): void => {
      const label = `${w}x${h} @ cssW=${cssW} dpr=${dpr}${maxTileDevicePx ? ` maxPx=${maxTileDevicePx}` : ''}`;
      const layout = computeTileLayout(w, h, cssW, dpr, maxTileDevicePx);
      expect(layout.tiles.length, label).toBeGreaterThan(0);
      expect(Number.isInteger(layout.totalPreviewCssHeight), label).toBe(true);
      expect(layout.totalPreviewCssHeight, label).toBeGreaterThanOrEqual(0);
      expect(layout.tiles[0]!.cssTop, label).toBe(0);

      for (let i = 0; i < layout.tiles.length; i++) {
        const slot = layout.tiles[i]!;
        expect(Number.isInteger(slot.cssTop), label).toBe(true);
        expect(Number.isInteger(slot.cssHeight), label).toBe(true);
        expect(slot.cssTop, label).toBeGreaterThanOrEqual(0);
        expect(slot.cssHeight, label).toBeGreaterThanOrEqual(0);
        expect(slot.targetDeviceHeight, label).toBeLessThanOrEqual(
          maxTileDevicePx ?? DEFAULT_MAX_TILE_DEVICE_PX,
        );
        expect(slot.targetDeviceWidth * slot.targetDeviceHeight, label).toBeLessThanOrEqual(
          MAX_TILE_DEVICE_PIXELS,
        );
        if (i + 1 < layout.tiles.length) {
          const next = layout.tiles[i + 1]!;
          expect(slot.cssTop + slot.cssHeight, label).toBe(next.cssTop);
        }
      }

      const last = layout.tiles[layout.tiles.length - 1]!;
      expect(last.cssTop + last.cssHeight, label).toBe(layout.totalPreviewCssHeight);
    };

    // 1. Real iPhone 16 Pro stitched height (1206x7143) across cssPreviewWidth = 340..420 & dpr = 1, 2, 3.
    for (const dpr of [1, 2, 3]) {
      for (let cssW = 340; cssW <= 420; cssW++) {
        assertIntegerSharedEdges(1206, 7143, cssW, dpr);
      }
      // Sub-pixel viewport widths reported by mobile browsers.
      for (const fracCssW of [375.5, 390.25, 393.33, 414.75]) {
        assertIntegerSharedEdges(1206, 7143, fracCssW, dpr);
      }
    }

    // 2. Extreme narrow, tall, short, prime, and small-max-tile-px combinations.
    const extremeDims: Array<readonly [number, number]> = [
      [1, 5000],
      [2, 7143],
      [17, 12345],
      [402, 874],
      [402, 65535],
      [403, 7143],
      [1179, 9973],
      [1206, 1],
      [1206, 3],
      [1206, 100000],
      [1290, 15437],
      [4000, 1],
      [10000, 1],
    ];
    for (const [w, h] of extremeDims) {
      for (const cssW of [1, 123, 360, 393, 1280]) {
        for (const dpr of [1, 2, 3]) {
          assertIntegerSharedEdges(w, h, cssW, dpr);
        }
      }
    }

    // High tile-count sweep with tight maxTileDevicePx.
    assertIntegerSharedEdges(1206, 7143, 393, 3, 64);
    assertIntegerSharedEdges(402, 12000, 361, 2, 128);
  });

  it('emits strictly integer top/height pixel strings with zero gaps from TiledPreview.mount()', async () => {
    interface FakeElement {
      readonly tagName: string;
      className: string;
      readonly dataset: Record<string, string>;
      readonly style: Record<string, string>;
      readonly classList: {
        add: (...names: string[]) => void;
        remove: (...names: string[]) => void;
      };
      clientWidth: number;
      width: number;
      height: number;
      readonly children: FakeElement[];
      textContent: string;
      append: (...nodes: FakeElement[]) => void;
      addEventListener: () => void;
    }

    const createFakeElement = (tag: string, viewportWidthRef: { value: number }): FakeElement => {
      const classes = new Set<string>();
      const children: FakeElement[] = [];
      let text = '';
      const el: FakeElement = {
        tagName: tag.toUpperCase(),
        get className() {
          return Array.from(classes).join(' ');
        },
        set className(v: string) {
          classes.clear();
          for (const part of v.split(/\s+/u)) {
            if (part) classes.add(part);
          }
        },
        dataset: {},
        style: {},
        classList: {
          add: (...names: string[]) => {
            for (const n of names) classes.add(n);
          },
          remove: (...names: string[]) => {
            for (const n of names) classes.delete(n);
          },
        },
        get clientWidth() {
          return classes.has('tiled-viewport') ? viewportWidthRef.value : 0;
        },
        set clientWidth(v: number) {
          if (classes.has('tiled-viewport')) {
            viewportWidthRef.value = v;
          }
        },
        width: 0,
        height: 0,
        children,
        get textContent() {
          return text;
        },
        set textContent(v: string) {
          text = v;
          if (v === '') {
            children.length = 0;
          }
        },
        append: (...nodes: FakeElement[]) => {
          children.push(...nodes);
        },
        addEventListener: () => {},
      };
      return el;
    };

    // Dynamic specifier avoids pulling DOM-only types into tsconfig.node.json while exercising the real module.
    // Hoisted before global stubbing so the document/window stub window is strictly synchronous.
    const tiledPreviewModulePath = '../../web/src/ui/tiled-preview.ts';
    const mod = (await import(tiledPreviewModulePath)) as {
      TiledPreview: new (callbacks: {
        readonly onRequestTile: (
          tileIndex: number,
          startRow: number,
          rowCount: number,
          targetWidth: number,
        ) => void;
      }) => {
        readonly element: FakeElement;
        mount: (
          stitchedWidth: number,
          stitchedHeight: number,
          seams: readonly SeamRecord[],
          debugEnabled: boolean,
        ) => void;
        clear: () => void;
      };
    };

    const g = globalThis as Record<string, unknown>;
    const hadDocument = Object.prototype.hasOwnProperty.call(g, 'document');
    const prevDocument = g.document;
    const hadWindow = Object.prototype.hasOwnProperty.call(g, 'window');
    const prevWindow = g.window;

    const viewportWidthRef = { value: 393 };
    const windowStub = { devicePixelRatio: 3 };
    g.document = {
      createElement: (tag: string) => createFakeElement(tag, viewportWidthRef),
    };
    g.window = windowStub;

    try {
      const requestedTiles: number[] = [];
      const preview = new mod.TiledPreview({
        onRequestTile: (tileIndex) => {
          requestedTiles.push(tileIndex);
        },
      });

      const mountCases: Array<readonly [number, number, number, number]> = [
        [1206, 7143, 340, 1],
        [1206, 7143, 375, 2],
        [1206, 7143, 390, 3],
        [1206, 7143, 393, 3],
        [1206, 7143, 414, 3],
        [1206, 7143, 420, 2],
        [1170, 25000, 390, 3],
        [402, 8740, 361, 2],
      ];

      const intPxRe = /^\d+px$/u;

      for (const [w, h, cssW, dpr] of mountCases) {
        const label = `mount ${w}x${h} @ cssW=${cssW} dpr=${dpr}`;
        viewportWidthRef.value = cssW;
        windowStub.devicePixelRatio = dpr;
        requestedTiles.length = 0;

        preview.mount(w, h, [], false);

        const viewportEl = preview.element.children[1]!;
        const containerEl = viewportEl.children[0]!;
        expect(containerEl.className, label).toContain('tiled-container');
        expect(containerEl.style.height, label).toMatch(intPxRe);

        const totalHeightPx = Number.parseInt(containerEl.style.height!, 10);
        const slots = containerEl.children;
        expect(slots.length, label).toBeGreaterThan(1);
        expect(requestedTiles.length, label).toBeGreaterThan(0);

        let expectedTop = 0;
        for (let i = 0; i < slots.length; i++) {
          const slotEl = slots[i]!;
          expect(slotEl.className, label).toContain('tile-slot');
          expect(slotEl.style.top, `${label} slot[${i}].top`).toMatch(intPxRe);
          expect(slotEl.style.height, `${label} slot[${i}].height`).toMatch(intPxRe);

          const topPx = Number.parseInt(slotEl.style.top!, 10);
          const heightPx = Number.parseInt(slotEl.style.height!, 10);
          expect(topPx, `${label} slot[${i}] contiguous`).toBe(expectedTop);
          expectedTop += heightPx;
        }

        expect(expectedTop, `${label} total container height`).toBe(totalHeightPx);
      }

      preview.clear();
    } finally {
      if (hadDocument) {
        g.document = prevDocument;
      } else {
        delete g.document;
      }
      if (hadWindow) {
        g.window = prevWindow;
      } else {
        delete g.window;
      }
    }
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

    // Every tile's local CSS Y plus tile.cssTop must stay aligned with global mapSeamYToCssY
    // within <= 0.5 px integer-edge rounding, and connect continuously at every shared boundary.
    for (let i = 0; i < layout.tiles.length; i++) {
      const tile = layout.tiles[i]!;
      const midY = tile.startRow + tile.rowCount / 2;
      const localY = mapSeamYToTileCssY(midY, tile);
      expect(localY).not.toBeNull();
      const globalY = mapSeamYToCssY(midY, layout.stitchedHeight, layout.totalPreviewCssHeight);
      expect(Math.abs(tile.cssTop + localY! - globalY)).toBeLessThanOrEqual(0.5);

      const endRow = tile.startRow + tile.rowCount;
      expect(mapSeamYToTileCssY(tile.startRow, tile)).toBe(0);
      expect(mapSeamYToTileCssY(endRow, tile)).toBe(tile.cssHeight);
      if (i + 1 < layout.tiles.length) {
        const nextTile = layout.tiles[i + 1]!;
        expect(tile.cssTop + mapSeamYToTileCssY(endRow, tile)!).toBe(
          nextTile.cssTop + mapSeamYToTileCssY(endRow, nextTile)!,
        );
      }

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
    firstTimestampSec: 0,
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

  it('initializes auto-trim on probeResult, manages backgroundMode across Review/Result/reopenCropEditor, and resets to crossfade on new video', async () => {
    const workers: FakeWorker[] = [];
    const pendingLoads: Array<(file: File) => void> = [];
    const mountedCropValues: Array<{ cropTop: number; cropBottom: number; trimStartSec: number; trimEndSec: number }> = [];

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async () =>
        await new Promise<File>((resolve) => {
          pendingLoads.push(resolve);
        }),
      callbacks: {
        onProbeReady: (_probe, cropTrim) => {
          mountedCropValues.push(cropTrim);
        },
      },
    });

    // 1. Probe with auto-trim [0.8..9.6] and detected static photo background.
    controller.startProbe(new File([new Uint8Array([1])], 'photo-bg.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit({
      ...makeProbeEvent(),
      durationSec: 10.8,
      autoTrimStartSec: 0.8,
      autoTrimEndSec: 9.6,
      trimStartReason: 'borderChange',
      trimEndReason: 'globalDimming',
      staticBackground: {
        detected: true,
        coverageFraction: 0.62,
        bgSpatialStd: 24.5,
        foregroundFraction: 0.38,
      },
    });

    const snapReview = controller.getSnapshot();
    expect(snapReview.view).toBe('review');
    expect(snapReview.backgroundMode).toBe('crossfade');
    expect(snapReview.lastCropTrim).toEqual({
      cropTop: 32,
      cropBottom: 216,
      trimStartSec: 0.8,
      trimEndSec: 9.6,
    });
    expect(snapReview.autoTrim).toEqual({
      startSec: 0.8,
      endSec: 9.6,
      startReason: 'borderChange',
      endReason: 'globalDimming',
      wasTrimmed: true,
    });
    expect(snapReview.staticBackground?.detected).toBe(true);
    expect(mountedCropValues[0]).toEqual({
      cropTop: 32,
      cropBottom: 216,
      trimStartSec: 0.8,
      trimEndSec: 9.6,
    });

    // 2. Changing backgroundMode in Review view updates state without immediately stitching.
    w.posted.length = 0;
    controller.setBackgroundMode('solid');
    expect(controller.getSnapshot().backgroundMode).toBe('solid');
    expect(controller.getSnapshot().view).toBe('review');
    expect(w.posted).toEqual([]);

    // Start stitch with user-edited crop/trim -> sends backgroundMode: 'solid'.
    const userCropTrim = { cropTop: 40, cropBottom: 208, trimStartSec: 1.0, trimEndSec: 9.2 };
    controller.startStitch(userCropTrim);
    expect(w.posted).toEqual([
      {
        type: 'stitch',
        cropTop: 40,
        cropBottom: 208,
        trimStartSec: 1.0,
        trimEndSec: 9.2,
        exportFormat: 'png',
        jpegQuality: 85,
        scalePreset: 'full',
        backgroundMode: 'solid',
      },
    ]);

    w.emit({ ...makeStitchEvent(120, 440), backgroundMode: 'solid' });
    w.emit(makeEncodeEvent(1, 'image/png', 120, 440));
    expect(pendingLoads).toHaveLength(1);
    const staleSolidLoad = pendingLoads[0]!;

    // Start a re-encode so we verify switching backgroundMode cancels in-flight re-encode & invalidates OPFS load token!
    controller.setExportFormat('jpeg');
    const tokenBeforeBgSwitch = controller.getOpfsLoadToken();
    w.posted.length = 0;

    // 3. No-op when setting same backgroundMode ('solid').
    controller.setBackgroundMode('solid');
    expect(w.posted).toEqual([]);

    // 4. Switching to 'mirror' in Result view cancels active re-encode, invalidates opfsLoadToken,
    //    transitions to 'busy', and dispatches fresh Stage 1 stitch preserving userCropTrim!
    controller.setBackgroundMode('mirror');
    expect(controller.getSnapshot().backgroundMode).toBe('mirror');
    expect(controller.getSnapshot().view).toBe('busy');
    expect(controller.getOpfsLoadToken()).toBeGreaterThan(tokenBeforeBgSwitch);
    expect(w.posted).toEqual([
      { type: 'cancel' },
      {
        type: 'stitch',
        cropTop: 40,
        cropBottom: 208,
        trimStartSec: 1.0,
        trimEndSec: 9.2,
        exportFormat: 'jpeg',
        jpegQuality: 85,
        scalePreset: 'full',
        backgroundMode: 'mirror',
      },
    ]);

    // Stale OPFS load from previous result must be ignored.
    staleSolidLoad(new File([new Uint8Array([1])], 'stale.png', { type: 'image/png' }));
    await flushMicrotasks();
    expect(controller.getSnapshot().readyOutputFile).toBeNull();

    // Complete mirror stitch -> result view.
    w.emit({ type: 'cancelled' });
    w.emit({ ...makeStitchEvent(120, 440), backgroundMode: 'mirror' });
    w.emit(makeEncodeEvent(2, 'image/jpeg', 120, 440));
    expect(controller.getSnapshot().view).toBe('result');
    expect(controller.getSnapshot().backgroundMode).toBe('mirror');

    // 5. reopenCropEditor() preserves BOTH backgroundMode ('mirror') and userCropTrim!
    controller.reopenCropEditor();
    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().backgroundMode).toBe('mirror');
    expect(mountedCropValues[1]).toEqual(userCropTrim);

    // 6. Probing a new video resets backgroundMode back to 'crossfade'!
    controller.startProbe(new File([new Uint8Array([2])], 'second.mov'));
    expect(controller.getSnapshot().backgroundMode).toBe('crossfade');

    // 7. resetToPicker() also resets backgroundMode back to 'crossfade'.
    w.emit(makeProbeEvent());
    controller.setBackgroundMode('mirror');
    expect(controller.getSnapshot().backgroundMode).toBe('mirror');
    controller.resetToPicker();
    expect(controller.getSnapshot().backgroundMode).toBe('crossfade');
  });

  it('recovers cleanly to review view when switching backgroundMode in Result hits INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND or user cancellation', async () => {
    const workers: FakeWorker[] = [];
    let clearPreviewCalls = 0;

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async (_jobId, _fn, name, mime) =>
        new File([new Uint8Array([1, 2, 3])], name, { type: mime }),
      callbacks: {
        onClearPreview: () => {
          clearPreviewCalls += 1;
        },
      },
    });

    // Complete initial probe -> stitch (crossfade) -> result.
    controller.startProbe(new File([new Uint8Array([1])], 'short-scroll.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit(makeProbeEvent());
    const cropTrim = { cropTop: 32, cropBottom: 216, trimStartSec: 0, trimEndSec: 2.0 };
    controller.startStitch(cropTrim);
    w.emit(makeStitchEvent(120, 440));
    w.emit(makeEncodeEvent(1, 'image/png', 120, 440));
    await flushMicrotasks();
    expect(controller.getSnapshot().view).toBe('result');

    // 1. Switch to 'mirror' in Result -> worker fails Stage 1 with INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND.
    clearPreviewCalls = 0;
    controller.setBackgroundMode('mirror');
    expect(clearPreviewCalls).toBe(1);
    expect(controller.getSnapshot().view).toBe('busy');
    expect(controller.getSnapshot().stitchResult).toBeNull();

    w.emit({
      type: 'error',
      code: 'INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND',
      message: 'found 2, required 3',
      stage: 'stitch',
    });

    const errSnap = controller.getSnapshot();
    expect(errSnap.view).toBe('review');
    expect(errSnap.activeOp).toBe('idle');
    expect(errSnap.stitchResult).toBeNull();
    expect(errSnap.errorMessage).toMatch(/Crossfade|3 distinct/i);

    // Recover cleanly by switching back to 'crossfade' and re-stitching.
    w.posted.length = 0;
    controller.setBackgroundMode('crossfade');
    controller.startStitch(cropTrim);
    expect(w.posted[w.posted.length - 1]).toMatchObject({
      type: 'stitch',
      backgroundMode: 'crossfade',
    });
    w.emit(makeStitchEvent(120, 440));
    w.emit(makeEncodeEvent(2, 'image/png', 120, 440));
    await flushMicrotasks();
    expect(controller.getSnapshot().view).toBe('result');
    expect(controller.getSnapshot().errorMessage).toBeNull();

    // 2. Switch to 'mirror' in Result -> user cancels active work -> returns cleanly to review!
    clearPreviewCalls = 0;
    controller.setBackgroundMode('mirror');
    expect(clearPreviewCalls).toBe(1);
    expect(controller.getSnapshot().view).toBe('busy');

    controller.cancelActiveWork();
    w.emit({ type: 'cancelled' });

    const cancelSnap = controller.getSnapshot();
    expect(cancelSnap.view).toBe('review');
    expect(cancelSnap.activeOp).toBe('idle');
    expect(cancelSnap.stitchResult).toBeNull();
  });

  it('manages Preference B live trim reprobe lifecycle, stale requestId filtering, reprobe errors, startStitch cancellation, stationary guardrail, and DiagnosticBundle parity', async () => {
    const workers: FakeWorker[] = [];
    const reprobeCallbacks: ReprobeTrimResultEvent[] = [];

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async (_jobId, _fn, name, mime) =>
        new File([new Uint8Array([1, 2, 3])], name, { type: mime }),
      callbacks: {
        onTrimReprobeResult: (ev) => {
          reprobeCallbacks.push(ev);
        },
      },
    });

    controller.startProbe(new File([new Uint8Array([1])], 'reprobe.mov'));
    const w = workers[0]!;
    w.emit({ type: 'ready' });
    w.emit({
      ...makeProbeEvent(),
      durationSec: 4.0,
      firstTimestampSec: 0.4,
      autoTrimStartSec: 0.8,
      autoTrimEndSec: 3.4,
      trimStartReason: 'borderChange',
      trimEndReason: 'globalDimming',
    });

    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().isReprobing).toBe(false);

    // 1. Trigger two rapid reprobes (id1 -> id2); stale result #1 must be dropped.
    w.posted.length = 0;
    controller.requestTrimReprobe(0.6, 3.0);
    controller.requestTrimReprobe(1.0, 3.2);
    expect(controller.getSnapshot().isReprobing).toBe(true);
    expect(w.posted).toHaveLength(2);
    const req1 = w.posted[0]!;
    const req2 = w.posted[1]!;
    expect(req1.type).toBe('reprobeTrimRange');
    expect(req2.type).toBe('reprobeTrimRange');
    if (req1.type !== 'reprobeTrimRange' || req2.type !== 'reprobeTrimRange') {
      throw new Error('expected reprobeTrimRange requests');
    }
    const id1 = req1.requestId;
    const id2 = req2.requestId;
    expect(id2).toBeGreaterThan(id1);
    expect(req1).toEqual({
      type: 'reprobeTrimRange',
      requestId: id1,
      trimStartSec: 0.6,
      trimEndSec: 3.0,
      collapsingBars: false,
    });
    expect(req2).toEqual({
      type: 'reprobeTrimRange',
      requestId: id2,
      trimStartSec: 1.0,
      trimEndSec: 3.2,
      collapsingBars: false,
    });

    // Stale result #1 dropped -> isReprobing remains true, probeResult unchanged.
    w.emit({
      type: 'reprobeTrimResult',
      requestId: id1,
      trimStartSec: 0.6,
      trimEndSec: 3.0,
      collapsingBars: false,
      autoCropTop: 99,
      autoCropBottom: 190,
      baseCropTop: 99,
      baseCropBottom: 190,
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
    });
    expect(controller.getSnapshot().isReprobing).toBe(true);
    expect(controller.getSnapshot().probeResult?.autoCropTop).toBe(32);
    expect(reprobeCallbacks).toHaveLength(0);

    // Matching result #2 (movingPairs > 0) updates probeResult (preserving autoTrim bounds) & DiagnosticBundle parity!
    const topStop = {
      y: 44,
      pixelMad: 18.5,
      staticPixelFraction: 0.25,
      edgeMad: 12.1,
      edgeEnergy: 30.2,
    };
    const botStop = {
      y: 204,
      pixelMad: 22.0,
      staticPixelFraction: 0.2,
      edgeMad: 14.0,
      edgeEnergy: 28.0,
    };
    const updatedStaticBg = {
      detected: true,
      coverageFraction: 0.58,
      bgSpatialStd: 19.2,
      foregroundFraction: 0.42,
    };
    w.emit({
      type: 'reprobeTrimResult',
      requestId: id2,
      trimStartSec: 1.0,
      trimEndSec: 3.2,
      collapsingBars: false,
      autoCropTop: 44,
      autoCropBottom: 204,
      baseCropTop: 44,
      baseCropBottom: 204,
      envelopeExpanded: false,
      movingPairs: 9,
      totalPairs: 12,
      chromeTopStopReason: topStop,
      chromeBottomStopReason: botStop,
      staticBackground: updatedStaticBg,
    });

    const snap2 = controller.getSnapshot();
    expect(snap2.isReprobing).toBe(false);
    expect(reprobeCallbacks).toHaveLength(1);
    expect(snap2.probeResult?.autoCropTop).toBe(44);
    expect(snap2.probeResult?.autoCropBottom).toBe(204);
    expect(snap2.probeResult?.movingPairs).toBe(9);
    expect(snap2.probeResult?.totalPairs).toBe(12);
    expect(snap2.probeResult?.chromeTopStopReason).toEqual(topStop);
    expect(snap2.probeResult?.chromeBottomStopReason).toEqual(botStop);
    expect(snap2.probeResult?.staticBackground).toEqual(updatedStaticBg);
    // Original autoTrimStartSec/autoTrimEndSec preserved for "Reset Auto"!
    expect(snap2.probeResult?.autoTrimStartSec).toBe(0.8);
    expect(snap2.probeResult?.autoTrimEndSec).toBe(3.4);

    // 2. Stationary reprobe result (#3, movingPairs === 0) clears isReprobing, preserves prior probeResult, notifies callback.
    w.posted.length = 0;
    controller.requestTrimReprobe(3.2, 3.6);
    const id3 = (w.posted[0] as { readonly requestId: number }).requestId;
    w.emit({
      type: 'reprobeTrimResult',
      requestId: id3,
      trimStartSec: 3.2,
      trimEndSec: 3.6,
      collapsingBars: false,
      autoCropTop: 0,
      autoCropBottom: 240,
      baseCropTop: 0,
      baseCropBottom: 240,
      envelopeExpanded: false,
      movingPairs: 0,
      totalPairs: 5,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 0,
      },
    });
    const snap3 = controller.getSnapshot();
    expect(snap3.isReprobing).toBe(false);
    expect(reprobeCallbacks).toHaveLength(2);
    expect(snap3.probeResult?.autoCropTop).toBe(44);
    expect(snap3.probeResult?.autoCropBottom).toBe(204);
    expect(snap3.probeResult?.movingPairs).toBe(9);
    expect(snap3.probeResult?.staticBackground).toEqual(updatedStaticBg);

    // 3. Reprobe error: stale requestId ignored, matching requestId clears isReprobing and surfaces error in review view.
    w.posted.length = 0;
    controller.requestTrimReprobe(1.2, 2.8);
    const id4 = (w.posted[0] as { readonly requestId: number }).requestId;
    w.emit({
      type: 'error',
      code: 'INVALID_TRIM_RANGE',
      message: 'stale error',
      stage: 'reprobe',
      requestId: id3,
    });
    expect(controller.getSnapshot().isReprobing).toBe(true);
    expect(controller.getSnapshot().errorMessage).toBeNull();

    w.emit({
      type: 'error',
      code: 'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
      message: 'only 1 frame',
      stage: 'reprobe',
      requestId: id4,
    });
    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().isReprobing).toBe(false);
    expect(controller.getSnapshot().errorMessage).toContain('only 1 frame');

    // 4. Starting stitch while reprobe #5 is in-flight sends cancel before stitch, ignores late reprobe events,
    //    and yields updated DiagnosticBundle parity!
    w.posted.length = 0;
    controller.requestTrimReprobe(1.0, 3.2);
    const id5 = (w.posted[0] as { readonly requestId: number }).requestId;
    expect(controller.getSnapshot().isReprobing).toBe(true);
    w.posted.length = 0;

    controller.startStitch({ cropTop: 44, cropBottom: 204, trimStartSec: 1.0, trimEndSec: 3.2 });
    expect(w.posted.map((r) => r.type)).toEqual(['cancel', 'stitch']);
    expect(controller.getSnapshot().isReprobing).toBe(false);
    expect(controller.getSnapshot().view).toBe('busy');

    // Late stale reprobe #5 result & error must be completely ignored!
    w.emit({
      type: 'reprobeTrimResult',
      requestId: id5,
      trimStartSec: 1.0,
      trimEndSec: 3.2,
      collapsingBars: false,
      autoCropTop: 10,
      autoCropBottom: 230,
      baseCropTop: 10,
      baseCropBottom: 230,
      envelopeExpanded: false,
      movingPairs: 2,
      totalPairs: 2,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
    });
    w.emit({
      type: 'error',
      code: 'DECODE_ERROR',
      message: 'late reprobe error',
      stage: 'reprobe',
      requestId: id5,
    });
    w.emit({ type: 'cancelled' });
    expect(controller.getSnapshot().view).toBe('busy');
    expect(controller.getSnapshot().errorMessage).toBeNull();

    const stitchEv = { ...makeStitchEvent(120, 440), staticBackground: updatedStaticBg };
    w.emit(stitchEv);
    w.emit(makeEncodeEvent(1, 'image/png', 120, 440));
    await flushMicrotasks();

    const finalSnap = controller.getSnapshot();
    expect(finalSnap.view).toBe('result');
    const bundle = buildDiagnosticBundle({
      appVersion: '0.1.0',
      source: {
        width: finalSnap.probeResult!.width,
        height: finalSnap.probeResult!.height,
        durationSec: finalSnap.probeResult!.durationSec,
        autoCropTop: finalSnap.probeResult!.autoCropTop,
        autoCropBottom: finalSnap.probeResult!.autoCropBottom,
        movingPairs: finalSnap.probeResult!.movingPairs,
        totalPairs: finalSnap.probeResult!.totalPairs,
      },
      probe: {
        autoTrimStartSec: finalSnap.probeResult!.autoTrimStartSec,
        autoTrimEndSec: finalSnap.probeResult!.autoTrimEndSec,
        trimStartReason: finalSnap.probeResult!.trimStartReason,
        trimEndReason: finalSnap.probeResult!.trimEndReason,
        chromeTopStopReason: finalSnap.probeResult!.chromeTopStopReason,
        chromeBottomStopReason: finalSnap.probeResult!.chromeBottomStopReason,
        pairs: finalSnap.probeResult!.probePairs,
      },
      staticBackground: {
        ...finalSnap.stitchResult!.staticBackground,
        mode: finalSnap.stitchResult!.backgroundMode,
      },
      includeFilename: false,
      settings: {
        cropTop: finalSnap.lastCropTrim!.cropTop,
        cropBottom: finalSnap.lastCropTrim!.cropBottom,
        trimStartSec: finalSnap.lastCropTrim!.trimStartSec,
        trimEndSec: finalSnap.lastCropTrim!.trimEndSec,
        exportFormat: finalSnap.exportFormat,
        jpegQuality: finalSnap.jpegQuality,
        scalePreset: finalSnap.scalePreset,
        backgroundMode: finalSnap.stitchResult!.backgroundMode,
      },
      output: {
        stitchedWidth: finalSnap.stitchResult!.stitchedWidth,
        stitchedHeight: finalSnap.stitchResult!.stitchedHeight,
        encodedWidth: finalSnap.encodeResult!.width,
        encodedHeight: finalSnap.encodeResult!.height,
        mimeType: finalSnap.encodeResult!.mimeType,
        bytesWritten: finalSnap.encodeResult!.bytesWritten,
      },
      timingsMs: {
        probeMs: finalSnap.stitchResult!.probeMs,
        stitchMs: finalSnap.stitchResult!.stitchMs,
        encodeMs: finalSnap.encodeResult!.encodeMs,
        stitchBreakdown: finalSnap.stitchResult!.stitchBreakdown,
      },
      storage: {
        opfsStripBytes: finalSnap.stitchResult!.opfsStripBytes,
        opfsOutputBytes: finalSnap.encodeResult!.opfsOutputBytes,
        wasmMemoryBytes: finalSnap.encodeResult!.wasmMemoryBytes,
      },
      stats: finalSnap.stitchResult!.stats,
      seams: finalSnap.stitchResult!.seams,
      trace: finalSnap.stitchResult!.trace,
    });
    expect(bundle.source.autoCropTop).toBe(44);
    expect(bundle.source.autoCropBottom).toBe(204);
    expect(bundle.source.movingPairs).toBe(9);
    expect(bundle.source.totalPairs).toBe(12);
    expect(bundle.probe.chromeTopStopReason).toEqual(topStop);
    expect(bundle.probe.chromeBottomStopReason).toEqual(botStop);
  });

  it('exercises CropEditor Preference B snapping, firstTimestampSec anchoring, Reset Full Video, stationary guardrail, and timer cleanup', async () => {
    interface FakeEditorEl {
      readonly tagName: string;
      className: string;
      readonly dataset: Record<string, string>;
      readonly style: Record<string, string>;
      readonly classList: {
        add: (...names: string[]) => void;
        remove: (...names: string[]) => void;
        toggle: (name: string, force?: boolean) => boolean;
        contains: (name: string) => boolean;
      };
      type: string;
      min: string;
      max: string;
      step: string;
      value: string;
      width: number;
      height: number;
      textContent: string;
      readonly children: FakeEditorEl[];
      append: (...nodes: FakeEditorEl[]) => void;
      addEventListener: (ev: string, fn: () => void) => void;
      dispatch: (ev: string) => void;
      getContext: () => null;
    }

    const allCreated: FakeEditorEl[] = [];
    const createFakeEditorEl = (tag: string): FakeEditorEl => {
      const classes = new Set<string>();
      const listeners = new Map<string, Array<() => void>>();
      const children: FakeEditorEl[] = [];
      let text = '';
      const el: FakeEditorEl = {
        tagName: tag.toUpperCase(),
        get className() {
          return Array.from(classes).join(' ');
        },
        set className(v: string) {
          classes.clear();
          for (const part of v.split(/\s+/u)) {
            if (part) classes.add(part);
          }
        },
        dataset: {},
        style: {},
        classList: {
          add: (...names: string[]) => {
            for (const n of names) classes.add(n);
          },
          remove: (...names: string[]) => {
            for (const n of names) classes.delete(n);
          },
          toggle: (name: string, force?: boolean) => {
            const shouldHave = force !== undefined ? force : !classes.has(name);
            if (shouldHave) {
              classes.add(name);
            } else {
              classes.delete(name);
            }
            return shouldHave;
          },
          contains: (name: string) => classes.has(name),
        },
        type: '',
        min: '',
        max: '',
        step: '',
        value: '',
        width: 0,
        height: 0,
        get textContent() {
          return text;
        },
        set textContent(v: string) {
          text = v;
        },
        children,
        append: (...nodes: FakeEditorEl[]) => {
          children.push(...nodes);
        },
        addEventListener: (ev: string, fn: () => void) => {
          const list = listeners.get(ev) ?? [];
          list.push(fn);
          listeners.set(ev, list);
        },
        dispatch: (ev: string) => {
          for (const fn of listeners.get(ev) ?? []) {
            fn();
          }
        },
        getContext: () => null,
      };
      allCreated.push(el);
      return el;
    };

    const findByTestId = (id: string): FakeEditorEl => {
      const found = allCreated.find((e) => e.dataset.testid === id);
      expect(found, `expected element with data-testid="${id}"`).toBeDefined();
      return found!;
    };

    // Hoist dynamic import before stubbing document so the global-stub window is strictly synchronous.
    const cropEditorModulePath = '../../web/src/ui/crop-editor.ts';
    const mod = (await import(cropEditorModulePath)) as {
      CropEditor: new (callbacks: {
        readonly onRequestTrimPreview: (timestampSec: number) => void;
        readonly onRequestTrimReprobe?: (trimStartSec: number, trimEndSec: number) => void;
      }) => {
        setSource: (source: ProbeResultEvent) => void;
        setReprobing: (reprobing: boolean) => void;
        applyReprobeResult: (event: ReprobeTrimResultEvent) => void;
        clearPendingTimers: () => void;
        getValues: () => {
          readonly cropTop: number;
          readonly cropBottom: number;
          readonly trimStartSec: number;
          readonly trimEndSec: number;
        };
        clear: () => void;
      };
    };

    const g = globalThis as Record<string, unknown>;
    const hadDocument = Object.prototype.hasOwnProperty.call(g, 'document');
    const prevDocument = g.document;

    vi.useFakeTimers();
    g.document = {
      createElement: (tag: string) => createFakeEditorEl(tag),
    };

    try {
      const previewCalls: number[] = [];
      const reprobeCalls: Array<{ readonly start: number; readonly end: number }> = [];
      const editor = new mod.CropEditor({
        onRequestTrimPreview: (ts) => previewCalls.push(ts),
        onRequestTrimReprobe: (start, end) => reprobeCalls.push({ start, end }),
      });

      const initialSource: ProbeResultEvent = {
        ...makeProbeEvent(),
        durationSec: 4.0,
        firstTimestampSec: 0.4,
        autoCropTop: 32,
        autoCropBottom: 216,
        autoTrimStartSec: 0.8,
        autoTrimEndSec: 3.4,
        trimStartReason: 'borderChange',
        trimEndReason: 'globalDimming',
      };
      editor.setSource(initialSource);

      const trimStartInput = findByTestId('trim-start-input');
      const trimEndInput = findByTestId('trim-end-input');
      const reprobeStatusEl = findByTestId('reprobe-status');
      const stationaryNoteEl = findByTestId('reprobe-stationary-note');
      const resetFullBtn = findByTestId('reset-full-video-btn');
      const resetAutoBtn = findByTestId('reset-auto-btn');

      // 1. Sliders anchored at firstTimestampSec = 0.4 (never hardcoded 0!).
      expect(trimStartInput.min).toBe('0.4');
      expect(trimEndInput.min).toBe('0.4');

      // Attempting to drag trimStart below firstTimestampSec clamps cleanly to 0.4.
      trimStartInput.value = '0.1';
      trimStartInput.dispatch('input');
      expect(editor.getValues().trimStartSec).toBeCloseTo(0.4, 6);
      expect(trimStartInput.value).toBe('0.4');

      // 2. Debounced preview (120ms) and reprobe (350ms) fire on schedule.
      expect(previewCalls).toEqual([]);
      expect(reprobeCalls).toEqual([]);
      vi.advanceTimersByTime(120);
      expect(previewCalls).toEqual([0.4]);
      expect(reprobeCalls).toEqual([]);
      vi.advanceTimersByTime(230);
      expect(reprobeCalls).toEqual([{ start: 0.4, end: 3.4 }]);

      // 3. clearPendingTimers cancels pending preview & reprobe timers (e.g., on "Stitch Now").
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      trimEndInput.value = '3.0';
      trimEndInput.dispatch('input');
      editor.clearPendingTimers();
      vi.advanceTimersByTime(1000);
      expect(previewCalls).toEqual([]);
      expect(reprobeCalls).toEqual([]);

      // 4. setReprobing toggles status pill visibility.
      expect(reprobeStatusEl.classList.contains('hidden')).toBe(true);
      editor.setReprobing(true);
      expect(reprobeStatusEl.classList.contains('hidden')).toBe(false);
      expect(reprobeStatusEl.textContent).toBe('Recalculating crop…');
      editor.setReprobing(false);
      expect(reprobeStatusEl.classList.contains('hidden')).toBe(true);

      // 5. applyReprobeResult (movingPairs > 0) snaps crop sliders (Preference B) without mutating initialSource!
      editor.applyReprobeResult({
        type: 'reprobeTrimResult',
        requestId: 1,
        trimStartSec: 0.4,
        trimEndSec: 3.0,
        collapsingBars: false,
        autoCropTop: 48,
        autoCropBottom: 200,
        baseCropTop: 48,
        baseCropBottom: 200,
        envelopeExpanded: false,
        movingPairs: 7,
        totalPairs: 10,
        chromeTopStopReason: null,
        chromeBottomStopReason: null,
        staticBackground: {
          detected: true,
          coverageFraction: 0.65,
          bgSpatialStd: 21.0,
          foregroundFraction: 0.35,
        },
      });
      expect(editor.getValues().cropTop).toBe(48);
      expect(editor.getValues().cropBottom).toBe(200);
      expect(initialSource.autoCropTop).toBe(32); // immutable!
      expect(stationaryNoteEl.classList.contains('hidden')).toBe(true);

      // 6. applyReprobeResult (movingPairs === 0) preserves current crops and shows non-blocking note.
      editor.applyReprobeResult({
        type: 'reprobeTrimResult',
        requestId: 2,
        trimStartSec: 2.8,
        trimEndSec: 3.0,
        collapsingBars: false,
        autoCropTop: 0,
        autoCropBottom: 240,
        baseCropTop: 0,
        baseCropBottom: 240,
        envelopeExpanded: false,
        movingPairs: 0,
        totalPairs: 4,
        chromeTopStopReason: null,
        chromeBottomStopReason: null,
        staticBackground: {
          detected: false,
          coverageFraction: 0,
          bgSpatialStd: 0,
          foregroundFraction: 0,
        },
      });
      expect(editor.getValues().cropTop).toBe(48);
      expect(editor.getValues().cropBottom).toBe(200);
      expect(stationaryNoteEl.classList.contains('hidden')).toBe(false);
      expect(stationaryNoteEl.textContent).toBe(
        'Selected range appears stationary — keeping current crop',
      );

      // 7. "Reset Full Video" anchors at firstTimestampSec (0.4), clears stationary note, and immediately triggers preview + reprobe.
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      resetFullBtn.dispatch('click');
      expect(editor.getValues().trimStartSec).toBeCloseTo(0.4, 6);
      expect(editor.getValues().trimEndSec).toBeCloseTo(4.0, 6);
      expect(stationaryNoteEl.classList.contains('hidden')).toBe(true);
      expect(previewCalls).toEqual([0.4]);
      expect(reprobeCalls).toEqual([{ start: 0.4, end: 4.0 }]);

      // 8. "Reset Auto" restores autoTrimStartSec/autoTrimEndSec and triggers immediate preview + reprobe.
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      resetAutoBtn.dispatch('click');
      expect(editor.getValues().trimStartSec).toBeCloseTo(0.8, 6);
      expect(editor.getValues().trimEndSec).toBeCloseTo(3.4, 6);
      expect(previewCalls).toEqual([0.8]);
      expect(reprobeCalls).toEqual([{ start: 0.8, end: 3.4 }]);

      // 9. Regression: clicking "Reset Auto" when reprobeDebounceTimer is pending at target bounds
      //    (trimChanged === false) MUST still fire preview + reprobe immediately instead of dropping it!
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      trimStartInput.value = '0.8';
      trimStartInput.dispatch('input'); // arms 350ms reprobeDebounceTimer at target auto bounds
      resetAutoBtn.dispatch('click');
      expect(previewCalls).toEqual([0.8]);
      expect(reprobeCalls).toEqual([{ start: 0.8, end: 3.4 }]);
      // Pending timer was cleared so advancing timers must not duplicate the request.
      vi.advanceTimersByTime(1000);
      expect(previewCalls).toEqual([0.8]);
      expect(reprobeCalls).toEqual([{ start: 0.8, end: 3.4 }]);

      // 10. Regression: clicking "Reset Auto" / "Reset Full Video" while isReprobing === true at target bounds
      //     (trimChanged === false) MUST still fire preview + reprobe to supersede the in-flight reprobe!
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      editor.setReprobing(true);
      resetAutoBtn.dispatch('click');
      expect(previewCalls).toEqual([0.8]);
      expect(reprobeCalls).toEqual([{ start: 0.8, end: 3.4 }]);
      editor.setReprobing(false);

      // Same check for "Reset Full Video": move to full bounds, arm pending timer, then test both pending & in-flight.
      resetFullBtn.dispatch('click');
      previewCalls.length = 0;
      reprobeCalls.length = 0;
      trimEndInput.value = '4.0';
      trimEndInput.dispatch('input'); // arms pending timer at full bounds [0.4..4.0]
      resetFullBtn.dispatch('click');
      expect(previewCalls).toEqual([0.4]);
      expect(reprobeCalls).toEqual([{ start: 0.4, end: 4.0 }]);

      previewCalls.length = 0;
      reprobeCalls.length = 0;
      editor.setReprobing(true);
      resetFullBtn.dispatch('click');
      expect(previewCalls).toEqual([0.4]);
      expect(reprobeCalls).toEqual([{ start: 0.4, end: 4.0 }]);
      editor.setReprobing(false);

      editor.clear();
    } finally {
      vi.useRealTimers();
      if (hadDocument) {
        g.document = prevDocument;
      } else {
        delete g.document;
      }
    }
  });

  it('manages opt-in collapsingBars single source of truth in UiSessionController (defaults, toggle ON/OFF, reopenCropEditor preservation, stationary/error clearing, and resets)', async () => {
    const workers: FakeWorker[] = [];
    const reprobeCallbacks: ReprobeTrimResultEvent[] = [];

    const controller = new UiSessionController({
      createWorker: () => {
        const w = new FakeWorker();
        workers.push(w);
        return w;
      },
      loadOutputFile: async (_jobId, _fn, name, mime) =>
        new File([new Uint8Array([1, 2, 3])], name, { type: mime }),
      callbacks: {
        onTrimReprobeResult: (ev) => reprobeCallbacks.push(ev),
      },
    });

    // 1. Default OFF on fresh controller; setCollapsingBars outside review is a no-op.
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    controller.setCollapsingBars(true, 0, 2.0);
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(workers).toHaveLength(0);

    // 2. Start probe -> review starts with collapsingBars=false, collapsingEnvelope=null.
    controller.startProbe(new File([new Uint8Array([1])], 'safari.mov'));
    const w1 = workers[0]!;
    w1.emit({ type: 'ready' });
    w1.emit({
      ...makeProbeEvent(),
      height: 874,
      width: 402,
      autoCropTop: 56,
      autoCropBottom: 874,
      durationSec: 4.0,
      autoTrimStartSec: 0,
      autoTrimEndSec: 4.0,
    });
    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();

    // 3. Toggle ON immediately sends reprobeTrimRange with collapsingBars: true.
    w1.posted.length = 0;
    controller.setCollapsingBars(true, 0.2, 3.8);
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    expect(controller.getSnapshot().isReprobing).toBe(true);
    expect(w1.posted).toHaveLength(1);
    const reqOn = w1.posted[0]!;
    expect(reqOn.type).toBe('reprobeTrimRange');
    if (reqOn.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    expect(reqOn).toEqual({
      type: 'reprobeTrimRange',
      requestId: reqOn.requestId,
      trimStartSec: 0.2,
      trimEndSec: 3.8,
      collapsingBars: true,
    });

    // Moving result with expanded envelope populates probeResult and collapsingEnvelope.
    w1.emit({
      type: 'reprobeTrimResult',
      requestId: reqOn.requestId,
      trimStartSec: 0.2,
      trimEndSec: 3.8,
      collapsingBars: true,
      autoCropTop: 104,
      autoCropBottom: 790,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: true,
      movingPairs: 10,
      totalPairs: 12,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
    });
    const snapExpanded = controller.getSnapshot();
    expect(snapExpanded.isReprobing).toBe(false);
    expect(snapExpanded.collapsingBars).toBe(true);
    expect(snapExpanded.collapsingEnvelope).toEqual({
      enabled: true,
      baseCropTop: 56,
      baseCropBottom: 874,
      expanded: true,
    });
    expect(snapExpanded.probeResult?.autoCropTop).toBe(104);
    expect(snapExpanded.probeResult?.autoCropBottom).toBe(790);

    // Subsequent trim drag reprobe preserves collapsingBars: true.
    w1.posted.length = 0;
    controller.requestTrimReprobe(0.5, 3.5);
    const reqDrag = w1.posted[0]!;
    expect(reqDrag).toMatchObject({
      type: 'reprobeTrimRange',
      trimStartSec: 0.5,
      trimEndSec: 3.5,
      collapsingBars: true,
    });
    if (reqDrag.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    w1.emit({
      type: 'reprobeTrimResult',
      requestId: reqDrag.requestId,
      trimStartSec: 0.5,
      trimEndSec: 3.5,
      collapsingBars: true,
      autoCropTop: 104,
      autoCropBottom: 790,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: true,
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
    });

    // 4. Preserve collapsingBars & collapsingEnvelope across stitch -> result -> reopenCropEditor()!
    controller.startStitch({
      cropTop: 104,
      cropBottom: 790,
      trimStartSec: 0.5,
      trimEndSec: 3.5,
    });
    w1.emit(makeStitchEvent(402, 2400));
    w1.emit(makeEncodeEvent(1, 'image/png', 402, 2400));
    await flushMicrotasks();
    expect(controller.getSnapshot().view).toBe('result');
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    expect(controller.getSnapshot().collapsingEnvelope).toEqual({
      enabled: true,
      baseCropTop: 56,
      baseCropBottom: 874,
      expanded: true,
    });

    controller.reopenCropEditor();
    expect(controller.getSnapshot().view).toBe('review');
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    expect(controller.getSnapshot().collapsingEnvelope).toEqual({
      enabled: true,
      baseCropTop: 56,
      baseCropBottom: 874,
      expanded: true,
    });

    // 5. Stationary result (movingPairs === 0) clears collapsingEnvelope to null while preserving collapsingBars=true!
    w1.posted.length = 0;
    controller.requestTrimReprobe(3.5, 3.9);
    const reqStat = w1.posted[0]!;
    if (reqStat.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    w1.emit({
      type: 'reprobeTrimResult',
      requestId: reqStat.requestId,
      trimStartSec: 3.5,
      trimEndSec: 3.9,
      collapsingBars: true,
      autoCropTop: 0,
      autoCropBottom: 874,
      baseCropTop: 0,
      baseCropBottom: 874,
      envelopeExpanded: false,
      movingPairs: 0,
      totalPairs: 5,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 0,
      },
    });
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();

    // Restore expanded envelope, then verify 'reprobe' error clears isReprobing & collapsingEnvelope while preserving checkbox!
    w1.posted.length = 0;
    controller.setCollapsingBars(true, 0.2, 3.8);
    const reqBeforeErr = w1.posted[0]!;
    if (reqBeforeErr.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    w1.emit({
      type: 'reprobeTrimResult',
      requestId: reqBeforeErr.requestId,
      trimStartSec: 0.2,
      trimEndSec: 3.8,
      collapsingBars: true,
      autoCropTop: 104,
      autoCropBottom: 790,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: true,
      movingPairs: 9,
      totalPairs: 10,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
    });
    expect(controller.getSnapshot().collapsingEnvelope?.expanded).toBe(true);

    w1.posted.length = 0;
    controller.requestTrimReprobe(0.2, 0.21);
    const reqErr = w1.posted[0]!;
    if (reqErr.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    w1.emit({
      type: 'error',
      code: 'INSUFFICIENT_FRAMES_IN_TRIM_RANGE',
      message: 'too narrow',
      stage: 'reprobe',
      requestId: reqErr.requestId,
    });
    expect(controller.getSnapshot().isReprobing).toBe(false);
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    expect(controller.getSnapshot().errorMessage).toContain('too narrow');

    // 6. Toggle OFF immediately clears collapsingEnvelope and dispatches collapsingBars: false.
    w1.posted.length = 0;
    controller.setCollapsingBars(false, 0.2, 3.8);
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    const reqOff = w1.posted[0]!;
    if (reqOff.type !== 'reprobeTrimRange') throw new Error('expected reprobeTrimRange');
    expect(reqOff.collapsingBars).toBe(false);
    w1.emit({
      type: 'reprobeTrimResult',
      requestId: reqOff.requestId,
      trimStartSec: 0.2,
      trimEndSec: 3.8,
      collapsingBars: false,
      autoCropTop: 56,
      autoCropBottom: 874,
      baseCropTop: 56,
      baseCropBottom: 874,
      envelopeExpanded: false,
      movingPairs: 9,
      totalPairs: 10,
      chromeTopStopReason: null,
      chromeBottomStopReason: null,
      staticBackground: {
        detected: false,
        coverageFraction: 0,
        bgSpatialStd: 0,
        foregroundFraction: 1,
      },
    });
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    expect(controller.getSnapshot().probeResult?.autoCropTop).toBe(56);

    // 7. Reset on startProbe (new video), resetToPicker, resetBrokenWorker, and dispose.
    controller.setCollapsingBars(true, 0.2, 3.8);
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    controller.startProbe(new File([new Uint8Array([2])], 'second.mov'));
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();

    w1.emit(makeProbeEvent());
    controller.setCollapsingBars(true, 0, 2.0);
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    controller.resetToPicker();
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();

    // resetBrokenWorker via worker error event resets collapsingBars & collapsingEnvelope.
    controller.startProbe(new File([new Uint8Array([3])], 'third.mov'));
    w1.emit(makeProbeEvent());
    controller.setCollapsingBars(true, 0, 2.0);
    w1.emitError('worker crashed');
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();

    // dispose resets collapsingBars & collapsingEnvelope.
    controller.setCollapsingBars(true, 0, 2.0);
    expect(controller.getSnapshot().collapsingBars).toBe(true);
    controller.dispose();
    expect(controller.getSnapshot().collapsingBars).toBe(false);
    expect(controller.getSnapshot().collapsingEnvelope).toBeNull();
    expect(reprobeCallbacks.length).toBeGreaterThan(0);
  });

  it('wires CropEditor collapsing-bars-toggle checkbox, clears pending debounce timers on toggle, and manages collapsing-envelope-note badge visibility', async () => {
    interface FakeEditorEl {
      readonly tagName: string;
      className: string;
      readonly dataset: Record<string, string>;
      readonly style: Record<string, string>;
      readonly classList: {
        add: (...names: string[]) => void;
        remove: (...names: string[]) => void;
        toggle: (name: string, force?: boolean) => boolean;
        contains: (name: string) => boolean;
      };
      type: string;
      checked: boolean;
      min: string;
      max: string;
      step: string;
      value: string;
      width: number;
      height: number;
      textContent: string;
      readonly children: FakeEditorEl[];
      append: (...nodes: FakeEditorEl[]) => void;
      addEventListener: (ev: string, fn: () => void) => void;
      dispatch: (ev: string) => void;
      getContext: () => null;
    }

    const allCreated: FakeEditorEl[] = [];
    const createFakeEditorEl = (tag: string): FakeEditorEl => {
      const classes = new Set<string>();
      const listeners = new Map<string, Array<() => void>>();
      const children: FakeEditorEl[] = [];
      let text = '';
      const el: FakeEditorEl = {
        tagName: tag.toUpperCase(),
        get className() {
          return Array.from(classes).join(' ');
        },
        set className(v: string) {
          classes.clear();
          for (const part of v.split(/\s+/u)) {
            if (part) classes.add(part);
          }
        },
        dataset: {},
        style: {},
        classList: {
          add: (...names: string[]) => {
            for (const n of names) classes.add(n);
          },
          remove: (...names: string[]) => {
            for (const n of names) classes.delete(n);
          },
          toggle: (name: string, force?: boolean) => {
            const shouldHave = force !== undefined ? force : !classes.has(name);
            if (shouldHave) {
              classes.add(name);
            } else {
              classes.delete(name);
            }
            return shouldHave;
          },
          contains: (name: string) => classes.has(name),
        },
        type: '',
        checked: false,
        min: '',
        max: '',
        step: '',
        value: '',
        width: 0,
        height: 0,
        get textContent() {
          return text;
        },
        set textContent(v: string) {
          text = v;
        },
        children,
        append: (...nodes: FakeEditorEl[]) => {
          children.push(...nodes);
        },
        addEventListener: (ev: string, fn: () => void) => {
          const list = listeners.get(ev) ?? [];
          list.push(fn);
          listeners.set(ev, list);
        },
        dispatch: (ev: string) => {
          for (const fn of listeners.get(ev) ?? []) {
            fn();
          }
        },
        getContext: () => null,
      };
      allCreated.push(el);
      return el;
    };

    const findByTestId = (id: string): FakeEditorEl => {
      const found = allCreated.find((e) => e.dataset.testid === id);
      expect(found, `expected element with data-testid="${id}"`).toBeDefined();
      return found!;
    };

    const cropEditorModulePath = '../../web/src/ui/crop-editor.ts';
    const mod = (await import(cropEditorModulePath)) as {
      CropEditor: new (callbacks: {
        readonly onRequestTrimPreview: (timestampSec: number) => void;
        readonly onRequestTrimReprobe?: (trimStartSec: number, trimEndSec: number) => void;
        readonly onCollapsingBarsChange?: (
          enabled: boolean,
          trimStartSec: number,
          trimEndSec: number,
        ) => void;
      }) => {
        readonly element: FakeEditorEl;
        setSource: (source: ProbeResultEvent) => void;
        setCollapsingBars: (
          enabled: boolean,
          envelope: CollapsingEnvelopeTelemetry | null,
        ) => void;
        applyReprobeResult: (event: ReprobeTrimResultEvent) => void;
        getValues: () => {
          readonly cropTop: number;
          readonly cropBottom: number;
          readonly trimStartSec: number;
          readonly trimEndSec: number;
        };
        clear: () => void;
      };
    };

    const g = globalThis as Record<string, unknown>;
    const hadDocument = Object.prototype.hasOwnProperty.call(g, 'document');
    const prevDocument = g.document;

    vi.useFakeTimers();
    g.document = {
      createElement: (tag: string) => createFakeEditorEl(tag),
    };

    try {
      const previewCalls: number[] = [];
      const reprobeCalls: Array<{ readonly start: number; readonly end: number }> = [];
      const toggleCalls: Array<{
        readonly enabled: boolean;
        readonly start: number;
        readonly end: number;
      }> = [];

      const editor = new mod.CropEditor({
        onRequestTrimPreview: (ts) => previewCalls.push(ts),
        onRequestTrimReprobe: (start, end) => reprobeCalls.push({ start, end }),
        onCollapsingBarsChange: (enabled, start, end) =>
          toggleCalls.push({ enabled, start, end }),
      });

      const source: ProbeResultEvent = {
        ...makeProbeEvent(),
        width: 402,
        height: 874,
        durationSec: 4.0,
        firstTimestampSec: 0,
        autoCropTop: 56,
        autoCropBottom: 874,
        autoTrimStartSec: 0,
        autoTrimEndSec: 4.0,
      };
      editor.setSource(source);

      const toggleInput = findByTestId('collapsing-bars-toggle');
      const envelopeNoteEl = findByTestId('collapsing-envelope-note');
      const trimStartInput = findByTestId('trim-start-input');
      const badgesRowEl = editor.element.children[1]!;

      // 1. Default unchecked, envelope note & badges row hidden.
      expect(toggleInput.type).toBe('checkbox');
      expect(toggleInput.checked).toBe(false);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(true);
      expect(badgesRowEl.classList.contains('hidden')).toBe(true);

      // 2. Drag trim slider (arming debounce timers), then check collapsing-bars-toggle ->
      //    clears pending preview/reprobe timers and dispatches onCollapsingBarsChange immediately!
      trimStartInput.value = '0.5';
      trimStartInput.dispatch('input');
      toggleInput.checked = true;
      toggleInput.dispatch('change');

      expect(toggleCalls).toEqual([{ enabled: true, start: 0.5, end: 4.0 }]);
      vi.advanceTimersByTime(1000);
      expect(previewCalls).toEqual([]);
      expect(reprobeCalls).toEqual([]);

      // 3. Apply expanded reprobe result + sync setCollapsingBars -> Preference B slider snap & envelope note visible!
      editor.applyReprobeResult({
        type: 'reprobeTrimResult',
        requestId: 1,
        trimStartSec: 0.5,
        trimEndSec: 4.0,
        collapsingBars: true,
        autoCropTop: 104,
        autoCropBottom: 790,
        baseCropTop: 56,
        baseCropBottom: 874,
        envelopeExpanded: true,
        movingPairs: 10,
        totalPairs: 12,
        chromeTopStopReason: null,
        chromeBottomStopReason: null,
        staticBackground: {
          detected: false,
          coverageFraction: 0,
          bgSpatialStd: 0,
          foregroundFraction: 1,
        },
      });
      editor.setCollapsingBars(true, {
        enabled: true,
        baseCropTop: 56,
        baseCropBottom: 874,
        expanded: true,
      });
      expect(editor.getValues().cropTop).toBe(104);
      expect(editor.getValues().cropBottom).toBe(790);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(false);
      expect(envelopeNoteEl.textContent).toBe(
        'Collapsing bars detected — safe envelope [104..790]',
      );
      expect(badgesRowEl.classList.contains('hidden')).toBe(false);

      // 4. Re-calling setSource (as on reopenCropEditor) preserves the envelope note cleanly!
      editor.setSource({
        ...source,
        autoCropTop: 104,
        autoCropBottom: 790,
      });
      expect(toggleInput.checked).toBe(true);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(false);
      expect(envelopeNoteEl.textContent).toBe(
        'Collapsing bars detected — safe envelope [104..790]',
      );

      // 5. Non-expanded envelope hides the note and collapses badgesRowEl.
      editor.setCollapsingBars(true, {
        enabled: true,
        baseCropTop: 56,
        baseCropBottom: 874,
        expanded: false,
      });
      expect(toggleInput.checked).toBe(true);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(true);
      expect(badgesRowEl.classList.contains('hidden')).toBe(true);

      // 6. Turning OFF syncs checkbox false & hides note; clear() resets cleanly.
      editor.setCollapsingBars(true, {
        enabled: true,
        baseCropTop: 56,
        baseCropBottom: 874,
        expanded: true,
      });
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(false);

      editor.setCollapsingBars(false, null);
      expect(toggleInput.checked).toBe(false);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(true);
      expect(badgesRowEl.classList.contains('hidden')).toBe(true);

      editor.setCollapsingBars(true, {
        enabled: true,
        baseCropTop: 56,
        baseCropBottom: 874,
        expanded: true,
      });
      editor.clear();
      expect(toggleInput.checked).toBe(false);
      expect(envelopeNoteEl.classList.contains('hidden')).toBe(true);
      expect(badgesRowEl.classList.contains('hidden')).toBe(true);
    } finally {
      vi.useRealTimers();
      if (hadDocument) {
        g.document = prevDocument;
      } else {
        delete g.document;
      }
    }
  });
});

describe('Debug HUD v2 timeline-scaled RLE sparkline & seam quality summary', () => {
  it('maps sparkline X coordinates by frameIndex and emits RLE pause plateaus at true timeline scale', () => {
    const empty = computeSparklineGeometry([]);
    expect(empty.points).toEqual([]);

    const single = computeSparklineGeometry([
      {
        frameIndex: 0,
        timestampUs: 0,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'Initial',
        repeatCount: 1,
      },
    ]);
    expect(single.points).toHaveLength(1);
    expect(single.points[0]!.x).toBeCloseTo(single.padX, 6);

    // Trace with a 50-frame stationary pause (frames 1..50) followed by 2 scroll frames (51, 52).
    const rleTrace: FrameTraceSample[] = [
      {
        frameIndex: 0,
        timestampUs: 0,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'Initial',
        repeatCount: 1,
      },
      {
        frameIndex: 1,
        timestampUs: 16_667,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'SkippedStatic',
        repeatCount: 50,
      },
      {
        frameIndex: 51,
        timestampUs: 850_000,
        dy: 120,
        virtualY: 120,
        committedMaxY: 120,
        confidence: 0.96,
        action: 'Committed',
        repeatCount: 1,
      },
      {
        frameIndex: 52,
        timestampUs: 866_667,
        dy: 120,
        virtualY: 240,
        committedMaxY: 240,
        confidence: 0.25,
        action: 'LowConfidenceGap',
        repeatCount: 1,
      },
    ];

    const geom = computeSparklineGeometry(rleTrace, 53);
    const plotW = geom.width - geom.padX * 2;
    // 4 trace entries + 1 plateau end point for the repeatCount=50 entry = 5 points.
    expect(geom.points).toHaveLength(5);

    const p0 = geom.points[0]!; // frame 0
    const pPauseStart = geom.points[1]!; // frame 1
    const pPauseEnd = geom.points[2]!; // frame 50 (end of 50-frame pause)
    const pScroll = geom.points[3]!; // frame 51
    const pGap = geom.points[4]!; // frame 52

    expect(p0.x).toBeCloseTo(geom.padX, 4);
    expect(pPauseStart.x).toBeCloseTo(geom.padX + (1 / 52) * plotW, 4);
    expect(pPauseEnd.x).toBeCloseTo(geom.padX + (50 / 52) * plotW, 4);
    expect(pPauseEnd.yDy).toBe(pPauseStart.yDy);
    expect(pPauseEnd.isGap).toBe(false);
    // Pause plateau spans 49/52 (~94%) of timeline width rather than collapsing to 1/3 array index!
    expect((pPauseEnd.x - pPauseStart.x) / plotW).toBeGreaterThan(0.9);

    expect(pScroll.x).toBeCloseTo(geom.padX + (51 / 52) * plotW, 4);
    expect(pGap.x).toBeCloseTo(geom.padX + plotW, 4);
    expect(pGap.isGap).toBe(true);

    // Single sample with repeatCount > 1 emits 2 plateau endpoints spanning [padX, width - padX].
    const singleRun = computeSparklineGeometry([
      {
        frameIndex: 5,
        timestampUs: 0,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'SkippedStatic',
        repeatCount: 10,
      },
    ]);
    expect(singleRun.points).toHaveLength(2);
    expect(singleRun.points[0]!.x).toBeCloseTo(singleRun.padX, 4);
    expect(singleRun.points[1]!.x).toBeCloseTo(singleRun.width - singleRun.padX, 4);

    // Adversarial NaN / Infinity / negative inputs produce strictly finite, in-bounds coordinates.
    const adversarial = computeSparklineGeometry(
      [
        {
          frameIndex: Number.NaN,
          timestampUs: 0,
          dy: Number.POSITIVE_INFINITY,
          virtualY: 0,
          committedMaxY: 0,
          confidence: Number.NaN,
          action: 'Initial',
          repeatCount: -5,
        },
        {
          frameIndex: -10,
          timestampUs: 100,
          dy: Number.NEGATIVE_INFINITY,
          virtualY: 0,
          committedMaxY: 0,
          confidence: 5.0,
          action: 'Committed',
          repeatCount: Number.POSITIVE_INFINITY,
        },
        {
          frameIndex: 20,
          timestampUs: 200,
          dy: -50,
          virtualY: 0,
          committedMaxY: 0,
          confidence: -2.0,
          action: 'LowConfidenceGap',
          repeatCount: 3,
        },
      ],
      Number.NaN,
    );
    expect(adversarial.points.length).toBeGreaterThanOrEqual(3);
    for (const pt of adversarial.points) {
      expect(Number.isFinite(pt.x)).toBe(true);
      expect(Number.isFinite(pt.yDy)).toBe(true);
      expect(Number.isFinite(pt.yConf)).toBe(true);
      expect(pt.x).toBeGreaterThanOrEqual(adversarial.padX - 1e-6);
      expect(pt.x).toBeLessThanOrEqual(adversarial.width - adversarial.padX + 1e-6);
      expect(pt.yDy).toBeGreaterThanOrEqual(adversarial.padY - 1e-6);
      expect(pt.yDy).toBeLessThanOrEqual(adversarial.height - adversarial.padY + 1e-6);
      expect(pt.yConf).toBeGreaterThanOrEqual(adversarial.padY - 1e-6);
      expect(pt.yConf).toBeLessThanOrEqual(adversarial.height - adversarial.padY + 1e-6);
    }
  });

  it('summarizes seam quality metrics safely for empty and populated seam lists', () => {
    expect(summarizeSeamMetrics([])).toEqual({
      seamCount: 0,
      maxJumpRatio: null,
      minConfidence: null,
      maxRunnerUpConfidence: null,
    });

    const seams: SeamRecord[] = [
      {
        outputY: 600,
        frameIndex: 12,
        timestampUs: 200_000,
        dy: 320,
        confidence: 0.98,
        kind: 'Confident',
        seamSourceY: 420,
        featherRows: 128,
        seamJumpRatio: 1.08,
        runnerUpConfidence: 0.22,
      },
      {
        outputY: 1200,
        frameIndex: 35,
        timestampUs: 583_333,
        dy: 310,
        confidence: 0.87,
        kind: 'Confident',
        seamSourceY: 410,
        featherRows: 128,
        seamJumpRatio: 1.42,
        runnerUpConfidence: 0.41,
      },
    ];

    expect(summarizeSeamMetrics(seams)).toEqual({
      seamCount: 2,
      maxJumpRatio: 1.42,
      minConfidence: 0.87,
      maxRunnerUpConfidence: 0.41,
    });
  });
});
