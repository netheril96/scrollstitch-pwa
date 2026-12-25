import type { SeamRecord } from '../protocol.ts';
import {
  computeTileLayout,
  computeVisibleTileRange,
  isTilePaintValid,
  mapSeamYToCssY,
  mapSeamYToTileCssY,
  type TileLayout,
  type TileSlot,
} from './tile-math.ts';

export interface TiledPreviewCallbacks {
  readonly onRequestTile: (
    tileIndex: number,
    startRow: number,
    rowCount: number,
    targetWidth: number,
  ) => void;
}

interface MountedTile {
  readonly slot: TileSlot;
  readonly slotEl: HTMLElement;
  readonly canvas: HTMLCanvasElement;
  readonly overlayEl: HTMLElement;
}

const DEFAULT_FALLBACK_PREVIEW_WIDTH = 360;
const RESIZE_DEBOUNCE_MS = 150;

export class TiledPreview {
  readonly element: HTMLElement;

  private readonly callbacks: TiledPreviewCallbacks;
  private readonly gapBannerEl: HTMLElement;
  private readonly viewportEl: HTMLElement;
  private readonly containerEl: HTMLElement;

  private layout: TileLayout | null = null;
  private seams: readonly SeamRecord[] = [];
  private debugEnabled = false;
  private lastLayoutCssWidth = 0;
  private observer: IntersectionObserver | null = null;
  private resizeObserver: ResizeObserver | null = null;
  private resizeTimer: ReturnType<typeof setTimeout> | null = null;
  private readonly mountedTiles = new Map<number, MountedTile>();
  private readonly visibleIndices = new Set<number>();
  private readonly requestedTiles = new Set<number>();
  private readonly renderedTiles = new Set<number>();

  constructor(callbacks: TiledPreviewCallbacks) {
    this.callbacks = callbacks;

    this.element = document.createElement('div');
    this.element.className = 'preview-card';
    this.element.dataset.testid = 'tiled-preview';

    this.gapBannerEl = document.createElement('div');
    this.gapBannerEl.className = 'banner banner-warn hidden';
    this.gapBannerEl.dataset.testid = 'gap-warning-banner';

    this.viewportEl = document.createElement('div');
    this.viewportEl.className = 'tiled-viewport';

    this.containerEl = document.createElement('div');
    this.containerEl.className = 'tiled-container';

    this.viewportEl.append(this.containerEl);
    this.element.append(this.gapBannerEl, this.viewportEl);
  }

  mount(
    stitchedWidth: number,
    stitchedHeight: number,
    seams: readonly SeamRecord[],
    debugEnabled: boolean,
  ): void {
    this.clear();
    this.seams = seams;
    this.debugEnabled = debugEnabled;

    const measuredWidth = this.viewportEl.clientWidth;
    const cssWidth = measuredWidth > 0 ? measuredWidth : DEFAULT_FALLBACK_PREVIEW_WIDTH;
    this.lastLayoutCssWidth = cssWidth;
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;

    this.layout = computeTileLayout(stitchedWidth, stitchedHeight, cssWidth, dpr);
    this.containerEl.style.height = `${this.layout.totalPreviewCssHeight.toFixed(2)}px`;

    this.renderGapWarningBanner();

    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => {
        const nextWidth = this.viewportEl.clientWidth;
        if (nextWidth <= 0 || Math.abs(nextWidth - this.lastLayoutCssWidth) < 2) {
          return;
        }
        if (this.resizeTimer !== null) {
          clearTimeout(this.resizeTimer);
        }
        this.resizeTimer = setTimeout(() => {
          this.resizeTimer = null;
          if (!this.layout) return;
          const latestWidth = this.viewportEl.clientWidth;
          if (latestWidth <= 0 || Math.abs(latestWidth - this.lastLayoutCssWidth) < 2) {
            return;
          }
          const savedWidth = this.layout.stitchedWidth;
          const savedHeight = this.layout.stitchedHeight;
          const savedSeams = this.seams;
          const savedDebug = this.debugEnabled;
          this.mount(savedWidth, savedHeight, savedSeams, savedDebug);
        }, RESIZE_DEBOUNCE_MS);
      });
      this.resizeObserver.observe(this.viewportEl);
    }

    if (typeof IntersectionObserver !== 'undefined') {
      this.observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            const idxStr = (entry.target as HTMLElement).dataset.tileIndex;
            if (idxStr === undefined) continue;
            const tileIndex = Number(idxStr);
            if (!Number.isInteger(tileIndex)) continue;
            if (entry.isIntersecting) {
              this.visibleIndices.add(tileIndex);
            } else {
              this.visibleIndices.delete(tileIndex);
            }
          }
          this.syncVisibleTiles();
        },
        {
          root: this.viewportEl,
          rootMargin: '200px 0px',
          threshold: 0.01,
        },
      );
    }

    for (const slot of this.layout.tiles) {
      const slotEl = document.createElement('div');
      slotEl.className = 'tile-slot';
      slotEl.dataset.tileIndex = String(slot.tileIndex);
      slotEl.style.top = `${slot.cssTop.toFixed(2)}px`;
      slotEl.style.height = `${slot.cssHeight.toFixed(2)}px`;

      const canvas = document.createElement('canvas');
      canvas.className = 'tile-canvas';

      const overlayEl = document.createElement('div');
      overlayEl.className = 'seam-overlay-layer';

      slotEl.append(canvas, overlayEl);
      this.containerEl.append(slotEl);

      const mounted: MountedTile = { slot, slotEl, canvas, overlayEl };
      this.mountedTiles.set(slot.tileIndex, mounted);
      this.renderTileSeams(mounted);
      this.observer?.observe(slotEl);
    }

    // Eagerly seed the top visible tile(s) immediately on mount so initial render never stalls.
    if (this.layout.tiles.length > 0) {
      this.visibleIndices.add(0);
      if (this.layout.tiles.length > 1) {
        this.visibleIndices.add(1);
      }
      this.syncVisibleTiles();
    }
  }

  paintTile(tileIndex: number, width: number, height: number, rgba: Uint8Array): void {
    const mounted = this.mountedTiles.get(tileIndex);
    const wasRequested = this.requestedTiles.has(tileIndex);
    if (!isTilePaintValid(mounted?.slot, wasRequested, width, height)) {
      return;
    }
    this.requestedTiles.delete(tileIndex);

    // If the tile scrolled out of the active render window while in-flight, drop cleanly.
    if (this.layout) {
      const { toRender } = computeVisibleTileRange(
        this.visibleIndices,
        this.layout.tiles.length,
        1,
      );
      if (!toRender.includes(tileIndex)) {
        return;
      }
    }

    if (width <= 0 || height <= 0 || rgba.byteLength < width * height * 4) {
      return;
    }

    mounted!.canvas.width = width;
    mounted!.canvas.height = height;
    const ctx = mounted!.canvas.getContext('2d');
    if (!ctx) return;

    const clamped = new Uint8ClampedArray(width * height * 4);
    clamped.set(rgba.subarray(0, clamped.length));
    ctx.putImageData(new ImageData(clamped, width, height), 0, 0);
    this.renderedTiles.add(tileIndex);
  }

  setDebugEnabled(enabled: boolean): void {
    if (this.debugEnabled === enabled) {
      return;
    }
    this.debugEnabled = enabled;
    for (const mounted of this.mountedTiles.values()) {
      this.renderTileSeams(mounted);
    }
  }

  scrollToOutputY(outputY: number): void {
    if (!this.layout) return;
    const cssY = mapSeamYToCssY(
      outputY,
      this.layout.stitchedHeight,
      this.layout.totalPreviewCssHeight,
    );
    this.viewportEl.scrollTo({
      top: Math.max(0, cssY - 80),
      behavior: 'smooth',
    });
  }

  clear(): void {
    if (this.resizeTimer !== null) {
      clearTimeout(this.resizeTimer);
      this.resizeTimer = null;
    }
    if (this.resizeObserver !== null) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    if (this.observer !== null) {
      this.observer.disconnect();
      this.observer = null;
    }
    for (const mounted of this.mountedTiles.values()) {
      mounted.canvas.width = 0;
      mounted.canvas.height = 0;
    }
    this.mountedTiles.clear();
    this.visibleIndices.clear();
    this.requestedTiles.clear();
    this.renderedTiles.clear();
    this.containerEl.textContent = '';
    this.containerEl.style.height = '0px';
    this.gapBannerEl.textContent = '';
    this.gapBannerEl.classList.add('hidden');
    this.layout = null;
    this.lastLayoutCssWidth = 0;
    this.seams = [];
  }

  private syncVisibleTiles(): void {
    if (!this.layout) return;
    const { toRender, toRelease } = computeVisibleTileRange(
      this.visibleIndices,
      this.layout.tiles.length,
      1,
    );

    for (const idx of toRelease) {
      const mounted = this.mountedTiles.get(idx);
      if (mounted && (this.renderedTiles.has(idx) || this.requestedTiles.has(idx))) {
        mounted.canvas.width = 0;
        mounted.canvas.height = 0;
        this.renderedTiles.delete(idx);
        this.requestedTiles.delete(idx);
      }
    }

    for (const idx of toRender) {
      if (this.renderedTiles.has(idx) || this.requestedTiles.has(idx)) {
        continue;
      }
      const mounted = this.mountedTiles.get(idx);
      if (!mounted) continue;
      this.requestedTiles.add(idx);
      this.callbacks.onRequestTile(
        mounted.slot.tileIndex,
        mounted.slot.startRow,
        mounted.slot.rowCount,
        mounted.slot.targetDeviceWidth,
      );
    }
  }

  private renderTileSeams(mounted: MountedTile): void {
    mounted.overlayEl.textContent = '';
    if (!this.debugEnabled || this.seams.length === 0) {
      return;
    }

    const endRow = mounted.slot.startRow + mounted.slot.rowCount;
    for (const seam of this.seams) {
      // Half-open [startRow, endRow) avoids duplicating a seam sitting on a tile boundary,
      // except for the very last tile where outputY === endRow is allowed.
      const isLastTile =
        this.layout !== null && mounted.slot.tileIndex === this.layout.tiles.length - 1;
      if (seam.outputY < mounted.slot.startRow) continue;
      if (seam.outputY > endRow || (!isLastTile && seam.outputY === endRow)) continue;

      const localCssY = mapSeamYToTileCssY(seam.outputY, mounted.slot);
      if (localCssY === null) continue;

      const line = document.createElement('div');
      line.className =
        seam.kind === 'LowConfidenceGap'
          ? 'seam-line seam-line-gap'
          : 'seam-line seam-line-confident';
      line.style.top = `${localCssY.toFixed(2)}px`;

      const badge = document.createElement('span');
      const jumpText = Number.isFinite(seam.seamJumpRatio)
        ? ` · ${seam.seamJumpRatio.toFixed(2)}×`
        : '';
      if (seam.kind === 'LowConfidenceGap') {
        badge.className = 'seam-badge';
        badge.textContent = `Gap y=${seam.outputY} · dy=${seam.dy} · ${Math.round(seam.confidence * 100)}%${jumpText}`;
      } else {
        badge.className = 'seam-badge seam-badge-confident';
        badge.textContent = `dy=${seam.dy} · ${Math.round(seam.confidence * 100)}%${jumpText}`;
      }
      line.append(badge);

      mounted.overlayEl.append(line);
    }
  }

  private renderGapWarningBanner(): void {
    this.gapBannerEl.textContent = '';
    const gaps = this.seams.filter((s) => s.kind === 'LowConfidenceGap');
    if (gaps.length === 0) {
      this.gapBannerEl.classList.add('hidden');
      return;
    }

    this.gapBannerEl.classList.remove('hidden');

    const title = document.createElement('div');
    title.className = 'banner-header';
    title.textContent = `${gaps.length} low-confidence jump${gaps.length === 1 ? '' : 's'} detected (fast scroll flick)`;

    const links = document.createElement('div');
    links.className = 'gap-links';

    for (const gap of gaps) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'gap-jump-btn';
      btn.textContent = `Jump to y=${gap.outputY}px`;
      btn.addEventListener('click', () => {
        this.scrollToOutputY(gap.outputY);
      });
      links.append(btn);
    }

    this.gapBannerEl.append(title, links);
  }
}
