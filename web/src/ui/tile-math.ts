import type { ScalePreset } from '../protocol.ts';

export const DEFAULT_MAX_TILE_DEVICE_PX = 1024;
export const MAX_TILE_DEVICE_PIXELS = 4_000_000;

export function computeScaledOutputDims(
  stitchedWidth: number,
  stitchedHeight: number,
  preset: ScalePreset,
): { readonly width: number; readonly height: number } {
  let num = 1;
  let den = 1;
  switch (preset) {
    case 'full':
      num = 1;
      den = 1;
      break;
    case 'threeQuarters':
      num = 3;
      den = 4;
      break;
    case 'half':
      num = 1;
      den = 2;
      break;
    case 'quarter':
      num = 1;
      den = 4;
      break;
  }
  return {
    width: Math.max(1, Math.floor((stitchedWidth * num) / den)),
    height: Math.max(1, Math.floor((stitchedHeight * num) / den)),
  };
}

/**
 * Validates that an incoming rendered tile corresponds to an actively requested tile slot
 * and matches the slot's expected device pixel dimensions.
 */
export function isTilePaintValid(
  slot: TileSlot | undefined,
  isRequested: boolean,
  width: number,
  height: number,
): boolean {
  if (!slot || !isRequested) {
    return false;
  }
  return width === slot.targetDeviceWidth && height === slot.targetDeviceHeight;
}

export interface TileSlot {
  readonly tileIndex: number;
  readonly startRow: number;
  readonly rowCount: number;
  readonly cssTop: number;
  readonly cssHeight: number;
  readonly targetDeviceWidth: number;
  readonly targetDeviceHeight: number;
}

export interface TileLayout {
  readonly stitchedWidth: number;
  readonly stitchedHeight: number;
  readonly cssPreviewWidth: number;
  readonly totalPreviewCssHeight: number;
  readonly targetDeviceWidth: number;
  readonly tiles: readonly TileSlot[];
}

export interface VisibleTileDiff {
  readonly toRender: readonly number[];
  readonly toRelease: readonly number[];
}

/**
 * Computes a virtualized vertical tile layout for `stitchedWidth × stitchedHeight`.
 *
 * Guarantees every tile satisfies:
 * - `targetDeviceHeight <= maxTileDevicePx` (default `1024`)
 * - `targetDeviceWidth * targetDeviceHeight <= MAX_TILE_DEVICE_PIXELS` (`4,000,000`)
 * - contiguous `startRow`/`rowCount` covering `[0, stitchedHeight)` with zero gaps or overlaps
 * - shared exact integer CSS edges: `cssTop`, `cssHeight`, and `totalPreviewCssHeight` are
 *   non-negative integers with `tiles[i].cssTop + tiles[i].cssHeight === tiles[i + 1].cssTop`
 *   and `tiles[last].cssTop + tiles[last].cssHeight === totalPreviewCssHeight`.
 */
export function computeTileLayout(
  stitchedWidth: number,
  stitchedHeight: number,
  cssPreviewWidth: number,
  dpr: number,
  maxTileDevicePx: number = DEFAULT_MAX_TILE_DEVICE_PX,
): TileLayout {
  const safeW = Number.isFinite(stitchedWidth) ? Math.floor(stitchedWidth) : 0;
  const safeH = Number.isFinite(stitchedHeight) ? Math.floor(stitchedHeight) : 0;
  if (safeW <= 0 || safeH <= 0) {
    return {
      stitchedWidth: 0,
      stitchedHeight: 0,
      cssPreviewWidth: Math.max(1, Number.isFinite(cssPreviewWidth) ? cssPreviewWidth : 1),
      totalPreviewCssHeight: 0,
      targetDeviceWidth: 1,
      tiles: [],
    };
  }

  const safeCssW = Math.max(1, Number.isFinite(cssPreviewWidth) ? cssPreviewWidth : safeW);
  const safeDpr = Math.max(1, Number.isFinite(dpr) ? dpr : 1);
  const safeMaxPx = Math.max(
    1,
    Math.floor(Number.isFinite(maxTileDevicePx) ? maxTileDevicePx : DEFAULT_MAX_TILE_DEVICE_PX),
  );

  const targetDeviceWidth = Math.max(
    1,
    Math.min(safeW, MAX_TILE_DEVICE_PIXELS, Math.round(safeCssW * safeDpr)),
  );
  const maxTileDeviceHeight = Math.max(
    1,
    Math.min(safeMaxPx, Math.floor(MAX_TILE_DEVICE_PIXELS / targetDeviceWidth)),
  );

  // Match stitch-core `render_preview_tile_rgba`: out_h = max(1, floor(rowCount * targetW / srcW)).
  const maxSourceRowsPerTile = Math.max(
    1,
    Math.floor((maxTileDeviceHeight * safeW) / targetDeviceWidth),
  );

  const exactTotalCssHeight = (safeH / safeW) * safeCssW;
  const tiles: TileSlot[] = [];

  let startRow = 0;
  let tileIndex = 0;
  while (startRow < safeH) {
    const rowCount = Math.min(maxSourceRowsPerTile, safeH - startRow);
    const targetDeviceHeight = Math.max(
      1,
      Math.floor((rowCount * targetDeviceWidth) / safeW),
    );
    const cssTop = Math.round((startRow / safeH) * exactTotalCssHeight);
    const cssBottom = Math.round(((startRow + rowCount) / safeH) * exactTotalCssHeight);
    const cssHeight = Math.max(0, cssBottom - cssTop);

    tiles.push({
      tileIndex,
      startRow,
      rowCount,
      cssTop,
      cssHeight,
      targetDeviceWidth,
      targetDeviceHeight,
    });

    startRow += rowCount;
    tileIndex += 1;
  }

  const totalPreviewCssHeight =
    tiles.length > 0
      ? tiles[tiles.length - 1]!.cssTop + tiles[tiles.length - 1]!.cssHeight
      : 0;

  return {
    stitchedWidth: safeW,
    stitchedHeight: safeH,
    cssPreviewWidth: safeCssW,
    totalPreviewCssHeight,
    targetDeviceWidth,
    tiles,
  };
}

/**
 * Maps a full-resolution vertical coordinate `seamOutputY` in `[0, stitchedHeight]` to CSS Y
 * across the entire virtualized preview container.
 */
export function mapSeamYToCssY(
  seamOutputY: number,
  stitchedHeight: number,
  totalPreviewCssHeight: number,
): number {
  if (stitchedHeight <= 0 || totalPreviewCssHeight <= 0) {
    return 0;
  }
  const clamped = Math.max(0, Math.min(seamOutputY, stitchedHeight));
  return (clamped / stitchedHeight) * totalPreviewCssHeight;
}

/**
 * Maps a full-resolution `seamOutputY` to its CSS Y offset inside a specific tile slot,
 * returning `null` if the seam falls outside `[tile.startRow, tile.startRow + tile.rowCount]`.
 */
export function mapSeamYToTileCssY(seamOutputY: number, tile: TileSlot): number | null {
  if (tile.rowCount <= 0) {
    return null;
  }
  const endRow = tile.startRow + tile.rowCount;
  if (seamOutputY < tile.startRow || seamOutputY > endRow) {
    return null;
  }
  return ((seamOutputY - tile.startRow) / tile.rowCount) * tile.cssHeight;
}

/**
 * Given the currently intersecting tile indices, computes which tiles should be rendered
 * (visible ± `overscan`, clamped to `[0, totalTiles - 1]`) and which should be released.
 */
export function computeVisibleTileRange(
  visibleIndices: Iterable<number>,
  totalTiles: number,
  overscan = 1,
): VisibleTileDiff {
  if (totalTiles <= 0) {
    return { toRender: [], toRelease: [] };
  }

  const safeOverscan = Math.max(0, Math.floor(overscan));
  const keepSet = new Set<number>();

  for (const rawIdx of visibleIndices) {
    if (!Number.isInteger(rawIdx) || rawIdx < 0 || rawIdx >= totalTiles) {
      continue;
    }
    const lo = Math.max(0, rawIdx - safeOverscan);
    const hi = Math.min(totalTiles - 1, rawIdx + safeOverscan);
    for (let i = lo; i <= hi; i++) {
      keepSet.add(i);
    }
  }

  const toRender: number[] = [];
  const toRelease: number[] = [];
  for (let i = 0; i < totalTiles; i++) {
    if (keepSet.has(i)) {
      toRender.push(i);
    } else {
      toRelease.push(i);
    }
  }

  return { toRender, toRelease };
}
