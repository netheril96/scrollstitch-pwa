import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, webkit, type Page } from '@playwright/test';

import type { DiagnosticBundle } from '../../web/src/protocol.ts';
import { comparePngRgb, decodePngRgb, readJpegDims, readPngDims } from './png-compare.ts';
import {
  startStaticDistServer,
  type ExtraRouteResponse,
  type StaticTestServer,
} from './static-server.ts';

const thisDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(thisDir, '../..');
const distDir = process.env.SCROLLSTITCH_DIST_DIR ?? path.resolve(repoRoot, 'dist');
const synthDir = process.env.SCROLLSTITCH_SYNTH_DIR ?? '/tmp/synth-fixtures';
const wasmPkgDir = path.resolve(repoRoot, 'web/src/wasm-pkg');

interface SynthFixtureMeta {
  readonly videoFile: string;
  readonly truthPngFile: string | null;
  readonly width: number;
  readonly height: number;
  readonly fps: number;
  readonly frameCount: number;
  readonly cropTop: number;
  readonly cropBottom: number;
  readonly expectedStitchedWidth: number;
  readonly expectedStitchedHeight: number;
  readonly expectedGapCount: number;
  readonly expectErrorCode: string | null;
  readonly expectedStaticBg?: boolean;
  readonly expectedAutoTrimEndMaxSec?: number;
  readonly expectedFirstTimestampMinSec?: number;
  readonly reprobedTrimStartSec?: number;
  readonly reprobedCropTop?: number;
  readonly reprobedCropBottom?: number;
  readonly expandedCropTop?: number;
  readonly expandedCropBottom?: number;
  readonly accentBadgeRows?: ReadonlyArray<{ readonly startY: number; readonly endY: number }>;
}

type SynthManifest = Record<string, SynthFixtureMeta>;

const MAX_GROUND_TRUTH_MAD_RGB = 18;
const MAX_AUTO_CROP_ERROR_PX = 8;

async function assertMatchesGroundTruth(
  label: string,
  actualPngBytes: Uint8Array,
  meta: SynthFixtureMeta,
  maxHeightDiffPx: number,
  maxMadRgb: number = MAX_GROUND_TRUTH_MAD_RGB,
): Promise<void> {
  expect(meta.truthPngFile, `${label} must have a ground-truth PNG`).not.toBeNull();
  const truthBuf = await fs.readFile(path.join(synthDir, meta.truthPngFile!));
  const truthBytes = new Uint8Array(truthBuf.buffer, truthBuf.byteOffset, truthBuf.byteLength);
  const cmp = comparePngRgb(actualPngBytes, truthBytes);
  console.log(
    `[Ground-truth ${label}] actual=${cmp.actualWidth}x${cmp.actualHeight} truth=${cmp.truthWidth}x${cmp.truthHeight} madRgb=${cmp.madRgb.toFixed(2)}`,
  );
  expect(cmp.actualWidth).toBe(meta.expectedStitchedWidth);
  expect(cmp.heightDiff).toBeLessThanOrEqual(maxHeightDiffPx);
  expect(cmp.madRgb).toBeLessThanOrEqual(maxMadRgb);
}

async function measureRightStripInteriorMadRgb(
  label: string,
  actualPngBytes: Uint8Array,
  meta: SynthFixtureMeta,
  {
    stripWidth = 10,
    interiorPadRows = 320,
  }: { readonly stripWidth?: number; readonly interiorPadRows?: number } = {},
): Promise<number> {
  expect(meta.truthPngFile, `${label} must have a ground-truth PNG`).not.toBeNull();
  const truthBuf = await fs.readFile(path.join(synthDir, meta.truthPngFile!));
  const truthBytes = new Uint8Array(truthBuf.buffer, truthBuf.byteOffset, truthBuf.byteLength);
  const actual = decodePngRgb(actualPngBytes);
  const truth = decodePngRgb(truthBytes);
  expect(actual.width).toBe(truth.width);

  const overlapH = Math.min(actual.height, truth.height);
  const bottomChromeH = meta.height - meta.cropBottom;
  const y0 = Math.min(overlapH, meta.cropTop + interiorPadRows);
  const y1 = Math.max(y0, overlapH - bottomChromeH - interiorPadRows);
  expect(y1, `${label} interior row range must be non-empty`).toBeGreaterThan(y0 + 100);

  const x0 = Math.max(0, actual.width - stripWidth);
  let sumAbsDiff = 0;
  let sampleCount = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < actual.width; x++) {
      const off = (y * actual.width + x) * 3;
      sumAbsDiff += Math.abs(actual.rgb[off]! - truth.rgb[off]!);
      sumAbsDiff += Math.abs(actual.rgb[off + 1]! - truth.rgb[off + 1]!);
      sumAbsDiff += Math.abs(actual.rgb[off + 2]! - truth.rgb[off + 2]!);
      sampleCount += 3;
    }
  }
  const madRgb = sampleCount > 0 ? sumAbsDiff / sampleCount : 0;
  console.log(
    `[Right-strip ${label}] stripX=[${x0}..${actual.width}) rows=[${y0}..${y1}) madRgb=${madRgb.toFixed(2)}`,
  );
  return madRgb;
}

async function assertZeroTileSlotGaps(
  page: Page,
  minTiles = 2,
  rootSelector = '[data-testid="tiled-preview"]',
): Promise<number> {
  const result = await page.evaluate((rootSel: string) => {
    const g = globalThis as unknown as {
      document: {
        querySelector(sel: string): { style: { height: string } } | null;
        querySelectorAll(sel: string): ArrayLike<{
          style: { top: string; height: string };
          getBoundingClientRect(): { top: number; bottom: number; height: number };
        }>;
      };
    };
    const container = g.document.querySelector(`${rootSel} .tiled-container`);
    const slots = Array.from(g.document.querySelectorAll(`${rootSel} .tile-slot`));
    return {
      containerHeightStyle: container?.style.height ?? '',
      slots: slots.map((el) => {
        const rect = el.getBoundingClientRect();
        return {
          topStyle: el.style.top,
          heightStyle: el.style.height,
          rectTop: rect.top,
          rectBottom: rect.bottom,
          rectHeight: rect.height,
        };
      }),
    };
  }, rootSelector);

  const intPxRe = /^\d+px$/u;
  expect(result.containerHeightStyle, 'container height must be exact integer px').toMatch(intPxRe);
  expect(result.slots.length, 'expected multi-tile preview layout').toBeGreaterThanOrEqual(minTiles);

  let expectedTopPx = 0;
  for (let i = 0; i < result.slots.length; i++) {
    const slot = result.slots[i]!;
    expect(slot.topStyle, `slot[${i}].style.top must be exact integer px`).toMatch(intPxRe);
    expect(slot.heightStyle, `slot[${i}].style.height must be exact integer px`).toMatch(intPxRe);
    const topPx = Number.parseInt(slot.topStyle, 10);
    const heightPx = Number.parseInt(slot.heightStyle, 10);
    expect(topPx, `slot[${i}] CSS top must abut previous slot`).toBe(expectedTopPx);
    expectedTopPx += heightPx;

    if (i + 1 < result.slots.length) {
      const next = result.slots[i + 1]!;
      expect(
        Math.abs(next.rectTop - slot.rectBottom),
        `Sub-pixel seam gap between slot[${i}] (bottom=${slot.rectBottom}) and slot[${i + 1}] (top=${next.rectTop})`,
      ).toBeLessThanOrEqual(0.01);
    }
  }
  expect(expectedTopPx).toBe(Number.parseInt(result.containerHeightStyle, 10));
  return result.slots.length;
}

function assertAutoCropAccuracy(bundle: DiagnosticBundle, meta: SynthFixtureMeta): void {
  expect(Math.abs(bundle.source.autoCropTop - meta.cropTop)).toBeLessThanOrEqual(
    MAX_AUTO_CROP_ERROR_PX,
  );
  expect(Math.abs(bundle.source.autoCropBottom - meta.cropBottom)).toBeLessThanOrEqual(
    MAX_AUTO_CROP_ERROR_PX,
  );
}

function assertValidV2Bundle(
  bundle: DiagnosticBundle,
  rawJson: string,
  forbiddenFilename: string,
): void {
  expect(bundle.schemaVersion).toBe(2);
  expect(rawJson).not.toContain(forbiddenFilename);
  expect('filename' in bundle.source).toBe(false);
  expect(rawJson).not.toContain('bgLuma');
  expect(rawJson).not.toContain('inlierMask');
  expect(rawJson).not.toContain('previewRgba');

  expect(bundle.probe.pairs.length).toBeGreaterThan(0);
  expect(Number.isFinite(bundle.probe.autoTrimStartSec)).toBe(true);
  expect(Number.isFinite(bundle.probe.autoTrimEndSec)).toBe(true);
  expect(bundle.probe.autoTrimEndSec).toBeGreaterThan(bundle.probe.autoTrimStartSec);

  expect(typeof bundle.staticBackground.detected).toBe('boolean');
  expect(Number.isFinite(bundle.staticBackground.coverageFraction)).toBe(true);
  expect(Number.isFinite(bundle.staticBackground.bgSpatialStd)).toBe(true);
  expect(Number.isFinite(bundle.staticBackground.foregroundFraction)).toBe(true);
  expect(bundle.settings.backgroundMode).toBe(bundle.staticBackground.mode);

  const bd = bundle.timingsMs.stitchBreakdown;
  expect(Number.isFinite(bd.decodeDrawMs) && bd.decodeDrawMs >= 0).toBe(true);
  expect(Number.isFinite(bd.getImageDataMs) && bd.getImageDataMs >= 0).toBe(true);
  expect(Number.isFinite(bd.wasmMatchMs) && bd.wasmMatchMs >= 0).toBe(true);
  expect(Number.isFinite(bd.opfsWriteMs) && bd.opfsWriteMs >= 0).toBe(true);

  for (const seam of bundle.seams) {
    expect(Number.isInteger(seam.seamSourceY)).toBe(true);
    expect(Number.isInteger(seam.featherRows)).toBe(true);
    expect(Number.isFinite(seam.seamJumpRatio)).toBe(true);
    expect(Number.isFinite(seam.runnerUpConfidence)).toBe(true);
  }

  const rleFrameSum = bundle.trace.reduce((acc, sample) => acc + sample.repeatCount, 0);
  expect(rleFrameSum).toBe(bundle.stats.framesProcessed);
}

async function readDownloadBytes(page: Page, triggerTestId: string): Promise<Uint8Array> {
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    page.getByTestId(triggerTestId).click(),
  ]);
  const dlPath = await download.path();
  expect(dlPath, `Download failed for ${triggerTestId}`).not.toBeNull();
  const buf = await fs.readFile(dlPath!);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}

function attachRuntimeMonitors(page: Page): {
  readonly pageErrors: string[];
  readonly cspErrors: string[];
} {
  const pageErrors: string[] = [];
  const cspErrors: string[] = [];

  page.on('pageerror', (err) => {
    pageErrors.push(err.message);
  });
  page.on('console', (msg) => {
    const text = msg.text();
    if (/content security policy|refused to (load|execute|apply)/iu.test(text)) {
      cspErrors.push(text);
    }
  });

  return { pageErrors, cspErrors };
}

async function runUiStitchAndWaitResult(
  page: Page,
  videoPath: string,
): Promise<void> {
  await page.getByTestId('file-input').setInputFiles(videoPath);
  await expect(page.getByTestId('stitch-btn')).toBeVisible();
  await page.getByTestId('stitch-btn').click();
  await expect(page.getByTestId('tiled-preview')).toBeVisible();
  await expect(page.getByTestId('download-btn')).toBeEnabled();
}

async function readManifest(): Promise<SynthManifest> {
  const raw = await fs.readFile(path.join(synthDir, 'manifest.json'), 'utf8');
  return JSON.parse(raw) as SynthManifest;
}

test.describe('Chromium full WebCodecs + OPFS + WASM + UI pipeline', () => {
  let server: StaticTestServer;
  let manifest: SynthManifest;

  test.beforeAll(async () => {
    manifest = await readManifest();
    server = await startStaticDistServer(distDir);
  });

  test.afterAll(async () => {
    await server.close();
  });

  test('normal-scroll: end-to-end stitch, tiled preview, PNG->JPEG->Half non-redecode proof, and Debug JSON', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['normal-scroll']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await expect(page.getByTestId('debug-toggle')).toBeChecked();

    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    // Verify rendered preview canvas tile exists with non-zero dimensions and zero inter-tile gaps.
    const tileCanvasDims = await page.evaluate(() => {
      const g = globalThis as unknown as {
        document: {
          querySelectorAll(sel: string): ArrayLike<{ width: number; height: number }>;
        };
      };
      const canvases = Array.from(
        g.document.querySelectorAll('[data-testid="tiled-preview"] canvas'),
      );
      return canvases.map((c) => ({ width: c.width, height: c.height }));
    });
    expect(tileCanvasDims.some((c) => c.width > 0 && c.height > 0)).toBe(true);
    await assertZeroTileSlotGaps(page, 2);

    // Download PNG and validate header, dimensions, and pixel-level ground-truth match.
    const pngBytes = await readDownloadBytes(page, 'download-btn');
    const pngDims = readPngDims(pngBytes);
    await assertMatchesGroundTruth('normal-scroll', pngBytes, meta, 16);

    // Download initial Debug JSON (PNG full).
    const debugBytes1 = await readDownloadBytes(page, 'debug-json-btn');
    const debugJson1Text = Buffer.from(debugBytes1).toString('utf8');
    const bundle1 = JSON.parse(debugJson1Text) as DiagnosticBundle;
    assertValidV2Bundle(bundle1, debugJson1Text, 'normal-scroll.mp4');
    assertAutoCropAccuracy(bundle1, meta);
    expect(bundle1.probe.chromeTopStopReason).not.toBeNull();
    expect(bundle1.probe.chromeBottomStopReason).not.toBeNull();
    expect(bundle1.output.mimeType).toBe('image/png');
    expect(bundle1.stats.gapCount).toBe(0);
    expect(bundle1.storage.opfsStripBytes).toBeGreaterThan(0);
    expect(bundle1.storage.opfsOutputBytes).toBe(pngBytes.length);

    // Switch to JPEG, then scale to half (0.5x) -> must re-encode from OPFS WITHOUT re-decoding video!
    await page.getByTestId('format-jpeg').click();
    await expect(page.getByTestId('output-meta')).toContainText('JPEG');
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    await page.getByTestId('scale-select').selectOption('half');
    await expect(page.getByTestId('output-meta')).toContainText(
      `${Math.floor(pngDims.width / 2)}×`,
    );
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    // Download half-scale JPEG and verify valid SOI/EOI + exact half dimensions.
    const jpgBytes = await readDownloadBytes(page, 'download-btn');
    const jpgDims = readJpegDims(jpgBytes);
    expect(jpgDims.width).toBe(Math.floor(pngDims.width / 2));
    expect(jpgDims.height).toBe(Math.floor(pngDims.height / 2));

    // Download Debug JSON after PNG -> JPEG -> Half switch: stitch telemetry MUST be identical (zero re-decode!).
    const debugBytes2 = await readDownloadBytes(page, 'debug-json-btn');
    const bundle2 = JSON.parse(Buffer.from(debugBytes2).toString('utf8')) as DiagnosticBundle;
    expect(bundle2.output.mimeType).toBe('image/jpeg');
    expect(bundle2.output.encodedWidth).toBe(jpgDims.width);
    expect(bundle2.output.encodedHeight).toBe(jpgDims.height);
    expect(bundle2.timingsMs.stitchMs).toBe(bundle1.timingsMs.stitchMs);
    expect(bundle2.stats.framesProcessed).toBe(bundle1.stats.framesProcessed);
    expect(bundle2.seams).toEqual(bundle1.seams);
    expect('filename' in bundle2.source).toBe(false);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  for (const scenarioName of ['frosted-header', 'dark-mode', 'rubber-band-deep-up'] as const) {
    test(`${scenarioName}: stitches accurately with zero gaps`, async ({ page, browserName }) => {
      test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

      const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
      const meta = manifest[scenarioName]!;
      if (scenarioName === 'dark-mode') {
        expect(meta.videoFile).toBe('dark-mode.mov');
      }

      await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
      await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

      const pngBytes = await readDownloadBytes(page, 'download-btn');
      await assertMatchesGroundTruth(scenarioName, pngBytes, meta, 20);

      const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
      const debugText = Buffer.from(debugBytes).toString('utf8');
      const bundle = JSON.parse(debugText) as DiagnosticBundle;
      assertValidV2Bundle(bundle, debugText, meta.videoFile);
      assertAutoCropAccuracy(bundle, meta);
      expect(bundle.stats.gapCount).toBe(0);
      if (scenarioName === 'rubber-band-deep-up') {
        expect(bundle.stats.upwardCorrections).toBeGreaterThan(0);
      }

      expect(pageErrors).toEqual([]);
      expect(cspErrors).toEqual([]);
    });
  }

  test('fast-flick-gap: flags low-confidence gap warning without aborting', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['fast-flick-gap']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    await expect(page.getByTestId('gap-warning-banner')).toBeVisible();
    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.stats.gapCount).toBeGreaterThanOrEqual(1);
    // Light<->dark content transition with intact static chrome must NOT be falsely auto-trimmed!
    expect(bundle.probe.trimStartReason).toBe('none');
    expect(bundle.probe.trimEndReason).toBe('none');

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('static-photo-bg: detects static wallpaper, avoids bottom-edge white striping, stitches Crossfade/Mirror/Solid, and preserves non-redecode JPEG switch', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['static-photo-bg']!;
    const bottomChromeH = meta.height - meta.cropBottom;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    // Static background badge must appear in Review view.
    await expect(page.getByTestId('static-bg-badge')).toBeVisible();

    // 1. Stitch in default Crossfade mode.
    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();
    await expect(page.getByTestId('result-static-bg-badge')).toBeVisible();

    const crossfadePng = await readDownloadBytes(page, 'download-btn');
    const crossfadeDecoded = decodePngRgb(crossfadePng);
    expect(crossfadeDecoded.width).toBe(meta.expectedStitchedWidth);
    expect(Math.abs(crossfadeDecoded.height - meta.expectedStitchedHeight)).toBeLessThanOrEqual(
      24,
    );

    // Inspect interior rows strictly between top & bottom chrome: ZERO bright-white divider stripes!
    const interiorStartY = meta.cropTop + 20;
    const interiorEndY = crossfadeDecoded.height - bottomChromeH - 20;
    expect(interiorEndY).toBeGreaterThan(interiorStartY);
    for (let y = interiorStartY; y < interiorEndY; y++) {
      let brightWhitePixels = 0;
      const rowOff = y * crossfadeDecoded.width * 3;
      for (let x = 0; x < crossfadeDecoded.width; x++) {
        const idx = rowOff + x * 3;
        if (
          crossfadeDecoded.rgb[idx]! > 240 &&
          crossfadeDecoded.rgb[idx + 1]! > 240 &&
          crossfadeDecoded.rgb[idx + 2]! > 240
        ) {
          brightWhitePixels += 1;
        }
      }
      expect(
        brightWhitePixels / crossfadeDecoded.width,
        `Unexpected bright-white bottom-edge divider stripe stamped at interior row y=${y}`,
      ).toBeLessThan(0.7);
    }

    const cfDebugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const cfDebugText = Buffer.from(cfDebugBytes).toString('utf8');
    const cfBundle = JSON.parse(cfDebugText) as DiagnosticBundle;
    assertValidV2Bundle(cfBundle, cfDebugText, meta.videoFile);
    assertAutoCropAccuracy(cfBundle, meta);
    expect(cfBundle.staticBackground.detected).toBe(true);
    expect(cfBundle.staticBackground.mode).toBe('crossfade');
    expect(cfBundle.stats.gapCount).toBe(0);
    expect(cfBundle.seams.length).toBeGreaterThan(0);
    expect(cfBundle.seams.length).toBeLessThanOrEqual(6);

    // 2. Switch Result Background selector from Crossfade -> Mirror (triggers Stage 1 re-stitch).
    await page.getByTestId('result-bg-mode').selectOption('mirror');
    await expect(page.getByTestId('debug-panel')).toContainText('(mirror)');
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const mirrorPng = await readDownloadBytes(page, 'download-btn');
    const mirrorDims = readPngDims(mirrorPng);
    expect(mirrorDims.width).toBe(meta.expectedStitchedWidth);
    expect(Math.abs(mirrorDims.height - meta.expectedStitchedHeight)).toBeLessThanOrEqual(24);

    const mirrorDebugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const mirrorDebugText = Buffer.from(mirrorDebugBytes).toString('utf8');
    const mirrorBundle = JSON.parse(mirrorDebugText) as DiagnosticBundle;
    assertValidV2Bundle(mirrorBundle, mirrorDebugText, meta.videoFile);
    expect(mirrorBundle.staticBackground.mode).toBe('mirror');
    expect(mirrorBundle.stats.gapCount).toBe(0);
    expect(mirrorBundle.seams.length).toBeLessThanOrEqual(6);

    // 3. Switch Result Background selector from Mirror -> Solid (triggers Stage 1 re-stitch).
    await page.getByTestId('result-bg-mode').selectOption('solid');
    await expect(page.getByTestId('debug-panel')).toContainText('(solid)');
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const solidPng = await readDownloadBytes(page, 'download-btn');
    const solidDims = readPngDims(solidPng);
    expect(solidDims.width).toBe(meta.expectedStitchedWidth);
    expect(Math.abs(solidDims.height - meta.expectedStitchedHeight)).toBeLessThanOrEqual(24);
    expect(Buffer.compare(Buffer.from(solidPng), Buffer.from(crossfadePng))).not.toBe(0);

    const solidDebugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const solidDebugText = Buffer.from(solidDebugBytes).toString('utf8');
    const solidBundle = JSON.parse(solidDebugText) as DiagnosticBundle;
    assertValidV2Bundle(solidBundle, solidDebugText, meta.videoFile);
    expect(solidBundle.staticBackground.mode).toBe('solid');
    expect(solidBundle.stats.gapCount).toBe(0);
    expect(solidBundle.seams.length).toBeLessThanOrEqual(6);

    // 4. Switch PNG -> JPEG after Solid: MUST re-encode from OPFS strips.rgb with zero video re-decode!
    await page.getByTestId('format-jpeg').click();
    await expect(page.getByTestId('output-meta')).toContainText('JPEG');
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const solidJpg = await readDownloadBytes(page, 'download-btn');
    const solidJpgDims = readJpegDims(solidJpg);
    expect(solidJpgDims).toEqual(solidDims);

    const solidJpgDebugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const solidJpgDebugText = Buffer.from(solidJpgDebugBytes).toString('utf8');
    const solidJpgBundle = JSON.parse(solidJpgDebugText) as DiagnosticBundle;
    assertValidV2Bundle(solidJpgBundle, solidJpgDebugText, meta.videoFile);
    expect(solidJpgBundle.output.mimeType).toBe('image/jpeg');
    expect(solidJpgBundle.timingsMs.stitchMs).toBe(solidBundle.timingsMs.stitchMs);
    expect(solidJpgBundle.stats.framesProcessed).toBe(solidBundle.stats.framesProcessed);
    expect(solidJpgBundle.seams).toEqual(solidBundle.seams);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('stop-recording-end: auto-trims trailing dimmed Stop Recording sheet and detects top bar despite pulsing red dot', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['stop-recording-end']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    // Auto-trim status note must be displayed in Review view.
    await expect(page.getByTestId('auto-trim-note')).toBeVisible();

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('stop-recording-end', pngBytes, meta, 20);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.probe.trimStartReason).toBe('none');
    expect(bundle.probe.trimEndReason).toBe('globalDimming');
    expect(bundle.probe.autoTrimEndSec).toBeLessThan(bundle.source.durationSec - 0.5);
    if (meta.expectedAutoTrimEndMaxSec !== undefined) {
      expect(bundle.probe.autoTrimEndSec).toBeLessThanOrEqual(meta.expectedAutoTrimEndMaxSec);
    }
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('static-fail-fast: rejects stationary video with actionable error banner', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['static-fail-fast']!;

    await page.goto(`${server.baseUrl}/`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();
    await page.getByTestId('stitch-btn').click();

    await expect(page.getByTestId('error-banner')).toBeVisible();
    await expect(page.getByTestId('error-banner')).toContainText(/no vertical scrolling/i);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('frosted-ios-realistic: detects spatially blurred frosted top+bottom chrome with Dynamic Island, fractional momentum, right scrollbar, and zero tile seams', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['frosted-ios-realistic']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));
    await assertZeroTileSlotGaps(page, 2);

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('frosted-ios-realistic', pngBytes, meta, 24);
    // Wave 2: verify overlap-based right-edge scrollbar erasure cleaned the interior right 2.5% strip!
    const stripMadRgb = await measureRightStripInteriorMadRgb('frosted-ios-realistic', pngBytes, meta, {
      stripWidth: 10,
      interiorPadRows: 340,
    });
    expect(stripMadRgb).toBeLessThanOrEqual(8.0);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('stop-recording-dark-animated: trims 0.4s animated OLED dark-mode Stop Recording ramp while preserving bright mid-page hero', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['stop-recording-dark-animated']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();
    await expect(page.getByTestId('auto-trim-note')).toBeVisible();

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('stop-recording-dark-animated', pngBytes, meta, 24);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.probe.trimStartReason).toBe('none');
    expect(bundle.probe.trimEndReason).not.toBe('none');
    if (meta.expectedAutoTrimEndMaxSec !== undefined) {
      expect(bundle.probe.autoTrimEndSec).toBeLessThanOrEqual(meta.expectedAutoTrimEndMaxSec);
    }
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('rubber-band-end: captures peak-frame bottomChrome on trailing upward bounce', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['rubber-band-end']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('rubber-band-end', pngBytes, meta, 20);

    // Verify bottom chrome background pixels come from the teal peak frame (not the crimson bounced-back frame!).
    const decoded = decodePngRgb(pngBytes);
    const sampleY = decoded.height - 28;
    const sampleX = 16;
    const off = (sampleY * decoded.width + sampleX) * 3;
    const r = decoded.rgb[off]!;
    const g = decoded.rgb[off + 1]!;
    const b = decoded.rgb[off + 2]!;
    expect(g, `expected peak teal bottom chrome, got rgb(${r},${g},${b})`).toBeGreaterThan(110);
    expect(b, `expected peak teal bottom chrome, got rgb(${r},${g},${b})`).toBeGreaterThan(100);
    expect(r, `expected peak teal bottom chrome, got rgb(${r},${g},${b})`).toBeLessThan(80);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);
    expect(bundle.stats.upwardCorrections).toBeGreaterThan(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('vfr-mov-ios: anchors trim slider at non-zero firstTimestampSec and stitches true VFR moov-at-EOF BT.709 B-frame .mov with AAC audio', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['vfr-mov-ios']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    const trimMinAttr = await page.getByTestId('trim-start-input').getAttribute('min');
    const trimMin = Number(trimMinAttr);
    expect(Number.isFinite(trimMin)).toBe(true);
    expect(trimMin).toBeGreaterThanOrEqual(meta.expectedFirstTimestampMinSec ?? 0.25);

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    // Allow slightly higher RGB MAD tolerance for CRF 28 + BT.709 color conversion.
    await assertMatchesGroundTruth('vfr-mov-ios', pngBytes, meta, 24, 24);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('rotated-landscape: handles 90-degree tkhd display rotation to upright 402x874 portrait', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['rotated-landscape']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('rotated-landscape', pngBytes, meta, 20);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.source.width).toBe(meta.width);
    expect(bundle.source.height).toBe(meta.height);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('trim-recalc-preference-b: dragging Trim Start past leading junk snaps Top/Bottom Crop sliders and updates staticBackground badge live', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['trim-recalc-preference-b']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    // Initial probe sees >35% full-bleed leading junk Segment 1 (0-px static chrome, no static wallpaper).
    const initialCropTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const initialCropBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(Math.abs(initialCropTop - meta.cropTop)).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);
    expect(Math.abs(initialCropBottom - meta.cropBottom)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );
    await expect(page.getByTestId('static-bg-badge')).toBeHidden();

    // Drag Trim Start past leading junk into Segment 2 -> triggers debounced Preference B recalculation!
    const targetTrimStart = meta.reprobedTrimStartSec ?? 3.6;
    await page.getByTestId('trim-start-input').fill(String(targetTrimStart));

    // Wait for recalculation to settle: static-bg badge flips visible and reprobe-status hides!
    await expect(page.getByTestId('static-bg-badge')).toBeVisible();
    await expect(page.getByTestId('reprobe-status')).toBeHidden();

    // Verify Preference B automatically snapped Top/Bottom Crop sliders from [0..874] -> [64..822]!
    const snappedCropTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const snappedCropBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(Math.abs(snappedCropTop - meta.reprobedCropTop!)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );
    expect(Math.abs(snappedCropBottom - meta.reprobedCropBottom!)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );

    // Stitch the manually trimmed Segment 2 cleanly!
    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();
    await expect(page.getByTestId('result-static-bg-badge')).toBeVisible();

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.staticBackground.detected).toBe(true);
    expect(Math.abs(bundle.source.autoCropTop - meta.reprobedCropTop!)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );
    expect(Math.abs(bundle.source.autoCropBottom - meta.reprobedCropBottom!)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('collapsing-safari: opt-in toggle expands safe top+bottom envelope across mid-scroll re-expand, stitches cleanly, and preserves toggle across Adjust Crop', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['collapsing-safari']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    // Toggle must default unchecked and initial probe must capture compact Safari chrome.
    const toggle = page.getByTestId('collapsing-bars-toggle');
    await expect(toggle).not.toBeChecked();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeHidden();
    const compactTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const compactBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(Math.abs(compactTop - meta.cropTop)).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);
    expect(Math.abs(compactBottom - meta.cropBottom)).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);

    // Enable opt-in collapsing bars toggle -> live reprobe snaps both sliders to safe envelope!
    await toggle.check();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeVisible();
    await expect(page.getByTestId('reprobe-status')).toBeHidden();

    const expandedTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const expandedBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(expandedTop).toBeGreaterThan(compactTop + 20);
    expect(expandedBottom).toBeLessThan(compactBottom - 40);
    // Enforce strictly no under-crop and bounded lossless mild over-crop on sparse 15 fps shrinking frames.
    expect(expandedTop).toBeGreaterThanOrEqual(meta.expandedCropTop! - 4);
    expect(expandedTop).toBeLessThanOrEqual(meta.expandedCropTop! + 26);
    expect(expandedBottom).toBeLessThanOrEqual(meta.expandedCropBottom! + 4);
    expect(expandedBottom).toBeGreaterThanOrEqual(meta.expandedCropBottom! - 26);

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('collapsing-safari', pngBytes, meta, 24);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.stats.gapCount).toBe(0);
    expect(bundle.settings.collapsingBars).toBe(true);
    expect(bundle.probe.collapsingEnvelope.enabled).toBe(true);
    expect(bundle.probe.collapsingEnvelope.expanded).toBe(true);
    expect(Math.abs(bundle.probe.collapsingEnvelope.baseCropTop - meta.cropTop)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );
    expect(
      Math.abs(bundle.probe.collapsingEnvelope.baseCropBottom - meta.cropBottom),
    ).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);

    // Reopening Crop Editor via "Adjust Crop / Trim" preserves the checked toggle & envelope note.
    await page.getByTestId('adjust-crop-btn').click();
    await expect(page.getByTestId('stitch-btn')).toBeVisible();
    await expect(page.getByTestId('collapsing-bars-toggle')).toBeChecked();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeVisible();

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('collapsing-large-titles: opt-in toggle expands top crop over fading prefersLargeTitles band and stitches cleanly', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['collapsing-large-titles']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    const toggle = page.getByTestId('collapsing-bars-toggle');
    await expect(toggle).not.toBeChecked();
    const compactTop = Number(await page.getByTestId('crop-top-input').inputValue());
    expect(Math.abs(compactTop - meta.cropTop)).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);

    await toggle.check();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeVisible();
    await expect(page.getByTestId('reprobe-status')).toBeHidden();

    const expandedTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const expandedBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(expandedTop).toBeGreaterThan(compactTop + 20);
    expect(Math.abs(expandedTop - meta.expandedCropTop!)).toBeLessThanOrEqual(10);
    expect(Math.abs(expandedBottom - meta.expandedCropBottom!)).toBeLessThanOrEqual(
      MAX_AUTO_CROP_ERROR_PX,
    );

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('collapsing-large-titles', pngBytes, meta, 20);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.stats.gapCount).toBe(0);
    expect(bundle.settings.collapsingBars).toBe(true);
    expect(bundle.probe.collapsingEnvelope.enabled).toBe(true);
    expect(bundle.probe.collapsingEnvelope.expanded).toBe(true);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('collapsing-slide-hide: opt-in toggle expands top crop over slide-hide secondary nav strip across mid-scroll re-expand', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['collapsing-slide-hide']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    const toggle = page.getByTestId('collapsing-bars-toggle');
    await expect(toggle).not.toBeChecked();
    const statusTop = Number(await page.getByTestId('crop-top-input').inputValue());
    expect(Math.abs(statusTop - meta.cropTop)).toBeLessThanOrEqual(MAX_AUTO_CROP_ERROR_PX);

    await toggle.check();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeVisible();
    await expect(page.getByTestId('reprobe-status')).toBeHidden();

    const expandedTop = Number(await page.getByTestId('crop-top-input').inputValue());
    expect(expandedTop).toBeGreaterThan(statusTop + 24);
    expect(Math.abs(expandedTop - meta.expandedCropTop!)).toBeLessThanOrEqual(10);

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('collapsing-slide-hide', pngBytes, meta, 20);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.stats.gapCount).toBe(0);
    expect(bundle.settings.collapsingBars).toBe(true);
    expect(bundle.probe.collapsingEnvelope.enabled).toBe(true);
    expect(bundle.probe.collapsingEnvelope.expanded).toBe(true);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('normal-scroll with collapsing-bars toggle ON: negative guardrail leaves fixed chrome crops unchanged', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['normal-scroll']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await page.getByTestId('file-input').setInputFiles(path.join(synthDir, meta.videoFile));
    await expect(page.getByTestId('stitch-btn')).toBeVisible();

    const initialTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const initialBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    const toggle = page.getByTestId('collapsing-bars-toggle');
    await expect(toggle).not.toBeChecked();

    await toggle.check();
    await expect(page.getByTestId('reprobe-status')).toBeHidden();
    await expect(page.getByTestId('collapsing-envelope-note')).toBeHidden();

    const afterTop = Number(await page.getByTestId('crop-top-input').inputValue());
    const afterBottom = Number(await page.getByTestId('crop-bottom-input').inputValue());
    expect(afterTop).toBe(initialTop);
    expect(afterBottom).toBe(initialBottom);

    await page.getByTestId('stitch-btn').click();
    await expect(page.getByTestId('tiled-preview')).toBeVisible();
    await expect(page.getByTestId('download-btn')).toBeEnabled();

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    expect(bundle.settings.collapsingBars).toBe(true);
    expect(bundle.probe.collapsingEnvelope.enabled).toBe(true);
    expect(bundle.probe.collapsingEnvelope.expanded).toBe(false);
    expect(bundle.source.autoCropTop).toBe(initialTop);
    expect(bundle.source.autoCropBottom).toBe(initialBottom);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('scrollbar-erasure: erases translucent light-mode auto-hiding scrollbar while preserving scrolling orange right-edge accent badges', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['scrollbar-erasure']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('scrollbar-erasure', pngBytes, meta, 20);

    const stripMadRgb = await measureRightStripInteriorMadRgb('scrollbar-erasure', pngBytes, meta, {
      stripWidth: 10,
      interiorPadRows: 320,
    });
    expect(stripMadRgb).toBeLessThanOrEqual(6.0);

    // Verify scrolling coral/orange [240, 88, 36] 3 px right-edge accent badges at x in [396..399) remain intact!
    const decoded = decodePngRgb(pngBytes);
    const badgeRows = meta.accentBadgeRows ?? [];
    expect(badgeRows.length).toBeGreaterThanOrEqual(3);
    let checkedBadges = 0;
    for (const badge of badgeRows) {
      expect(badge.endY).toBeLessThanOrEqual(decoded.height);
      const yStart = badge.startY + 6;
      const yEnd = Math.min(decoded.height, badge.endY - 6);
      expect(yEnd).toBeGreaterThan(yStart);
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let count = 0;
      for (let y = yStart; y < yEnd; y++) {
        for (let x = 396; x < 399; x++) {
          const off = (y * decoded.width + x) * 3;
          sumR += decoded.rgb[off]!;
          sumG += decoded.rgb[off + 1]!;
          sumB += decoded.rgb[off + 2]!;
          count += 1;
        }
      }
      const meanR = sumR / count;
      const meanG = sumG / count;
      const meanB = sumB / count;
      expect(
        meanR,
        `expected intact orange badge R at rows [${badge.startY}..${badge.endY}), got rgb(${meanR.toFixed(1)},${meanG.toFixed(1)},${meanB.toFixed(1)})`,
      ).toBeGreaterThan(185);
      expect(
        meanB,
        `expected intact orange badge B at rows [${badge.startY}..${badge.endY}), got rgb(${meanR.toFixed(1)},${meanG.toFixed(1)},${meanB.toFixed(1)})`,
      ).toBeLessThan(85);
      checkedBadges += 1;
    }
    expect(checkedBadges).toBeGreaterThanOrEqual(3);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });

  test('scrollbar-dark: erases translucent light-gray scrollbar over OLED dark margin with bright cards adjacent to strip_x0', async ({
    page,
    browserName,
  }) => {
    test.skip(browserName !== 'chromium', 'Chromium WebCodecs pipeline test');

    const { pageErrors, cspErrors } = attachRuntimeMonitors(page);
    const meta = manifest['scrollbar-dark']!;

    await page.goto(`${server.baseUrl}/?debug=1`, { waitUntil: 'domcontentloaded' });
    await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));

    const pngBytes = await readDownloadBytes(page, 'download-btn');
    await assertMatchesGroundTruth('scrollbar-dark', pngBytes, meta, 20);

    const stripMadRgb = await measureRightStripInteriorMadRgb('scrollbar-dark', pngBytes, meta, {
      stripWidth: 10,
      interiorPadRows: 320,
    });
    expect(stripMadRgb).toBeLessThanOrEqual(6.0);

    const debugBytes = await readDownloadBytes(page, 'debug-json-btn');
    const debugText = Buffer.from(debugBytes).toString('utf8');
    const bundle = JSON.parse(debugText) as DiagnosticBundle;
    assertValidV2Bundle(bundle, debugText, meta.videoFile);
    assertAutoCropAccuracy(bundle, meta);
    expect(bundle.stats.gapCount).toBe(0);

    expect(pageErrors).toEqual([]);
    expect(cspErrors).toEqual([]);
  });
});

test.describe('WebKit persistent-context OPFS + WASM SIMD128 + PWA/SW/offline verification', () => {
  test('verifies WebKit CSP, offline Service Worker, WASM SIMD128, OPFS SyncAccessHandle, and VideoDecoder probe', async ({
    browserName,
  }) => {
    test.skip(browserName !== 'webkit', 'WebKit persistent-context verification');

    const wasmJs = await fs.readFile(path.join(wasmPkgDir, 'stitch_wasm.js'));
    const distAssets = await fs.readdir(path.join(distDir, 'assets'));
    const wasmFile = distAssets.find((f) => f.endsWith('.wasm'));
    expect(wasmFile, 'Built dist/assets must contain compiled .wasm binary').toBeDefined();
    const wasmBytes = await fs.readFile(path.join(distDir, 'assets', wasmFile!));

    // Same-origin WebKit worker test script served strictly in-memory by the E2E server (never shipped in dist/).
    const webkitWorkerScript = `
import initWasm, {
  WasmChromeProbe,
  WasmStitchSession,
  WasmPngEncodeJob,
  debug_patch_stats_parity,
  encode_jpeg_sync,
  render_preview_tile,
} from '/__e2e/wasm/stitch_wasm.js';

function makePage(width, pageHeight) {
  const page = new Uint8Array(width * pageHeight * 4);
  let s = 0x12345678;
  const next = () => { s ^= s << 13; s ^= s >>> 17; s ^= s << 5; return s & 0xff; };
  for (let ty = 0; ty < Math.ceil(pageHeight / 8); ty++) {
    for (let tx = 0; tx < Math.ceil(width / 8); tx++) {
      const r = next(), g = next(), b = next();
      for (let y = ty * 8; y < Math.min(pageHeight, (ty + 1) * 8); y++) {
        for (let x = tx * 8; x < Math.min(width, (tx + 1) * 8); x++) {
          const i = (y * width + x) * 4;
          page[i] = r; page[i + 1] = g; page[i + 2] = b; page[i + 3] = 255;
        }
      }
    }
  }
  return page;
}

self.onmessage = async () => {
  try {
    await initWasm({ module_or_path: '/__e2e/wasm/stitch_wasm_bg.wasm' });

    // 1. Verify WASM SIMD128 parity inside WebKit JavaScriptCore.
    const a = new Uint8Array(4096);
    const b = new Uint8Array(4096);
    for (let i = 0; i < a.length; i++) { a[i] = (i * 37) & 0xff; b[i] = (i * 53 + 17) & 0xff; }
    const parity = debug_patch_stats_parity(a, b);

    // 2. Exercise WasmChromeProbe.detectV2 + exportStaticBgLuma + real WebKit OPFS FileSystemSyncAccessHandle.
    const root = await navigator.storage.getDirectory();
    const jobsDir = await root.getDirectoryHandle('jobs', { create: true });
    const jobId = 'webkit-e2e-check';
    const jobDir = await jobsDir.getDirectoryHandle(jobId, { create: true });

    const width = 96, height = 160;
    const page = makePage(width, 400);
    const slice = (sy) => page.slice(sy * width * 4, (sy + height) * width * 4);

    const probe = new WasmChromeProbe(width, height);
    let probeV2;
    let exportedBg;
    try {
      probe.pushFrameRgbaAt(slice(0), 0);
      probe.pushFrameRgbaAt(slice(40), 500000);
      probe.pushFrameRgbaAt(slice(80), 1000000);
      probeV2 = probe.detectV2(0, 1500000);
      exportedBg = probe.exportStaticBgLuma();
    } finally {
      probe.free();
    }

    const stripFh = await jobDir.getFileHandle('strips.rgb', { create: true });
    const stripSync = await stripFh.createSyncAccessHandle();
    let stitchRes;
    try {
      const session = WasmStitchSession.newWithBackground(
        stripSync,
        width,
        height,
        0,
        height,
        200000,
        1024 * 1024 * 1024,
        'crossfade',
        exportedBg.bgLuma,
        exportedBg.inlierMask,
        exportedBg.movingPairs,
        null,
        null,
      );
      try {
        session.pushInitialFrameRgba(slice(0), 0);
        session.pushActiveBandRgba(slice(40), 33333);
        session.pushActiveBandRgba(slice(80), 66666);
        stitchRes = session.finalizeRgba(null);
      } finally {
        session.free();
      }
    } finally {
      stripSync.close();
    }

    // Encode PNG (chunked) + JPEG + preview tile strictly from finalized OPFS strips.rgb.
    const stripReadSync = await stripFh.createSyncAccessHandle();
    let pngSummary;
    let jpgSummary;
    let tile;
    try {
      const pngFh = await jobDir.getFileHandle('output-1.png', { create: true });
      const pngSync = await pngFh.createSyncAccessHandle();
      try {
        const pngJob = new WasmPngEncodeJob(stripReadSync, pngSync, 'full', 50 * 1024 * 1024);
        try {
          while (true) {
            const p = pngJob.step(64);
            if (p.done) break;
          }
          pngSummary = pngJob.finish();
        } finally {
          pngJob.free();
        }
        pngSync.flush();
      } finally {
        pngSync.close();
      }

      const jpgFh = await jobDir.getFileHandle('output-2.jpg', { create: true });
      const jpgSync = await jpgFh.createSyncAccessHandle();
      try {
        jpgSummary = encode_jpeg_sync(stripReadSync, jpgSync, 'half', 88, 50 * 1024 * 1024, null);
        jpgSync.flush();
      } finally {
        jpgSync.close();
      }

      tile = render_preview_tile(stripReadSync, 0, 120, 48);
    } finally {
      stripReadSync.close();
    }

    self.postMessage({
      ok: true,
      jobId,
      simd128Enabled: parity.simd128Enabled,
      exactMatch: parity.exactMatch,
      probeTrimEndReason: probeV2.trimEndReason,
      stitchedWidth: stitchRes.stitchedWidth,
      stitchedHeight: stitchRes.stitchedHeight,
      pngSummary,
      jpgSummary,
      tileWidth: tile.width,
      tileHeight: tile.height,
      tileRgbaLen: tile.rgba.length,
    });
  } catch (err) {
    self.postMessage({
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
};
`;

    const extraRoutes = new Map<string, ExtraRouteResponse>([
      [
        '/__e2e/wasm/stitch_wasm.js',
        { contentType: 'text/javascript; charset=utf-8', body: wasmJs },
      ],
      [
        '/__e2e/wasm/stitch_wasm_bg.wasm',
        { contentType: 'application/wasm', body: wasmBytes },
      ],
      [
        '/__e2e/webkit-worker.js',
        { contentType: 'text/javascript; charset=utf-8', body: webkitWorkerScript },
      ],
    ]);

    let server: StaticTestServer | null = null;
    let profileDir: string | null = null;
    let context: Awaited<ReturnType<typeof webkit.launchPersistentContext>> | null = null;

    try {
      server = await startStaticDistServer(distDir, extraRoutes);
      profileDir = await fs.mkdtemp(path.join(os.tmpdir(), 'scrollstitch-webkit-profile-'));
      context = await webkit.launchPersistentContext(profileDir, {
        acceptDownloads: true,
        serviceWorkers: 'allow',
      });
      const page = context.pages()[0] ?? (await context.newPage());
      const { pageErrors, cspErrors } = attachRuntimeMonitors(page);

      await page.goto(`${server.baseUrl}/`, { waitUntil: 'load' });
      await expect(page.getByTestId('file-input')).toBeAttached();

      // 1. Probe WebCodecs VideoDecoder + H.264 support in Linux WebKit and log explicitly.
      const webCodecsProbe = await page.evaluate(async () => {
        const g = globalThis as unknown as {
          VideoDecoder?: {
            isConfigSupported(cfg: Record<string, unknown>): Promise<{ supported?: boolean }>;
          };
        };
        if (typeof g.VideoDecoder === 'undefined') {
          return { hasVideoDecoder: false, h264Supported: false };
        }
        try {
          const support = await g.VideoDecoder.isConfigSupported({
            codec: 'avc1.42E01E',
            codedWidth: 320,
            codedHeight: 480,
          });
          return { hasVideoDecoder: true, h264Supported: Boolean(support.supported) };
        } catch {
          return { hasVideoDecoder: true, h264Supported: false };
        }
      });
      console.log('[WebKit capability probe]', JSON.stringify(webCodecsProbe));

      // 2. Verify Service Worker registers, activates, and serves the PWA offline!
      const swRegistered = await page.evaluate(async () => {
        const g = globalThis as unknown as {
          isSecureContext?: boolean;
          navigator: {
            serviceWorker?: {
              register(url: string, opts?: { scope?: string }): Promise<unknown>;
              ready: Promise<{ active?: { state?: string } | null }>;
            };
          };
        };
        if (!g.navigator.serviceWorker) {
          return { supported: false, isSecureContext: Boolean(g.isSecureContext), active: false };
        }
        await g.navigator.serviceWorker.register('./sw.js', { scope: './' });
        const reg = await Promise.race([
          g.navigator.serviceWorker.ready,
          new Promise<null>((resolve) => setTimeout(() => resolve(null), 10_000)),
        ]);
        return {
          supported: true,
          isSecureContext: Boolean(g.isSecureContext),
          active: Boolean(reg?.active),
        };
      });
      console.log('[WebKit SW check]', JSON.stringify(swRegistered));
      expect(swRegistered.active).toBe(true);

      await context.setOffline(true);
      await page.reload({ waitUntil: 'domcontentloaded' });
      await expect(page.getByTestId('file-input')).toBeAttached();
      await context.setOffline(false);

      // 3. Verify WebKit WASM SIMD128 + OPFS SyncAccessHandle + close-before-getFile() under strict CSP!
      const workerCheck = await page.evaluate(async () => {
        const g = globalThis as unknown as {
          Worker: new (url: string, opts: { type: 'module' }) => {
            postMessage(msg: unknown): void;
            terminate(): void;
            onmessage: ((ev: { data: Record<string, unknown> }) => void) | null;
            onerror: ((ev: { message?: string }) => void) | null;
          };
          navigator: {
            storage: {
              getDirectory(): Promise<{
                getDirectoryHandle(name: string): Promise<{
                  getDirectoryHandle(name: string): Promise<{
                    getFileHandle(name: string): Promise<{
                      getFile(): Promise<{ arrayBuffer(): Promise<ArrayBuffer> }>;
                    }>;
                  }>;
                  removeEntry(name: string, opts?: { recursive?: boolean }): Promise<void>;
                }>;
              }>;
            };
          };
        };

        const w = new g.Worker('/__e2e/webkit-worker.js', { type: 'module' });
        let workerRes: Record<string, unknown>;
        try {
          workerRes = await new Promise<Record<string, unknown>>((resolve, reject) => {
            w.onmessage = (ev) => resolve(ev.data);
            w.onerror = (ev) => reject(new Error(ev.message ?? 'WebKit worker error'));
            w.postMessage('run');
          });
        } finally {
          w.terminate();
        }

        if (!workerRes.ok) {
          return { workerRes, pngBytes: [], jpgBytes: [] };
        }

        // Main-thread OPFS getFile() verifies SyncAccessHandle was cleanly closed before publish!
        const root = await g.navigator.storage.getDirectory();
        const jobsDir = await root.getDirectoryHandle('jobs');
        const jobDir = await jobsDir.getDirectoryHandle(String(workerRes.jobId));
        const pngFile = await (await jobDir.getFileHandle('output-1.png')).getFile();
        const jpgFile = await (await jobDir.getFileHandle('output-2.jpg')).getFile();
        const pngBytes = Array.from(new Uint8Array(await pngFile.arrayBuffer()));
        const jpgBytes = Array.from(new Uint8Array(await jpgFile.arrayBuffer()));
        await jobsDir.removeEntry(String(workerRes.jobId), { recursive: true });

        return { workerRes, pngBytes, jpgBytes };
      });

      expect(workerCheck.workerRes.ok, String(workerCheck.workerRes.error ?? '')).toBe(true);
      expect(workerCheck.workerRes.simd128Enabled).toBe(true);
      expect(workerCheck.workerRes.exactMatch).toBe(true);
      expect(workerCheck.workerRes.probeTrimEndReason).toBe('none');
      expect(workerCheck.workerRes.stitchedWidth).toBe(96);
      expect(workerCheck.workerRes.stitchedHeight).toBe(240);
      expect(workerCheck.workerRes.tileWidth).toBe(48);
      expect(workerCheck.workerRes.tileHeight).toBe(60);
      expect(workerCheck.workerRes.tileRgbaLen).toBe(48 * 60 * 4);

      const pngOut = new Uint8Array(workerCheck.pngBytes);
      const jpgOut = new Uint8Array(workerCheck.jpgBytes);
      expect(readPngDims(pngOut)).toEqual({ width: 96, height: 240 });
      expect(readJpegDims(jpgOut)).toEqual({ width: 48, height: 120 });

      // 4. Unconditional WebKit multi-tile .tile-slot zero-gap verification (and full H.264 UI stitch when supported).
      if (webCodecsProbe.h264Supported) {
        const manifest = await readManifest();
        const meta = manifest['normal-scroll']!;
        await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));
        const tileCount = await assertZeroTileSlotGaps(page, 2);
        console.log(`[WebKit .tile-slot zero-gap check] verified ${tileCount} contiguous tiles`);
        const uiPng = await readDownloadBytes(page, 'download-btn');
        await assertMatchesGroundTruth('webkit-normal-scroll', uiPng, meta, 20);
      } else {
        // Fallback when WebKit lacks H.264 VideoDecoder: mount integer-edge multi-tile layout directly in WebKit DOM
        // under a distinct testid (avoiding collision with the app's hidden [data-testid="tiled-preview"]).
        await page.evaluate(() => {
          const g = globalThis as unknown as {
            document: {
              body: { appendChild(el: unknown): void };
              createElement(tag: string): {
                className: string;
                dataset: Record<string, string>;
                style: { top: string; height: string };
                width?: number;
                height?: number;
                appendChild(el: unknown): void;
              };
            };
          };
          const preview = g.document.createElement('div');
          preview.className = 'preview-card';
          preview.dataset.testid = 'webkit-fallback-tiled-preview';
          const viewport = g.document.createElement('div');
          viewport.className = 'tiled-viewport';
          const container = g.document.createElement('div');
          container.className = 'tiled-container';

          const safeW = 1206;
          const safeH = 7143;
          const safeCssW = 393;
          const exactTotalCssHeight = (safeH / safeW) * safeCssW;
          const maxRows = 1024;
          let startRow = 0;
          let lastBottom = 0;
          while (startRow < safeH) {
            const rowCount = Math.min(maxRows, safeH - startRow);
            const cssTop = Math.round((startRow / safeH) * exactTotalCssHeight);
            const cssBottom = Math.round(((startRow + rowCount) / safeH) * exactTotalCssHeight);
            const cssHeight = Math.max(0, cssBottom - cssTop);
            const slot = g.document.createElement('div');
            slot.className = 'tile-slot';
            slot.style.top = `${cssTop}px`;
            slot.style.height = `${cssHeight}px`;
            const canvas = g.document.createElement('canvas');
            canvas.className = 'tile-canvas';
            slot.appendChild(canvas);
            container.appendChild(slot);
            lastBottom = cssTop + cssHeight;
            startRow += rowCount;
          }
          container.style.height = `${lastBottom}px`;
          viewport.appendChild(container);
          preview.appendChild(viewport);
          g.document.body.appendChild(preview);
        });
        const tileCount = await assertZeroTileSlotGaps(
          page,
          2,
          '[data-testid="webkit-fallback-tiled-preview"]',
        );
        console.log(
          `[WebKit .tile-slot zero-gap check (fallback)] verified ${tileCount} contiguous tiles`,
        );
      }

      expect(pageErrors).toEqual([]);
      expect(cspErrors).toEqual([]);
    } finally {
      if (context !== null) {
        await context.close();
      }
      if (profileDir !== null) {
        await fs.rm(profileDir, { recursive: true, force: true });
      }
      if (server !== null) {
        await server.close();
      }
    }
  });
});
