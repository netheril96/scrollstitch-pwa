import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, webkit, type Page } from '@playwright/test';

import type { DiagnosticBundle } from '../../web/src/protocol.ts';
import { comparePngRgb, readJpegDims, readPngDims } from './png-compare.ts';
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
}

type SynthManifest = Record<string, SynthFixtureMeta>;

const MAX_GROUND_TRUTH_MAD_RGB = 18;
const MAX_AUTO_CROP_ERROR_PX = 8;

async function assertMatchesGroundTruth(
  label: string,
  actualPngBytes: Uint8Array,
  meta: SynthFixtureMeta,
  maxHeightDiffPx: number,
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
  expect(cmp.madRgb).toBeLessThanOrEqual(MAX_GROUND_TRUTH_MAD_RGB);
}

function assertAutoCropAccuracy(bundle: DiagnosticBundle, meta: SynthFixtureMeta): void {
  expect(Math.abs(bundle.source.autoCropTop - meta.cropTop)).toBeLessThanOrEqual(
    MAX_AUTO_CROP_ERROR_PX,
  );
  expect(Math.abs(bundle.source.autoCropBottom - meta.cropBottom)).toBeLessThanOrEqual(
    MAX_AUTO_CROP_ERROR_PX,
  );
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

    // Verify rendered preview canvas tile exists with non-zero dimensions.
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

    // Download PNG and validate header, dimensions, and pixel-level ground-truth match.
    const pngBytes = await readDownloadBytes(page, 'download-btn');
    const pngDims = readPngDims(pngBytes);
    await assertMatchesGroundTruth('normal-scroll', pngBytes, meta, 16);

    // Download initial Debug JSON (PNG full).
    const debugBytes1 = await readDownloadBytes(page, 'debug-json-btn');
    const debugJson1Text = Buffer.from(debugBytes1).toString('utf8');
    expect(debugJson1Text).not.toContain('normal-scroll.mp4');
    const bundle1 = JSON.parse(debugJson1Text) as DiagnosticBundle;
    expect(bundle1.schemaVersion).toBe(1);
    expect('filename' in bundle1.source).toBe(false);
    assertAutoCropAccuracy(bundle1, meta);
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
      const bundle = JSON.parse(Buffer.from(debugBytes).toString('utf8')) as DiagnosticBundle;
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
    const bundle = JSON.parse(Buffer.from(debugBytes).toString('utf8')) as DiagnosticBundle;
    expect(bundle.stats.gapCount).toBeGreaterThanOrEqual(1);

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

    // 2. Exercise real WebKit OPFS FileSystemSyncAccessHandle end-to-end.
    const root = await navigator.storage.getDirectory();
    const jobsDir = await root.getDirectoryHandle('jobs', { create: true });
    const jobId = 'webkit-e2e-check';
    const jobDir = await jobsDir.getDirectoryHandle(jobId, { create: true });

    const width = 96, height = 160;
    const page = makePage(width, 400);
    const slice = (sy) => page.slice(sy * width * 4, (sy + height) * width * 4);

    const stripFh = await jobDir.getFileHandle('strips.rgb', { create: true });
    const stripSync = await stripFh.createSyncAccessHandle();
    let stitchRes;
    try {
      const session = new WasmStitchSession(stripSync, width, height, 0, height, 200000, 1024 * 1024 * 1024);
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
        const workerRes = await new Promise<Record<string, unknown>>((resolve, reject) => {
          w.onmessage = (ev) => resolve(ev.data);
          w.onerror = (ev) => reject(new Error(ev.message ?? 'WebKit worker error'));
          w.postMessage('run');
        });
        w.terminate();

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
      expect(workerCheck.workerRes.stitchedWidth).toBe(96);
      expect(workerCheck.workerRes.stitchedHeight).toBe(240);
      expect(workerCheck.workerRes.tileWidth).toBe(48);
      expect(workerCheck.workerRes.tileHeight).toBe(60);
      expect(workerCheck.workerRes.tileRgbaLen).toBe(48 * 60 * 4);

      const pngOut = new Uint8Array(workerCheck.pngBytes);
      const jpgOut = new Uint8Array(workerCheck.jpgBytes);
      expect(readPngDims(pngOut)).toEqual({ width: 96, height: 240 });
      expect(readJpegDims(jpgOut)).toEqual({ width: 48, height: 120 });

      // 4. If WebKit supports H.264 VideoDecoder, also exercise the full UI stitch flow & ground-truth match!
      if (webCodecsProbe.h264Supported) {
        const manifest = await readManifest();
        const meta = manifest['normal-scroll']!;
        await runUiStitchAndWaitResult(page, path.join(synthDir, meta.videoFile));
        const uiPng = await readDownloadBytes(page, 'download-btn');
        await assertMatchesGroundTruth('webkit-normal-scroll', uiPng, meta, 16);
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
