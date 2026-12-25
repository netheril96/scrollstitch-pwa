import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { build, createServer } from 'vite';
import { describe, expect, it } from 'vitest';

import {
  PRODUCTION_CSP,
  SW_CACHE_PREFIX,
  SW_FILENAME,
  generateServiceWorkerFile,
  scrollStitchPwaPlugin,
} from '../../web/vite-sw-plugin.ts';

const thisDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(thisDir, '../..');
const viteConfigPath = path.resolve(repoRoot, 'web/vite.config.ts');
const swTemplatePath = path.resolve(repoRoot, 'web/src/sw-template.ts');

const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const ALLOWED_MANIFEST_KEYS = new Set([
  'name',
  'short_name',
  'description',
  'start_url',
  'scope',
  'display',
  'orientation',
  'background_color',
  'theme_color',
  'icons',
]);

async function collectAllFiles(rootDir: string, curDir = rootDir): Promise<string[]> {
  const entries = await fs.readdir(curDir, { withFileTypes: true });
  const files: string[] = [];
  for (const entry of entries) {
    const full = path.join(curDir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await collectAllFiles(rootDir, full)));
    } else if (entry.isFile()) {
      files.push(path.relative(rootDir, full).split(path.sep).join('/'));
    }
  }
  return files.sort();
}

function assertNoUtf8Bom(bytes: Uint8Array, label: string): void {
  const hasBom =
    bytes.length >= 3 && bytes[0] === 0xef && bytes[1] === 0xbb && bytes[2] === 0xbf;
  expect(hasBom, `${label} must not contain a UTF-8 BOM`).toBe(false);
}

function readPngIhdrDims(bytes: Uint8Array): { width: number; height: number } {
  expect(Array.from(bytes.subarray(0, 8))).toEqual(PNG_SIGNATURE);
  const view = new DataView(bytes.buffer, bytes.byteOffset + 16, 8);
  return {
    width: view.getUint32(0, false),
    height: view.getUint32(4, false),
  };
}

class FakeSwRequest {
  readonly url: string;
  readonly cache: string | undefined;

  constructor(input: string | FakeSwRequest, init?: { readonly cache?: string }) {
    this.url = typeof input === 'string' ? input : input.url;
    this.cache = init?.cache;
  }
}

interface CapturedSwRuntime {
  readonly listeners: Map<string, (event: unknown) => void>;
  readonly openedCaches: Map<string, Map<string, { readonly url: string }>>;
  readonly addedRequests: FakeSwRequest[];
  readonly deletedCaches: string[];
  readonly skipWaitingCalled: () => boolean;
  readonly clientsClaimCalled: () => boolean;
}

function evaluateServiceWorkerScript(
  swSource: string,
  options?: {
    readonly swHref?: string;
    readonly preExistingCaches?: readonly string[];
  },
): CapturedSwRuntime {
  // First verify valid classic script syntax (no top-level ESM export/import).
  const script = new vm.Script(swSource, { filename: 'sw.js' });

  const swUrl = new URL(options?.swHref ?? 'https://scrollstitch.example/sw.js');
  const listeners = new Map<string, (event: unknown) => void>();
  const openedCaches = new Map<string, Map<string, { readonly url: string }>>();
  for (const name of options?.preExistingCaches ?? []) {
    openedCaches.set(name, new Map());
  }
  const addedRequests: FakeSwRequest[] = [];
  const deletedCaches: string[] = [];
  let skipWaitingCalled = false;
  let clientsClaimCalled = false;

  const normalizeKey = (
    reqOrUrl: string | { readonly url: string },
    ignoreSearch = false,
  ): string => {
    const raw = typeof reqOrUrl === 'string' ? reqOrUrl : reqOrUrl.url;
    const resolved = new URL(raw, swUrl.href);
    if (ignoreSearch) {
      resolved.search = '';
    }
    return resolved.href;
  };

  const fakeCaches = {
    open: async (name: string) => {
      let store = openedCaches.get(name);
      if (!store) {
        store = new Map();
        openedCaches.set(name, store);
      }
      return {
        addAll: async (items: readonly (string | FakeSwRequest)[]) => {
          for (const item of items) {
            const req = item instanceof FakeSwRequest ? item : new FakeSwRequest(item);
            addedRequests.push(req);
            store.set(normalizeKey(req), { url: req.url });
          }
        },
        match: async (
          req: string | { readonly url: string },
          opts?: { readonly ignoreSearch?: boolean },
        ) => {
          return store.get(normalizeKey(req, opts?.ignoreSearch === true));
        },
      };
    },
    keys: async () => [...openedCaches.keys()],
    delete: async (name: string) => {
      deletedCaches.push(name);
      return openedCaches.delete(name);
    },
  };

  const swSelf = {
    location: {
      origin: swUrl.origin,
      href: swUrl.href,
    },
    addEventListener: (type: string, cb: (event: unknown) => void) => {
      listeners.set(type, cb);
    },
    skipWaiting: async () => {
      skipWaitingCalled = true;
    },
    clients: {
      claim: async () => {
        clientsClaimCalled = true;
      },
    },
  };

  const sandbox = vm.createContext({
    self: swSelf,
    caches: fakeCaches,
    Request: FakeSwRequest,
    URL,
    Promise,
    fetch: async (req: { readonly url: string }) => ({ url: req.url, fromNetwork: true }),
  });

  script.runInContext(sandbox);

  return {
    listeners,
    openedCaches,
    addedRequests,
    deletedCaches,
    skipWaitingCalled: () => skipWaitingCalled,
    clientsClaimCalled: () => clientsClaimCalled,
  };
}

describe('PWA production bundle, CSP, manifest, and Service Worker precache', () => {
  it('emits valid manifest, icons, strict CSP HTML, and deterministic sw.js precaching 100% of assets including worker & wasm', async () => {
    const tmpOutDir = await fs.mkdtemp(path.join(os.tmpdir(), 'scrollstitch-pwa-dist-'));
    const tmpOutDir2 = await fs.mkdtemp(path.join(os.tmpdir(), 'scrollstitch-pwa-dist2-'));

    try {
      await build({
        configFile: viteConfigPath,
        build: { outDir: tmpOutDir, emptyOutDir: true },
        logLevel: 'silent',
      });

      const emittedFiles = await collectAllFiles(tmpOutDir);
      expect(emittedFiles).toContain('index.html');
      expect(emittedFiles).toContain('manifest.webmanifest');
      expect(emittedFiles).toContain(SW_FILENAME);

      // 1. Validate manifest.webmanifest (UTF-8 without BOM, allowlisted keys, and exact PNG IHDR dimensions).
      const manifestBytes = await fs.readFile(path.join(tmpOutDir, 'manifest.webmanifest'));
      assertNoUtf8Bom(manifestBytes, 'manifest.webmanifest');
      const manifest = JSON.parse(manifestBytes.toString('utf8')) as {
        name: string;
        short_name: string;
        display: string;
        orientation: string;
        start_url: string;
        scope: string;
        icons: Array<{ src: string; sizes: string; type: string }>;
      };

      for (const key of Object.keys(manifest)) {
        expect(ALLOWED_MANIFEST_KEYS.has(key), `Unexpected manifest key '${key}'`).toBe(true);
      }
      expect(manifest.name).toBe('ScrollStitch');
      expect(manifest.short_name).toBe('ScrollStitch');
      expect(manifest.display).toBe('standalone');
      expect(manifest.orientation).toBe('any');
      expect(manifest.start_url).toBe('./');
      expect(manifest.scope).toBe('./');
      expect(manifest.icons.length).toBeGreaterThanOrEqual(3);

      for (const icon of manifest.icons) {
        const rel = icon.src.replace(/^\.\//u, '');
        const iconBytes = await fs.readFile(path.join(tmpOutDir, rel));
        expect(iconBytes.length).toBeGreaterThan(0);
        if (icon.type === 'image/png') {
          const [expW, expH] = icon.sizes.split('x').map(Number);
          expect(readPngIhdrDims(iconBytes)).toEqual({ width: expW, height: expH });
        }
      }
      // Verify apple-touch-icon IHDR dimensions (180x180).
      const appleIconBytes = await fs.readFile(
        path.join(tmpOutDir, 'icons/apple-touch-icon-180.png'),
      );
      expect(readPngIhdrDims(appleIconBytes)).toEqual({ width: 180, height: 180 });

      // 2. Validate production index.html CSP, iOS tags, zero inline scripts/styles, zero external URLs.
      const htmlBytes = await fs.readFile(path.join(tmpOutDir, 'index.html'));
      assertNoUtf8Bom(htmlBytes, 'index.html');
      const html = htmlBytes.toString('utf8');

      const cspMatch = html.match(
        /<meta\s+http-equiv="Content-Security-Policy"\s+content="([^"]+)"\s*\/?>/iu,
      );
      expect(
        cspMatch,
        'index.html must contain production Content-Security-Policy meta tag',
      ).not.toBeNull();
      expect(cspMatch![1]).toBe(PRODUCTION_CSP);
      expect(html).toContain('viewport-fit=cover');
      expect(html).toContain('apple-mobile-web-app-capable');
      expect(html).toContain('apple-touch-icon');
      expect(html).toContain('manifest.webmanifest');
      expect(html).not.toMatch(/https?:\/\//iu);
      expect(html).not.toMatch(/\sstyle\s*=/iu);

      const scriptTags = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/giu)];
      expect(scriptTags.length).toBeGreaterThanOrEqual(1);
      for (const [, attrs, body] of scriptTags) {
        expect(attrs).toMatch(/\bsrc\s*=\s*"[^"]+"/iu);
        expect(body!.trim()).toBe('');
      }

      // 3. Validate sw.js syntax, cache: 'reload' requests, deterministic hash, and 100% precache coverage.
      const swBytes = await fs.readFile(path.join(tmpOutDir, SW_FILENAME));
      assertNoUtf8Bom(swBytes, SW_FILENAME);
      const swSource = swBytes.toString('utf8');

      const rt = evaluateServiceWorkerScript(swSource, {
        swHref: 'https://scrollstitch.example/sw.js',
        preExistingCaches: ['scrollstitch-stale0000000000', 'unrelated-other-cache'],
      });

      const installWaitPromises: Promise<unknown>[] = [];
      rt.listeners.get('install')!({
        waitUntil: (p: Promise<unknown>) => installWaitPromises.push(p),
      });
      await Promise.all(installWaitPromises);
      expect(rt.skipWaitingCalled()).toBe(true);

      // Every precache Request must bypass the HTTP cache with cache: 'reload'.
      expect(rt.addedRequests.length).toBeGreaterThan(0);
      for (const req of rt.addedRequests) {
        expect(req.cache).toBe('reload');
      }

      const createdCacheNames = [...rt.openedCaches.keys()].filter(
        (k) => k.startsWith(SW_CACHE_PREFIX) && k !== 'scrollstitch-stale0000000000',
      );
      expect(createdCacheNames).toHaveLength(1);
      const activeCacheName = createdCacheNames[0]!;
      expect(activeCacheName).toMatch(/^scrollstitch-[0-9a-f]{16}$/u);

      // Exercise activate event -> old scrollstitch-* cache deleted, unrelated cache preserved.
      const activateWaitPromises: Promise<unknown>[] = [];
      rt.listeners.get('activate')!({
        waitUntil: (p: Promise<unknown>) => activateWaitPromises.push(p),
      });
      await Promise.all(activateWaitPromises);
      expect(rt.clientsClaimCalled()).toBe(true);
      expect(rt.deletedCaches).toEqual(['scrollstitch-stale0000000000']);
      expect(rt.openedCaches.has('unrelated-other-cache')).toBe(true);

      // Verify 100% precache coverage of all emitted files (excluding sw.js itself).
      const expectedAbsUrls = [
        'https://scrollstitch.example/',
        ...emittedFiles
          .filter((f) => f !== SW_FILENAME)
          .map((f) => `https://scrollstitch.example/${f}`),
      ];
      const addedUrls = rt.addedRequests.map((r) => r.url);
      expect(addedUrls).toEqual(expectedAbsUrls);
      expect(addedUrls).not.toContain(`https://scrollstitch.example/${SW_FILENAME}`);

      expect(addedUrls.some((u) => u.endsWith('.html'))).toBe(true);
      expect(addedUrls.some((u) => u.endsWith('.css'))).toBe(true);
      expect(addedUrls.some((u) => u.endsWith('.webmanifest'))).toBe(true);
      expect(addedUrls.some((u) => u.endsWith('.png'))).toBe(true);
      expect(addedUrls.some((u) => u.endsWith('.svg'))).toBe(true);
      expect(addedUrls.some((u) => u.endsWith('.js'))).toBe(true);
      expect(addedUrls.some((u) => /stitch\.worker.*\.js$/u.test(u))).toBe(true);
      expect(addedUrls.some((u) => /stitch_wasm_bg.*\.wasm$/u.test(u))).toBe(true);

      // 4. Verify subpath deployment (/scrollstitch/sw.js) serves /scrollstitch/?debug=1,
      //    /scrollstitch/assets/..., and /scrollstitch/unknown-route offline from cache!
      const subpathRt = evaluateServiceWorkerScript(swSource, {
        swHref: 'https://scrollstitch.example/scrollstitch/sw.js',
      });
      const subInstall: Promise<unknown>[] = [];
      subpathRt.listeners.get('install')!({
        waitUntil: (p: Promise<unknown>) => subInstall.push(p),
      });
      await Promise.all(subInstall);

      const subFetch = subpathRt.listeners.get('fetch')!;
      // Non-GET and cross-origin ignored.
      let ignoredCalled = false;
      subFetch({
        request: { method: 'POST', url: 'https://scrollstitch.example/scrollstitch/', mode: 'cors' },
        respondWith: () => {
          ignoredCalled = true;
        },
      });
      subFetch({
        request: { method: 'GET', url: 'https://evil.example/tracker.js', mode: 'no-cors' },
        respondWith: () => {
          ignoredCalled = true;
        },
      });
      expect(ignoredCalled).toBe(false);

      const runSubFetch = async (url: string, mode: string) => {
        let resPromise: Promise<{ url: string; fromNetwork?: boolean }> | null = null;
        subFetch({
          request: { method: 'GET', url, mode },
          respondWith: (p: Promise<{ url: string; fromNetwork?: boolean }>) => {
            resPromise = p;
          },
        });
        expect(resPromise, `Expected fetch handler to respond for ${url}`).not.toBeNull();
        return await resPromise!;
      };

      // (a) /scrollstitch/?debug=1 navigation served offline from cache.
      const debugNav = await runSubFetch(
        'https://scrollstitch.example/scrollstitch/?debug=1',
        'navigate',
      );
      expect(debugNav.fromNetwork).toBeUndefined();

      // (b) /scrollstitch/assets/... static asset served offline from cache.
      const wasmRel = emittedFiles.find((f) => /stitch_wasm_bg.*\.wasm$/u.test(f))!;
      const assetRes = await runSubFetch(
        `https://scrollstitch.example/scrollstitch/${wasmRel}`,
        'cors',
      );
      expect(assetRes.fromNetwork).toBeUndefined();
      expect(assetRes.url).toBe(`https://scrollstitch.example/scrollstitch/${wasmRel}`);

      // (c) /scrollstitch/unknown-route navigation falls back offline to cached /scrollstitch/index.html.
      const unknownRouteRes = await runSubFetch(
        'https://scrollstitch.example/scrollstitch/unknown-route',
        'navigate',
      );
      expect(unknownRouteRes.fromNetwork).toBeUndefined();
      expect(unknownRouteRes.url).toBe('https://scrollstitch.example/scrollstitch/index.html');

      // 5. Determinism check: building again yields the exact same sw.js (identical cache hash).
      await build({
        configFile: viteConfigPath,
        build: { outDir: tmpOutDir2, emptyOutDir: true },
        logLevel: 'silent',
      });
      const swSource2 = await fs.readFile(path.join(tmpOutDir2, SW_FILENAME), 'utf8');
      expect(swSource2).toBe(swSource);

      // 6. Modifying sw-template.ts rotates CACHE_NAME even when emitted assets are identical!
      const modifiedTemplatePath = path.join(tmpOutDir2, '.modified-sw-template.ts');
      const origTemplate = await fs.readFile(swTemplatePath, 'utf8');
      await fs.writeFile(
        modifiedTemplatePath,
        `${origTemplate}\n// cache-rotation-probe\n`,
        'utf8',
      );
      const origResult = await generateServiceWorkerFile(tmpOutDir, swTemplatePath);
      // Generate into tmpOutDir (not tmpOutDir2, where the temp template file sits) so asset lists match 100%.
      const rotatedResult = await generateServiceWorkerFile(tmpOutDir, modifiedTemplatePath);
      expect(rotatedResult.cacheName).not.toBe(origResult.cacheName);
      expect(rotatedResult.cacheName).toMatch(/^scrollstitch-[0-9a-f]{16}$/u);
    } finally {
      await fs.rm(tmpOutDir, { recursive: true, force: true });
      await fs.rm(tmpOutDir2, { recursive: true, force: true });
    }
  }, 30_000);

  it('does not inject production CSP during vite dev mode', async () => {
    expect(scrollStitchPwaPlugin().apply).toBe('build');

    const server = await createServer({
      configFile: viteConfigPath,
      server: { middlewareMode: true, hmr: false },
      logLevel: 'silent',
    });

    try {
      const rawHtml = await fs.readFile(path.resolve(repoRoot, 'web/index.html'), 'utf8');
      const devHtml = await server.transformIndexHtml('/', rawHtml);
      expect(devHtml).not.toContain('Content-Security-Policy');
    } finally {
      await server.close();
    }
  });
});
