import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { transformWithOxc, type Plugin } from 'vite';

export const PRODUCTION_CSP =
  "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'; img-src 'self' blob: data:; style-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none';";

export const SW_FILENAME = 'sw.js';
export const SW_CACHE_PREFIX = 'scrollstitch-';

const CACHE_PREFIX_PLACEHOLDER = '__SCROLLSTITCH_CACHE_PREFIX__';
const CACHE_NAME_PLACEHOLDER = '__SCROLLSTITCH_CACHE_NAME__';
const PRECACHE_URLS_PLACEHOLDER = '__SCROLLSTITCH_PRECACHE_URLS__';

export interface ScrollStitchPwaPluginOptions {
  readonly swTemplatePath?: string;
}

async function collectRelativeFiles(rootDir: string, currentDir: string): Promise<string[]> {
  const entries = await fs.readdir(currentDir, { withFileTypes: true });
  const results: string[] = [];

  for (const entry of entries) {
    const fullPath = path.join(currentDir, entry.name);
    if (entry.isDirectory()) {
      const nested = await collectRelativeFiles(rootDir, fullPath);
      results.push(...nested);
    } else if (entry.isFile()) {
      const relPath = path.relative(rootDir, fullPath).split(path.sep).join('/');
      if (relPath !== SW_FILENAME) {
        results.push(relPath);
      }
    }
  }

  return results;
}

export async function generateServiceWorkerFile(
  outDir: string,
  swTemplatePath: string,
): Promise<{ readonly cacheName: string; readonly precacheUrls: readonly string[] }> {
  const relativeFiles = (await collectRelativeFiles(outDir, outDir)).sort((a, b) =>
    a < b ? -1 : a > b ? 1 : 0,
  );

  const templateSource = await fs.readFile(swTemplatePath, 'utf8');

  const hash = createHash('sha256');
  // Include SW template source so Service Worker logic edits always rotate CACHE_NAME.
  hash.update('__sw-template__', 'utf8');
  hash.update('\0', 'utf8');
  hash.update(String(Buffer.byteLength(templateSource, 'utf8')), 'utf8');
  hash.update('\0', 'utf8');
  hash.update(templateSource, 'utf8');

  for (const relPath of relativeFiles) {
    const fileBytes = await fs.readFile(path.join(outDir, relPath));
    hash.update(relPath, 'utf8');
    hash.update('\0', 'utf8');
    hash.update(String(fileBytes.byteLength), 'utf8');
    hash.update('\0', 'utf8');
    hash.update(fileBytes);
  }

  const digest = hash.digest('hex').slice(0, 16);
  const cacheName = `${SW_CACHE_PREFIX}${digest}`;
  const precacheUrls = ['./', ...relativeFiles.map((relPath) => `./${relPath}`)];

  const transformed = await transformWithOxc(templateSource, swTemplatePath, {
    lang: 'ts',
    target: 'es2022',
  });

  let jsCode = transformed.code.replace(/\n?export\s*\{\s*\}\s*;?\s*$/u, '\n');

  if (
    !jsCode.includes(CACHE_PREFIX_PLACEHOLDER) ||
    !jsCode.includes(CACHE_NAME_PLACEHOLDER) ||
    !jsCode.includes(PRECACHE_URLS_PLACEHOLDER)
  ) {
    throw new Error(
      `Service Worker template '${swTemplatePath}' is missing required placeholders`,
    );
  }

  jsCode = jsCode
    .replaceAll(CACHE_PREFIX_PLACEHOLDER, () => JSON.stringify(SW_CACHE_PREFIX))
    .replaceAll(CACHE_NAME_PLACEHOLDER, () => JSON.stringify(cacheName))
    .replaceAll(PRECACHE_URLS_PLACEHOLDER, () => JSON.stringify(precacheUrls, null, 2));

  await fs.writeFile(path.join(outDir, SW_FILENAME), jsCode, 'utf8');
  return { cacheName, precacheUrls };
}

export function scrollStitchPwaPlugin(options?: ScrollStitchPwaPluginOptions): Plugin {
  let resolvedOutDir = '';
  let resolvedTemplatePath = '';

  return {
    name: 'scrollstitch-pwa',
    apply: 'build',

    configResolved(config) {
      resolvedOutDir = path.resolve(config.root, config.build.outDir);
      resolvedTemplatePath =
        options?.swTemplatePath ?? path.resolve(config.root, 'src/sw-template.ts');
    },

    transformIndexHtml: {
      order: 'pre',
      handler(html) {
        const metaTag = `<meta http-equiv="Content-Security-Policy" content="${PRODUCTION_CSP}" />`;
        if (!/<head\b[^>]*>/iu.test(html)) {
          throw new Error('scrollstitch-pwa plugin expected <head> element in index.html');
        }
        return html.replace(/<head\b[^>]*>/iu, (match) => `${match}\n    ${metaTag}`);
      },
    },

    async closeBundle() {
      if (!resolvedOutDir) {
        throw new Error('scrollstitch-pwa plugin did not receive resolved Vite config');
      }
      await generateServiceWorkerFile(resolvedOutDir, resolvedTemplatePath);
    },
  };
}
