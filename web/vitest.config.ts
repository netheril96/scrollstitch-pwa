import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

const webDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(webDir, '..');
const cacheDir = process.env.VITE_CACHE_DIR;
const vitestCacheDir = process.env.VITEST_CACHE_DIR;

export default defineConfig({
  root: repoRoot,
  ...(cacheDir ? { cacheDir } : {}),
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    ...(vitestCacheDir ? { fsModuleCachePath: vitestCacheDir } : {}),
  },
});
