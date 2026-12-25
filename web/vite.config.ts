import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { scrollStitchPwaPlugin } from './vite-sw-plugin.ts';

const webDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(webDir, '..');
const outDir = process.env.VITE_OUT_DIR
  ? path.resolve(process.env.VITE_OUT_DIR)
  : path.resolve(repoRoot, 'dist');
const cacheDir = process.env.VITE_CACHE_DIR;

export default defineConfig({
  root: webDir,
  base: './',
  ...(cacheDir ? { cacheDir } : {}),
  plugins: [scrollStitchPwaPlugin()],
  worker: {
    format: 'es',
  },
  server: {
    fs: {
      allow: ['..', '../..'],
    },
  },
  build: {
    outDir,
    emptyOutDir: true,
    target: 'es2022',
  },
});
