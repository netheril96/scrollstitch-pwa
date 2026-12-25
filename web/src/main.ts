import './ui/styles.css';
import { registerServiceWorker } from './sw-register.ts';
import { ScrollStitchApp } from './ui/app.ts';

export function createStitchWorker(): Worker {
  return new Worker(new URL('./worker/stitch.worker.ts', import.meta.url), {
    type: 'module',
  });
}

const appRoot = document.getElementById('app');
if (appRoot) {
  new ScrollStitchApp({
    root: appRoot,
    createWorker: createStitchWorker,
  });
}

void registerServiceWorker();
