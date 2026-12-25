import { registerServiceWorker } from './sw-register.ts';

export function createStitchWorker(): Worker {
  return new Worker(new URL('./worker/stitch.worker.ts', import.meta.url), {
    type: 'module',
  });
}

const appRoot = document.getElementById('app');
if (appRoot) {
  appRoot.dataset.ready = 'true';
  // Keep a lazy reference to the worker factory on the root controller hook so Vite
  // emits the worker + WASM chunks cleanly without spawning a worker during bootstrap.
  appRoot.addEventListener(
    'scrollstitch:init-worker',
    () => {
      createStitchWorker();
    },
    { once: true },
  );
}

void registerServiceWorker();
