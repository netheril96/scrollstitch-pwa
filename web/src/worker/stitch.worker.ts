import initWasm, * as wasmModule from '../wasm-pkg/stitch_wasm.js';
import { PipelineError, type WorkerEvent, type WorkerRequest } from '../protocol.ts';
import { WorkerCoordinator } from './coordinator.ts';
import { MediabunnyDecoderSession } from './decoder.ts';
import { OpfsJobManager, createBrowserOpfsEnvironment } from './opfs.ts';
import { StitchPipeline, createRealWasmBackend } from './pipeline.ts';

let wasmInitPromise: Promise<void> | null = null;
let wasmMemory: WebAssembly.Memory | null = null;

function assertWorkerCapabilities(): void {
  if (typeof VideoDecoder === 'undefined') {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      'init',
      'WebCodecs VideoDecoder is not supported in this browser',
    );
  }
  if (typeof OffscreenCanvas === 'undefined') {
    throw new PipelineError(
      'UNSUPPORTED_BROWSER',
      'init',
      'OffscreenCanvas is not supported in this browser/worker',
    );
  }
}

async function ensureWasmInitialized(): Promise<void> {
  if (wasmInitPromise === null) {
    wasmInitPromise = initWasm()
      .then((output) => {
        wasmMemory = output.memory;
      })
      .catch((err: unknown) => {
        wasmInitPromise = null;
        wasmMemory = null;
        throw err;
      });
  }
  await wasmInitPromise;
}

const coordinator = new WorkerCoordinator({
  initPipeline: async () => {
    assertWorkerCapabilities();
    const opfsEnv = createBrowserOpfsEnvironment();
    await ensureWasmInitialized();
    const opfs = await OpfsJobManager.create(opfsEnv);
    return new StitchPipeline({
      opfs,
      openDecoder: (file) => MediabunnyDecoderSession.open(file),
      wasm: createRealWasmBackend(wasmModule),
    });
  },
  getWasmMemory: () => wasmMemory,
  postMessage: (event: WorkerEvent, transfer?: ArrayBuffer[]) => {
    if (transfer && transfer.length > 0) {
      self.postMessage(event, transfer);
    } else {
      self.postMessage(event);
    }
  },
});

self.onmessage = (event: MessageEvent<WorkerRequest>): void => {
  coordinator.handleMessage(event.data);
};
