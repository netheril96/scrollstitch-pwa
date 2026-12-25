import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';

import {
  WasmChromeProbe,
  WasmPngEncodeJob,
  WasmStitchSession,
  core_version,
  debug_patch_stats_parity,
  encode_jpeg_sync,
  initSync,
  render_preview_tile,
  wasm_memory_bytes,
  type SyncAccessHandleLike,
} from '../../web/src/wasm-pkg/stitch_wasm.js';

const thisDir = path.dirname(fileURLToPath(import.meta.url));
const wasmBinaryPath = path.resolve(
  thisDir,
  '../../web/src/wasm-pkg/stitch_wasm_bg.wasm',
);

interface FakeHandleOptions {
  maxTransferBytes?: number;
  zeroReadOnCall?: number;
  zeroWriteOnCall?: number;
  quotaErrorOnWriteCall?: number;
  overflowReadReturnOnCall?: number;
}

class FakeSyncAccessHandle implements SyncAccessHandleLike {
  private data: Uint8Array;
  private size: number;
  private readonly opts: FakeHandleOptions;

  readCalls = 0;
  writeCalls = 0;
  flushCalls = 0;

  constructor(initial?: Uint8Array, opts: FakeHandleOptions = {}) {
    if (initial) {
      this.data = new Uint8Array(initial);
      this.size = initial.length;
    } else {
      this.data = new Uint8Array(0);
      this.size = 0;
    }
    this.opts = opts;
  }

  snapshot(): Uint8Array {
    return this.data.slice(0, this.size);
  }

  private ensureCapacity(required: number): void {
    if (required <= this.data.length) return;
    let nextCap = Math.max(256, this.data.length);
    while (nextCap < required) {
      nextCap *= 2;
    }
    const grown = new Uint8Array(nextCap);
    grown.set(this.data.subarray(0, this.size), 0);
    this.data = grown;
  }

  read(buffer: Uint8Array, options?: { at?: number }): number {
    this.readCalls += 1;
    if (this.opts.overflowReadReturnOnCall === this.readCalls) {
      return buffer.length + 1;
    }
    if (this.opts.zeroReadOnCall === this.readCalls) {
      return 0;
    }

    const at = options?.at ?? 0;
    if (at >= this.size || buffer.length === 0) {
      return 0;
    }
    const available = this.size - at;
    const cap = this.opts.maxTransferBytes ?? buffer.length;
    const n = Math.min(buffer.length, available, cap);
    buffer.set(this.data.subarray(at, at + n), 0);
    return n;
  }

  write(buffer: Uint8Array, options?: { at?: number }): number {
    this.writeCalls += 1;
    if (this.opts.quotaErrorOnWriteCall === this.writeCalls) {
      throw new DOMException('Simulated OPFS quota exceeded', 'QuotaExceededError');
    }
    if (this.opts.zeroWriteOnCall === this.writeCalls) {
      return 0;
    }

    const at = options?.at ?? 0;
    if (buffer.length === 0) {
      return 0;
    }
    const cap = this.opts.maxTransferBytes ?? buffer.length;
    const n = Math.min(buffer.length, cap);
    const end = at + n;
    this.ensureCapacity(end);
    this.data.set(buffer.subarray(0, n), at);
    if (end > this.size) {
      this.size = end;
    }
    return n;
  }

  getSize(): number {
    return this.size;
  }

  truncate(newSize: number): void {
    if (newSize > this.size) {
      this.ensureCapacity(newSize);
      this.data.fill(0, this.size, newSize);
    }
    this.size = newSize;
  }

  flush(): void {
    this.flushCalls += 1;
  }
}

interface CodedError extends Error {
  code?: string;
}

function captureError(fn: () => unknown): CodedError {
  try {
    fn();
  } catch (err) {
    expect(err).toBeInstanceOf(Error);
    return err as CodedError;
  }
  throw new Error('Expected function to throw, but it succeeded');
}

function assertNoBigInt(value: unknown, pathLabel = 'root'): void {
  expect(typeof value, `Unexpected BigInt at ${pathLabel}`).not.toBe('bigint');
  if (Array.isArray(value)) {
    value.forEach((item, idx) => assertNoBigInt(item, `${pathLabel}[${idx}]`));
  } else if (value !== null && typeof value === 'object') {
    for (const [k, v] of Object.entries(value)) {
      assertNoBigInt(v, `${pathLabel}.${k}`);
    }
  }
}

function makeSeededBytes(len: number, seed: number): Uint8Array {
  const out = new Uint8Array(len);
  let state = seed >>> 0;
  for (let i = 0; i < len; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    out[i] = state & 0xff;
  }
  return out;
}

function makeTexturedPageRgba(width: number, pageHeight: number): Uint8Array {
  const page = new Uint8Array(width * pageHeight * 4);
  const tile = 8;
  let state = 0x1234abcd;
  const nextByte = (): number => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state & 0xff;
  };

  for (let ty = 0; ty < Math.ceil(pageHeight / tile); ty++) {
    const y0 = ty * tile;
    const y1 = Math.min(pageHeight, y0 + tile);
    for (let tx = 0; tx < Math.ceil(width / tile); tx++) {
      const x0 = tx * tile;
      const x1 = Math.min(width, x0 + tile);
      const r = nextByte();
      const g = nextByte();
      const b = nextByte();
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * 4;
          page[idx] = r;
          page[idx + 1] = g;
          page[idx + 2] = b;
          page[idx + 3] = 255;
        }
      }
    }
  }
  return page;
}

function makeSolidChromeRgba(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    out[i * 4] = r;
    out[i * 4 + 1] = g;
    out[i * 4 + 2] = b;
    out[i * 4 + 3] = 255;
  }
  return out;
}

function sliceBandRgba(
  page: Uint8Array,
  width: number,
  scrollY: number,
  bandHeight: number,
): Uint8Array {
  const stride = width * 4;
  return page.slice(scrollY * stride, (scrollY + bandHeight) * stride);
}

function composeFullFrameRgba(
  topChrome: Uint8Array,
  activeBand: Uint8Array,
  bottomChrome: Uint8Array,
): Uint8Array {
  const out = new Uint8Array(topChrome.length + activeBand.length + bottomChrome.length);
  out.set(topChrome, 0);
  out.set(activeBand, topChrome.length);
  out.set(bottomChrome, topChrome.length + activeBand.length);
  return out;
}

beforeAll(() => {
  const wasmBytes = fs.readFileSync(wasmBinaryPath);
  initSync({ module: wasmBytes });
});

describe('stitch-wasm compiled wasm32 +simd128 runtime suite', () => {
  it('exposes core version and live wasm linear memory size', () => {
    expect(core_version()).toBe('0.1.0');
    const mem = wasm_memory_bytes();
    expect(Number.isFinite(mem)).toBe(true);
    expect(mem).toBeGreaterThan(0);
    expect(mem % 65536).toBe(0);
  });

  it('verifies bit-for-bit wasm32 simd128 vs scalar PatchStats parity across edge and flush-boundary lengths', () => {
    const lengths = [0, 1, 15, 16, 17, 31, 32, 33, 257, 65536, 70000];

    for (const len of lengths) {
      const payloads: Array<[Uint8Array, Uint8Array]> = [
        [new Uint8Array(len), new Uint8Array(len)],
        [new Uint8Array(len).fill(255), new Uint8Array(len).fill(255)],
        [new Uint8Array(len), new Uint8Array(len).fill(255)],
        [makeSeededBytes(len, 0x100 + len), makeSeededBytes(len, 0x9000 + len)],
      ];

      for (const [a, b] of payloads) {
        const res = debug_patch_stats_parity(a, b) as {
          simd128Enabled: boolean;
          exactMatch: boolean;
          scalar: Record<string, number>;
          simd: Record<string, number>;
        };
        expect(res.simd128Enabled).toBe(true);
        expect(res.exactMatch).toBe(true);
        expect(res.simd).toEqual(res.scalar);
        assertNoBigInt(res);
        expect(() => JSON.stringify(res)).not.toThrow();
      }
    }
  });

  it('runs end-to-end probe -> stitch -> chunked PNG -> JPEG -> preview tile with 17-byte partial I/O parity', () => {
    const width = 120;
    const topH = 32;
    const bandH = 184;
    const bottomH = 24;
    const frameH = topH + bandH + bottomH; // 240
    const page = makeTexturedPageRgba(width, 900);
    const topChrome = makeSolidChromeRgba(width, topH, 16, 24, 40);
    const bottomChrome = makeSolidChromeRgba(width, bottomH, 48, 56, 72);

    // 1. WasmChromeProbe detects exact opaque top and bottom chrome.
    const probe = new WasmChromeProbe(width, frameH);
    try {
      for (const sy of [0, 35, 70, 105, 140, 175]) {
        const frame = composeFullFrameRgba(
          topChrome,
          sliceBandRgba(page, width, sy, bandH),
          bottomChrome,
        );
        probe.pushFrameRgba(frame);
      }
      const det = probe.detect() as {
        cropTop: number;
        cropBottom: number;
        frameHeight: number;
        movingPairs: number;
        totalPairs: number;
      };
      expect(det).toEqual({
        cropTop: topH,
        cropBottom: topH + bandH,
        frameHeight: frameH,
        movingPairs: 5,
        totalPairs: 5,
      });
      assertNoBigInt(det);
    } finally {
      probe.free();
    }

    // 2. Run identical stitch + PNG + JPEG + preview tile on both unthrottled and 17-byte partial I/O handles.
    const runPipeline = (maxTransferBytes?: number) => {
      const stripHandle = new FakeSyncAccessHandle(
        undefined,
        maxTransferBytes !== undefined ? { maxTransferBytes } : {},
      );
      const session = new WasmStitchSession(
        stripHandle,
        width,
        frameH,
        topH,
        topH + bandH,
        200_000,
        1024 * 1024 * 1024,
      );
      let stitchRes: {
        stitchedWidth: number;
        stitchedHeight: number;
        seams: Array<Record<string, unknown>>;
        trace: Array<Record<string, unknown>>;
        stats: Record<string, number>;
      };
      try {
        session.pushInitialFrameRgba(
          composeFullFrameRgba(topChrome, sliceBandRgba(page, width, 0, bandH), bottomChrome),
          0,
        );
        const offsets = [40, 80, 120, 160];
        offsets.forEach((sy, idx) => {
          const action = session.pushActiveBandRgba(
            sliceBandRgba(page, width, sy, bandH),
            (idx + 1) * 33_333,
          );
          expect(action).toBe('Committed');
        });
        stitchRes = session.finalizeRgba(bottomChrome);
      } finally {
        session.free();
      }

      // JSON-safe telemetry (zero BigInt).
      assertNoBigInt(stitchRes);
      expect(() => JSON.stringify(stitchRes)).not.toThrow();
      expect(stitchRes.stitchedWidth).toBe(width);
      expect(stitchRes.stitchedHeight).toBe(frameH + 160);
      expect(stitchRes.stats.confidentMatches).toBe(4);
      expect(stitchRes.stats.gapCount).toBe(0);

      // Chunked PNG encode (step 17 rows at a time).
      const pngOut = new FakeSyncAccessHandle(
        undefined,
        maxTransferBytes !== undefined ? { maxTransferBytes } : {},
      );
      const pngJob = new WasmPngEncodeJob(stripHandle, pngOut, 'full', 100 * 1024 * 1024);
      let pngSummary: { width: number; height: number; bytesWritten: number };
      let stepCount = 0;
      try {
        while (true) {
          const prog = pngJob.step(17) as {
            rowsWritten: number;
            totalRows: number;
            done: boolean;
          };
          stepCount += 1;
          assertNoBigInt(prog);
          if (prog.done) {
            expect(prog.rowsWritten).toBe(frameH + 160);
            break;
          }
        }
        expect(stepCount).toBeGreaterThan(1);
        pngSummary = pngJob.finish();
      } finally {
        pngJob.free();
      }

      const pngBytes = pngOut.snapshot();
      expect(pngSummary).toEqual({
        width,
        height: frameH + 160,
        bytesWritten: pngBytes.length,
      });
      // PNG signature + IHDR dimensions check.
      expect(Array.from(pngBytes.subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
      const ihdrView = new DataView(pngBytes.buffer, pngBytes.byteOffset + 16, 8);
      expect(ihdrView.getUint32(0, false)).toBe(width);
      expect(ihdrView.getUint32(4, false)).toBe(frameH + 160);

      // Streaming JPEG encode with progress callback.
      const jpgOut = new FakeSyncAccessHandle(
        undefined,
        maxTransferBytes !== undefined ? { maxTransferBytes } : {},
      );
      const progressEvents: Array<[number, number]> = [];
      const jpgSummary = encode_jpeg_sync(
        stripHandle,
        jpgOut,
        'full',
        90,
        100 * 1024 * 1024,
        (done: number, total: number) => {
          progressEvents.push([done, total]);
        },
      ) as { width: number; height: number; bytesWritten: number };
      assertNoBigInt(jpgSummary);

      const jpgBytes = jpgOut.snapshot();
      expect(jpgSummary).toEqual({
        width,
        height: frameH + 160,
        bytesWritten: jpgBytes.length,
      });
      expect(progressEvents.length).toBeGreaterThanOrEqual(2);
      expect(progressEvents[progressEvents.length - 1]).toEqual([frameH + 160, frameH + 160]);
      expect(jpgBytes[0]).toBe(0xff);
      expect(jpgBytes[1]).toBe(0xd8);
      expect(jpgBytes[jpgBytes.length - 2]).toBe(0xff);
      expect(jpgBytes[jpgBytes.length - 1]).toBe(0xd9);

      // Preview tile render from finalized strip handle.
      const tile = render_preview_tile(stripHandle, 0, 200, 60) as {
        width: number;
        height: number;
        startRow: number;
        sourceRows: number;
        rgba: Uint8Array;
      };
      expect(tile.width).toBe(60);
      expect(tile.height).toBe(100);
      expect(tile.startRow).toBe(0);
      expect(tile.sourceRows).toBe(200);
      expect(tile.rgba).toBeInstanceOf(Uint8Array);
      expect(tile.rgba.length).toBe(60 * 100 * 4);
      for (let i = 3; i < tile.rgba.length; i += 4) {
        expect(tile.rgba[i]).toBe(255);
      }

      return {
        stripBytes: stripHandle.snapshot(),
        pngBytes,
        jpgBytes,
        tileRgba: tile.rgba,
        stripReadCalls: stripHandle.readCalls,
        stripWriteCalls: stripHandle.writeCalls,
      };
    };

    const fullRun = runPipeline(undefined);
    const partial17Run = runPipeline(17);

    // 17-byte chunking actually exercised multi-iteration read/write loops and matched bit-for-bit!
    expect(partial17Run.stripWriteCalls).toBeGreaterThan(fullRun.stripWriteCalls * 10);
    expect(partial17Run.stripReadCalls).toBeGreaterThan(fullRun.stripReadCalls * 10);
    expect(partial17Run.stripBytes).toEqual(fullRun.stripBytes);
    expect(partial17Run.pngBytes).toEqual(fullRun.pngBytes);
    expect(partial17Run.jpgBytes).toEqual(fullRun.jpgBytes);
    expect(partial17Run.tileRgba).toEqual(fullRun.tileRgba);

    // Separate WasmPngEncodeJob.abort() test: zero trailing writes on abort & post-abort calls fail closed.
    const finalizedStrip = new FakeSyncAccessHandle(fullRun.stripBytes);
    const abortedOut = new FakeSyncAccessHandle();
    const abortJob = new WasmPngEncodeJob(finalizedStrip, abortedOut, 'full', 100 * 1024 * 1024);
    try {
      const p = abortJob.step(17) as { done: boolean };
      expect(p.done).toBe(false);
      const writesBeforeAbort = abortedOut.writeCalls;
      abortJob.abort();
      expect(abortedOut.writeCalls).toBe(writesBeforeAbort);
      expect(captureError(() => abortJob.step(1)).code).toBe('CANCELLED');
      expect(captureError(() => abortJob.finish()).code).toBe('CANCELLED');
    } finally {
      abortJob.free();
    }

    // Calling free() directly without abort() (e.g. during JS exception unwinding) also suppresses trailing writes.
    const unwoundStrip = new FakeSyncAccessHandle(fullRun.stripBytes);
    const unwoundOut = new FakeSyncAccessHandle();
    const unwoundJob = new WasmPngEncodeJob(unwoundStrip, unwoundOut, 'full', 100 * 1024 * 1024);
    const up = unwoundJob.step(17) as { done: boolean };
    expect(up.done).toBe(false);
    const writesBeforeFree = unwoundOut.writeCalls;
    unwoundJob.free();
    expect(unwoundOut.writeCalls).toBe(writesBeforeFree);
  });

  it('maps JsSyncStore faults, QuotaExceededError, and invalid safe-integer f64 inputs to typed error codes', () => {
    const width = 80;
    const height = 80;
    const page = makeTexturedPageRgba(width, 300);

    // Build a valid finalized strip first for read-fault tests.
    const validStrip = new FakeSyncAccessHandle();
    const s = new WasmStitchSession(validStrip, width, height, 0, height, 10_000, 10_000_000);
    try {
      s.pushInitialFrameRgba(sliceBandRgba(page, width, 0, height), 0);
      s.pushActiveBandRgba(sliceBandRgba(page, width, 30, height), 10_000);
      s.finalizeRgba(null);
    } finally {
      s.free();
    }
    const validStripBytes = validStrip.snapshot();

    // 1. 0-byte write -> WriteZero -> STORAGE_IO_ERROR.
    const writeZeroHandle = new FakeSyncAccessHandle(undefined, { zeroWriteOnCall: 1 });
    expect(
      captureError(
        () => new WasmStitchSession(writeZeroHandle, width, height, 0, height, 10_000, 10_000_000),
      ).code,
    ).toBe('STORAGE_IO_ERROR');

    // 2. 0-byte read -> UnexpectedEof -> STORAGE_IO_ERROR.
    const readZeroHandle = new FakeSyncAccessHandle(validStripBytes, { zeroReadOnCall: 1 });
    expect(
      captureError(() => render_preview_tile(readZeroHandle, 0, 40, 40)).code,
    ).toBe('STORAGE_IO_ERROR');

    // 3. Out-of-range read return (> chunk length) -> STORAGE_IO_ERROR.
    const overflowReadHandle = new FakeSyncAccessHandle(validStripBytes, {
      overflowReadReturnOnCall: 1,
    });
    expect(
      captureError(() => render_preview_tile(overflowReadHandle, 0, 40, 40)).code,
    ).toBe('STORAGE_IO_ERROR');

    // 4. DOMException('...', 'QuotaExceededError') -> STORAGE_QUOTA_EXCEEDED.
    const quotaHandle = new FakeSyncAccessHandle(undefined, { quotaErrorOnWriteCall: 1 });
    expect(
      captureError(
        () => new WasmStitchSession(quotaHandle, width, height, 0, height, 10_000, 10_000_000),
      ).code,
    ).toBe('STORAGE_QUOTA_EXCEEDED');

    // 5. Invalid non-safe-integer f64 arguments fail fast.
    const badNumbers = [
      -1,
      1.5,
      Number.NaN,
      Number.POSITIVE_INFINITY,
      Number.MAX_SAFE_INTEGER + 2,
    ];
    for (const bad of badNumbers) {
      const h = new FakeSyncAccessHandle();
      expect(
        captureError(() => new WasmStitchSession(h, width, height, 0, height, 10_000, bad)).code,
      ).toBe('STORAGE_IO_ERROR');
    }

    const tsHandle = new FakeSyncAccessHandle();
    const tsSession = new WasmStitchSession(tsHandle, width, height, 0, height, 10_000, 10_000_000);
    try {
      for (const bad of badNumbers) {
        expect(
          captureError(() =>
            tsSession.pushInitialFrameRgba(sliceBandRgba(page, width, 0, height), bad),
          ).code,
        ).toBe('STORAGE_IO_ERROR');
      }
    } finally {
      tsSession.free();
    }
  });
});
