import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { beforeAll, describe, expect, it } from 'vitest';

import {
  WasmBgMedianBuilder,
  WasmChromeProbe,
  WasmPngEncodeJob,
  WasmStitchSession,
  analyzeStaticBgCrop,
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
        const offsets = [90, 180, 270, 360];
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
      expect(stitchRes.stitchedHeight).toBe(frameH + 360);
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
            expect(prog.rowsWritten).toBe(frameH + 360);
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
        height: frameH + 360,
        bytesWritten: pngBytes.length,
      });
      // PNG signature + IHDR dimensions check.
      expect(Array.from(pngBytes.subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
      const ihdrView = new DataView(pngBytes.buffer, pngBytes.byteOffset + 16, 8);
      expect(ihdrView.getUint32(0, false)).toBe(width);
      expect(ihdrView.getUint32(4, false)).toBe(frameH + 360);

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
        height: frameH + 360,
        bytesWritten: jpgBytes.length,
      });
      expect(progressEvents.length).toBeGreaterThanOrEqual(2);
      expect(progressEvents[progressEvents.length - 1]).toEqual([frameH + 360, frameH + 360]);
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

  it('runs v2 WasmChromeProbe auto-trim, pulsing-dot chrome detection, static-bg export, and crop analysis', () => {
    const width = 200;
    const topH = 32;
    const bandH = 220;
    const bottomH = 28;
    const frameH = topH + bandH + bottomH; // 280

    // Textured scenic wallpaper behind scrolling foreground cards.
    const wallpaper = new Uint8Array(width * bandH * 4);
    for (let y = 0; y < bandH; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const grad = Math.floor((y * 130) / bandH);
        const wave = ((x * 11 + y * 5) % 52) - 26;
        wallpaper[idx] = Math.max(15, Math.min(215, 55 + grad + wave));
        wallpaper[idx + 1] = Math.max(15, Math.min(215, 70 + grad - Math.floor(wave / 2)));
        wallpaper[idx + 2] = Math.max(15, Math.min(215, 95 + grad + Math.floor(wave / 3)));
        wallpaper[idx + 3] = 255;
      }
    }

    const renderStaticPhotoBand = (scrollY: number): Uint8Array => {
      const band = new Uint8Array(wallpaper);
      const cardPitch = 110;
      const cardH = 38;
      for (let y = 0; y < bandH; y++) {
        const docY = scrollY + y;
        const cardId = Math.floor(docY / cardPitch);
        const localY = docY % cardPitch;
        if (localY >= cardH) continue;
        const cardW = Math.floor((width * (42 + ((cardId * 37) % 20))) / 100);
        const x0 = Math.floor(width * 0.12) + ((cardId * 29) % Math.max(1, width - cardW - Math.floor(width * 0.24)));
        const x1 = Math.min(width - 12, x0 + cardW);
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * 4;
          const isText =
            localY >= 10 && localY <= 28 && (((Math.floor(x / 4) * 17) ^ (cardId * 53)) & 3) < 2;
          if (isText) {
            band[idx] = 16;
            band[idx + 1] = 20;
            band[idx + 2] = 28;
          } else {
            band[idx] = 248;
            band[idx + 1] = 248;
            band[idx + 2] = 252;
          }
          band[idx + 3] = 255;
        }
      }
      return band;
    };

    const topBase = makeSolidChromeRgba(width, topH, 238, 238, 240);
    const botBase = makeSolidChromeRgba(width, bottomH, 232, 232, 236);
    const timestampsUs = [
      0, 800_000, 1_600_000, 2_500_000, 3_500_000, 4_500_000, 5_500_000, 6_500_000, 7_500_000,
      8_200_000, 9_000_000, 9_800_000,
    ];

    const probe = new WasmChromeProbe(width, frameH);
    try {
      // Calling exportStaticBgLuma before detectV2 fails fast with INVALID_CONFIG.
      expect(captureError(() => probe.exportStaticBgLuma()).code).toBe('INVALID_CONFIG');

      timestampsUs.forEach((ts, i) => {
        const top = new Uint8Array(topBase);
        // Pulsing red recording pill covering 8% of top status bar width (oscillating every frame).
        const dotR = i % 2 === 0 ? 220 : 20;
        for (let y = 6; y < 18; y++) {
          for (let x = 20; x < 36; x++) {
            const idx = (y * width + x) * 4;
            top[idx] = dotR;
            top[idx + 1] = 20;
            top[idx + 2] = 20;
          }
        }
        const frame = composeFullFrameRgba(top, renderStaticPhotoBand(i * 45), botBase);

        // Trailing frames 10..11: dimmed "Stop Recording" overlay sheet.
        if (i >= 10) {
          for (let p = 0; p < frame.length; p += 4) {
            frame[p] = Math.floor(frame[p]! * 0.4);
            frame[p + 1] = Math.floor(frame[p + 1]! * 0.4);
            frame[p + 2] = Math.floor(frame[p + 2]! * 0.4);
          }
          const sheetStart = Math.floor(frameH * 0.72) * width * 4;
          for (let p = sheetStart; p < frame.length; p += 4) {
            frame[p] = 24;
            frame[p + 1] = 24;
            frame[p + 2] = 28;
          }
        }

        probe.pushFrameRgbaAt(frame, ts);
      });

      const v2 = probe.detectV2(0, 10_000_000) as {
        cropTop: number;
        cropBottom: number;
        frameHeight: number;
        movingPairs: number;
        totalPairs: number;
        autoTrimStartUs: number;
        autoTrimEndUs: number;
        trimStartReason: string;
        trimEndReason: string;
        chromeTopStopReason: { y: number; pixelMad: number; staticPixelFraction: number } | null;
        chromeBottomStopReason: { y: number; pixelMad: number; staticPixelFraction: number } | null;
        probePairs: Array<{ isSceneCut: boolean }>;
        staticBg: {
          detected: boolean;
          coverageFraction: number;
          bgSpatialStd: number;
          foregroundFraction: number;
        };
      };

      assertNoBigInt(v2);
      expect(() => JSON.stringify(v2)).not.toThrow();
      expect(v2.autoTrimStartUs).toBe(0);
      expect(v2.trimStartReason).toBe('none');
      expect(v2.trimEndReason).toBe('globalDimming');
      expect(v2.autoTrimEndUs).toBeLessThan(timestampsUs[10]!);
      expect(v2.cropTop).toBe(topH);
      expect(v2.cropBottom).toBe(topH + bandH);
      expect(v2.chromeTopStopReason?.y).toBe(topH);
      expect(v2.chromeBottomStopReason?.y).toBe(topH + bandH - 1);
      expect(v2.probePairs.length).toBe(timestampsUs.length - 1);
      expect(v2.probePairs[9]?.isSceneCut).toBe(true);
      expect(v2.staticBg.detected).toBe(true);
      expect(v2.staticBg.bgSpatialStd).toBeGreaterThanOrEqual(6.0);

      const exported = probe.exportStaticBgLuma() as {
        sourceWidth: number;
        dsWidth: number;
        height: number;
        movingPairs: number;
        bgLuma: Uint8Array;
        inlierMask: Uint8Array;
      };
      expect(exported.sourceWidth).toBe(width);
      expect(exported.height).toBe(frameH);
      expect(exported.bgLuma).toBeInstanceOf(Uint8Array);
      expect(exported.inlierMask).toBeInstanceOf(Uint8Array);
      expect(exported.bgLuma.length).toBe(exported.dsWidth * frameH);

      // Re-analyzing a manually adjusted crop band returns JSON-safe StaticBgSummary.
      const manualSummary = analyzeStaticBgCrop(
        exported.bgLuma,
        exported.inlierMask,
        exported.sourceWidth,
        exported.height,
        exported.movingPairs,
        topH + 8,
        topH + bandH - 8,
      ) as { detected: boolean; bgSpatialStd: number };
      assertNoBigInt(manualSummary);
      expect(manualSummary.detected).toBe(true);
    } finally {
      probe.free();
    }
  });

  it('builds full-res bg median via WasmBgMedianBuilder (pause filtering, <3 fail-fast, 17-byte I/O) and stitches Crossfade/Mirror/Solid', () => {
    const width = 160;
    const topH = 24;
    const bandH = 220;
    const bottomH = 20;
    const frameH = topH + bandH + bottomH;

    const topChrome = makeSolidChromeRgba(width, topH, 20, 28, 36);
    const bottomChrome = makeSolidChromeRgba(width, bottomH, 40, 48, 56);

    const wallpaper = new Uint8Array(width * bandH * 4);
    for (let y = 0; y < bandH; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const grad = Math.floor((y * 130) / bandH);
        const wave = ((x * 11 + y * 5) % 48) - 24;
        wallpaper[idx] = Math.max(15, Math.min(215, 50 + grad + wave));
        wallpaper[idx + 1] = Math.max(15, Math.min(215, 65 + grad - Math.floor(wave / 2)));
        wallpaper[idx + 2] = Math.max(15, Math.min(215, 90 + grad + Math.floor(wave / 3)));
        wallpaper[idx + 3] = 255;
      }
    }

    const renderBand = (scrollY: number): Uint8Array => {
      const band = new Uint8Array(wallpaper);
      const cardPitch = 110;
      const cardH = 38;
      for (let y = 0; y < bandH; y++) {
        const docY = scrollY + y;
        const cardId = Math.floor(docY / cardPitch);
        const localY = docY % cardPitch;
        if (localY >= cardH) continue;
        const cardW = Math.floor((width * (40 + ((cardId * 31) % 22))) / 100);
        const x0 = 20 + ((cardId * 23) % Math.max(1, width - cardW - 40));
        for (let x = x0; x < Math.min(width - 10, x0 + cardW); x++) {
          const idx = (y * width + x) * 4;
          const isText =
            localY >= 10 && localY <= 28 && (((Math.floor(x / 4) * 13) ^ (cardId * 41)) & 3) < 2;
          if (isText) {
            band[idx] = 14;
            band[idx + 1] = 18;
            band[idx + 2] = 24;
          } else {
            band[idx] = 248;
            band[idx + 1] = 248;
            band[idx + 2] = 252;
          }
          band[idx + 3] = 255;
        }
      }
      return band;
    };

    // 1. WasmBgMedianBuilder: maxFrames < 3 fails fast with INVALID_CONFIG, and < 3 distinct
    //    moving frames fails fast with INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND.
    expect(
      captureError(
        () => new WasmBgMedianBuilder(new FakeSyncAccessHandle(), width, bandH, 2, 64 * 1024 * 1024),
      ).code,
    ).toBe('INVALID_CONFIG');

    const failProbeHandle = new FakeSyncAccessHandle();
    const failOutHandle = new FakeSyncAccessHandle();
    const failBuilder = new WasmBgMedianBuilder(failProbeHandle, width, bandH, 9, 64 * 1024 * 1024);
    try {
      const f0 = renderBand(0);
      expect(failBuilder.pushCandidateFrameRgba(f0)).toBe(true);
      // Duplicate stationary pause frames are skipped (return false)!
      expect(failBuilder.pushCandidateFrameRgba(f0)).toBe(false);
      expect(failBuilder.pushCandidateFrameRgba(f0)).toBe(false);
      expect(failBuilder.pushCandidateFrameRgba(renderBand(50))).toBe(true);
      expect(failBuilder.acceptedFrames()).toBe(2);
      expect(captureError(() => failBuilder.buildMedian(failOutHandle)).code).toBe(
        'INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND',
      );
    } finally {
      failBuilder.free();
    }

    // 2. WasmBgMedianBuilder with 17-byte partial-I/O throttling builds exact bg_median and solidColorRgb.
    const probeBgHandle = new FakeSyncAccessHandle(undefined, { maxTransferBytes: 17 });
    const bgMedianHandle = new FakeSyncAccessHandle(undefined, { maxTransferBytes: 17 });
    const builder = new WasmBgMedianBuilder(probeBgHandle, width, bandH, 5, 64 * 1024 * 1024);
    let bgMedRes: { width: number; height: number; frameCount: number; solidColorRgb: number[] };
    try {
      const candidates = [0, 0, 45, 45, 90, 135, 180, 225];
      for (const sy of candidates) {
        builder.pushCandidateFrameRgba(renderBand(sy));
      }
      expect(builder.acceptedFrames()).toBe(5); // 2 pauses skipped + capped at max_frames=5
      bgMedRes = builder.buildMedian(bgMedianHandle);
      assertNoBigInt(bgMedRes);
      expect(bgMedRes.width).toBe(width);
      expect(bgMedRes.height).toBe(bandH);
      expect(bgMedRes.frameCount).toBe(5);
      expect(bgMedRes.solidColorRgb).toHaveLength(3);
      // Post-buildMedian reuse fails closed with STORE_ALREADY_FINALIZED.
      expect(captureError(() => builder.pushCandidateFrameRgba(renderBand(0))).code).toBe(
        'STORE_ALREADY_FINALIZED',
      );
      expect(captureError(() => builder.buildMedian(new FakeSyncAccessHandle())).code).toBe(
        'STORE_ALREADY_FINALIZED',
      );
    } finally {
      builder.free();
    }
    const bgMedianBytes = bgMedianHandle.snapshot();

    // 3. Probe StaticBgLuma for foreground-masked matching.
    const probe = new WasmChromeProbe(width, frameH);
    let exportedBg: {
      bgLuma: Uint8Array;
      inlierMask: Uint8Array;
      movingPairs: number;
    };
    try {
      for (let i = 0; i < 10; i++) {
        probe.pushFrameRgbaAt(
          composeFullFrameRgba(topChrome, renderBand(i * 45), bottomChrome),
          i * 500_000,
        );
      }
      const det = probe.detectV2(0, 5_000_000) as { staticBg: { detected: boolean } };
      expect(det.staticBg.detected).toBe(true);
      exportedBg = probe.exportStaticBgLuma();
    } finally {
      probe.free();
    }

    // 4. Fail-fast INVALID_CONFIG checks on WasmStitchSession.newWithBackground.
    expect(
      captureError(() =>
        WasmStitchSession.newWithBackground(
          new FakeSyncAccessHandle(),
          width,
          frameH,
          topH,
          topH + bandH,
          200_000,
          100_000_000,
          'invalidMode',
          undefined,
          undefined,
          0,
          undefined,
          undefined,
        ),
      ).code,
    ).toBe('INVALID_CONFIG');

    expect(
      captureError(() =>
        WasmStitchSession.newWithBackground(
          new FakeSyncAccessHandle(),
          width,
          frameH,
          topH,
          topH + bandH,
          200_000,
          100_000_000,
          'mirror',
          exportedBg.bgLuma,
          exportedBg.inlierMask,
          exportedBg.movingPairs,
          undefined,
          undefined,
        ),
      ).code,
    ).toBe('INVALID_CONFIG');

    expect(
      captureError(() =>
        WasmStitchSession.newWithBackground(
          new FakeSyncAccessHandle(),
          width,
          frameH,
          topH,
          topH + bandH,
          200_000,
          100_000_000,
          'solid',
          exportedBg.bgLuma,
          exportedBg.inlierMask,
          exportedBg.movingPairs,
          new FakeSyncAccessHandle(bgMedianBytes),
          new Uint8Array([1, 2]), // invalid length != 3
        ),
      ).code,
    ).toBe('INVALID_CONFIG');

    // Partial staticBg (bgLuma without inlierMask) fails fast with INVALID_CONFIG.
    expect(
      captureError(() =>
        WasmStitchSession.newWithBackground(
          new FakeSyncAccessHandle(),
          width,
          frameH,
          topH,
          topH + bandH,
          200_000,
          100_000_000,
          'crossfade',
          exportedBg.bgLuma,
          undefined,
          exportedBg.movingPairs,
          undefined,
          undefined,
        ),
      ).code,
    ).toBe('INVALID_CONFIG');

    // Unfinalized / corrupt bgMedianHandle fails closed with CORRUPT_STRIP_STORE.
    expect(
      captureError(() =>
        WasmStitchSession.newWithBackground(
          new FakeSyncAccessHandle(),
          width,
          frameH,
          topH,
          topH + bandH,
          200_000,
          100_000_000,
          'mirror',
          exportedBg.bgLuma,
          exportedBg.inlierMask,
          exportedBg.movingPairs,
          new FakeSyncAccessHandle(new Uint8Array(64)),
          undefined,
        ),
      ).code,
    ).toBe('CORRUPT_STRIP_STORE');

    // 5. Run Crossfade, Mirror, and Solid end-to-end in compiled wasm32 +simd128.
    const scrollSeq = [0, 0, 0, 110, 110, 220, 330]; // includes stationary pauses to verify RLE repeatCount!
    for (const mode of ['crossfade', 'mirror', 'solid'] as const) {
      const stripHandle = new FakeSyncAccessHandle();
      const session = WasmStitchSession.newWithBackground(
        stripHandle,
        width,
        frameH,
        topH,
        topH + bandH,
        200_000,
        100_000_000,
        mode,
        exportedBg.bgLuma,
        exportedBg.inlierMask,
        exportedBg.movingPairs,
        mode === 'crossfade' ? undefined : new FakeSyncAccessHandle(bgMedianBytes),
        mode === 'solid' ? new Uint8Array(bgMedRes.solidColorRgb) : undefined,
      );
      try {
        session.pushInitialFrameRgba(
          composeFullFrameRgba(topChrome, renderBand(scrollSeq[0]!), bottomChrome),
          0,
        );
        for (let i = 1; i < scrollSeq.length; i++) {
          session.pushActiveBandRgba(renderBand(scrollSeq[i]!), i * 33_333);
        }
        const res = session.finalizeRgba(bottomChrome) as {
          stitchedWidth: number;
          stitchedHeight: number;
          seams: Array<{
            seamSourceY: number;
            featherRows: number;
            seamJumpRatio: number;
            runnerUpConfidence: number;
          }>;
          trace: Array<{ repeatCount: number }>;
          stats: { framesProcessed: number; gapCount: number };
        };

        assertNoBigInt(res);
        expect(() => JSON.stringify(res)).not.toThrow();
        expect(res.stitchedWidth).toBe(width);
        expect(res.stitchedHeight).toBe(frameH + 330);
        expect(res.stats.gapCount).toBe(0);
        expect(res.seams.length).toBe(3);

        for (const seam of res.seams) {
          expect(typeof seam.seamSourceY).toBe('number');
          expect(typeof seam.featherRows).toBe('number');
          expect(Number.isFinite(seam.seamJumpRatio)).toBe(true);
          expect(Number.isFinite(seam.runnerUpConfidence)).toBe(true);
        }
        if (mode === 'crossfade') {
          expect(res.seams[0]!.featherRows).toBeGreaterThan(16);
        }

        const rleSum = res.trace.reduce((acc, t) => acc + t.repeatCount, 0);
        expect(rleSum).toBe(res.stats.framesProcessed);
        expect(res.trace.length).toBeLessThan(res.stats.framesProcessed);
      } finally {
        session.free();
      }
    }
  });

  it('exercises full-width WasmChromeProbe detect, detectForManualTrim + exportStaticBgLuma, and atomic monotonic pushFrameRgbaAt', () => {
    const width = 402;
    const topH = 44;
    const bandH = 220;
    const bottomH = 36;
    const frameH = topH + bandH + bottomH; // 300
    const page = makeTexturedPageRgba(width, 1400);

    // Build a frosted top bar with thin 2px pinned title strokes (alternating every 4px,
    // which averages away under 4x horizontal box downscaling but survives full-width ROI
    // detection cleanly!) and a solid bottom tab bar.
    const makeFrostedFrame = (sy: number, tint: number): Uint8Array => {
      const frame = new Uint8Array(width * frameH * 4);
      const band = sliceBandRgba(page, width, sy, bandH);
      frame.set(band, topH * width * 4);

      for (let y = 0; y < topH; y++) {
        for (let x = 0; x < width; x++) {
          const isStroke = y >= 10 && y < 34 && (x % 4 < 2);
          const v = isStroke ? Math.max(0, tint - 120) : tint;
          const idx = (y * width + x) * 4;
          frame[idx] = v;
          frame[idx + 1] = v;
          frame[idx + 2] = v;
          frame[idx + 3] = 255;
        }
      }
      const bot = makeSolidChromeRgba(width, bottomH, 232, 234, 238);
      frame.set(bot, (topH + bandH) * width * 4);
      return frame;
    };

    const probe = new WasmChromeProbe(width, frameH);
    try {
      // 1. Before 2 frames: detect, detectForManualTrim, and exportStaticBgLuma fail fast,
      //    with 0 frames reporting `0` and 1 frame reporting `1`.
      const detectZeroErr = captureError(() => probe.detect());
      expect(detectZeroErr.code).toBe('INSUFFICIENT_FRAMES_IN_TRIM_RANGE');
      expect(detectZeroErr.message).toContain('0');
      const manualZeroErr = captureError(() => probe.detectForManualTrim());
      expect(manualZeroErr.code).toBe('INSUFFICIENT_FRAMES_IN_TRIM_RANGE');
      expect(manualZeroErr.message).toContain('0');
      const preExportErr = captureError(() => probe.exportStaticBgLuma());
      expect(preExportErr.code).toBe('INVALID_CONFIG');
      expect(preExportErr.message).toContain('detectV2 or detectForManualTrim');

      const tints = [185, 205, 190, 212, 188, 208];
      const tsUs = [100_000, 500_000, 900_000, 1_300_000, 1_700_000, 2_100_000];

      // Push frame 0 at t=100_000.
      probe.pushFrameRgbaAt(makeFrostedFrame(0, tints[0]!), tsUs[0]!);
      const detectOneErr = captureError(() => probe.detect());
      expect(detectOneErr.code).toBe('INSUFFICIENT_FRAMES_IN_TRIM_RANGE');
      expect(detectOneErr.message).toContain('1');
      const manualOneErr = captureError(() => probe.detectForManualTrim());
      expect(manualOneErr.code).toBe('INSUFFICIENT_FRAMES_IN_TRIM_RANGE');
      expect(manualOneErr.message).toContain('1');

      // Push frame 1 at t=500_000.
      probe.pushFrameRgbaAt(makeFrostedFrame(45, tints[1]!), tsUs[1]!);

      // 2. Non-monotonic timestamp fails fast with INVALID_CONFIG WITHOUT corrupting probe state!
      expect(
        captureError(() => probe.pushFrameRgbaAt(makeFrostedFrame(90, tints[2]!), 499_999)).code,
      ).toBe('INVALID_CONFIG');

      // Bad buffer length fails fast with INVALID_BUFFER_LENGTH WITHOUT corrupting probe state!
      expect(
        captureError(() => probe.pushFrameRgbaAt(new Uint8Array(128), tsUs[2]!)).code,
      ).toBe('INVALID_BUFFER_LENGTH');

      // Equal timestamp (<= monotonicity) and remaining valid frames continue cleanly.
      for (let i = 2; i < tints.length; i++) {
        probe.pushFrameRgbaAt(makeFrostedFrame(i * 45, tints[i]!), tsUs[i]!);
      }

      // 3. detect() uses full-width pairs (exact 5 pairs, ignoring the 2 rejected pushes).
      const det = probe.detect() as {
        cropTop: number;
        cropBottom: number;
        frameHeight: number;
        movingPairs: number;
        totalPairs: number;
      };
      assertNoBigInt(det);
      expect(det).toEqual({
        cropTop: topH,
        cropBottom: topH + bandH,
        frameHeight: frameH,
        movingPairs: 5,
        totalPairs: 5,
      });

      // 4. detectForManualTrim() evaluates ALL pushed frames without auto-trim and caches StaticBgLuma.
      const manual = probe.detectForManualTrim() as {
        cropTop: number;
        cropBottom: number;
        frameHeight: number;
        movingPairs: number;
        totalPairs: number;
        chromeTopStopReason: { y: number; pixelMad: number } | null;
        chromeBottomStopReason: { y: number; pixelMad: number } | null;
        staticBg: {
          detected: boolean;
          coverageFraction: number;
          bgSpatialStd: number;
          foregroundFraction: number;
        };
      };
      assertNoBigInt(manual);
      expect(() => JSON.stringify(manual)).not.toThrow();
      expect(manual.cropTop).toBe(topH);
      expect(manual.cropBottom).toBe(topH + bandH);
      expect(manual.frameHeight).toBe(frameH);
      expect(manual.movingPairs).toBe(5);
      expect(manual.totalPairs).toBe(5);
      expect(manual.chromeTopStopReason?.y).toBe(topH);
      expect(manual.chromeBottomStopReason?.y).toBe(topH + bandH - 1);
      expect(typeof manual.staticBg.detected).toBe('boolean');

      // exportStaticBgLuma() now succeeds immediately after detectForManualTrim().
      const exported = probe.exportStaticBgLuma() as {
        sourceWidth: number;
        dsWidth: number;
        height: number;
        movingPairs: number;
        bgLuma: Uint8Array;
        inlierMask: Uint8Array;
      };
      expect(exported.sourceWidth).toBe(width);
      expect(exported.height).toBe(frameH);
      expect(exported.movingPairs).toBe(5);
      expect(exported.bgLuma.length).toBe(exported.dsWidth * frameH);

      // Pushing another valid frame invalidates last_static_bg so exportStaticBgLuma fails fast again.
      probe.pushFrameRgbaAt(makeFrostedFrame(270, 195), 2_100_000); // equal timestamp allowed
      expect(captureError(() => probe.exportStaticBgLuma()).code).toBe('INVALID_CONFIG');

      // Push a dimmed trailing boundary frame (8th frame -> 7 total pairs).
      const dimmedTail = makeFrostedFrame(315, 195);
      for (let p = 0; p < dimmedTail.length; p += 4) {
        dimmedTail[p] = Math.floor(dimmedTail[p]! * 0.35);
        dimmedTail[p + 1] = Math.floor(dimmedTail[p + 1]! * 0.35);
        dimmedTail[p + 2] = Math.floor(dimmedTail[p + 2]! * 0.35);
      }
      probe.pushFrameRgbaAt(dimmedTail, 2_450_000);

      // 5. detectV2() auto-trims the dimmed trailing boundary frame (shrinking totalPairs),
      //    while detectForManualTrim() evaluates ALL 7 pushed pairs without auto-trimming!
      const v2 = probe.detectV2(100_000, 2_500_000) as {
        cropTop: number;
        cropBottom: number;
        movingPairs: number;
        totalPairs: number;
        trimEndReason: string;
      };
      assertNoBigInt(v2);
      expect(v2.trimEndReason).toBe('globalDimming');
      expect(v2.totalPairs).toBeLessThan(7);
      expect(v2.cropTop).toBe(topH);
      expect(v2.cropBottom).toBe(topH + bandH);

      const manualWithDimmedTail = probe.detectForManualTrim() as {
        cropTop: number;
        cropBottom: number;
        movingPairs: number;
        totalPairs: number;
      };
      assertNoBigInt(manualWithDimmedTail);
      expect(manualWithDimmedTail.totalPairs).toBe(7);
      expect(manualWithDimmedTail.movingPairs).toBe(7);
      expect(manualWithDimmedTail.cropTop).toBe(topH);
      expect(manualWithDimmedTail.cropBottom).toBe(topH + bandH);
    } finally {
      probe.free();
    }
  });

  it('tracks peakFrameIndex and endedAtPeak on WasmStitchSession across peak-ending and trailing-bounce scrolls', () => {
    const width = 120;
    const topH = 24;
    const bandH = 180;
    const bottomH = 24;
    const frameH = topH + bandH + bottomH;
    const page = makeTexturedPageRgba(width, 900);
    const topChrome = makeSolidChromeRgba(width, topH, 20, 24, 30);
    const bottomChrome = makeSolidChromeRgba(width, bottomH, 40, 44, 52);

    // 1. Normal downward scroll ending at the peak -> endedAtPeak === true, peakFrameIndex === last frame.
    const peakStrip = new FakeSyncAccessHandle();
    const peakSession = new WasmStitchSession(
      peakStrip,
      width,
      frameH,
      topH,
      topH + bandH,
      200_000,
      100_000_000,
    );
    try {
      peakSession.pushInitialFrameRgba(
        composeFullFrameRgba(topChrome, sliceBandRgba(page, width, 0, bandH), bottomChrome),
        0,
      );
      expect(peakSession.peakFrameIndex()).toBe(0);
      expect(peakSession.endedAtPeak()).toBe(true);

      peakSession.pushActiveBandRgba(sliceBandRgba(page, width, 90, bandH), 33_000);
      expect(peakSession.peakFrameIndex()).toBe(1);
      expect(peakSession.endedAtPeak()).toBe(true);

      peakSession.pushActiveBandRgba(sliceBandRgba(page, width, 180, bandH), 66_000);
      expect(peakSession.peakFrameIndex()).toBe(2);
      expect(peakSession.endedAtPeak()).toBe(true);

      peakSession.finalizeRgba(bottomChrome);
    } finally {
      peakSession.free();
    }

    // 2. Trailing rubber-band bounce / upward scroll -> endedAtPeak === false, peakFrameIndex pinned to peak!
    const bounceStrip = new FakeSyncAccessHandle();
    const bounceSession = new WasmStitchSession(
      bounceStrip,
      width,
      frameH,
      topH,
      topH + bandH,
      200_000,
      100_000_000,
    );
    try {
      bounceSession.pushInitialFrameRgba(
        composeFullFrameRgba(topChrome, sliceBandRgba(page, width, 0, bandH), bottomChrome),
        0,
      );
      bounceSession.pushActiveBandRgba(sliceBandRgba(page, width, 90, bandH), 33_000); // frame 1 (committed)
      bounceSession.pushActiveBandRgba(sliceBandRgba(page, width, 150, bandH), 66_000); // frame 2 (pending_peak)
      expect(bounceSession.peakFrameIndex()).toBe(2);
      expect(bounceSession.endedAtPeak()).toBe(true);

      // Bounce back to 110 -> below high-water peak (150).
      bounceSession.pushActiveBandRgba(sliceBandRgba(page, width, 110, bandH), 99_000); // frame 3
      expect(bounceSession.peakFrameIndex()).toBe(2);
      expect(bounceSession.endedAtPeak()).toBe(false);

      // Return to exact peak (150) -> endedAtPeak becomes true again.
      bounceSession.pushActiveBandRgba(sliceBandRgba(page, width, 150, bandH), 132_000); // frame 4
      expect(bounceSession.endedAtPeak()).toBe(true);

      // Final bounce back to 120 -> endedAtPeak returns to false.
      bounceSession.pushActiveBandRgba(sliceBandRgba(page, width, 120, bandH), 165_000); // frame 5
      expect(bounceSession.endedAtPeak()).toBe(false);

      const res = bounceSession.finalizeRgba(bottomChrome) as { stitchedHeight: number };
      expect(res.stitchedHeight).toBe(frameH + 150);
    } finally {
      bounceSession.free();
    }
  });

  it('supports backward-compatible detectForManualTrim(undefined | false | true) for Safari collapsing bars', () => {
    const width = 200;
    const frameH = 440;
    const baseTopH = 28; // compact fixed header 0..28
    const extraTopMax = 24; // expanded top bar reaches 52
    const botMaxH = 40; // auto-hiding bottom toolbar reaches 400..440
    const page = makeTexturedPageRgba(width, 1400);

    const paintBarRgba = (
      frame: Uint8Array,
      y0: number,
      y1: number,
      baseVal: number,
      withGlyphs: boolean,
    ) => {
      for (let y = y0; y < y1; y++) {
        for (let x = 0; x < width; x++) {
          let v = baseVal;
          if (withGlyphs) {
            const isBorder = y === y0 || y + 1 === y1;
            const isGlyph =
              y > y0 + 2 &&
              y + 2 < y1 &&
              x >= 20 &&
              x < width - 20 &&
              y % 4 < 2 &&
              x % 8 < 4;
            if (isBorder) v = 120;
            else if (isGlyph) v = 30;
          }
          const idx = (y * width + x) * 4;
          frame[idx] = v;
          frame[idx + 1] = v;
          frame[idx + 2] = v;
          frame[idx + 3] = 255;
        }
      }
    };

    const timeline: Array<[number, number]> = [
      [0, 1.0],
      [10, 0.7],
      [24, 0.3],
      [48, 0.0],
      [84, 0.0],
      [124, 0.0],
      [164, 0.0],
      [144, 1.0], // mid-scroll upward nudge re-expands both bars to 1.0
      [184, 0.0],
      [224, 0.0],
    ];

    const probe = new WasmChromeProbe(width, frameH);
    try {
      timeline.forEach(([sy, prog], idx) => {
        const frame = sliceBandRgba(page, width, sy, frameH);
        paintBarRgba(frame, 0, baseTopH, 240, true);
        const extraTop = Math.round(extraTopMax * prog);
        if (extraTop > 0) {
          paintBarRgba(frame, baseTopH, baseTopH + extraTop, 236, true);
        }
        const botH = Math.round(botMaxH * prog);
        if (botH > 0) {
          paintBarRgba(frame, frameH - botH, frameH, 236, true);
        }
        probe.pushFrameRgbaAt(frame, idx * 250_000);
      });

      // 1. 0-arg call (backward-compatible default = false)
      const omitted = probe.detectForManualTrim() as {
        cropTop: number;
        cropBottom: number;
        baseCropTop: number;
        baseCropBottom: number;
        envelopeExpanded: boolean;
        frameHeight: number;
      };
      assertNoBigInt(omitted);
      expect(omitted.envelopeExpanded).toBe(false);
      expect(omitted.cropTop).toBe(omitted.baseCropTop);
      expect(omitted.cropBottom).toBe(omitted.baseCropBottom);
      expect(omitted.cropTop).toBe(baseTopH);
      expect(omitted.cropBottom).toBe(frameH);

      // 2. Explicit false matches 0-arg call bit-for-bit
      const disabled = probe.detectForManualTrim(false) as typeof omitted;
      assertNoBigInt(disabled);
      expect(disabled).toEqual(omitted);

      // 3. Explicit true expands safe envelope over both collapsing top & bottom bars
      const enabled = probe.detectForManualTrim(true) as typeof omitted;
      assertNoBigInt(enabled);
      expect(enabled.envelopeExpanded).toBe(true);
      expect(enabled.baseCropTop).toBe(baseTopH);
      expect(enabled.baseCropBottom).toBe(frameH);
      expect(enabled.cropTop).toBeGreaterThan(enabled.baseCropTop);
      expect(enabled.cropBottom).toBeLessThan(enabled.baseCropBottom);
      expect(enabled.cropTop).toBeGreaterThanOrEqual(baseTopH + extraTopMax - 2);
      expect(enabled.cropBottom).toBeLessThanOrEqual(frameH - botMaxH + 2);

      // 4. exportStaticBgLuma remains valid after detectForManualTrim(true)
      const bgExport = probe.exportStaticBgLuma() as {
        sourceWidth: number;
        dsWidth: number;
        height: number;
        bgLuma: Uint8Array;
        inlierMask: Uint8Array;
      };
      expect(bgExport.sourceWidth).toBe(width);
      expect(bgExport.height).toBe(frameH);
      expect(bgExport.bgLuma.length).toBe(bgExport.dsWidth * frameH);
      expect(bgExport.inlierMask.length).toBe(bgExport.dsWidth * frameH);
    } finally {
      probe.free();
    }
  });
});
