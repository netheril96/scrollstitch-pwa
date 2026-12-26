import { describe, expect, it } from 'vitest';

import {
  DEBUG_STORAGE_KEY,
  buildDiagnosticBundle,
  parseDebugQueryParam,
  persistDebugEnabled,
  resolveDebugEnabled,
  serializeDiagnosticBundle,
  type DiagnosticBundleInput,
  type StorageLike,
} from '../../web/src/debug.ts';
import { DIAGNOSTIC_BUNDLE_VERSION, type DiagnosticBundle } from '../../web/src/protocol.ts';
import { registerServiceWorker } from '../../web/src/sw-register.ts';

class MemoryStorage implements StorageLike {
  private readonly map = new Map<string, string>();

  constructor(initial?: Record<string, string>) {
    if (initial) {
      for (const [k, v] of Object.entries(initial)) {
        this.map.set(k, v);
      }
    }
  }

  getItem(key: string): string | null {
    return this.map.get(key) ?? null;
  }

  setItem(key: string, value: string): void {
    this.map.set(key, value);
  }
}

function makeSampleBundleInput(
  overrides: Partial<DiagnosticBundleInput> = {},
): DiagnosticBundleInput {
  return {
    appVersion: '0.1.0',
    exportedAtIso: '2026-12-25T04:00:00.000Z',
    source: {
      width: 1170,
      height: 2532,
      durationSec: 12.4,
      autoCropTop: 140,
      autoCropBottom: 2380,
      movingPairs: 10,
      totalPairs: 11,
      filename: 'private-bank-statement.mov',
    },
    probe: {
      autoTrimStartSec: 0,
      autoTrimEndSec: 11.2,
      trimStartReason: 'none',
      trimEndReason: 'globalDimming',
      chromeTopStopReason: {
        y: 140,
        pixelMad: 18.4,
        staticPixelFraction: 0.42,
        edgeMad: 6.2,
        edgeEnergy: 12.1,
      },
      chromeBottomStopReason: {
        y: 2379,
        pixelMad: 22.0,
        staticPixelFraction: 0.35,
        edgeMad: 8.5,
        edgeEnergy: 14.3,
      },
      pairs: [
        {
          t0Us: 0,
          t1Us: 500_000,
          centralMad: 12.5,
          topMad: 0.4,
          bottomMad: 0.3,
          lumaShift: 0.8,
          isSceneCut: false,
        },
        {
          t0Us: 11_200_000,
          t1Us: 11_800_000,
          centralMad: 48.2,
          topMad: 52.1,
          bottomMad: 60.4,
          lumaShift: -42.5,
          isSceneCut: true,
        },
      ],
    },
    staticBackground: {
      detected: true,
      coverageFraction: 0.64,
      bgSpatialStd: 28.5,
      foregroundFraction: 0.36,
      mode: 'crossfade',
    },
    settings: {
      cropTop: 140,
      cropBottom: 2380,
      trimStartSec: 0,
      trimEndSec: 11.2,
      exportFormat: 'png',
      jpegQuality: 85,
      scalePreset: 'full',
      backgroundMode: 'crossfade',
    },
    output: {
      stitchedWidth: 1170,
      stitchedHeight: 8420,
      encodedWidth: 1170,
      encodedHeight: 8420,
      mimeType: 'image/png',
      bytesWritten: 2_345_678,
    },
    timingsMs: {
      probeMs: 82,
      stitchMs: 1420,
      encodeMs: 630,
      stitchBreakdown: {
        decodeDrawMs: 740,
        getImageDataMs: 210,
        wasmMatchMs: 320,
        opfsWriteMs: 150,
      },
    },
    storage: {
      opfsStripBytes: 29_554_232,
      opfsOutputBytes: 2_345_678,
      wasmMemoryBytes: 16_777_216,
    },
    stats: {
      framesProcessed: 180,
      framesSkipped: 42,
      confidentMatches: 136,
      gapCount: 1,
      upwardCorrections: 3,
      outputWidth: 1170,
      outputHeight: 8420,
      stripBytesWritten: 29_554_232,
      meanConfidence: 0.94,
    },
    seams: [
      {
        outputY: 2532,
        frameIndex: 5,
        timestampUs: 166_667,
        dy: 120,
        confidence: 0.97,
        kind: 'Confident',
        seamSourceY: 640,
        featherRows: 128,
        seamJumpRatio: 1.05,
        runnerUpConfidence: 0.31,
      },
    ],
    trace: [
      {
        frameIndex: 0,
        timestampUs: 0,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'Initial',
        repeatCount: 1,
      },
      {
        frameIndex: 1,
        timestampUs: 16_667,
        dy: 0,
        virtualY: 0,
        committedMaxY: 0,
        confidence: 1,
        action: 'SkippedStatic',
        repeatCount: 14,
      },
    ],
    ...overrides,
  };
}

describe('debug configuration & diagnostic bundle', () => {
  it('parses ?debug= query parameter strictly for 1 and 0, ignoring invalid values', () => {
    expect(parseDebugQueryParam('?debug=1')).toBe(true);
    expect(parseDebugQueryParam('?debug=0')).toBe(false);
    expect(parseDebugQueryParam('?foo=bar&debug=1&baz=2')).toBe(true);
    expect(parseDebugQueryParam('debug=0')).toBe(false);

    expect(parseDebugQueryParam('')).toBeNull();
    expect(parseDebugQueryParam('?other=1')).toBeNull();
    expect(parseDebugQueryParam('?debug=')).toBeNull();
    expect(parseDebugQueryParam('?debug=foo')).toBeNull();
    expect(parseDebugQueryParam('?debug=true')).toBeNull();
    expect(parseDebugQueryParam('?debug=false')).toBeNull();
    expect(parseDebugQueryParam('?debug=2')).toBeNull();
  });

  it('applies URL override precedence over localStorage and fails open on invalid values or SecurityError', () => {
    const storedOff = new MemoryStorage({ [DEBUG_STORAGE_KEY]: '0' });
    const storedOn = new MemoryStorage({ [DEBUG_STORAGE_KEY]: '1' });
    const storedGarbage = new MemoryStorage({ [DEBUG_STORAGE_KEY]: 'yes-please' });

    // URL overrides localStorage in both directions.
    expect(resolveDebugEnabled('?debug=1', storedOff)).toBe(true);
    expect(resolveDebugEnabled('?debug=0', storedOn)).toBe(false);

    // Invalid ?debug= query values fall back to localStorage.
    expect(resolveDebugEnabled('?debug=foo', storedOn)).toBe(true);
    expect(resolveDebugEnabled('?debug=true', storedOff)).toBe(false);
    expect(resolveDebugEnabled('?debug=', storedOn)).toBe(true);
    expect(resolveDebugEnabled('', storedOn)).toBe(true);
    expect(resolveDebugEnabled('', storedOff)).toBe(false);
    expect(resolveDebugEnabled('', storedGarbage)).toBe(false);
    expect(resolveDebugEnabled('', null)).toBe(false);

    // Storage throwing SecurityError fails open to false (while URL override still works).
    const throwingStorage: StorageLike = {
      getItem: () => {
        throw new DOMException('Storage access denied', 'SecurityError');
      },
      setItem: () => {
        throw new DOMException('Storage access denied', 'SecurityError');
      },
    };
    expect(resolveDebugEnabled('', throwingStorage)).toBe(false);
    expect(resolveDebugEnabled('?debug=foo', throwingStorage)).toBe(false);
    expect(resolveDebugEnabled('?debug=1', throwingStorage)).toBe(true);
  });

  it('persists debug preference cleanly and fails open when storage is blocked or full', () => {
    const storage = new MemoryStorage();
    expect(persistDebugEnabled(true, storage)).toBe(true);
    expect(storage.getItem(DEBUG_STORAGE_KEY)).toBe('1');
    expect(resolveDebugEnabled('', storage)).toBe(true);

    expect(persistDebugEnabled(false, storage)).toBe(true);
    expect(storage.getItem(DEBUG_STORAGE_KEY)).toBe('0');
    expect(resolveDebugEnabled('', storage)).toBe(false);

    expect(persistDebugEnabled(true, null)).toBe(false);

    const quotaStorage: StorageLike = {
      getItem: () => null,
      setItem: () => {
        throw new DOMException('Quota exceeded', 'QuotaExceededError');
      },
    };
    expect(persistDebugEnabled(true, quotaStorage)).toBe(false);
  });

  it('serializes schemaVersion 2 diagnostic bundle without raw pixels/luma and omits filename by default unless explicitly opted in', () => {
    // Default build omits source.filename even when provided on input.
    const defaultBundle = buildDiagnosticBundle(makeSampleBundleInput());
    expect(defaultBundle.schemaVersion).toBe(2);
    expect(defaultBundle.schemaVersion).toBe(DIAGNOSTIC_BUNDLE_VERSION);
    expect('filename' in defaultBundle.source).toBe(false);

    const defaultJson = serializeDiagnosticBundle(defaultBundle);
    expect(defaultJson).not.toContain('private-bank-statement.mov');
    const parsedDefault = JSON.parse(defaultJson) as DiagnosticBundle;
    expect(parsedDefault.schemaVersion).toBe(2);
    expect(parsedDefault.source.width).toBe(1170);
    expect(parsedDefault.output.stitchedHeight).toBe(8420);
    expect(parsedDefault.probe.autoTrimEndSec).toBe(11.2);
    expect(parsedDefault.probe.trimEndReason).toBe('globalDimming');
    expect(parsedDefault.probe.chromeTopStopReason?.y).toBe(140);
    expect(parsedDefault.probe.pairs).toHaveLength(2);
    expect(parsedDefault.probe.collapsingEnvelope).toEqual({
      enabled: false,
      baseCropTop: 140,
      baseCropBottom: 2380,
      expanded: false,
    });
    expect(parsedDefault.staticBackground).toEqual({
      detected: true,
      coverageFraction: 0.64,
      bgSpatialStd: 28.5,
      foregroundFraction: 0.36,
      mode: 'crossfade',
    });
    expect(parsedDefault.settings.backgroundMode).toBe('crossfade');
    expect(parsedDefault.settings.collapsingBars).toBe(false);
    expect(parsedDefault.timingsMs).toEqual({
      probeMs: 82,
      stitchMs: 1420,
      encodeMs: 630,
      stitchBreakdown: {
        decodeDrawMs: 740,
        getImageDataMs: 210,
        wasmMatchMs: 320,
        opfsWriteMs: 150,
      },
    });
    expect(parsedDefault.seams[0]).toMatchObject({
      seamSourceY: 640,
      featherRows: 128,
      seamJumpRatio: 1.05,
      runnerUpConfidence: 0.31,
    });
    expect(parsedDefault.trace[1]?.repeatCount).toBe(14);

    // Explicit includeFilename: true retains source.filename.
    const optInBundle = buildDiagnosticBundle(makeSampleBundleInput({ includeFilename: true }));
    expect(optInBundle.source.filename).toBe('private-bank-statement.mov');
    expect(serializeDiagnosticBundle(optInBundle)).toContain('private-bank-statement.mov');

    // Extra pixel/luma properties attached to input objects are stripped by allowlist copy.
    const noisyInput = makeSampleBundleInput();
    (noisyInput.source as unknown as Record<string, unknown>).previewRgba = new Uint8Array([
      255, 0, 0, 255,
    ]);
    (noisyInput.staticBackground as unknown as Record<string, unknown>).bgLuma = new Uint8Array([
      12, 34, 56,
    ]);
    (noisyInput.staticBackground as unknown as Record<string, unknown>).inlierMask = new Uint8Array([
      1, 0, 1,
    ]);
    const cleanBundle = buildDiagnosticBundle(noisyInput);
    expect('previewRgba' in cleanBundle.source).toBe(false);
    expect('bgLuma' in cleanBundle.staticBackground).toBe(false);
    expect('inlierMask' in cleanBundle.staticBackground).toBe(false);
    expect(() => serializeDiagnosticBundle(cleanBundle)).not.toThrow();

    // Direct serialization of a tampered bundle containing raw pixels, bgLuma, or BigInt fails closed.
    const withPixels = {
      ...defaultBundle,
      rgba: new Uint8Array([1, 2, 3, 4]),
    } as unknown as DiagnosticBundle;
    expect(() => serializeDiagnosticBundle(withPixels)).toThrow(/pixel|binary/i);

    const withBgLuma = {
      ...defaultBundle,
      staticBackground: { ...defaultBundle.staticBackground, bgLuma: [1, 2, 3] },
    } as unknown as DiagnosticBundle;
    expect(() => serializeDiagnosticBundle(withBgLuma)).toThrow(/pixel/i);

    const withBigInt = {
      ...defaultBundle,
      storage: { ...defaultBundle.storage, opfsStripBytes: 123n },
    } as unknown as DiagnosticBundle;
    expect(() => serializeDiagnosticBundle(withBigInt)).toThrow(/BigInt/);
  });

  it('populates probe.collapsingEnvelope and settings.collapsingBars accurately for OFF default, ON expanded, ON non-expanded, and allowlist stripping', () => {
    // 1. Toggle OFF explicitly even if stale collapsingEnvelope object was supplied -> clean OFF defaults.
    const baseInput = makeSampleBundleInput();
    const offWithStaleEnv = buildDiagnosticBundle({
      ...baseInput,
      probe: {
        ...baseInput.probe,
        collapsingEnvelope: {
          enabled: true,
          baseCropTop: 56,
          baseCropBottom: 874,
          expanded: true,
        },
      },
      settings: {
        ...baseInput.settings,
        collapsingBars: false,
      },
    });
    expect(offWithStaleEnv.settings.collapsingBars).toBe(false);
    expect(offWithStaleEnv.probe.collapsingEnvelope).toEqual({
      enabled: false,
      baseCropTop: 140,
      baseCropBottom: 2380,
      expanded: false,
    });

    // 2. Toggle ON with expanded envelope -> serialized cleanly and strips any extra fields.
    const rawExpanded = {
      enabled: true,
      baseCropTop: 56,
      baseCropBottom: 874,
      expanded: true,
      rgba: new Uint8Array([1, 2, 3, 4]),
    };
    const onExpanded = buildDiagnosticBundle({
      ...baseInput,
      source: {
        ...baseInput.source,
        autoCropTop: 104,
        autoCropBottom: 790,
      },
      probe: {
        ...baseInput.probe,
        collapsingEnvelope: rawExpanded,
      },
      settings: {
        ...baseInput.settings,
        cropTop: 104,
        cropBottom: 790,
        collapsingBars: true,
      },
    });
    expect('rgba' in onExpanded.probe.collapsingEnvelope).toBe(false);
    const parsedExpanded = JSON.parse(serializeDiagnosticBundle(onExpanded)) as DiagnosticBundle;
    expect(parsedExpanded.settings.collapsingBars).toBe(true);
    expect(parsedExpanded.probe.collapsingEnvelope).toEqual({
      enabled: true,
      baseCropTop: 56,
      baseCropBottom: 874,
      expanded: true,
    });

    // 3. Toggle ON with non-expanded envelope (fixed-chrome video).
    const onNotExpanded = buildDiagnosticBundle({
      ...baseInput,
      probe: {
        ...baseInput.probe,
        collapsingEnvelope: {
          enabled: true,
          baseCropTop: 140,
          baseCropBottom: 2380,
          expanded: false,
        },
      },
      settings: {
        ...baseInput.settings,
        collapsingBars: true,
      },
    });
    expect(onNotExpanded.settings.collapsingBars).toBe(true);
    expect(onNotExpanded.probe.collapsingEnvelope).toEqual({
      enabled: true,
      baseCropTop: 140,
      baseCropBottom: 2380,
      expanded: false,
    });

    // 4. Toggle ON with null collapsingEnvelope (e.g. stationary range / reprobe error) -> safe non-expanded fallback.
    const onNullEnv = buildDiagnosticBundle({
      ...baseInput,
      probe: {
        ...baseInput.probe,
        collapsingEnvelope: null,
      },
      settings: {
        ...baseInput.settings,
        collapsingBars: true,
      },
    });
    expect(onNullEnv.settings.collapsingBars).toBe(true);
    expect(onNullEnv.probe.collapsingEnvelope).toEqual({
      enabled: false,
      baseCropTop: 140,
      baseCropBottom: 2380,
      expanded: false,
    });

    // 5. Contradictory { enabled: false, expanded: true } normalizes cleanly to disabled non-expanded defaults.
    const onContradictoryEnv = buildDiagnosticBundle({
      ...baseInput,
      probe: {
        ...baseInput.probe,
        collapsingEnvelope: {
          enabled: false,
          baseCropTop: 56,
          baseCropBottom: 874,
          expanded: true,
        },
      },
      settings: {
        ...baseInput.settings,
        collapsingBars: true,
      },
    });
    expect(onContradictoryEnv.settings.collapsingBars).toBe(true);
    expect(onContradictoryEnv.probe.collapsingEnvelope).toEqual({
      enabled: false,
      baseCropTop: 140,
      baseCropBottom: 2380,
      expanded: false,
    });
  });

  it('registers Service Worker only in production with updateViaCache: none and fails open on rejection', async () => {
    const calls: Array<{
      url: string;
      scope: string | undefined;
      updateViaCache: string | undefined;
    }> = [];
    const okSw = {
      register: async (
        url: string,
        opts?: { readonly scope?: string; readonly updateViaCache?: 'imports' | 'all' | 'none' },
      ) => {
        calls.push({ url, scope: opts?.scope, updateViaCache: opts?.updateViaCache });
      },
    };

    expect(await registerServiceWorker({ isProd: false, serviceWorker: okSw })).toBe(false);
    expect(calls).toHaveLength(0);

    expect(await registerServiceWorker({ isProd: true, serviceWorker: undefined })).toBe(false);

    expect(await registerServiceWorker({ isProd: true, serviceWorker: okSw })).toBe(true);
    expect(calls).toEqual([{ url: './sw.js', scope: './', updateViaCache: 'none' }]);

    const failingSw = {
      register: async () => {
        throw new DOMException('SW blocked in private mode', 'SecurityError');
      },
    };
    expect(await registerServiceWorker({ isProd: true, serviceWorker: failingSw })).toBe(false);
  });
});
