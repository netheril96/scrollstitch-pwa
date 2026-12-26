import {
  DIAGNOSTIC_BUNDLE_VERSION,
  type BackgroundMode,
  type ChromeStopReason,
  type CollapsingEnvelopeTelemetry,
  type DiagnosticBundle,
  type ExportFormat,
  type FrameTraceSample,
  type OutputMimeType,
  type ProbePairMetrics,
  type ScalePreset,
  type SeamRecord,
  type StitchBreakdownMs,
  type StitchStats,
  type TrimReason,
} from './protocol.ts';

export const DEBUG_STORAGE_KEY = 'scrollstitch.debug';

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

export function getBrowserLocalStorage(): StorageLike | null {
  try {
    return typeof localStorage !== 'undefined' ? localStorage : null;
  } catch {
    return null;
  }
}

/**
 * Parses the `?debug=` URL query parameter.
 *
 * Returns `true` strictly for `debug=1`, `false` strictly for `debug=0`, and `null`
 * (ignored) for absent or unrecognized values (`debug=foo`, `debug=true`, `debug=`).
 */
export function parseDebugQueryParam(search: string): boolean | null {
  if (search.length === 0) {
    return null;
  }
  const params = new URLSearchParams(search);
  const value = params.get('debug');
  if (value === '1') {
    return true;
  }
  if (value === '0') {
    return false;
  }
  return null;
}

/**
 * Resolves whether debug mode is enabled:
 * 1. Explicit `?debug=1` / `?debug=0` URL query override takes precedence.
 * 2. Otherwise reads `localStorage["scrollstitch.debug"]` (`'1'` -> `true`, anything else -> `false`).
 * 3. Fails open to `false` if storage is unavailable or throws `SecurityError`.
 */
export function resolveDebugEnabled(search: string, storage: StorageLike | null): boolean {
  const queryOverride = parseDebugQueryParam(search);
  if (queryOverride !== null) {
    return queryOverride;
  }
  if (storage === null) {
    return false;
  }
  try {
    return storage.getItem(DEBUG_STORAGE_KEY) === '1';
  } catch {
    return false;
  }
}

/**
 * Persists the user's debug toggle preference to storage.
 * Fails open (returning `false` without throwing) if storage is null or throws `SecurityError` / `QuotaExceededError`.
 */
export function persistDebugEnabled(enabled: boolean, storage: StorageLike | null): boolean {
  if (storage === null) {
    return false;
  }
  try {
    storage.setItem(DEBUG_STORAGE_KEY, enabled ? '1' : '0');
    return true;
  } catch {
    return false;
  }
}

export interface DiagnosticBundleInput {
  readonly appVersion: string;
  readonly exportedAtIso?: string;
  readonly source: {
    readonly width: number;
    readonly height: number;
    readonly durationSec: number;
    readonly autoCropTop: number;
    readonly autoCropBottom: number;
    readonly movingPairs: number;
    readonly totalPairs: number;
    readonly filename?: string;
  };
  readonly probe: {
    readonly autoTrimStartSec: number;
    readonly autoTrimEndSec: number;
    readonly trimStartReason: TrimReason;
    readonly trimEndReason: TrimReason;
    readonly chromeTopStopReason: ChromeStopReason | null;
    readonly chromeBottomStopReason: ChromeStopReason | null;
    readonly pairs: readonly ProbePairMetrics[];
    readonly collapsingEnvelope?: CollapsingEnvelopeTelemetry | null;
  };
  readonly staticBackground: {
    readonly detected: boolean;
    readonly coverageFraction: number;
    readonly bgSpatialStd: number;
    readonly foregroundFraction: number;
    readonly mode: BackgroundMode;
  };
  /** Must be explicitly set to `true` to include `source.filename`; defaults to `false` (omitted). */
  readonly includeFilename?: boolean;
  readonly settings: {
    readonly cropTop: number;
    readonly cropBottom: number;
    readonly trimStartSec: number;
    readonly trimEndSec: number;
    readonly exportFormat: ExportFormat;
    readonly jpegQuality: number;
    readonly scalePreset: ScalePreset;
    readonly backgroundMode: BackgroundMode;
    readonly collapsingBars?: boolean;
  };
  readonly output: {
    readonly stitchedWidth: number;
    readonly stitchedHeight: number;
    readonly encodedWidth: number;
    readonly encodedHeight: number;
    readonly mimeType: OutputMimeType;
    readonly bytesWritten: number;
  };
  readonly timingsMs: {
    readonly probeMs: number;
    readonly stitchMs: number;
    readonly encodeMs: number;
    readonly stitchBreakdown: StitchBreakdownMs;
  };
  readonly storage: {
    readonly opfsStripBytes: number;
    readonly opfsOutputBytes: number;
    readonly wasmMemoryBytes: number;
  };
  readonly stats: StitchStats;
  readonly seams: readonly SeamRecord[];
  readonly trace: readonly FrameTraceSample[];
}

function copyStopReason(reason: ChromeStopReason | null): ChromeStopReason | null {
  if (reason === null) {
    return null;
  }
  return {
    y: reason.y,
    pixelMad: reason.pixelMad,
    staticPixelFraction: reason.staticPixelFraction,
    edgeMad: reason.edgeMad,
    edgeEnergy: reason.edgeEnergy,
  };
}

/**
 * Builds a clean, allowlisted, versioned `DiagnosticBundle` containing strictly numeric/metadata
 * telemetry (never raw pixels; `source.filename` omitted unless `includeFilename === true`).
 */
export function buildDiagnosticBundle(input: DiagnosticBundleInput): DiagnosticBundle {
  const includeFilename =
    input.includeFilename === true &&
    typeof input.source.filename === 'string' &&
    input.source.filename.length > 0;
  const collapsingBars = input.settings.collapsingBars === true;
  const rawEnvelope = input.probe.collapsingEnvelope;
  const collapsingEnvelope: CollapsingEnvelopeTelemetry =
    collapsingBars &&
    rawEnvelope !== undefined &&
    rawEnvelope !== null &&
    rawEnvelope.enabled === true
      ? {
          enabled: true,
          baseCropTop: rawEnvelope.baseCropTop,
          baseCropBottom: rawEnvelope.baseCropBottom,
          expanded: rawEnvelope.expanded === true,
        }
      : {
          enabled: false,
          baseCropTop: input.source.autoCropTop,
          baseCropBottom: input.source.autoCropBottom,
          expanded: false,
        };

  return {
    schemaVersion: DIAGNOSTIC_BUNDLE_VERSION,
    exportedAtIso: input.exportedAtIso ?? new Date().toISOString(),
    appVersion: input.appVersion,
    source: {
      width: input.source.width,
      height: input.source.height,
      durationSec: input.source.durationSec,
      autoCropTop: input.source.autoCropTop,
      autoCropBottom: input.source.autoCropBottom,
      movingPairs: input.source.movingPairs,
      totalPairs: input.source.totalPairs,
      ...(includeFilename ? { filename: input.source.filename! } : {}),
    },
    probe: {
      autoTrimStartSec: input.probe.autoTrimStartSec,
      autoTrimEndSec: input.probe.autoTrimEndSec,
      trimStartReason: input.probe.trimStartReason,
      trimEndReason: input.probe.trimEndReason,
      chromeTopStopReason: copyStopReason(input.probe.chromeTopStopReason),
      chromeBottomStopReason: copyStopReason(input.probe.chromeBottomStopReason),
      pairs: input.probe.pairs.map((p) => ({
        t0Us: p.t0Us,
        t1Us: p.t1Us,
        centralMad: p.centralMad,
        topMad: p.topMad,
        bottomMad: p.bottomMad,
        lumaShift: p.lumaShift,
        isSceneCut: p.isSceneCut,
      })),
      collapsingEnvelope,
    },
    staticBackground: {
      detected: input.staticBackground.detected,
      coverageFraction: input.staticBackground.coverageFraction,
      bgSpatialStd: input.staticBackground.bgSpatialStd,
      foregroundFraction: input.staticBackground.foregroundFraction,
      mode: input.staticBackground.mode,
    },
    settings: {
      cropTop: input.settings.cropTop,
      cropBottom: input.settings.cropBottom,
      trimStartSec: input.settings.trimStartSec,
      trimEndSec: input.settings.trimEndSec,
      exportFormat: input.settings.exportFormat,
      jpegQuality: input.settings.jpegQuality,
      scalePreset: input.settings.scalePreset,
      backgroundMode: input.settings.backgroundMode,
      collapsingBars,
    },
    output: {
      stitchedWidth: input.output.stitchedWidth,
      stitchedHeight: input.output.stitchedHeight,
      encodedWidth: input.output.encodedWidth,
      encodedHeight: input.output.encodedHeight,
      mimeType: input.output.mimeType,
      bytesWritten: input.output.bytesWritten,
    },
    timingsMs: {
      probeMs: input.timingsMs.probeMs,
      stitchMs: input.timingsMs.stitchMs,
      encodeMs: input.timingsMs.encodeMs,
      stitchBreakdown: {
        decodeDrawMs: input.timingsMs.stitchBreakdown.decodeDrawMs,
        getImageDataMs: input.timingsMs.stitchBreakdown.getImageDataMs,
        wasmMatchMs: input.timingsMs.stitchBreakdown.wasmMatchMs,
        opfsWriteMs: input.timingsMs.stitchBreakdown.opfsWriteMs,
      },
    },
    storage: {
      opfsStripBytes: input.storage.opfsStripBytes,
      opfsOutputBytes: input.storage.opfsOutputBytes,
      wasmMemoryBytes: input.storage.wasmMemoryBytes,
    },
    stats: {
      framesProcessed: input.stats.framesProcessed,
      framesSkipped: input.stats.framesSkipped,
      confidentMatches: input.stats.confidentMatches,
      gapCount: input.stats.gapCount,
      upwardCorrections: input.stats.upwardCorrections,
      outputWidth: input.stats.outputWidth,
      outputHeight: input.stats.outputHeight,
      stripBytesWritten: input.stats.stripBytesWritten,
      meanConfidence: input.stats.meanConfidence,
    },
    seams: input.seams.map((s) => ({
      outputY: s.outputY,
      frameIndex: s.frameIndex,
      timestampUs: s.timestampUs,
      dy: s.dy,
      confidence: s.confidence,
      kind: s.kind,
      seamSourceY: s.seamSourceY,
      featherRows: s.featherRows,
      seamJumpRatio: s.seamJumpRatio,
      runnerUpConfidence: s.runnerUpConfidence,
    })),
    trace: input.trace.map((t) => ({
      frameIndex: t.frameIndex,
      timestampUs: t.timestampUs,
      dy: t.dy,
      virtualY: t.virtualY,
      committedMaxY: t.committedMaxY,
      confidence: t.confidence,
      action: t.action,
      repeatCount: t.repeatCount,
    })),
  };
}

function assertJsonTelemetrySafe(value: unknown, pathLabel = 'bundle'): void {
  if (typeof value === 'bigint') {
    throw new Error(`DiagnosticBundle must not contain BigInt values (at ${pathLabel})`);
  }
  if (value instanceof ArrayBuffer || ArrayBuffer.isView(value)) {
    throw new Error(`DiagnosticBundle must not contain raw binary/pixel buffers (at ${pathLabel})`);
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      assertJsonTelemetrySafe(value[i], `${pathLabel}[${i}]`);
    }
    return;
  }
  if (value !== null && typeof value === 'object') {
    for (const [key, entry] of Object.entries(value)) {
      if (
        key === 'rgba' ||
        key === 'previewRgba' ||
        key === 'pixels' ||
        key === 'bgLuma' ||
        key === 'inlierMask'
      ) {
        throw new Error(`DiagnosticBundle must not contain pixel field '${key}' (at ${pathLabel})`);
      }
      assertJsonTelemetrySafe(entry, `${pathLabel}.${key}`);
    }
  }
}

export function serializeDiagnosticBundle(bundle: DiagnosticBundle): string {
  assertJsonTelemetrySafe(bundle);
  return JSON.stringify(bundle, null, 2);
}
