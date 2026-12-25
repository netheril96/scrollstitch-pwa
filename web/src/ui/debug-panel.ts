import type {
  BackgroundMode,
  ChromeStopReason,
  FrameTraceSample,
  SeamRecord,
  StaticBgSummary,
  StitchBreakdownMs,
  StitchStats,
  TrimReason,
} from '../protocol.ts';
import {
  computeSparklineGeometry,
  summarizeSeamMetrics,
  type SeamQualitySummary,
  type SparklineGeometry,
  type SparklinePoint,
} from './debug-math.ts';
import { formatBytes, formatMs } from './format.ts';

export {
  computeSparklineGeometry,
  summarizeSeamMetrics,
  type SeamQualitySummary,
  type SparklineGeometry,
  type SparklinePoint,
};

const SVG_NS = 'http://www.w3.org/2000/svg';

export interface DebugTelemetrySnapshot {
  readonly probeMs: number;
  readonly stitchMs: number;
  readonly encodeMs: number;
  readonly stitchBreakdown: StitchBreakdownMs;
  readonly autoTrimStartSec: number;
  readonly autoTrimEndSec: number;
  readonly trimStartReason: TrimReason;
  readonly trimEndReason: TrimReason;
  readonly chromeTopStopReason: ChromeStopReason | null;
  readonly chromeBottomStopReason: ChromeStopReason | null;
  readonly staticBackground: StaticBgSummary;
  readonly backgroundMode: BackgroundMode;
  readonly stats: StitchStats;
  readonly seams: readonly SeamRecord[];
  readonly opfsStripBytes: number;
  readonly opfsOutputBytes: number;
  readonly wasmMemoryBytes: number;
  readonly trace: readonly FrameTraceSample[];
}

export interface DebugPanelCallbacks {
  readonly onDownloadDebugJson: () => void;
}

/**
 * Builds an inline SVG sparkline plotting per-frame Δy (solid accent line), match confidence
 * (dashed green line), and low-confidence gap markers (amber circles) with zero inline styles.
 */
export function buildSparklineSvg(
  trace: readonly FrameTraceSample[],
  totalFramesProcessed?: number,
): SVGSVGElement {
  const geom = computeSparklineGeometry(trace, totalFramesProcessed);

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${geom.width} ${geom.height}`);
  svg.setAttribute('class', 'sparkline-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Per-frame scroll delta and match confidence trace');

  const axis = document.createElementNS(SVG_NS, 'line');
  axis.setAttribute('x1', String(geom.padX));
  axis.setAttribute('y1', String(geom.midY));
  axis.setAttribute('x2', String(geom.width - geom.padX));
  axis.setAttribute('y2', String(geom.midY));
  axis.setAttribute('class', 'sparkline-axis');
  svg.append(axis);

  if (geom.points.length === 0) {
    return svg;
  }

  const dyPoints: string[] = [];
  const confPoints: string[] = [];
  const gapCoords: Array<{ x: number; y: number }> = [];

  for (const pt of geom.points) {
    dyPoints.push(`${pt.x.toFixed(1)},${pt.yDy.toFixed(1)}`);
    confPoints.push(`${pt.x.toFixed(1)},${pt.yConf.toFixed(1)}`);
    if (pt.isGap) {
      gapCoords.push({ x: pt.x, y: pt.yConf });
    }
  }

  const dyLine = document.createElementNS(SVG_NS, 'polyline');
  dyLine.setAttribute('points', dyPoints.join(' '));
  dyLine.setAttribute('class', 'sparkline-dy');
  svg.append(dyLine);

  const confLine = document.createElementNS(SVG_NS, 'polyline');
  confLine.setAttribute('points', confPoints.join(' '));
  confLine.setAttribute('class', 'sparkline-conf');
  svg.append(confLine);

  for (const pt of gapCoords) {
    const dot = document.createElementNS(SVG_NS, 'circle');
    dot.setAttribute('cx', pt.x.toFixed(1));
    dot.setAttribute('cy', pt.y.toFixed(1));
    dot.setAttribute('r', '4');
    dot.setAttribute('class', 'sparkline-gap-dot');
    svg.append(dot);
  }

  return svg;
}

function formatChromeStop(stop: ChromeStopReason | null): string {
  if (stop === null) {
    return '—';
  }
  const staticPct = Math.round(Math.max(0, Math.min(1, stop.staticPixelFraction)) * 100);
  return `y=${stop.y} (${staticPct}%)`;
}

function formatTrimSummary(
  startSec: number,
  endSec: number,
  startReason: TrimReason,
  endReason: TrimReason,
): string {
  const windowText = `${startSec.toFixed(2)}s–${endSec.toFixed(2)}s`;
  if (startReason === 'none' && endReason === 'none') {
    return `${windowText} (none)`;
  }
  return `${windowText} (${startReason}/${endReason})`;
}

export class DebugPanel {
  readonly element: HTMLElement;

  private readonly gridEl: HTMLElement;
  private readonly sparklineContainer: HTMLElement;
  private readonly downloadBtn: HTMLButtonElement;

  constructor(callbacks: DebugPanelCallbacks) {
    this.element = document.createElement('section');
    this.element.className = 'card debug-panel hidden';
    this.element.dataset.testid = 'debug-panel';

    const header = document.createElement('div');
    header.className = 'debug-panel-header';

    const title = document.createElement('h2');
    title.className = 'debug-panel-title';
    title.textContent = 'Diagnostics';

    this.downloadBtn = document.createElement('button');
    this.downloadBtn.type = 'button';
    this.downloadBtn.className = 'btn btn-sm';
    this.downloadBtn.dataset.testid = 'debug-json-btn';
    this.downloadBtn.textContent = 'Download Debug JSON';
    this.downloadBtn.addEventListener('click', () => {
      callbacks.onDownloadDebugJson();
    });

    header.append(title, this.downloadBtn);

    this.gridEl = document.createElement('div');
    this.gridEl.className = 'telemetry-grid';

    const sparkWrap = document.createElement('div');
    sparkWrap.className = 'sparkline-wrap';

    this.sparklineContainer = document.createElement('div');

    const legend = document.createElement('div');
    legend.className = 'sparkline-legend';
    const legDy = document.createElement('span');
    legDy.textContent = '— Δy (scroll step)';
    const legConf = document.createElement('span');
    legConf.textContent = '-- Match confidence';
    const legGap = document.createElement('span');
    legGap.textContent = '● Low-confidence gap';
    legend.append(legDy, legConf, legGap);

    sparkWrap.append(this.sparklineContainer, legend);

    this.element.append(header, this.gridEl, sparkWrap);
  }

  setVisible(visible: boolean): void {
    this.element.classList.toggle('hidden', !visible);
  }

  update(snapshot: DebugTelemetrySnapshot | null): void {
    this.gridEl.textContent = '';
    this.sparklineContainer.textContent = '';

    if (!snapshot) {
      this.downloadBtn.disabled = true;
      return;
    }

    this.downloadBtn.disabled = false;
    const decodeFps =
      snapshot.stitchMs > 0
        ? ((snapshot.stats.framesProcessed * 1000) / snapshot.stitchMs).toFixed(1)
        : '—';
    const seamSummary = summarizeSeamMetrics(snapshot.seams);
    const bd = snapshot.stitchBreakdown;
    const bg = snapshot.staticBackground;
    const bgLabel = `${bg.detected ? 'Yes' : 'No'} · ${Math.round(bg.coverageFraction * 100)}% · σ=${bg.bgSpatialStd.toFixed(1)} · fg ${Math.round(bg.foregroundFraction * 100)}% (${snapshot.backgroundMode})`;
    const seamJumpText =
      seamSummary.maxJumpRatio !== null ? `${seamSummary.maxJumpRatio.toFixed(2)}×` : '—';
    const confSummaryText =
      seamSummary.minConfidence !== null && seamSummary.maxRunnerUpConfidence !== null
        ? `min ${(seamSummary.minConfidence * 100).toFixed(0)}% · 2nd ${(seamSummary.maxRunnerUpConfidence * 100).toFixed(0)}%`
        : `${(snapshot.stats.meanConfidence * 100).toFixed(1)}%`;

    const metrics: Array<[string, string]> = [
      ['Probe', formatMs(snapshot.probeMs)],
      ['Stitch', formatMs(snapshot.stitchMs)],
      ['Encode', formatMs(snapshot.encodeMs)],
      ['Decode / Read', `${formatMs(bd.decodeDrawMs)} / ${formatMs(bd.getImageDataMs)}`],
      ['WASM / OPFS', `${formatMs(bd.wasmMatchMs)} / ${formatMs(bd.opfsWriteMs)}`],
      ['Decode FPS', `${decodeFps} fps`],
      [
        'Auto-Trim',
        formatTrimSummary(
          snapshot.autoTrimStartSec,
          snapshot.autoTrimEndSec,
          snapshot.trimStartReason,
          snapshot.trimEndReason,
        ),
      ],
      [
        'Chrome Stops',
        `T ${formatChromeStop(snapshot.chromeTopStopReason)} · B ${formatChromeStop(snapshot.chromeBottomStopReason)}`,
      ],
      ['Static BG', bgLabel],
      ['Frames', `${snapshot.stats.framesProcessed} (${snapshot.stats.framesSkipped} skipped)`],
      ['Seams / Gaps', `${seamSummary.seamCount} (${snapshot.stats.gapCount} gaps)`],
      ['Max Seam Jump', seamJumpText],
      ['Conf / Runner-Up', confSummaryText],
      ['Mean Conf', `${(snapshot.stats.meanConfidence * 100).toFixed(1)}%`],
      ['Upward Fixes', String(snapshot.stats.upwardCorrections)],
      ['OPFS Strip', formatBytes(snapshot.opfsStripBytes)],
      ['OPFS Output', formatBytes(snapshot.opfsOutputBytes)],
      ['WASM Heap', formatBytes(snapshot.wasmMemoryBytes)],
    ];

    for (const [label, value] of metrics) {
      const item = document.createElement('div');
      item.className = 'telemetry-item';

      const keyEl = document.createElement('span');
      keyEl.className = 'telemetry-key';
      keyEl.textContent = label;

      const valEl = document.createElement('span');
      valEl.className = 'telemetry-val';
      valEl.textContent = value;

      item.append(keyEl, valEl);
      this.gridEl.append(item);
    }

    this.sparklineContainer.append(
      buildSparklineSvg(snapshot.trace, snapshot.stats.framesProcessed),
    );
  }
}
