import type { FrameTraceSample, StitchStats } from '../protocol.ts';
import { formatBytes, formatMs } from './format.ts';

const SVG_NS = 'http://www.w3.org/2000/svg';

export interface DebugTelemetrySnapshot {
  readonly probeMs: number;
  readonly stitchMs: number;
  readonly encodeMs: number;
  readonly stats: StitchStats;
  readonly seamCount: number;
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
export function buildSparklineSvg(trace: readonly FrameTraceSample[]): SVGSVGElement {
  const width = 480;
  const height = 120;
  const padX = 8;
  const padY = 10;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;

  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'sparkline-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Per-frame scroll delta and match confidence trace');

  const midY = padY + plotH / 2;
  const axis = document.createElementNS(SVG_NS, 'line');
  axis.setAttribute('x1', String(padX));
  axis.setAttribute('y1', String(midY));
  axis.setAttribute('x2', String(width - padX));
  axis.setAttribute('y2', String(midY));
  axis.setAttribute('class', 'sparkline-axis');
  svg.append(axis);

  if (trace.length === 0) {
    return svg;
  }

  let maxAbsDy = 1;
  for (const sample of trace) {
    const absDy = Math.abs(sample.dy);
    if (absDy > maxAbsDy) {
      maxAbsDy = absDy;
    }
  }

  const denom = Math.max(1, trace.length - 1);
  const dyPoints: string[] = [];
  const confPoints: string[] = [];
  const gapCoords: Array<{ x: number; y: number }> = [];

  for (let i = 0; i < trace.length; i++) {
    const s = trace[i]!;
    const x = padX + (i / denom) * plotW;
    const dyNorm = s.dy / maxAbsDy; // [-1, 1]
    const yDy = midY - dyNorm * (plotH * 0.45);
    dyPoints.push(`${x.toFixed(1)},${yDy.toFixed(1)}`);

    const confClamped = Math.max(0, Math.min(1, s.confidence));
    const yConf = padY + (1 - confClamped) * plotH;
    confPoints.push(`${x.toFixed(1)},${yConf.toFixed(1)}`);

    if (s.action === 'LowConfidenceGap') {
      gapCoords.push({ x, y: yConf });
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

    const metrics: Array<[string, string]> = [
      ['Probe', formatMs(snapshot.probeMs)],
      ['Stitch', formatMs(snapshot.stitchMs)],
      ['Encode', formatMs(snapshot.encodeMs)],
      ['Decode FPS', `${decodeFps} fps`],
      ['Frames', `${snapshot.stats.framesProcessed} (${snapshot.stats.framesSkipped} skipped)`],
      ['Seams / Gaps', `${snapshot.seamCount} (${snapshot.stats.gapCount} gaps)`],
      ['Upward Fixes', String(snapshot.stats.upwardCorrections)],
      ['Mean Conf', `${(snapshot.stats.meanConfidence * 100).toFixed(1)}%`],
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

    this.sparklineContainer.append(buildSparklineSvg(snapshot.trace));
  }
}
