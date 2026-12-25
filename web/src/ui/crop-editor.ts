import {
  MIN_ACTIVE_BAND_PX,
  type BackgroundMode,
  type StaticBgSummary,
  type TrimReason,
} from '../protocol.ts';
import { formatDurationSec } from './format.ts';
import type { CropTrimValues } from './session.ts';

export type { CropTrimValues };

export const BACKGROUND_MODE_OPTIONS: ReadonlyArray<readonly [BackgroundMode, string]> = [
  ['crossfade', 'Crossfade (Auto)'],
  ['mirror', 'Mirror Wallpaper'],
  ['solid', 'Clean Solid'],
];

export interface CropEditorSource {
  readonly width: number;
  readonly height: number;
  readonly durationSec: number;
  readonly autoCropTop: number;
  readonly autoCropBottom: number;
  readonly autoTrimStartSec: number;
  readonly autoTrimEndSec: number;
  readonly trimStartReason: TrimReason;
  readonly trimEndReason: TrimReason;
  readonly staticBackground: StaticBgSummary;
  readonly movingPairs: number;
  readonly totalPairs: number;
  readonly previewRgba: Uint8Array;
  readonly previewWidth: number;
  readonly previewHeight: number;
}

export interface CropEditorCallbacks {
  readonly onRequestTrimPreview: (timestampSec: number) => void;
  readonly onBackgroundModeChange?: (mode: BackgroundMode) => void;
}

function formatAutoTrimNote(
  startSec: number,
  endSec: number,
  startReason: TrimReason,
  endReason: TrimReason,
): string | null {
  const trimmedStart = startReason !== 'none';
  const trimmedEnd = endReason !== 'none';
  if (!trimmedStart && !trimmedEnd) {
    return null;
  }
  const rangeText = `${startSec.toFixed(2)}s – ${endSec.toFixed(2)}s`;
  if (trimmedStart && trimmedEnd) {
    return `Auto-trimmed leading & trailing scene transitions (${rangeText})`;
  }
  if (trimmedStart) {
    return `Auto-trimmed leading scene transition (${rangeText})`;
  }
  return `Auto-trimmed trailing scene transition (${rangeText})`;
}

export function formatStaticBgBadge(summary: StaticBgSummary): string {
  const pct = Math.round(Math.max(0, Math.min(1, summary.coverageFraction)) * 100);
  return `Static background detected (${pct}%)`;
}

const TRIM_PREVIEW_DEBOUNCE_MS = 150;
const MIN_TRIM_GAP_SEC = 0.05;

export class CropEditor {
  readonly element: HTMLElement;

  private readonly callbacks: CropEditorCallbacks;
  private readonly metaEl: HTMLElement;
  private readonly badgesRowEl: HTMLElement;
  private readonly autoTrimNoteEl: HTMLElement;
  private readonly staticBgBadgeEl: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly shadeTop: HTMLElement;
  private readonly shadeBottom: HTMLElement;
  private readonly lineTop: HTMLElement;
  private readonly lineBottom: HTMLElement;
  private readonly autoLineTop: HTMLElement;
  private readonly autoLineBottom: HTMLElement;

  private readonly cropTopInput: HTMLInputElement;
  private readonly cropBottomInput: HTMLInputElement;
  private readonly trimStartInput: HTMLInputElement;
  private readonly trimEndInput: HTMLInputElement;
  private readonly bgModeSelect: HTMLSelectElement;
  private readonly cropTopVal: HTMLElement;
  private readonly cropBottomVal: HTMLElement;
  private readonly trimStartVal: HTMLElement;
  private readonly trimEndVal: HTMLElement;

  private source: CropEditorSource | null = null;
  private cropTop = 0;
  private cropBottom = MIN_ACTIVE_BAND_PX;
  private trimStartSec = 0;
  private trimEndSec = 1;
  private debugEnabled = false;
  private debounceTimer: ReturnType<typeof setTimeout> | null = null;

  constructor(callbacks: CropEditorCallbacks) {
    this.callbacks = callbacks;

    this.element = document.createElement('div');
    this.element.className = 'crop-editor';

    const header = document.createElement('div');
    header.className = 'editor-header';

    this.metaEl = document.createElement('div');
    this.metaEl.className = 'editor-meta';

    const headerActions = document.createElement('div');
    headerActions.className = 'editor-actions';

    const resetBtn = document.createElement('button');
    resetBtn.type = 'button';
    resetBtn.className = 'btn btn-sm';
    resetBtn.dataset.testid = 'reset-auto-btn';
    resetBtn.textContent = 'Reset Auto';
    resetBtn.addEventListener('click', () => {
      this.resetToAuto();
    });

    const resetFullBtn = document.createElement('button');
    resetFullBtn.type = 'button';
    resetFullBtn.className = 'btn btn-sm';
    resetFullBtn.dataset.testid = 'reset-full-video-btn';
    resetFullBtn.textContent = 'Reset Full Video';
    resetFullBtn.addEventListener('click', () => {
      this.resetToFullVideo();
    });

    headerActions.append(resetBtn, resetFullBtn);
    header.append(this.metaEl, headerActions);

    this.badgesRowEl = document.createElement('div');
    this.badgesRowEl.className = 'editor-badges-row hidden';

    this.autoTrimNoteEl = document.createElement('div');
    this.autoTrimNoteEl.className = 'editor-note hidden';
    this.autoTrimNoteEl.dataset.testid = 'auto-trim-note';

    this.staticBgBadgeEl = document.createElement('span');
    this.staticBgBadgeEl.className = 'status-pill status-pill-accent hidden';
    this.staticBgBadgeEl.dataset.testid = 'static-bg-badge';

    this.badgesRowEl.append(this.autoTrimNoteEl, this.staticBgBadgeEl);

    const stageWrap = document.createElement('div');
    stageWrap.className = 'crop-stage-wrap';

    const stage = document.createElement('div');
    stage.className = 'crop-stage';

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'crop-preview-canvas';

    this.shadeTop = document.createElement('div');
    this.shadeTop.className = 'crop-shade crop-shade-top';

    this.shadeBottom = document.createElement('div');
    this.shadeBottom.className = 'crop-shade crop-shade-bottom';

    this.lineTop = document.createElement('div');
    this.lineTop.className = 'crop-line';

    this.lineBottom = document.createElement('div');
    this.lineBottom.className = 'crop-line';

    this.autoLineTop = document.createElement('div');
    this.autoLineTop.className = 'crop-line-auto hidden';

    this.autoLineBottom = document.createElement('div');
    this.autoLineBottom.className = 'crop-line-auto hidden';

    stage.append(
      this.canvas,
      this.shadeTop,
      this.shadeBottom,
      this.lineTop,
      this.lineBottom,
      this.autoLineTop,
      this.autoLineBottom,
    );
    stageWrap.append(stage);

    const controlsGrid = document.createElement('div');
    controlsGrid.className = 'controls-grid';

    const topCtrl = this.createRangeControl('Top Crop', 'crop-top-input', '1');
    this.cropTopInput = topCtrl.input;
    this.cropTopVal = topCtrl.valueEl;

    const bottomCtrl = this.createRangeControl('Bottom Crop', 'crop-bottom-input', '1');
    this.cropBottomInput = bottomCtrl.input;
    this.cropBottomVal = bottomCtrl.valueEl;

    const startCtrl = this.createRangeControl('Trim Start', 'trim-start-input', 'any');
    this.trimStartInput = startCtrl.input;
    this.trimStartVal = startCtrl.valueEl;

    const endCtrl = this.createRangeControl('Trim End', 'trim-end-input', 'any');
    this.trimEndInput = endCtrl.input;
    this.trimEndVal = endCtrl.valueEl;

    this.cropTopInput.addEventListener('input', () => {
      if (!this.source) return;
      const maxTop = Math.max(0, this.cropBottom - MIN_ACTIVE_BAND_PX);
      this.cropTop = Math.max(0, Math.min(Math.round(Number(this.cropTopInput.value)), maxTop));
      this.cropTopInput.value = String(this.cropTop);
      this.syncOverlayAndLabels();
    });

    this.cropBottomInput.addEventListener('input', () => {
      if (!this.source) return;
      const minBottom = Math.min(this.source.height, this.cropTop + MIN_ACTIVE_BAND_PX);
      this.cropBottom = Math.max(
        minBottom,
        Math.min(Math.round(Number(this.cropBottomInput.value)), this.source.height),
      );
      this.cropBottomInput.value = String(this.cropBottom);
      this.syncOverlayAndLabels();
    });

    this.trimStartInput.addEventListener('input', () => {
      if (!this.source) return;
      const maxStart = Math.max(0, this.trimEndSec - MIN_TRIM_GAP_SEC);
      this.trimStartSec = Math.max(0, Math.min(Number(this.trimStartInput.value), maxStart));
      this.trimStartInput.value = String(this.trimStartSec);
      this.syncOverlayAndLabels();
      this.scheduleTrimPreview(this.trimStartSec);
    });

    this.trimEndInput.addEventListener('input', () => {
      if (!this.source) return;
      const minEnd = Math.min(this.source.durationSec, this.trimStartSec + MIN_TRIM_GAP_SEC);
      this.trimEndSec = Math.max(
        minEnd,
        Math.min(Number(this.trimEndInput.value), this.source.durationSec),
      );
      this.trimEndInput.value = String(this.trimEndSec);
      this.syncOverlayAndLabels();
      this.scheduleTrimPreview(this.trimEndSec);
    });

    const bgField = document.createElement('label');
    bgField.className = 'control-field';
    const bgLabel = document.createElement('span');
    bgLabel.className = 'control-label';
    bgLabel.textContent = 'Background';

    this.bgModeSelect = document.createElement('select');
    this.bgModeSelect.className = 'select-input';
    this.bgModeSelect.dataset.testid = 'review-bg-mode';
    for (const [val, text] of BACKGROUND_MODE_OPTIONS) {
      const opt = document.createElement('option');
      opt.value = val;
      opt.textContent = text;
      this.bgModeSelect.append(opt);
    }
    this.bgModeSelect.addEventListener('change', () => {
      this.callbacks.onBackgroundModeChange?.(this.bgModeSelect.value as BackgroundMode);
    });
    bgField.append(bgLabel, this.bgModeSelect);

    controlsGrid.append(topCtrl.field, bottomCtrl.field, startCtrl.field, endCtrl.field, bgField);
    this.element.append(header, this.badgesRowEl, stageWrap, controlsGrid);
  }

  setSource(source: CropEditorSource, initialValues?: CropTrimValues): void {
    this.clearDebounce();
    this.source = source;

    this.cropTop = initialValues ? initialValues.cropTop : source.autoCropTop;
    this.cropBottom = initialValues ? initialValues.cropBottom : source.autoCropBottom;
    this.trimStartSec = initialValues ? initialValues.trimStartSec : source.autoTrimStartSec;
    this.trimEndSec = initialValues ? initialValues.trimEndSec : source.autoTrimEndSec;

    this.cropTopInput.min = '0';
    this.cropTopInput.max = String(Math.max(0, source.height - MIN_ACTIVE_BAND_PX));
    this.cropTopInput.value = String(this.cropTop);

    this.cropBottomInput.min = String(Math.min(source.height, MIN_ACTIVE_BAND_PX));
    this.cropBottomInput.max = String(source.height);
    this.cropBottomInput.value = String(this.cropBottom);

    this.trimStartInput.min = '0';
    this.trimStartInput.max = String(source.durationSec);
    this.trimStartInput.value = String(this.trimStartSec);

    this.trimEndInput.min = '0';
    this.trimEndInput.max = String(source.durationSec);
    this.trimEndInput.value = String(this.trimEndSec);

    this.metaEl.textContent = `${source.width}×${source.height} · ${formatDurationSec(source.durationSec)} · Auto-crop [${source.autoCropTop}..${source.autoCropBottom}]`;

    const autoTrimNote = formatAutoTrimNote(
      source.autoTrimStartSec,
      source.autoTrimEndSec,
      source.trimStartReason,
      source.trimEndReason,
    );
    if (autoTrimNote !== null) {
      this.autoTrimNoteEl.textContent = autoTrimNote;
      this.autoTrimNoteEl.classList.remove('hidden');
    } else {
      this.autoTrimNoteEl.textContent = '';
      this.autoTrimNoteEl.classList.add('hidden');
    }

    if (source.staticBackground.detected) {
      this.staticBgBadgeEl.textContent = formatStaticBgBadge(source.staticBackground);
      this.staticBgBadgeEl.classList.remove('hidden');
    } else {
      this.staticBgBadgeEl.textContent = '';
      this.staticBgBadgeEl.classList.add('hidden');
    }

    this.badgesRowEl.classList.toggle(
      'hidden',
      autoTrimNote === null && !source.staticBackground.detected,
    );

    this.paintPreviewFrame(source.previewRgba, source.previewWidth, source.previewHeight);
    this.syncOverlayAndLabels();
  }

  setBackgroundMode(mode: BackgroundMode): void {
    this.bgModeSelect.value = mode;
  }

  paintPreviewFrame(rgba: Uint8Array, width: number, height: number): void {
    if (width <= 0 || height <= 0 || rgba.byteLength < width * height * 4) {
      return;
    }
    this.canvas.width = width;
    this.canvas.height = height;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return;
    const clamped = new Uint8ClampedArray(width * height * 4);
    clamped.set(rgba.subarray(0, clamped.length));
    ctx.putImageData(new ImageData(clamped, width, height), 0, 0);
  }

  setDebugEnabled(enabled: boolean): void {
    this.debugEnabled = enabled;
    this.syncOverlayAndLabels();
  }

  getValues(): CropTrimValues {
    return {
      cropTop: this.cropTop,
      cropBottom: this.cropBottom,
      trimStartSec: this.trimStartSec,
      trimEndSec: this.trimEndSec,
    };
  }

  resetToAuto(): void {
    if (!this.source) return;
    const trimChanged =
      Math.abs(this.trimStartSec - this.source.autoTrimStartSec) > 1e-6 ||
      Math.abs(this.trimEndSec - this.source.autoTrimEndSec) > 1e-6;

    this.cropTop = this.source.autoCropTop;
    this.cropBottom = this.source.autoCropBottom;
    this.trimStartSec = this.source.autoTrimStartSec;
    this.trimEndSec = this.source.autoTrimEndSec;

    this.cropTopInput.value = String(this.cropTop);
    this.cropBottomInput.value = String(this.cropBottom);
    this.trimStartInput.value = String(this.trimStartSec);
    this.trimEndInput.value = String(this.trimEndSec);

    this.syncOverlayAndLabels();
    if (trimChanged) {
      this.scheduleTrimPreview(this.trimStartSec);
    }
  }

  resetToFullVideo(): void {
    if (!this.source) return;
    const trimChanged =
      Math.abs(this.trimStartSec - 0) > 1e-6 ||
      Math.abs(this.trimEndSec - this.source.durationSec) > 1e-6;

    this.cropTop = this.source.autoCropTop;
    this.cropBottom = this.source.autoCropBottom;
    this.trimStartSec = 0;
    this.trimEndSec = this.source.durationSec;

    this.cropTopInput.value = String(this.cropTop);
    this.cropBottomInput.value = String(this.cropBottom);
    this.trimStartInput.value = String(this.trimStartSec);
    this.trimEndInput.value = String(this.trimEndSec);

    this.syncOverlayAndLabels();
    if (trimChanged) {
      this.scheduleTrimPreview(0);
    }
  }

  clear(): void {
    this.clearDebounce();
    this.source = null;
    this.badgesRowEl.classList.add('hidden');
    this.autoTrimNoteEl.textContent = '';
    this.autoTrimNoteEl.classList.add('hidden');
    this.staticBgBadgeEl.textContent = '';
    this.staticBgBadgeEl.classList.add('hidden');
    this.canvas.width = 0;
    this.canvas.height = 0;
  }

  private createRangeControl(
    labelText: string,
    testId: string,
    step: string,
  ): {
    readonly field: HTMLElement;
    readonly input: HTMLInputElement;
    readonly valueEl: HTMLElement;
  } {
    const field = document.createElement('label');
    field.className = 'control-field';

    const labelRow = document.createElement('span');
    labelRow.className = 'control-label';

    const title = document.createElement('span');
    title.textContent = labelText;

    const valueEl = document.createElement('span');
    valueEl.className = 'control-value';

    labelRow.append(title, valueEl);

    const input = document.createElement('input');
    input.type = 'range';
    input.step = step;
    input.dataset.testid = testId;

    field.append(labelRow, input);
    return { field, input, valueEl };
  }

  private syncOverlayAndLabels(): void {
    if (!this.source || this.source.height <= 0) return;

    const h = this.source.height;
    const topPct = (this.cropTop / h) * 100;
    const bottomPct = (this.cropBottom / h) * 100;
    const bottomShadePct = Math.max(0, 100 - bottomPct);

    this.shadeTop.style.height = `${topPct.toFixed(3)}%`;
    this.shadeBottom.style.height = `${bottomShadePct.toFixed(3)}%`;
    this.lineTop.style.top = `${topPct.toFixed(3)}%`;
    this.lineBottom.style.top = `${bottomPct.toFixed(3)}%`;

    const showAuto = this.debugEnabled;
    this.autoLineTop.classList.toggle('hidden', !showAuto);
    this.autoLineBottom.classList.toggle('hidden', !showAuto);
    if (showAuto) {
      this.autoLineTop.style.top = `${((this.source.autoCropTop / h) * 100).toFixed(3)}%`;
      this.autoLineBottom.style.top = `${((this.source.autoCropBottom / h) * 100).toFixed(3)}%`;
    }

    this.cropTopVal.textContent = `${this.cropTop} px`;
    this.cropBottomVal.textContent = `${this.cropBottom} px (band ${this.cropBottom - this.cropTop} px)`;
    this.trimStartVal.textContent = formatDurationSec(this.trimStartSec);
    this.trimEndVal.textContent = formatDurationSec(this.trimEndSec);
  }

  private scheduleTrimPreview(timestampSec: number): void {
    this.clearDebounce();
    this.debounceTimer = setTimeout(() => {
      this.debounceTimer = null;
      this.callbacks.onRequestTrimPreview(timestampSec);
    }, TRIM_PREVIEW_DEBOUNCE_MS);
  }

  private clearDebounce(): void {
    if (this.debounceTimer !== null) {
      clearTimeout(this.debounceTimer);
      this.debounceTimer = null;
    }
  }
}
