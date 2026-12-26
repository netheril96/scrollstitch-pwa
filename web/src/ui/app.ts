import {
  buildDiagnosticBundle,
  getBrowserLocalStorage,
  persistDebugEnabled,
  resolveDebugEnabled,
  serializeDiagnosticBundle,
} from '../debug.ts';
import type { BackgroundMode, ScalePreset } from '../protocol.ts';
import {
  BACKGROUND_MODE_OPTIONS,
  CropEditor,
  formatStaticBgBadge,
} from './crop-editor.ts';
import { DebugPanel } from './debug-panel.ts';
import { formatErrorMessage } from './format.ts';
import {
  UiSessionController,
  type StitchWorkerLike,
  type UiSessionSnapshot,
} from './session.ts';
import {
  downloadTextFile,
  shareOrDownloadFile,
  triggerFileDownload,
} from './share.ts';
import { TiledPreview } from './tiled-preview.ts';

export type { StitchWorkerLike };

const APP_VERSION = '0.1.0';
const JPEG_QUALITY_REENCODE_DEBOUNCE_MS = 140;

export interface ScrollStitchAppOptions {
  readonly root: HTMLElement;
  readonly createWorker: () => StitchWorkerLike;
}

export class ScrollStitchApp {
  private readonly root: HTMLElement;
  private readonly session: UiSessionController;

  private debugEnabled: boolean;
  private jpegDebounceTimer: ReturnType<typeof setTimeout> | null = null;

  // DOM elements
  private readonly debugToggle: HTMLInputElement;
  private readonly errorBanner: HTMLElement;
  private readonly errorMessageEl: HTMLElement;

  private readonly pickerSection: HTMLElement;
  private readonly fileInput: HTMLInputElement;

  private readonly reviewSection: HTMLElement;
  private readonly cropEditor: CropEditor;
  private readonly stitchBtn: HTMLButtonElement;

  private readonly busySection: HTMLElement;
  private readonly progressStageEl: HTMLElement;
  private readonly progressDetailEl: HTMLElement;
  private readonly progressFillEl: HTMLElement;
  private readonly cancelBtn: HTMLButtonElement;

  private readonly resultSection: HTMLElement;
  private readonly formatPngBtn: HTMLButtonElement;
  private readonly formatJpegBtn: HTMLButtonElement;
  private readonly jpegQualityField: HTMLElement;
  private readonly jpegQualityInput: HTMLInputElement;
  private readonly jpegQualityVal: HTMLElement;
  private readonly scaleSelect: HTMLSelectElement;
  private readonly resultBgModeSelect: HTMLSelectElement;
  private readonly resultStaticBgBadge: HTMLElement;
  private readonly outputMetaEl: HTMLElement;
  private readonly shareBtn: HTMLButtonElement;
  private readonly downloadBtn: HTMLButtonElement;
  private readonly tiledPreview: TiledPreview;
  private readonly debugPanel: DebugPanel;

  private readonly onPageHide: (event: PageTransitionEvent) => void;

  constructor(options: ScrollStitchAppOptions) {
    this.root = options.root;

    const storage = getBrowserLocalStorage();
    const search = typeof window !== 'undefined' ? window.location.search : '';
    this.debugEnabled = resolveDebugEnabled(search, storage);

    this.root.textContent = '';
    this.root.className = 'app-shell';

    // Header
    const header = document.createElement('header');
    header.className = 'app-header';

    const brandGroup = document.createElement('div');
    brandGroup.className = 'brand-group';

    const title = document.createElement('h1');
    title.className = 'brand-title';
    title.textContent = 'ScrollStitch';

    const badge = document.createElement('span');
    badge.className = 'local-badge';
    badge.textContent = '100% local';

    brandGroup.append(title, badge);

    const debugLabel = document.createElement('label');
    debugLabel.className = 'debug-switch';

    this.debugToggle = document.createElement('input');
    this.debugToggle.type = 'checkbox';
    this.debugToggle.checked = this.debugEnabled;
    this.debugToggle.dataset.testid = 'debug-toggle';
    this.debugToggle.addEventListener('change', () => {
      this.setDebugEnabled(this.debugToggle.checked, true);
    });

    const debugText = document.createElement('span');
    debugText.textContent = 'Debug';

    debugLabel.append(this.debugToggle, debugText);
    header.append(brandGroup, debugLabel);

    // Main content container
    const main = document.createElement('main');
    main.className = 'app-main';

    // Actionable error banner
    this.errorBanner = document.createElement('div');
    this.errorBanner.className = 'banner banner-error hidden';
    this.errorBanner.setAttribute('role', 'alert');
    this.errorBanner.dataset.testid = 'error-banner';

    const errHeader = document.createElement('div');
    errHeader.className = 'banner-header';
    const errTitle = document.createElement('span');
    errTitle.textContent = 'Could not complete action';
    const errDismiss = document.createElement('button');
    errDismiss.type = 'button';
    errDismiss.className = 'btn btn-sm';
    errDismiss.textContent = 'Dismiss';
    errDismiss.addEventListener('click', () => this.session.clearError());
    errHeader.append(errTitle, errDismiss);

    this.errorMessageEl = document.createElement('div');
    this.errorBanner.append(errHeader, this.errorMessageEl);

    // 1. Picker section
    this.pickerSection = document.createElement('section');
    this.pickerSection.className = 'card picker-card';

    const pickerTitle = document.createElement('h2');
    pickerTitle.className = 'picker-title';
    pickerTitle.textContent = 'Stitch a Scrolling Screen Recording';

    const pickerSub = document.createElement('p');
    pickerSub.className = 'picker-subtitle';
    pickerSub.textContent =
      'Select an iOS .mov or .mp4 screen recording. Everything runs on your device—nothing is uploaded.';

    const pickerBtnLabel = document.createElement('label');
    pickerBtnLabel.className = 'file-picker-label';
    pickerBtnLabel.textContent = 'Choose Screen Recording';

    this.fileInput = document.createElement('input');
    this.fileInput.type = 'file';
    this.fileInput.accept = 'video/*';
    this.fileInput.className = 'file-input-hidden';
    this.fileInput.dataset.testid = 'file-input';
    this.fileInput.addEventListener('change', () => {
      const file = this.fileInput.files?.[0];
      if (file) {
        this.clearJpegDebounce();
        this.session.startProbe(file);
      }
    });

    pickerBtnLabel.append(this.fileInput);

    const pickerHint = document.createElement('p');
    pickerHint.className = 'picker-hint';
    pickerHint.textContent = 'Supports vertical scrolling recordings in MP4 / QuickTime MOV.';

    this.pickerSection.append(pickerTitle, pickerSub, pickerBtnLabel, pickerHint);

    // 2. Review / Crop section
    this.reviewSection = document.createElement('section');
    this.reviewSection.className = 'card hidden';

    this.cropEditor = new CropEditor({
      onRequestTrimPreview: (timestampSec) => {
        this.session.requestTrimPreview(timestampSec);
      },
      onRequestTrimReprobe: (trimStartSec, trimEndSec) => {
        this.session.requestTrimReprobe(trimStartSec, trimEndSec);
      },
      onBackgroundModeChange: (mode) => {
        this.clearJpegDebounce();
        this.session.setBackgroundMode(mode);
      },
      onCollapsingBarsChange: (enabled, trimStartSec, trimEndSec) => {
        this.clearJpegDebounce();
        this.session.setCollapsingBars(enabled, trimStartSec, trimEndSec);
      },
    });
    this.cropEditor.setDebugEnabled(this.debugEnabled);

    const reviewActions = document.createElement('div');
    reviewActions.className = 'btn-row';

    this.stitchBtn = document.createElement('button');
    this.stitchBtn.type = 'button';
    this.stitchBtn.className = 'btn btn-primary';
    this.stitchBtn.dataset.testid = 'stitch-btn';
    this.stitchBtn.textContent = 'Stitch Now';
    this.stitchBtn.addEventListener('click', () => {
      this.clearJpegDebounce();
      this.cropEditor.clearPendingTimers();
      this.session.startStitch(this.cropEditor.getValues());
    });

    const pickAnotherBtn = document.createElement('button');
    pickAnotherBtn.type = 'button';
    pickAnotherBtn.className = 'btn';
    pickAnotherBtn.textContent = 'Pick Different Video';
    pickAnotherBtn.addEventListener('click', () => {
      this.resetToPicker();
    });

    reviewActions.append(this.stitchBtn, pickAnotherBtn);
    this.reviewSection.append(this.cropEditor.element, reviewActions);

    // 3. Busy / Progress section
    this.busySection = document.createElement('section');
    this.busySection.className = 'card progress-card hidden';

    const progHeader = document.createElement('div');
    progHeader.className = 'progress-header';

    this.progressStageEl = document.createElement('div');
    this.progressStageEl.className = 'progress-stage';
    this.progressStageEl.textContent = 'Preparing…';

    this.progressDetailEl = document.createElement('div');
    this.progressDetailEl.className = 'progress-detail';

    progHeader.append(this.progressStageEl, this.progressDetailEl);

    const progTrack = document.createElement('div');
    progTrack.className = 'progress-track';
    this.progressFillEl = document.createElement('div');
    this.progressFillEl.className = 'progress-fill';
    progTrack.append(this.progressFillEl);

    this.cancelBtn = document.createElement('button');
    this.cancelBtn.type = 'button';
    this.cancelBtn.className = 'btn btn-danger';
    this.cancelBtn.dataset.testid = 'cancel-btn';
    this.cancelBtn.textContent = 'Cancel';
    this.cancelBtn.addEventListener('click', () => {
      this.session.cancelActiveWork();
    });

    this.busySection.append(progHeader, progTrack, this.cancelBtn);

    // 4. Result section (Export bar + Virtualized Tiled Preview + Debug HUD)
    this.resultSection = document.createElement('div');
    this.resultSection.className = 'hidden';

    const exportCard = document.createElement('section');
    exportCard.className = 'card export-card';

    const exportControlsRow = document.createElement('div');
    exportControlsRow.className = 'export-controls-row';

    // Format segmented control
    const formatField = document.createElement('div');
    formatField.className = 'control-field';
    const formatLabel = document.createElement('span');
    formatLabel.className = 'control-label';
    formatLabel.textContent = 'Format';

    const segmented = document.createElement('div');
    segmented.className = 'segmented';

    this.formatPngBtn = document.createElement('button');
    this.formatPngBtn.type = 'button';
    this.formatPngBtn.className = 'segmented-btn is-active';
    this.formatPngBtn.dataset.testid = 'format-png';
    this.formatPngBtn.textContent = 'PNG';
    this.formatPngBtn.addEventListener('click', () => {
      this.clearJpegDebounce();
      this.session.setExportFormat('png');
    });

    this.formatJpegBtn = document.createElement('button');
    this.formatJpegBtn.type = 'button';
    this.formatJpegBtn.className = 'segmented-btn';
    this.formatJpegBtn.dataset.testid = 'format-jpeg';
    this.formatJpegBtn.textContent = 'JPEG';
    this.formatJpegBtn.addEventListener('click', () => {
      this.clearJpegDebounce();
      this.session.setExportFormat('jpeg');
    });

    segmented.append(this.formatPngBtn, this.formatJpegBtn);
    formatField.append(formatLabel, segmented);

    // Scale selector
    const scaleField = document.createElement('label');
    scaleField.className = 'control-field';
    const scaleLabel = document.createElement('span');
    scaleLabel.className = 'control-label';
    scaleLabel.textContent = 'Scale';

    this.scaleSelect = document.createElement('select');
    this.scaleSelect.className = 'select-input';
    this.scaleSelect.dataset.testid = 'scale-select';
    const scaleOptions: Array<[ScalePreset, string]> = [
      ['full', '1.0× (Full)'],
      ['threeQuarters', '0.75×'],
      ['half', '0.5×'],
      ['quarter', '0.25×'],
    ];
    for (const [val, text] of scaleOptions) {
      const opt = document.createElement('option');
      opt.value = val;
      opt.textContent = text;
      this.scaleSelect.append(opt);
    }
    this.scaleSelect.addEventListener('change', () => {
      this.clearJpegDebounce();
      this.session.setScalePreset(this.scaleSelect.value as ScalePreset);
    });
    scaleField.append(scaleLabel, this.scaleSelect);

    // Background mode selector (Result view — triggers Stage 1 re-stitch)
    const resultBgField = document.createElement('label');
    resultBgField.className = 'control-field';
    const resultBgLabel = document.createElement('span');
    resultBgLabel.className = 'control-label';
    resultBgLabel.textContent = 'Background';

    this.resultBgModeSelect = document.createElement('select');
    this.resultBgModeSelect.className = 'select-input';
    this.resultBgModeSelect.dataset.testid = 'result-bg-mode';
    for (const [val, text] of BACKGROUND_MODE_OPTIONS) {
      const opt = document.createElement('option');
      opt.value = val;
      opt.textContent = text;
      this.resultBgModeSelect.append(opt);
    }
    this.resultBgModeSelect.addEventListener('change', () => {
      this.clearJpegDebounce();
      this.session.setBackgroundMode(this.resultBgModeSelect.value as BackgroundMode);
    });
    resultBgField.append(resultBgLabel, this.resultBgModeSelect);

    // JPEG quality slider
    this.jpegQualityField = document.createElement('label');
    this.jpegQualityField.className = 'control-field hidden';
    const qualityLabelRow = document.createElement('span');
    qualityLabelRow.className = 'control-label';
    const qualityTitle = document.createElement('span');
    qualityTitle.textContent = 'JPEG Quality';
    this.jpegQualityVal = document.createElement('span');
    this.jpegQualityVal.className = 'control-value';
    qualityLabelRow.append(qualityTitle, this.jpegQualityVal);

    this.jpegQualityInput = document.createElement('input');
    this.jpegQualityInput.type = 'range';
    this.jpegQualityInput.min = '40';
    this.jpegQualityInput.max = '100';
    this.jpegQualityInput.step = '1';
    this.jpegQualityInput.dataset.testid = 'jpeg-quality';
    this.jpegQualityInput.addEventListener('input', () => {
      const quality = Math.max(1, Math.min(100, Math.round(Number(this.jpegQualityInput.value))));
      this.session.setJpegQuality(quality, false);
      this.scheduleJpegQualityReencode(quality);
    });
    this.jpegQualityField.append(qualityLabelRow, this.jpegQualityInput);

    exportControlsRow.append(formatField, scaleField, resultBgField, this.jpegQualityField);

    const metaRow = document.createElement('div');
    metaRow.className = 'output-meta-bar';

    this.outputMetaEl = document.createElement('span');
    this.outputMetaEl.dataset.testid = 'output-meta';
    this.outputMetaEl.textContent = 'Encoding…';

    this.resultStaticBgBadge = document.createElement('span');
    this.resultStaticBgBadge.className = 'status-pill status-pill-accent hidden';
    this.resultStaticBgBadge.dataset.testid = 'result-static-bg-badge';

    metaRow.append(this.outputMetaEl, this.resultStaticBgBadge);

    const primaryActions = document.createElement('div');
    primaryActions.className = 'btn-row';

    this.shareBtn = document.createElement('button');
    this.shareBtn.type = 'button';
    this.shareBtn.className = 'btn btn-primary';
    this.shareBtn.dataset.testid = 'share-btn';
    this.shareBtn.textContent = 'Save / Share';
    this.shareBtn.disabled = true;
    this.shareBtn.addEventListener('click', () => {
      // Synchronous call directly inside click handler to preserve iOS transient user activation.
      const file = this.session.getSnapshot().readyOutputFile;
      if (!file) return;
      void shareOrDownloadFile(file).catch((err: unknown) => {
        this.session.showError(
          formatErrorMessage('INTERNAL_ERROR', err instanceof Error ? err.message : String(err)),
        );
      });
    });

    this.downloadBtn = document.createElement('button');
    this.downloadBtn.type = 'button';
    this.downloadBtn.className = 'btn';
    this.downloadBtn.dataset.testid = 'download-btn';
    this.downloadBtn.textContent = 'Download';
    this.downloadBtn.disabled = true;
    this.downloadBtn.addEventListener('click', () => {
      const file = this.session.getSnapshot().readyOutputFile;
      if (!file) return;
      try {
        triggerFileDownload(file, file.name);
      } catch (err) {
        this.session.showError(
          formatErrorMessage('INTERNAL_ERROR', err instanceof Error ? err.message : String(err)),
        );
      }
    });

    primaryActions.append(this.shareBtn, this.downloadBtn);

    const secondaryActions = document.createElement('div');
    secondaryActions.className = 'btn-row';

    const adjustCropBtn = document.createElement('button');
    adjustCropBtn.type = 'button';
    adjustCropBtn.className = 'btn btn-sm';
    adjustCropBtn.dataset.testid = 'adjust-crop-btn';
    adjustCropBtn.textContent = 'Adjust Crop / Trim';
    adjustCropBtn.addEventListener('click', () => {
      this.clearJpegDebounce();
      this.session.reopenCropEditor();
    });

    const newVideoBtn = document.createElement('button');
    newVideoBtn.type = 'button';
    newVideoBtn.className = 'btn btn-sm';
    newVideoBtn.dataset.testid = 'new-video-btn';
    newVideoBtn.textContent = 'New Video';
    newVideoBtn.addEventListener('click', () => {
      this.resetToPicker();
    });

    secondaryActions.append(adjustCropBtn, newVideoBtn);

    exportCard.append(exportControlsRow, metaRow, primaryActions, secondaryActions);

    this.tiledPreview = new TiledPreview({
      onRequestTile: (tileIndex, startRow, rowCount, targetWidth) => {
        this.session.requestPreviewTile(tileIndex, startRow, rowCount, targetWidth);
      },
    });

    const previewWrapper = document.createElement('section');
    previewWrapper.className = 'card';
    previewWrapper.append(this.tiledPreview.element);

    this.debugPanel = new DebugPanel({
      onDownloadDebugJson: () => {
        this.downloadDebugBundle();
      },
    });

    this.resultSection.append(exportCard, previewWrapper, this.debugPanel.element);

    main.append(
      this.errorBanner,
      this.pickerSection,
      this.reviewSection,
      this.busySection,
      this.resultSection,
    );
    this.root.append(header, main);
    this.root.dataset.ready = 'true';

    this.session = new UiSessionController({
      createWorker: options.createWorker,
      callbacks: {
        onStateChange: (snapshot) => this.renderState(snapshot),
        onProbeReady: (probe, cropTrim) => {
          this.cropEditor.setSource(probe, cropTrim);
          this.cropEditor.setDebugEnabled(this.debugEnabled);
        },
        onTrimFramePreview: (frame) => {
          this.cropEditor.paintPreviewFrame(frame.rgba, frame.width, frame.height);
        },
        onTrimReprobeResult: (event) => {
          this.cropEditor.applyReprobeResult(event);
        },
        onMountPreview: (stitch) => {
          this.tiledPreview.mount(
            stitch.stitchedWidth,
            stitch.stitchedHeight,
            stitch.seams,
            this.debugEnabled,
          );
        },
        onClearPreview: () => {
          this.tiledPreview.clear();
        },
        onPreviewTile: (tile) => {
          this.tiledPreview.paintTile(tile.tileIndex, tile.width, tile.height, tile.rgba);
        },
      },
    });

    this.onPageHide = (event: PageTransitionEvent): void => {
      if (event.persisted) {
        return;
      }
      this.dispose();
    };
    if (typeof window !== 'undefined') {
      window.addEventListener('pagehide', this.onPageHide);
    }

    this.renderState(this.session.getSnapshot());
  }

  dispose(): void {
    this.clearJpegDebounce();
    this.cropEditor.clear();
    this.tiledPreview.clear();
    if (typeof window !== 'undefined') {
      window.removeEventListener('pagehide', this.onPageHide);
    }
    this.session.dispose();
  }

  private resetToPicker(): void {
    this.clearJpegDebounce();
    this.fileInput.value = '';
    this.cropEditor.clear();
    this.session.resetToPicker();
  }

  private scheduleJpegQualityReencode(quality: number): void {
    this.clearJpegDebounce();
    this.jpegDebounceTimer = setTimeout(() => {
      this.jpegDebounceTimer = null;
      this.session.setJpegQuality(quality, true);
    }, JPEG_QUALITY_REENCODE_DEBOUNCE_MS);
  }

  private clearJpegDebounce(): void {
    if (this.jpegDebounceTimer !== null) {
      clearTimeout(this.jpegDebounceTimer);
      this.jpegDebounceTimer = null;
    }
  }

  private setDebugEnabled(enabled: boolean, persist: boolean): void {
    this.debugEnabled = enabled;
    this.debugToggle.checked = enabled;
    if (persist) {
      persistDebugEnabled(enabled, getBrowserLocalStorage());
    }
    this.cropEditor.setDebugEnabled(enabled);
    this.tiledPreview.setDebugEnabled(enabled);
    const snap = this.session.getSnapshot();
    this.debugPanel.setVisible(enabled && snap.view === 'result');
  }

  private renderState(snap: UiSessionSnapshot): void {
    this.pickerSection.classList.toggle('hidden', snap.view !== 'picker');
    this.reviewSection.classList.toggle('hidden', snap.view !== 'review');
    this.busySection.classList.toggle('hidden', snap.view !== 'busy');
    this.resultSection.classList.toggle('hidden', snap.view !== 'result');

    if (snap.errorMessage !== null) {
      this.errorMessageEl.textContent = snap.errorMessage;
      this.errorBanner.classList.remove('hidden');
    } else {
      this.errorMessageEl.textContent = '';
      this.errorBanner.classList.add('hidden');
    }

    this.progressStageEl.textContent = snap.progress.stageLabel;
    this.progressDetailEl.textContent = snap.progress.detailText;
    this.progressFillEl.style.width = `${Math.max(0, Math.min(100, snap.progress.pct)).toFixed(1)}%`;

    this.formatPngBtn.classList.toggle('is-active', snap.exportFormat === 'png');
    this.formatJpegBtn.classList.toggle('is-active', snap.exportFormat === 'jpeg');
    this.jpegQualityField.classList.toggle('hidden', snap.exportFormat !== 'jpeg');
    this.jpegQualityInput.value = String(snap.jpegQuality);
    this.jpegQualityVal.textContent = `${snap.jpegQuality}%`;
    this.scaleSelect.value = snap.scalePreset;
    this.cropEditor.setBackgroundMode(snap.backgroundMode);
    this.cropEditor.setReprobing(snap.isReprobing);
    this.cropEditor.setCollapsingBars(snap.collapsingBars, snap.collapsingEnvelope);
    this.resultBgModeSelect.value = snap.backgroundMode;

    if (snap.staticBackground?.detected) {
      this.resultStaticBgBadge.textContent = formatStaticBgBadge(snap.staticBackground);
      this.resultStaticBgBadge.classList.remove('hidden');
    } else {
      this.resultStaticBgBadge.textContent = '';
      this.resultStaticBgBadge.classList.add('hidden');
    }

    this.outputMetaEl.textContent = snap.outputMetaText;
    this.shareBtn.disabled = !snap.canExport;
    this.downloadBtn.disabled = !snap.canExport;

    this.debugPanel.setVisible(this.debugEnabled && snap.view === 'result');
    if (snap.stitchResult && snap.probeResult) {
      this.debugPanel.update({
        probeMs: snap.stitchResult.probeMs,
        stitchMs: snap.stitchResult.stitchMs,
        encodeMs: snap.encodeResult?.encodeMs ?? 0,
        stitchBreakdown: snap.stitchResult.stitchBreakdown,
        autoTrimStartSec: snap.probeResult.autoTrimStartSec,
        autoTrimEndSec: snap.probeResult.autoTrimEndSec,
        trimStartReason: snap.probeResult.trimStartReason,
        trimEndReason: snap.probeResult.trimEndReason,
        chromeTopStopReason: snap.probeResult.chromeTopStopReason,
        chromeBottomStopReason: snap.probeResult.chromeBottomStopReason,
        staticBackground: snap.stitchResult.staticBackground,
        backgroundMode: snap.stitchResult.backgroundMode,
        stats: snap.stitchResult.stats,
        seams: snap.stitchResult.seams,
        opfsStripBytes: snap.stitchResult.opfsStripBytes,
        opfsOutputBytes: snap.encodeResult?.opfsOutputBytes ?? 0,
        wasmMemoryBytes:
          snap.encodeResult?.wasmMemoryBytes ?? snap.stitchResult.wasmMemoryBytes,
        trace: snap.stitchResult.trace,
      });
    } else {
      this.debugPanel.update(null);
    }
  }

  private downloadDebugBundle(): void {
    const snap = this.session.getSnapshot();
    if (!snap.probeResult || !snap.stitchResult || !snap.lastCropTrim) {
      return;
    }

    const bundle = buildDiagnosticBundle({
      appVersion: APP_VERSION,
      source: {
        width: snap.probeResult.width,
        height: snap.probeResult.height,
        durationSec: snap.probeResult.durationSec,
        autoCropTop: snap.probeResult.autoCropTop,
        autoCropBottom: snap.probeResult.autoCropBottom,
        movingPairs: snap.probeResult.movingPairs,
        totalPairs: snap.probeResult.totalPairs,
        ...(snap.selectedFilename ? { filename: snap.selectedFilename } : {}),
      },
      probe: {
        autoTrimStartSec: snap.probeResult.autoTrimStartSec,
        autoTrimEndSec: snap.probeResult.autoTrimEndSec,
        trimStartReason: snap.probeResult.trimStartReason,
        trimEndReason: snap.probeResult.trimEndReason,
        chromeTopStopReason: snap.probeResult.chromeTopStopReason,
        chromeBottomStopReason: snap.probeResult.chromeBottomStopReason,
        pairs: snap.probeResult.probePairs,
        collapsingEnvelope: snap.collapsingEnvelope,
      },
      staticBackground: {
        ...snap.stitchResult.staticBackground,
        mode: snap.stitchResult.backgroundMode,
      },
      includeFilename: false,
      settings: {
        cropTop: snap.lastCropTrim.cropTop,
        cropBottom: snap.lastCropTrim.cropBottom,
        trimStartSec: snap.lastCropTrim.trimStartSec,
        trimEndSec: snap.lastCropTrim.trimEndSec,
        exportFormat: snap.exportFormat,
        jpegQuality: snap.jpegQuality,
        scalePreset: snap.scalePreset,
        backgroundMode: snap.stitchResult.backgroundMode,
        collapsingBars: snap.collapsingBars,
      },
      output: {
        stitchedWidth: snap.stitchResult.stitchedWidth,
        stitchedHeight: snap.stitchResult.stitchedHeight,
        encodedWidth: snap.encodeResult?.width ?? snap.stitchResult.stitchedWidth,
        encodedHeight: snap.encodeResult?.height ?? snap.stitchResult.stitchedHeight,
        mimeType:
          snap.encodeResult?.mimeType ??
          (snap.exportFormat === 'png' ? 'image/png' : 'image/jpeg'),
        bytesWritten: snap.encodeResult?.bytesWritten ?? 0,
      },
      timingsMs: {
        probeMs: snap.stitchResult.probeMs,
        stitchMs: snap.stitchResult.stitchMs,
        encodeMs: snap.encodeResult?.encodeMs ?? 0,
        stitchBreakdown: snap.stitchResult.stitchBreakdown,
      },
      storage: {
        opfsStripBytes: snap.stitchResult.opfsStripBytes,
        opfsOutputBytes: snap.encodeResult?.opfsOutputBytes ?? 0,
        wasmMemoryBytes:
          snap.encodeResult?.wasmMemoryBytes ?? snap.stitchResult.wasmMemoryBytes,
      },
      stats: snap.stitchResult.stats,
      seams: snap.stitchResult.seams,
      trace: snap.stitchResult.trace,
    });

    const json = serializeDiagnosticBundle(bundle);
    downloadTextFile('scrollstitch-diagnostics.json', json, 'application/json');
  }
}
