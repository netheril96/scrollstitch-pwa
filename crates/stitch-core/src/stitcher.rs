use crate::background::{BackgroundCompositor, CompositeTarget, StaticBgBand};
use crate::matcher::{CONFIDENCE_THRESHOLD, DownscaledBand, match_bands, match_bands_local};
use crate::store::{ByteStore, MemStore, RgbStripStore};
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, CropBand, FrameDims, MIN_OVERLAP_PX, MatchOutcome,
    RoiHorizontalLayout, SeamKind, SeamRecord, StitchError, StitchStats, StripLimits,
};

/// Default target large commit stride (`45%` of `band_h`), reducing seam count dramatically
/// on continuous swipes while retaining generous overlap for interior seam selection.
pub const DEFAULT_TARGET_COMMIT_STRIDE_RATIO: f32 = 0.45;

/// Default minimum commit stride (`25%` of `band_h`) when scrolling pauses for `>= 2`
/// near-static frames, favoring sharp paused frames for output commits.
pub const DEFAULT_PAUSE_COMMIT_MIN_RATIO: f32 = 0.25;

/// Default maximum commit stride (`70%` of `band_h`), preserving `>= 30%` overlap with
/// `prev_committed_rgb` under normal continuous scrolling.
pub const DEFAULT_MAX_COMMIT_STRIDE_RATIO: f32 = 0.70;

/// Default tracking-anchor hop threshold (`25%` of `band_h`) allowing `track_anchor` to
/// follow scrolling smoothly without committing pixels on every hop.
pub const DEFAULT_TRACK_REANCHOR_RATIO: f32 = 0.25;

/// Local refinement radius (`±12` px) around the accumulated delta when committing against
/// `prev_committed_band`.
const COMMIT_REFINE_RADIUS_PX: u32 = 12;

/// Streaming chunk height in rows for background compositing and overlap feathering.
const COMPOSITE_CHUNK_ROWS: u32 = 64;

/// Maximum linear cross-fade height (rows) in `Crossfade` mode when a textured static
/// background is detected.
const MAX_FEATHER_STATIC_BG_CROSSFADE: u32 = 160;

/// Maximum linear cross-fade height (rows) in `Crossfade` mode without a static photo background.
const MAX_FEATHER_DEFAULT_CROSSFADE: u32 = 16;

/// Maximum linear cross-fade height (rows) in `Mirror` or `Solid` compositing modes.
const MAX_FEATHER_COMPOSITED: u32 = 12;

/// Number of consecutive near-static frames (`|step_dy| <= 1`) that trigger a pause commit
/// once `delta >= pause_min_stride_px`.
const PAUSE_COMMIT_STATIC_FRAMES: u32 = 2;

/// Number of adjacent interior rows on each side of a seam sampled for `seam_jump_ratio`.
const SEAM_NEIGHBOR_PAIRS: u32 = 8;

/// Minimum ROI outer margin (`>= 6` px, i.e. `width >= 120`) required to enable right-edge
/// scrollbar scrubbing strictly inside the 5% outer margin excluded from matching.
const SCROLLBAR_MIN_MARGIN_PX: usize = 6;

/// Minimum and maximum right-edge strip widths (`2.5%` of frame width, clamped to `[6..=36]` px
/// and further bounded by `roi_layout.margin()`).
const SCROLLBAR_STRIP_MIN_PX: usize = 6;
const SCROLLBAR_STRIP_MAX_PX: usize = 36;

/// Width (in pixels) of the immediate left context band `[strip_x0 - 4 .. strip_x0)` checked for
/// inter-frame alignment before classifying right-edge differences as scrollbar candidates.
const SCROLLBAR_REF_LEFT_CONTEXT_PX: usize = 4;

/// Maximum per-channel mean RGB difference across `[ref_x0 .. strip_x0)` for a row to qualify as
/// aligned context.
const SCROLLBAR_REF_MAX_DIFF: f32 = 14.0;

/// Minimum per-channel max RGB difference (`max(|ΔR|, |ΔG|, |ΔB|)`) inside `[strip_x0 .. width)`
/// to count a pixel as differing between `prev` and `curr`.
const SCROLLBAR_DIFF_THRESHOLD: u8 = 16;

/// Minimum per-channel max RGB difference for horizontal 1-px and vertical 1–2 row tip
/// anti-aliasing halo cleanup around validated scrollbar runs.
const SCROLLBAR_HALO_DIFF_THRESHOLD: u8 = 6;

/// Per-differing-pixel L1 RGB margin below which a candidate row is classified as `Ambiguous`
/// (breaking polarity-consistent vertical runs across partial self-overlap).
const SCROLLBAR_ROW_AMBIGUITY_MARGIN: u64 = 6;

/// Minimum vertical height (in consecutive rows) of a polarity-consistent scrollbar capsule run.
const MIN_SCROLLBAR_RUN_ROWS: usize = 8;

/// Run-wide per-differing-pixel L1 RGB margin required before scrubbing a validated capsule run.
const SCROLLBAR_DECISION_MARGIN: u64 = 12;

/// Maximum number of vertical anti-alias tip rows scrubbed immediately above and below a run.
const SCROLLBAR_TIP_HALO_ROWS: usize = 2;

/// Tuning and resource-ceiling parameters for [`ScrollStitcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StitcherConfig {
    pub target_commit_stride_ratio: f32,
    pub pause_commit_min_ratio: f32,
    pub max_commit_stride_ratio: f32,
    pub track_reanchor_ratio: f32,
    pub limits: StripLimits,
}

impl Default for StitcherConfig {
    fn default() -> Self {
        Self {
            target_commit_stride_ratio: DEFAULT_TARGET_COMMIT_STRIDE_RATIO,
            pause_commit_min_ratio: DEFAULT_PAUSE_COMMIT_MIN_RATIO,
            max_commit_stride_ratio: DEFAULT_MAX_COMMIT_STRIDE_RATIO,
            track_reanchor_ratio: DEFAULT_TRACK_REANCHOR_RATIO,
            limits: StripLimits::default(),
        }
    }
}

/// Compile-time typed background compositing source for [`ScrollStitcher`].
///
/// Makes invalid combinations (such as `Mirror`/`Solid` without a finalized background median
/// store, or `Crossfade` holding unused compositor state) unrepresentable at compile time.
#[derive(Debug)]
pub enum StitchBackground<B: ByteStore> {
    Crossfade,
    Mirror {
        bg_store: RgbStripStore<B>,
        compositor: BackgroundCompositor,
    },
    Solid {
        bg_store: RgbStripStore<B>,
        compositor: BackgroundCompositor,
        solid_rgb: [u8; 3],
    },
}

/// Per-frame decision emitted into the diagnostic trace for the debug HUD sparkline and JSON bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameAction {
    Initial,
    SkippedStatic,
    SkippedSubThreshold,
    SkippedReverse,
    ReanchoredUpward,
    Committed,
    LowConfidenceGap,
}

/// Numeric per-frame telemetry record emitted during Stage 1 stitching.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameTraceSample {
    pub frame_index: u32,
    pub timestamp_us: u64,
    pub dy: i32,
    pub virtual_y: i64,
    pub committed_max_y: i64,
    pub confidence: f32,
    pub action: FrameAction,
    pub repeat_count: u32,
}

/// Completed Stage 1 stitching result and diagnostic telemetry.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchResult {
    pub stitched_width: u32,
    pub stitched_height: u32,
    pub seams: Vec<SeamRecord>,
    pub trace: Vec<FrameTraceSample>,
    pub stats: StitchStats,
}

#[derive(Debug, Clone, Copy)]
struct CommitMeta {
    virtual_y: i64,
    frame_index: u32,
    timestamp_us: u64,
    confidence: f32,
    runner_up_confidence: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CommitOutcome {
    dy: i32,
    kind: SeamKind,
    committed: bool,
}

#[derive(Debug)]
struct FeatherStats {
    max_excess_mad: f32,
    last_emitted_row: Option<Vec<u8>>,
    last_src_p_row: Option<Vec<u8>>,
    last_src_c_row: Option<Vec<u8>>,
}

#[derive(Debug)]
struct PendingPeak {
    rgb: Vec<u8>,
    band: DownscaledBand,
    meta: CommitMeta,
}

#[derive(Debug)]
struct ActiveState {
    prev_committed_rgb: Vec<u8>,
    prev_committed_band: DownscaledBand,
    committed_y: i64,
    prev_written_row: u32,
    track_anchor: DownscaledBand,
    track_anchor_y: i64,
    virtual_y: i64,
    consecutive_near_static: u32,
    pending_peak: Option<PendingPeak>,
}

/// Stateful, memory-bounded vertical scroll stitcher with large-stride deferred-tail commits,
/// interior minimum-difference seam selection, optional foreground-masked matching, and
/// `Crossfade` / `Mirror` / `Solid` background compositing spilling sequentially to [`RgbStripStore`].
#[derive(Debug)]
pub struct ScrollStitcher<S: ByteStore, B: ByteStore = MemStore> {
    strip_store: RgbStripStore<S>,
    dims: FrameDims,
    crop: CropBand,
    roi_layout: RoiHorizontalLayout,
    row_bytes: usize,
    target_stride_px: u32,
    pause_min_stride_px: u32,
    max_stride_px: u32,
    track_reanchor_px: u32,
    static_bg: Option<StaticBgBand>,
    background: StitchBackground<B>,
    active_rgb_scratch: Vec<u8>,
    pending_peak_rgb_pool: Option<Vec<u8>>,
    composite_chunk_buf: Vec<u8>,
    feather_curr_buf: Vec<u8>,
    seam_neighbor_buf: Vec<u8>,
    state: Option<ActiveState>,
    frames_processed: u32,
    frames_skipped: u32,
    confident_matches: u32,
    gap_count: u32,
    upward_corrections: u32,
    peak_frame_index: u32,
    peak_timestamp_us: u64,
    ended_at_peak: bool,
    seams: Vec<SeamRecord>,
    trace: Vec<FrameTraceSample>,
}

impl<S: ByteStore> ScrollStitcher<S, MemStore> {
    /// Initializes a new stitcher in default `Crossfade` mode without a static-background model.
    pub fn new(
        store: S,
        dims: FrameDims,
        crop: CropBand,
        config: StitcherConfig,
    ) -> Result<Self, StitchError> {
        Self::new_with_background(
            store,
            dims,
            crop,
            config,
            None,
            StitchBackground::Crossfade,
        )
    }
}

impl<S: ByteStore, B: ByteStore> ScrollStitcher<S, B> {
    /// Initializes a new stitcher with an optional active-band static background luma model
    /// (for foreground-masked matching and wide static-background crossfade) and a typed
    /// [`StitchBackground`] compositor (`Crossfade`, `Mirror`, or `Solid`).
    pub fn new_with_background(
        store: S,
        dims: FrameDims,
        crop: CropBand,
        config: StitcherConfig,
        static_bg: Option<StaticBgBand>,
        background: StitchBackground<B>,
    ) -> Result<Self, StitchError> {
        if crop.frame_height() != dims.height() {
            return Err(StitchError::InvalidCropBand {
                top: crop.top(),
                bottom: crop.bottom(),
                frame_height: dims.height(),
                min_active_band_px: crate::types::MIN_ACTIVE_BAND_PX,
            });
        }

        let band_h = crop.active_height();
        let expected_layout = RoiHorizontalLayout::for_width(dims.width())?;
        if let Some(ref bg) = static_bg
            && (bg.layout() != expected_layout || bg.height() != band_h)
        {
            return Err(StitchError::ResolutionChangedMidStream {
                expected_width: dims.width(),
                expected_height: band_h,
                actual_width: bg.layout().source_width(),
                actual_height: bg.height(),
            });
        }

        match &background {
            StitchBackground::Crossfade => {}
            StitchBackground::Mirror {
                bg_store,
                compositor,
            }
            | StitchBackground::Solid {
                bg_store,
                compositor,
                ..
            } => {
                if !bg_store.is_finalized()
                    || bg_store.width() != dims.width()
                    || bg_store.height() != band_h
                    || compositor.width() != dims.width()
                    || compositor.band_height() != band_h
                {
                    return Err(StitchError::CorruptStripStore(format!(
                        "background compositor store mismatch: expected finalized {}x{}, found store {}x{} (finalized={}) and compositor {}x{}",
                        dims.width(),
                        band_h,
                        bg_store.width(),
                        bg_store.height(),
                        bg_store.is_finalized(),
                        compositor.width(),
                        compositor.band_height(),
                    )));
                }
            }
        }

        let strip_store = RgbStripStore::create(store, dims.width_nz(), config.limits)?;
        let row_bytes = dims.rgb_row_bytes_usize()?;

        let clamp_ratio = |r: f32, def: f32, lo: f32, hi: f32| -> f32 {
            if r.is_finite() {
                r.clamp(lo, hi)
            } else {
                def
            }
        };
        let max_ratio = clamp_ratio(
            config.max_commit_stride_ratio,
            DEFAULT_MAX_COMMIT_STRIDE_RATIO,
            0.20,
            0.85,
        );
        let target_ratio = clamp_ratio(
            config.target_commit_stride_ratio,
            DEFAULT_TARGET_COMMIT_STRIDE_RATIO,
            0.10,
            max_ratio,
        );
        let pause_ratio = clamp_ratio(
            config.pause_commit_min_ratio,
            DEFAULT_PAUSE_COMMIT_MIN_RATIO,
            0.05,
            target_ratio,
        );
        let track_ratio = clamp_ratio(
            config.track_reanchor_ratio,
            DEFAULT_TRACK_REANCHOR_RATIO,
            0.10,
            0.50,
        );

        let max_stride_px =
            ((f64::from(band_h) * f64::from(max_ratio)).round() as u32).clamp(1, band_h);
        let target_stride_px = ((f64::from(band_h) * f64::from(target_ratio)).round() as u32)
            .clamp(1, max_stride_px);
        let pause_min_stride_px = ((f64::from(band_h) * f64::from(pause_ratio)).round() as u32)
            .clamp(1, target_stride_px);
        let track_reanchor_px =
            ((f64::from(band_h) * f64::from(track_ratio)).round() as u32).clamp(1, band_h);

        let scratch_len = usize::try_from(
            dims.rgb_row_bytes()
                .checked_mul(u64::from(band_h))
                .ok_or(StitchError::InvalidDimension {
                    width: dims.width(),
                    height: band_h,
                })?,
        )
        .map_err(|_| StitchError::InvalidDimension {
            width: dims.width(),
            height: band_h,
        })?;

        let chunk_rows = COMPOSITE_CHUNK_ROWS.min(band_h) as usize;
        let chunk_buf_len = row_bytes
            .checked_mul(chunk_rows)
            .ok_or(StitchError::InvalidDimension {
                width: dims.width(),
                height: band_h,
            })?;
        let neighbor_rows = (SEAM_NEIGHBOR_PAIRS + 1).min(band_h) as usize;
        let neighbor_buf_len = row_bytes
            .checked_mul(neighbor_rows)
            .ok_or(StitchError::InvalidDimension {
                width: dims.width(),
                height: band_h,
            })?;

        Ok(Self {
            strip_store,
            dims,
            crop,
            roi_layout: expected_layout,
            row_bytes,
            target_stride_px,
            pause_min_stride_px,
            max_stride_px,
            track_reanchor_px,
            static_bg,
            background,
            active_rgb_scratch: vec![0u8; scratch_len],
            pending_peak_rgb_pool: None,
            composite_chunk_buf: vec![0u8; chunk_buf_len],
            feather_curr_buf: vec![0u8; chunk_buf_len],
            seam_neighbor_buf: vec![0u8; neighbor_buf_len],
            state: None,
            frames_processed: 0,
            frames_skipped: 0,
            confident_matches: 0,
            gap_count: 0,
            upward_corrections: 0,
            peak_frame_index: 0,
            peak_timestamp_us: 0,
            ended_at_peak: true,
            seams: Vec::new(),
            trace: Vec::new(),
        })
    }

    pub const fn dims(&self) -> FrameDims {
        self.dims
    }

    pub const fn crop(&self) -> CropBand {
        self.crop
    }

    /// Logical stitched output height including any uncommitted deferred tail in `prev_committed_rgb`.
    pub fn current_output_height(&self) -> u32 {
        let written = self.strip_store.height();
        match &self.state {
            Some(st) => {
                let tail = self.crop.active_height().saturating_sub(st.prev_written_row);
                written.saturating_add(tail)
            }
            None => written,
        }
    }

    pub const fn frames_processed(&self) -> u32 {
        self.frames_processed
    }

    /// Index of the observed frame that established the current high-water scroll peak.
    pub const fn peak_frame_index(&self) -> u32 {
        self.peak_frame_index
    }

    /// Presentation timestamp (`us`) of the frame that established the high-water scroll peak.
    pub const fn peak_timestamp_us(&self) -> u64 {
        self.peak_timestamp_us
    }

    /// Returns `true` when the most recently processed frame is at or above the high-water scroll
    /// peak (so no extra seek is needed to capture bottom chrome).
    pub const fn ended_at_peak(&self) -> bool {
        self.ended_at_peak
    }

    fn validate_projected_total_height(&self, projected_height: u32) -> Result<(), StitchError> {
        let limits = self.strip_store.limits();
        let projected_bytes = crate::store::strip_total_bytes(self.dims.width(), projected_height)
            .map_err(|_| StitchError::OutputLimitExceeded {
                height: projected_height,
                max_height: limits.max_height_px,
                projected_bytes: u64::MAX,
                max_bytes: limits.max_bytes,
            })?;
        if projected_height > limits.max_height_px || projected_bytes > limits.max_bytes {
            return Err(StitchError::OutputLimitExceeded {
                height: projected_height,
                max_height: limits.max_height_px,
                projected_bytes,
                max_bytes: limits.max_bytes,
            });
        }
        Ok(())
    }

    fn push_trace_sample(&mut self, sample: FrameTraceSample) {
        let compressible = matches!(
            sample.action,
            FrameAction::SkippedStatic | FrameAction::SkippedSubThreshold
        );
        if compressible
            && let Some(last) = self.trace.last_mut()
            && last.action == sample.action
            && last.dy == sample.dy
            && last.virtual_y == sample.virtual_y
            && last.committed_max_y == sample.committed_max_y
        {
            last.repeat_count = last.repeat_count.saturating_add(sample.repeat_count);
            return;
        }
        self.trace.push(sample);
    }

    /// Feeds Frame 0 as a full-frame packed RGBA32 buffer (`width * height * 4`).
    ///
    /// Spills top chrome (`0..crop.top`, if non-empty) to the backing strip store and holds
    /// Frame 0's active band (`crop.top..crop.bottom`) in the deferred tail buffer.
    pub fn push_initial_frame_rgba(
        &mut self,
        full_frame_rgba: &[u8],
        timestamp_us: u64,
    ) -> Result<(), StitchError> {
        let expected = self.dims.rgba_frame_bytes();
        let actual = full_frame_rgba.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }
        self.push_initial_frame_interleaved(
            full_frame_rgba,
            BYTES_PER_RGBA_PIXEL as usize,
            timestamp_us,
        )
    }

    /// Feeds Frame 0 as a full-frame packed RGB24 buffer (`width * height * 3`).
    pub fn push_initial_frame_rgb24(
        &mut self,
        full_frame_rgb: &[u8],
        timestamp_us: u64,
    ) -> Result<(), StitchError> {
        let expected = self.dims.rgb_frame_bytes();
        let actual = full_frame_rgb.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }
        self.push_initial_frame_interleaved(
            full_frame_rgb,
            BYTES_PER_RGB_PIXEL as usize,
            timestamp_us,
        )
    }

    fn push_initial_frame_interleaved(
        &mut self,
        full_frame: &[u8],
        channels: usize,
        timestamp_us: u64,
    ) -> Result<(), StitchError> {
        if self.state.is_some() {
            return Err(StitchError::DecodeError(
                "initial frame was already pushed to ScrollStitcher".to_owned(),
            ));
        }

        let width = self.dims.width() as usize;
        let src_row_bytes = width * channels;
        let top_h = self.crop.top_chrome_height() as usize;
        let band_h = self.crop.active_height() as usize;

        // Pre-validate combined Frame 0 height and byte footprint before writing top chrome
        // so a limit rejection leaves the backing store completely untouched.
        let initial_rows = self
            .crop
            .top_chrome_height()
            .checked_add(self.crop.active_height())
            .ok_or_else(|| {
                let limits = self.strip_store.limits();
                StitchError::OutputLimitExceeded {
                    height: u32::MAX,
                    max_height: limits.max_height_px,
                    projected_bytes: u64::MAX,
                    max_bytes: limits.max_bytes,
                }
            })?;
        self.validate_projected_total_height(initial_rows)?;

        // Spill top chrome in chunks reusing `active_rgb_scratch` so no extra full-frame buffer is allocated.
        if top_h > 0 {
            self.append_interleaved_rows(&full_frame[..top_h * src_row_bytes], top_h, channels)?;
        }

        // Convert Frame 0's active band [crop.top..crop.bottom) into prev_committed_rgb (deferred tail!).
        let active_start = top_h * src_row_bytes;
        let active_end = (top_h + band_h) * src_row_bytes;
        let mut prev_committed_rgb = vec![0u8; self.active_rgb_scratch.len()];
        copy_interleaved_to_rgb24(
            &full_frame[active_start..active_end],
            channels,
            &mut prev_committed_rgb,
        );

        let anchor = DownscaledBand::from_rgb24_with_bg(
            &prev_committed_rgb,
            self.dims.width(),
            self.crop.active_height(),
            self.static_bg.as_ref(),
        )?;
        let track_anchor = anchor.clone();

        self.state = Some(ActiveState {
            prev_committed_rgb,
            prev_committed_band: anchor,
            committed_y: 0,
            prev_written_row: 0,
            track_anchor,
            track_anchor_y: 0,
            virtual_y: 0,
            consecutive_near_static: 0,
            pending_peak: None,
        });

        self.push_trace_sample(FrameTraceSample {
            frame_index: 0,
            timestamp_us,
            dy: 0,
            virtual_y: 0,
            committed_max_y: 0,
            confidence: 1.0,
            action: FrameAction::Initial,
            repeat_count: 1,
        });
        self.peak_frame_index = 0;
        self.peak_timestamp_us = timestamp_us;
        self.ended_at_peak = true;
        self.frames_processed = 1;

        Ok(())
    }

    /// Feeds a subsequent frame's active band `[crop.top..crop.bottom)` as packed RGBA32
    /// (`width * crop.active_height() * 4`).
    pub fn push_active_band_rgba(
        &mut self,
        active_band_rgba: &[u8],
        timestamp_us: u64,
    ) -> Result<FrameAction, StitchError> {
        let expected = self.dims.rgba_row_bytes() * u64::from(self.crop.active_height());
        let actual = active_band_rgba.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }
        copy_interleaved_to_rgb24(
            active_band_rgba,
            BYTES_PER_RGBA_PIXEL as usize,
            &mut self.active_rgb_scratch,
        );
        self.process_active_scratch(timestamp_us)
    }

    /// Feeds a subsequent frame's active band `[crop.top..crop.bottom)` as packed RGB24
    /// (`width * crop.active_height() * 3`).
    pub fn push_active_band_rgb24(
        &mut self,
        active_band_rgb: &[u8],
        timestamp_us: u64,
    ) -> Result<FrameAction, StitchError> {
        let expected = self.dims.rgb_row_bytes() * u64::from(self.crop.active_height());
        let actual = active_band_rgb.len() as u64;
        if actual != expected {
            return Err(StitchError::InvalidBufferLength { expected, actual });
        }
        self.active_rgb_scratch.copy_from_slice(active_band_rgb);
        self.process_active_scratch(timestamp_us)
    }

    fn process_active_scratch(&mut self, timestamp_us: u64) -> Result<FrameAction, StitchError> {
        if self.state.is_none() {
            return Err(StitchError::DecodeError(
                "push_initial_frame must be called before push_active_band".to_owned(),
            ));
        }

        let frame_index = self.frames_processed;
        let prev_committed_y = self.state.as_ref().expect("checked above").committed_y;
        let width = self.dims.width();
        let band_h = self.crop.active_height();
        let curr_band = DownscaledBand::from_rgb24_with_bg(
            &self.active_rgb_scratch,
            width,
            band_h,
            self.static_bg.as_ref(),
        )?;

        // Match against tracking anchor first; if low-confidence and tracking anchor diverged
        // from prev_committed_band, retry against prev_committed_band to recover without false gaps.
        let (outcome, ref_y, matched_via_retry) = {
            let st = self.state.as_ref().expect("checked above");
            let primary = match_bands(&st.track_anchor, &curr_band)?;
            match primary {
                MatchOutcome::LowConfidenceGap { .. } if st.track_anchor_y != st.committed_y => {
                    let retry = match_bands(&st.prev_committed_band, &curr_band)?;
                    match retry {
                        MatchOutcome::Static | MatchOutcome::Matched { .. } => {
                            (retry, st.committed_y, true)
                        }
                        MatchOutcome::LowConfidenceGap { .. } => (primary, st.track_anchor_y, false),
                    }
                }
                other => (other, st.track_anchor_y, false),
            }
        };

        let action = match outcome {
            MatchOutcome::Static => {
                let (virtual_y, committed_y, should_pause_commit) = {
                    let st = self.state.as_mut().expect("checked above");
                    let prev_vy = st.virtual_y;
                    let vy = ref_y;
                    st.virtual_y = vy;
                    if vy.abs_diff(prev_vy) <= 1 {
                        st.consecutive_near_static = st.consecutive_near_static.saturating_add(1);
                    } else {
                        st.consecutive_near_static = 0;
                    }
                    if matched_via_retry {
                        st.track_anchor = curr_band.clone();
                        st.track_anchor_y = vy;
                    }
                    let delta = vy - st.committed_y;
                    let pause_commit = delta >= i64::from(self.pause_min_stride_px)
                        && st.consecutive_near_static >= PAUSE_COMMIT_STATIC_FRAMES;
                    (vy, st.committed_y, pause_commit)
                };

                if should_pause_commit {
                    let meta = CommitMeta {
                        virtual_y,
                        frame_index,
                        timestamp_us,
                        confidence: 1.0,
                        runner_up_confidence: 0.0,
                    };
                    let outcome = self.commit_active_scratch(curr_band, meta)?;
                    let st = self.state.as_mut().expect("checked above");
                    st.consecutive_near_static = 0;
                    let new_committed_y = st.committed_y;
                    let frame_action = if !outcome.committed {
                        self.frames_skipped += 1;
                        FrameAction::SkippedSubThreshold
                    } else if outcome.kind == SeamKind::LowConfidenceGap {
                        FrameAction::LowConfidenceGap
                    } else {
                        FrameAction::Committed
                    };
                    self.push_trace_sample(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy: outcome.dy,
                        virtual_y: new_committed_y,
                        committed_max_y: new_committed_y,
                        confidence: 1.0,
                        action: frame_action,
                        repeat_count: 1,
                    });
                    frame_action
                } else {
                    if virtual_y > committed_y {
                        // Refresh pending_peak with sharp paused frame if at or above peak.
                        let meta = CommitMeta {
                            virtual_y,
                            frame_index,
                            timestamp_us,
                            confidence: 1.0,
                            runner_up_confidence: 0.0,
                        };
                        self.update_pending_peak_from_scratch(curr_band, meta, true);
                    }
                    self.frames_skipped += 1;
                    self.push_trace_sample(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy: 0,
                        virtual_y,
                        committed_max_y: committed_y,
                        confidence: 1.0,
                        action: FrameAction::SkippedStatic,
                        repeat_count: 1,
                    });
                    FrameAction::SkippedStatic
                }
            }
            MatchOutcome::Matched {
                dy,
                confidence,
                runner_up_confidence,
            } => {
                let (virtual_y, committed_y, should_commit, near_static_ready, need_track_hop) = {
                    let st = self.state.as_mut().expect("checked above");
                    let prev_vy = st.virtual_y;
                    let vy = ref_y.saturating_add(i64::from(dy));
                    st.virtual_y = vy;

                    if vy.abs_diff(prev_vy) <= 1 {
                        st.consecutive_near_static = st.consecutive_near_static.saturating_add(1);
                    } else {
                        st.consecutive_near_static = 0;
                    }

                    let delta = vy - st.committed_y;
                    let near_static = st.consecutive_near_static >= PAUSE_COMMIT_STATIC_FRAMES;
                    let commit_trigger = delta > 0
                        && (delta >= i64::from(self.target_stride_px)
                            || (delta >= i64::from(self.pause_min_stride_px) && near_static)
                            || delta >= i64::from(self.max_stride_px));

                    let overlap = band_h.saturating_sub(dy.unsigned_abs());
                    let drift = vy.abs_diff(st.track_anchor_y);
                    let track_hop = matched_via_retry
                        || drift >= u64::from(self.track_reanchor_px)
                        || overlap < band_h / 2;

                    (vy, st.committed_y, commit_trigger, near_static, track_hop)
                };

                if should_commit {
                    let meta = CommitMeta {
                        virtual_y,
                        frame_index,
                        timestamp_us,
                        confidence,
                        runner_up_confidence,
                    };
                    let outcome = self.commit_active_scratch(curr_band, meta)?;
                    let st = self.state.as_mut().expect("checked above");
                    st.consecutive_near_static = 0;
                    let new_committed_y = st.committed_y;
                    let frame_action = if !outcome.committed {
                        self.frames_skipped += 1;
                        FrameAction::SkippedSubThreshold
                    } else if outcome.kind == SeamKind::LowConfidenceGap {
                        FrameAction::LowConfidenceGap
                    } else {
                        FrameAction::Committed
                    };
                    self.push_trace_sample(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy: outcome.dy,
                        virtual_y: new_committed_y,
                        committed_max_y: new_committed_y,
                        confidence,
                        action: frame_action,
                        repeat_count: 1,
                    });
                    frame_action
                } else if virtual_y > committed_y {
                    // Uncommitted positive progress below commit threshold: retain high-water
                    // peak frame and hop tracking anchor smoothly if needed without committing.
                    if need_track_hop {
                        let st = self.state.as_mut().expect("checked above");
                        st.track_anchor = curr_band.clone();
                        st.track_anchor_y = virtual_y;
                    }
                    let meta = CommitMeta {
                        virtual_y,
                        frame_index,
                        timestamp_us,
                        confidence,
                        runner_up_confidence,
                    };
                    self.update_pending_peak_from_scratch(curr_band, meta, near_static_ready);
                    self.frames_skipped += 1;
                    self.push_trace_sample(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy,
                        virtual_y,
                        committed_max_y: committed_y,
                        confidence,
                        action: FrameAction::SkippedSubThreshold,
                        repeat_count: 1,
                    });
                    FrameAction::SkippedSubThreshold
                } else {
                    // Upward scroll, rubber-band bounce, or scrolling back while still at/below
                    // committed_y: emit zero rows, preserve committed_y and any pending_peak.
                    if dy < 0 {
                        self.upward_corrections += 1;
                    }
                    self.frames_skipped += 1;

                    let action = if need_track_hop {
                        let st = self.state.as_mut().expect("checked above");
                        st.track_anchor = curr_band;
                        st.track_anchor_y = virtual_y;
                        FrameAction::ReanchoredUpward
                    } else {
                        FrameAction::SkippedReverse
                    };

                    self.push_trace_sample(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy,
                        virtual_y,
                        committed_max_y: committed_y,
                        confidence,
                        action,
                        repeat_count: 1,
                    });
                    action
                }
            }
            MatchOutcome::LowConfidenceGap {
                best_dy,
                confidence,
            } => {
                // 1. Flush any uncommitted high-water pending_peak before recording the gap.
                self.flush_pending_peak()?;

                // 2. Pre-validate full projected height (remaining tail of prev + full gap frame)
                //    before mutating strip_store or state.
                let unwritten_rows = {
                    let st = self.state.as_ref().expect("checked above");
                    band_h.saturating_sub(st.prev_written_row)
                };
                let projected_total = self
                    .strip_store
                    .height()
                    .checked_add(unwritten_rows)
                    .and_then(|h| h.checked_add(band_h))
                    .ok_or_else(|| {
                        let limits = self.strip_store.limits();
                        StitchError::OutputLimitExceeded {
                            height: u32::MAX,
                            max_height: limits.max_height_px,
                            projected_bytes: u64::MAX,
                            max_bytes: limits.max_bytes,
                        }
                    })?;
                self.validate_projected_total_height(projected_total)?;

                // 3. Flush remaining deferred tail of prev_committed_rgb and compute seam_jump_ratio.
                let prev_start = self.state.as_ref().expect("checked above").prev_written_row;
                let seam_jump_ratio = self.compute_hard_cut_jump_ratio(band_h, prev_start, 0)?;
                self.spill_prev_rows(prev_start, unwritten_rows)?;

                let seam_y = self.strip_store.height();
                self.seams.push(SeamRecord {
                    output_y: seam_y,
                    frame_index,
                    timestamp_us,
                    dy: best_dy,
                    confidence,
                    kind: SeamKind::LowConfidenceGap,
                    seam_source_y: 0,
                    feather_rows: 0,
                    seam_jump_ratio,
                    runner_up_confidence: 0.0,
                });
                self.gap_count += 1;

                let st = self.state.as_mut().expect("checked above");
                std::mem::swap(&mut st.prev_committed_rgb, &mut self.active_rgb_scratch);
                st.prev_written_row = 0;
                st.committed_y = st.committed_y.saturating_add(i64::from(band_h));
                st.virtual_y = st.committed_y;
                st.track_anchor_y = st.committed_y;
                st.prev_committed_band = curr_band.clone();
                st.track_anchor = curr_band;
                st.consecutive_near_static = 0;
                if let Some(old_peak) = st.pending_peak.take() {
                    self.pending_peak_rgb_pool = Some(old_peak.rgb);
                }

                let new_committed_y = st.committed_y;
                self.push_trace_sample(FrameTraceSample {
                    frame_index,
                    timestamp_us,
                    dy: best_dy,
                    virtual_y: new_committed_y,
                    committed_max_y: new_committed_y,
                    confidence,
                    action: FrameAction::LowConfidenceGap,
                    repeat_count: 1,
                });
                FrameAction::LowConfidenceGap
            }
        };

        // Update high-water peak tracking solely from the observed frame (never inside
        // `commit_active_scratch`, so `flush_pending_peak()` cannot corrupt peak state).
        {
            let st = self.state.as_ref().expect("checked above");
            let high_water_y = st.committed_y.max(
                st.pending_peak
                    .as_ref()
                    .map_or(st.committed_y, |p| p.meta.virtual_y),
            );
            let advanced_high_water = st.committed_y > prev_committed_y
                && st.committed_y >= high_water_y
                && matches!(action, FrameAction::Committed | FrameAction::LowConfidenceGap);
            let set_pending_peak = st
                .pending_peak
                .as_ref()
                .is_some_and(|peak| peak.meta.frame_index == frame_index);

            if advanced_high_water || set_pending_peak {
                self.peak_frame_index = frame_index;
                self.peak_timestamp_us = timestamp_us;
                self.ended_at_peak = true;
            } else {
                self.ended_at_peak = st.virtual_y >= high_water_y;
            }
        }

        self.frames_processed = self.frames_processed.saturating_add(1);
        Ok(action)
    }

    fn update_pending_peak_from_scratch(
        &mut self,
        curr_band: DownscaledBand,
        meta: CommitMeta,
        prefer_at_equal_y: bool,
    ) {
        let st = self.state.as_mut().expect("state initialized");
        let should_update = match &st.pending_peak {
            None => true,
            Some(prev) => {
                meta.virtual_y > prev.meta.virtual_y
                    || (prefer_at_equal_y && meta.virtual_y == prev.meta.virtual_y)
            }
        };
        if !should_update {
            return;
        }

        if let Some(peak) = st.pending_peak.as_mut() {
            peak.rgb.copy_from_slice(&self.active_rgb_scratch);
            peak.band = curr_band;
            peak.meta = meta;
        } else {
            let rgb = match self.pending_peak_rgb_pool.take() {
                Some(mut buf) if buf.len() == self.active_rgb_scratch.len() => {
                    buf.copy_from_slice(&self.active_rgb_scratch);
                    buf
                }
                _ => self.active_rgb_scratch.clone(),
            };
            st.pending_peak = Some(PendingPeak {
                rgb,
                band: curr_band,
                meta,
            });
        }
    }

    fn flush_pending_peak(&mut self) -> Result<(), StitchError> {
        let Some(peak) = self.state.as_mut().and_then(|st| st.pending_peak.take()) else {
            return Ok(());
        };
        let committed_y = self.state.as_ref().expect("state initialized").committed_y;
        if peak.meta.virtual_y <= committed_y {
            self.pending_peak_rgb_pool = Some(peak.rgb);
            return Ok(());
        }

        // Move `peak.rgb` into `active_rgb_scratch` temporarily (swap so zero allocation!)
        // and restore on error so a failed flush does not lose `pending_peak`.
        let mut peak_rgb = peak.rgb;
        std::mem::swap(&mut self.active_rgb_scratch, &mut peak_rgb);
        let commit_res = self.commit_active_scratch(peak.band.clone(), peak.meta);
        match commit_res {
            Ok(_) => {
                // `peak_rgb` now holds the old `active_rgb_scratch`; put it back into `active_rgb_scratch`
                // and park the old `prev_committed_rgb` (currently in `active_rgb_scratch`) in the pool.
                std::mem::swap(&mut self.active_rgb_scratch, &mut peak_rgb);
                self.pending_peak_rgb_pool = Some(peak_rgb);
                Ok(())
            }
            Err(err) => {
                std::mem::swap(&mut self.active_rgb_scratch, &mut peak_rgb);
                if let Some(st) = self.state.as_mut() {
                    st.pending_peak = Some(PendingPeak {
                        rgb: peak_rgb,
                        band: peak.band,
                        meta: peak.meta,
                    });
                }
                Err(err)
            }
        }
    }

    /// Commits the frame currently in `self.active_rgb_scratch` against `state.prev_committed_rgb`
    /// using deferred-tail interior seam selection, direct local refinement, and optional
    /// foreground/background compositing + overlap feathering.
    fn commit_active_scratch(
        &mut self,
        curr_band: DownscaledBand,
        meta: CommitMeta,
    ) -> Result<CommitOutcome, StitchError> {
        let band_h = self.crop.active_height();
        let (mut committed_y, mut prev_written_row, mut track_anchor_y) = {
            let st = self.state.as_ref().expect("state initialized");
            (st.committed_y, st.prev_written_row, st.track_anchor_y)
        };
        let mut raw_delta = meta.virtual_y - committed_y;
        debug_assert!(raw_delta > 0);

        let max_overlap_delta = band_h.saturating_sub(MIN_OVERLAP_PX);
        let mut flushed_peak = false;

        // ONLY when `raw_delta >= max_overlap_delta`: if an uncommitted intermediate `pending_peak`
        // exists strictly between `committed_y` and `meta.virtual_y`, flush it first (depth
        // strictly bounded to 1 because `flush_pending_peak` `.take()`s `pending_peak`) so
        // accelerating flicks preserve overlap instead of degrading into a hard cut or gap.
        if raw_delta >= i64::from(max_overlap_delta) {
            let has_intermediate_peak = self
                .state
                .as_ref()
                .and_then(|st| st.pending_peak.as_ref())
                .is_some_and(|peak| {
                    committed_y < peak.meta.virtual_y && peak.meta.virtual_y < meta.virtual_y
                });
            if has_intermediate_peak {
                self.flush_pending_peak()?;
                flushed_peak = true;
                let st = self.state.as_ref().expect("state initialized");
                committed_y = st.committed_y;
                prev_written_row = st.prev_written_row;
                track_anchor_y = st.track_anchor_y;
                raw_delta = meta.virtual_y - committed_y;
                if raw_delta <= 0 {
                    let st = self.state.as_mut().expect("state initialized");
                    st.virtual_y = st.committed_y;
                    return Ok(CommitOutcome {
                        dy: 0,
                        kind: SeamKind::Confident,
                        committed: false,
                    });
                }
            }
        }

        // Case 1: Accumulated jump >= band_h - MIN_OVERLAP_PX (insufficient overlap for local
        // refinement / feathering). Flush remaining prev tail cleanly; if `raw_delta < band_h`,
        // skip the `band_h - raw_delta` already-emitted overlapping rows at the top of `curr`
        // so zero rows are ever duplicated. If `raw_delta > band_h`, rows are physically missing
        // so the seam MUST be recorded as `SeamKind::LowConfidenceGap`.
        if raw_delta >= i64::from(max_overlap_delta) {
            let unwritten_rows = band_h.saturating_sub(prev_written_row);
            let new_prev_written_row = if raw_delta < i64::from(band_h) {
                band_h - (raw_delta as u32)
            } else {
                0
            };
            let new_tail_rows = band_h - new_prev_written_row;
            let projected_total = self
                .strip_store
                .height()
                .checked_add(unwritten_rows)
                .and_then(|h| h.checked_add(new_tail_rows))
                .ok_or_else(|| {
                    let limits = self.strip_store.limits();
                    StitchError::OutputLimitExceeded {
                        height: u32::MAX,
                        max_height: limits.max_height_px,
                        projected_bytes: u64::MAX,
                        max_bytes: limits.max_bytes,
                    }
                })?;
            self.validate_projected_total_height(projected_total)?;

            let seam_jump_ratio = self.compute_hard_cut_jump_ratio(
                band_h,
                prev_written_row,
                new_prev_written_row,
            )?;
            self.spill_prev_rows(prev_written_row, unwritten_rows)?;

            let is_gap = raw_delta > i64::from(band_h);
            let kind = if is_gap {
                SeamKind::LowConfidenceGap
            } else {
                SeamKind::Confident
            };
            let seam_y = self.strip_store.height();
            let clamped_dy = raw_delta.min(i64::from(i32::MAX)) as i32;
            self.seams.push(SeamRecord {
                output_y: seam_y,
                frame_index: meta.frame_index,
                timestamp_us: meta.timestamp_us,
                dy: clamped_dy,
                confidence: meta.confidence,
                kind,
                seam_source_y: new_prev_written_row,
                feather_rows: 0,
                seam_jump_ratio,
                runner_up_confidence: meta.runner_up_confidence,
            });
            if is_gap {
                self.gap_count += 1;
            } else {
                self.confident_matches += 1;
            }

            let new_committed_y = meta.virtual_y;
            let st = self.state.as_mut().expect("state initialized");
            std::mem::swap(&mut st.prev_committed_rgb, &mut self.active_rgb_scratch);
            st.prev_written_row = new_prev_written_row;
            st.committed_y = new_committed_y;
            st.virtual_y = new_committed_y;
            st.prev_committed_band = curr_band.clone();
            st.track_anchor = curr_band;
            st.track_anchor_y = new_committed_y;
            if st
                .pending_peak
                .as_ref()
                .is_some_and(|peak| peak.meta.virtual_y <= new_committed_y)
                && let Some(old_peak) = st.pending_peak.take()
            {
                self.pending_peak_rgb_pool = Some(old_peak.rgb);
            }
            return Ok(CommitOutcome {
                dy: clamped_dy,
                kind,
                committed: true,
            });
        }

        // Case 2: Standard overlapping commit (0 < raw_delta < band_h - MIN_OVERLAP_PX).
        let mut delta = raw_delta as u32;
        let mut commit_confidence = meta.confidence;
        let mut commit_runner_up = meta.runner_up_confidence;

        // Directly refine delta against prev_committed_band (±12 px) when tracking anchor
        // diverged from committed_y OR after flushing an intermediate pending_peak, while
        // preserving the global runner_up_confidence from full-range match_bands.
        if track_anchor_y != committed_y || flushed_peak {
            let st = self.state.as_ref().expect("state initialized");
            if let Ok(MatchOutcome::Matched {
                dy: refined_dy,
                confidence: ref_conf,
                runner_up_confidence: ref_ru,
            }) = match_bands_local(
                &st.prev_committed_band,
                &curr_band,
                delta as i32,
                COMMIT_REFINE_RADIUS_PX,
            ) && ref_conf >= CONFIDENCE_THRESHOLD
                && refined_dy > 0
                && (refined_dy as u32) < max_overlap_delta
            {
                delta = refined_dy as u32;
                commit_confidence = ref_conf;
                commit_runner_up = commit_runner_up.max(ref_ru);
            }
        }

        let overlap = band_h - delta;
        let inset = (overlap / 6).min(band_h / 10);
        let min_s = prev_written_row.saturating_sub(delta).min(overlap - 1);
        let s_hi = overlap.saturating_sub(inset).min(overlap - 1).max(min_s);
        let s_lo = inset.max(min_s).min(s_hi);

        // Select interior seam row s in [s_lo..=s_hi] minimizing RGB row SAD strictly within the
        // horizontal ROI (excluding left/right 5% scrollbar margins), breaking ties toward mid.
        let s = {
            let st = self.state.as_ref().expect("state initialized");
            let mid = s_lo + (s_hi - s_lo) / 2;
            let roi_byte_start =
                (self.roi_layout.roi_start() as usize) * (BYTES_PER_RGB_PIXEL as usize);
            let roi_byte_end = ((self.roi_layout.roi_start() + self.roi_layout.roi_width())
                as usize)
                * (BYTES_PER_RGB_PIXEL as usize);
            let mut best_s = mid;
            let mut best_sad = u64::MAX;
            let mut best_dist = u32::MAX;
            for cand_s in s_lo..=s_hi {
                let prev_y = (delta + cand_s) as usize;
                let curr_y = cand_s as usize;
                let prev_row = &st.prev_committed_rgb
                    [prev_y * self.row_bytes + roi_byte_start..prev_y * self.row_bytes + roi_byte_end];
                let curr_row = &self.active_rgb_scratch
                    [curr_y * self.row_bytes + roi_byte_start..curr_y * self.row_bytes + roi_byte_end];
                let sad = row_rgb_sad(prev_row, curr_row);
                let dist = cand_s.abs_diff(mid);
                if sad < best_sad || (sad == best_sad && dist < best_dist) {
                    best_sad = sad;
                    best_dist = dist;
                    best_s = cand_s;
                }
            }
            best_s
        };

        let static_bg_detected = self
            .static_bg
            .as_ref()
            .is_some_and(StaticBgBand::is_detected);
        let desired_feather = match &self.background {
            StitchBackground::Crossfade => {
                if static_bg_detected {
                    (overlap / 3).min(MAX_FEATHER_STATIC_BG_CROSSFADE)
                } else {
                    (overlap / 8).min(MAX_FEATHER_DEFAULT_CROSSFADE)
                }
            }
            StitchBackground::Mirror { .. } | StitchBackground::Solid { .. } => {
                (overlap / 8).min(MAX_FEATHER_COMPOSITED)
            }
        };

        // Exact odd/even feather clamping preserving zero dropped/duplicated rows.
        let max_before = (delta + s - prev_written_row).min(s);
        let max_after = overlap - s;
        let feather_before = (desired_feather / 2).min(max_before);
        let feather_after = (desired_feather - desired_feather / 2).min(max_after);
        let actual_feather = feather_before + feather_after;

        let prev_emit_end = delta + s - feather_before;
        let prev_only_rows = prev_emit_end - prev_written_row;
        let new_prev_written_row = s + feather_after;

        // Pre-validate total projected output height (including remaining deferred tail of curr)
        // before writing any rows to strip_store.
        let projected_total = self
            .strip_store
            .height()
            .checked_add(prev_only_rows)
            .and_then(|h| h.checked_add(actual_feather))
            .and_then(|h| h.checked_add(band_h - new_prev_written_row))
            .ok_or_else(|| {
                let limits = self.strip_store.limits();
                StitchError::OutputLimitExceeded {
                    height: u32::MAX,
                    max_height: limits.max_height_px,
                    projected_bytes: u64::MAX,
                    max_bytes: limits.max_bytes,
                }
            })?;
        self.validate_projected_total_height(projected_total)?;

        // Scrub transient right-edge vertical scrollbar capsules strictly in-place over the
        // overlapping region `[0..overlap)` (cleaning both `prev[delta..band_h)` and `curr`'s
        // deferred tail) AFTER atomic output-limit validation and BEFORE spilling/feathering.
        // Skipped when a static photo background is detected OR when `Mirror`/`Solid` compositing
        // is active (preventing mutation of compositor input buffers even if `static_bg` is `None`).
        if !static_bg_detected && matches!(self.background, StitchBackground::Crossfade) {
            let st = self.state.as_mut().expect("state initialized");
            scrub_scrollbar_overlap(
                &mut st.prev_committed_rgb,
                &mut self.active_rgb_scratch,
                self.dims.width() as usize,
                self.roi_layout.margin() as usize,
                delta as usize,
                overlap as usize,
            );
        }

        // 1. Spill non-feathered prefix of prev [prev_written_row .. prev_emit_end).
        let top_h = self.crop.top_chrome_height();
        let seam_start_output_y = self.strip_store.height() + prev_only_rows;
        let seam_center_output_y = seam_start_output_y + feather_before;
        let seam_start_content_y = u64::from(seam_start_output_y - top_h);

        // Compute interior neighbor stats above seam (clamped 8 pairs in prev) and capture
        // the boundary row immediately before the seam transition, strictly in-memory.
        let (above_mad_sum, above_pairs, prev_boundary_row) =
            self.sample_above_seam_neighbors(prev_emit_end, seam_start_content_y)?;

        self.spill_prev_rows(prev_written_row, prev_only_rows)?;

        // 2. Spill feathered overlap transition [0..actual_feather), tracking excess transition MAD
        //    above the source frames' natural vertical edges strictly in-memory.
        let feather_stats = self.spill_feather_rows(
            prev_emit_end,
            s - feather_before,
            actual_feather,
            seam_start_content_y,
            prev_boundary_row,
        )?;

        // 3. Sample interior neighbor stats below seam (clamped 8 pairs in curr) and compute final
        //    excess seam_jump_ratio across entry, feather, and exit transitions.
        let after_content_y = u64::from(self.strip_store.height() - top_h);
        let prev_exit_idx = prev_emit_end + actual_feather;
        let prev_exit_row = if prev_exit_idx < band_h {
            let prev_rgb = &self.state.as_ref().expect("state initialized").prev_committed_rgb;
            Some(Self::composite_single_row(
                &mut self.background,
                prev_rgb,
                prev_exit_idx,
                after_content_y,
                self.row_bytes,
            )?)
        } else {
            None
        };
        let (below_mad_sum, below_pairs, exit_excess_mad) = self.sample_below_seam_neighbors(
            new_prev_written_row,
            band_h,
            after_content_y,
            feather_stats.last_emitted_row.as_deref(),
            feather_stats.last_src_p_row.as_deref(),
            feather_stats.last_src_c_row.as_deref(),
            prev_exit_row.as_deref(),
        )?;

        let final_excess_mad = feather_stats.max_excess_mad.max(exit_excess_mad);
        let total_neighbor_pairs = above_pairs + below_pairs;
        let mean_neighbor_mad = if total_neighbor_pairs == 0 {
            0.0
        } else {
            ((above_mad_sum + below_mad_sum) / (total_neighbor_pairs as f64)) as f32
        };
        let seam_jump_ratio = final_excess_mad / mean_neighbor_mad.max(1.0);
        debug_assert!(seam_jump_ratio.is_finite() && seam_jump_ratio >= 0.0);

        self.seams.push(SeamRecord {
            output_y: seam_center_output_y,
            frame_index: meta.frame_index,
            timestamp_us: meta.timestamp_us,
            dy: delta as i32,
            confidence: commit_confidence,
            kind: SeamKind::Confident,
            seam_source_y: s,
            feather_rows: actual_feather,
            seam_jump_ratio,
            runner_up_confidence: commit_runner_up,
        });
        self.confident_matches += 1;

        let new_committed_y = committed_y.saturating_add(i64::from(delta));
        let st = self.state.as_mut().expect("state initialized");
        std::mem::swap(&mut st.prev_committed_rgb, &mut self.active_rgb_scratch);
        st.prev_written_row = new_prev_written_row;
        st.committed_y = new_committed_y;
        st.virtual_y = new_committed_y;
        st.prev_committed_band = curr_band.clone();
        st.track_anchor = curr_band;
        st.track_anchor_y = new_committed_y;
        if st
            .pending_peak
            .as_ref()
            .is_some_and(|peak| peak.meta.virtual_y <= new_committed_y)
            && let Some(old_peak) = st.pending_peak.take()
        {
            self.pending_peak_rgb_pool = Some(old_peak.rgb);
        }

        Ok(CommitOutcome {
            dy: delta as i32,
            kind: SeamKind::Confident,
            committed: true,
        })
    }

    /// Spills `row_count` rows starting at `src_start_row` from `state.prev_committed_rgb`,
    /// applying `Mirror`/`Solid` compositing in 64-row streaming chunks when active.
    fn spill_prev_rows(&mut self, src_start_row: u32, row_count: u32) -> Result<(), StitchError> {
        if row_count == 0 {
            return Ok(());
        }
        let row_bytes = self.row_bytes;
        let top_h = self.crop.top_chrome_height();
        let prev_rgb = &self.state.as_ref().expect("state initialized").prev_committed_rgb;

        match &mut self.background {
            StitchBackground::Crossfade => {
                let start_b = (src_start_row as usize) * row_bytes;
                let end_b = ((src_start_row + row_count) as usize) * row_bytes;
                self.strip_store.append_rows(&prev_rgb[start_b..end_b])?;
            }
            StitchBackground::Mirror {
                bg_store,
                compositor,
            } => {
                let mut offset = 0u32;
                while offset < row_count {
                    let chunk = (row_count - offset).min(COMPOSITE_CHUNK_ROWS);
                    let content_y = u64::from(self.strip_store.height() - top_h);
                    let dst = &mut self.composite_chunk_buf[..(chunk as usize) * row_bytes];
                    compositor.composite_rows(
                        prev_rgb,
                        src_start_row + offset,
                        chunk,
                        CompositeTarget::Mirror {
                            output_content_y_start: content_y,
                        },
                        bg_store,
                        dst,
                    )?;
                    self.strip_store.append_rows(dst)?;
                    offset += chunk;
                }
            }
            StitchBackground::Solid {
                bg_store,
                compositor,
                solid_rgb,
            } => {
                let target = CompositeTarget::Solid { rgb: *solid_rgb };
                let mut offset = 0u32;
                while offset < row_count {
                    let chunk = (row_count - offset).min(COMPOSITE_CHUNK_ROWS);
                    let dst = &mut self.composite_chunk_buf[..(chunk as usize) * row_bytes];
                    compositor.composite_rows(
                        prev_rgb,
                        src_start_row + offset,
                        chunk,
                        target,
                        bg_store,
                        dst,
                    )?;
                    self.strip_store.append_rows(dst)?;
                    offset += chunk;
                }
            }
        }
        Ok(())
    }

    /// Composites a single RGB24 scanline from `frame_rgb` at `row_idx` onto `output_content_y`.
    fn composite_single_row(
        background: &mut StitchBackground<B>,
        frame_rgb: &[u8],
        row_idx: u32,
        output_content_y: u64,
        row_bytes: usize,
    ) -> Result<Vec<u8>, StitchError> {
        match background {
            StitchBackground::Crossfade => {
                let off = (row_idx as usize) * row_bytes;
                Ok(frame_rgb[off..off + row_bytes].to_vec())
            }
            StitchBackground::Mirror {
                bg_store,
                compositor,
            } => {
                let mut out = vec![0u8; row_bytes];
                compositor.composite_rows(
                    frame_rgb,
                    row_idx,
                    1,
                    CompositeTarget::Mirror {
                        output_content_y_start: output_content_y,
                    },
                    bg_store,
                    &mut out,
                )?;
                Ok(out)
            }
            StitchBackground::Solid {
                bg_store,
                compositor,
                solid_rgb,
            } => {
                let mut out = vec![0u8; row_bytes];
                compositor.composite_rows(
                    frame_rgb,
                    row_idx,
                    1,
                    CompositeTarget::Solid { rgb: *solid_rgb },
                    bg_store,
                    &mut out,
                )?;
                Ok(out)
            }
        }
    }

    /// Spills `feather_rows` blended rows from `prev[prev_start..]` and `curr[curr_start..]`
    /// (compositing each onto the exact same strip coordinate before blending when `Mirror`/`Solid`
    /// is active), tracking excess transition MAD above each source frame's natural vertical edge
    /// strictly in-memory.
    fn spill_feather_rows(
        &mut self,
        prev_start: u32,
        curr_start: u32,
        feather_rows: u32,
        seam_start_content_y: u64,
        prev_boundary_row: Option<Vec<u8>>,
    ) -> Result<FeatherStats, StitchError> {
        let row_bytes = self.row_bytes;
        let mut last_emitted = prev_boundary_row;
        let mut last_src_p = last_emitted.clone();
        let mut last_src_c = if curr_start > 0 {
            Some(Self::composite_single_row(
                &mut self.background,
                &self.active_rgb_scratch,
                curr_start - 1,
                seam_start_content_y.saturating_sub(1),
                row_bytes,
            )?)
        } else {
            None
        };

        if feather_rows == 0 {
            return Ok(FeatherStats {
                max_excess_mad: 0.0,
                last_emitted_row: last_emitted,
                last_src_p_row: last_src_p,
                last_src_c_row: last_src_c,
            });
        }

        let top_h = self.crop.top_chrome_height();
        let denom = feather_rows + 1;
        let half_denom = denom / 2;
        let prev_rgb = &self.state.as_ref().expect("state initialized").prev_committed_rgb;
        let curr_rgb = &self.active_rgb_scratch;

        let mut max_excess_mad = 0.0f32;
        let mut emitted = 0u32;

        while emitted < feather_rows {
            let chunk = (feather_rows - emitted).min(COMPOSITE_CHUNK_ROWS);
            let chunk_bytes = (chunk as usize) * row_bytes;
            let content_y = u64::from(self.strip_store.height() - top_h);
            let out_chunk = &mut self.composite_chunk_buf[..chunk_bytes];

            match &mut self.background {
                StitchBackground::Crossfade => {
                    for r in 0..chunk {
                        let global_r = emitted + r;
                        let curr_w = global_r + 1;
                        let prev_w = denom - curr_w;
                        let py = (prev_start + global_r) as usize;
                        let cy = (curr_start + global_r) as usize;
                        let p_row = &prev_rgb[py * row_bytes..(py + 1) * row_bytes];
                        let c_row = &curr_rgb[cy * row_bytes..(cy + 1) * row_bytes];
                        let d_row =
                            &mut out_chunk[(r as usize) * row_bytes..((r as usize) + 1) * row_bytes];
                        blend_rgb_row(p_row, c_row, prev_w, curr_w, denom, half_denom, d_row);

                        let src_p_mad = last_src_p.as_deref().map_or(0.0, |lp| row_rgb_mad(lp, p_row));
                        let src_c_mad = last_src_c.as_deref().map_or(0.0, |lc| row_rgb_mad(lc, c_row));
                        if let Some(ref mut prev_em) = last_emitted {
                            let natural_mad = src_p_mad.max(src_c_mad);
                            let excess = (row_rgb_mad(prev_em, d_row) - natural_mad).max(0.0);
                            max_excess_mad = max_excess_mad.max(excess);
                            prev_em.copy_from_slice(d_row);
                        } else {
                            last_emitted = Some(d_row.to_vec());
                        }
                        if let Some(ref mut lp) = last_src_p {
                            lp.copy_from_slice(p_row);
                        } else {
                            last_src_p = Some(p_row.to_vec());
                        }
                        if let Some(ref mut lc) = last_src_c {
                            lc.copy_from_slice(c_row);
                        } else {
                            last_src_c = Some(c_row.to_vec());
                        }
                    }
                }
                StitchBackground::Mirror {
                    bg_store,
                    compositor,
                } => {
                    let target = CompositeTarget::Mirror {
                        output_content_y_start: content_y,
                    };
                    let curr_comp = &mut self.feather_curr_buf[..chunk_bytes];
                    compositor.composite_rows(
                        prev_rgb,
                        prev_start + emitted,
                        chunk,
                        target,
                        bg_store,
                        out_chunk,
                    )?;
                    compositor.composite_rows(
                        curr_rgb,
                        curr_start + emitted,
                        chunk,
                        target,
                        bg_store,
                        curr_comp,
                    )?;
                    for r in 0..chunk {
                        let global_r = emitted + r;
                        let curr_w = global_r + 1;
                        let prev_w = denom - curr_w;
                        let off = (r as usize) * row_bytes;
                        let p_slice = &mut out_chunk[off..off + row_bytes];
                        let c_slice = &curr_comp[off..off + row_bytes];

                        // Measure and preserve unblended composited `src_p` BEFORE
                        // `blend_rgb_row_in_place` overwrites `p_slice` in place.
                        let src_p_mad = last_src_p.as_deref().map_or(0.0, |lp| row_rgb_mad(lp, p_slice));
                        let src_c_mad = last_src_c.as_deref().map_or(0.0, |lc| row_rgb_mad(lc, c_slice));
                        if let Some(ref mut lp) = last_src_p {
                            lp.copy_from_slice(p_slice);
                        } else {
                            last_src_p = Some(p_slice.to_vec());
                        }
                        if let Some(ref mut lc) = last_src_c {
                            lc.copy_from_slice(c_slice);
                        } else {
                            last_src_c = Some(c_slice.to_vec());
                        }

                        blend_rgb_row_in_place(p_slice, c_slice, prev_w, curr_w, denom, half_denom);

                        if let Some(ref mut prev_em) = last_emitted {
                            let natural_mad = src_p_mad.max(src_c_mad);
                            let excess = (row_rgb_mad(prev_em, p_slice) - natural_mad).max(0.0);
                            max_excess_mad = max_excess_mad.max(excess);
                            prev_em.copy_from_slice(p_slice);
                        } else {
                            last_emitted = Some(p_slice.to_vec());
                        }
                    }
                }
                StitchBackground::Solid {
                    bg_store,
                    compositor,
                    solid_rgb,
                } => {
                    let target = CompositeTarget::Solid { rgb: *solid_rgb };
                    let curr_comp = &mut self.feather_curr_buf[..chunk_bytes];
                    compositor.composite_rows(
                        prev_rgb,
                        prev_start + emitted,
                        chunk,
                        target,
                        bg_store,
                        out_chunk,
                    )?;
                    compositor.composite_rows(
                        curr_rgb,
                        curr_start + emitted,
                        chunk,
                        target,
                        bg_store,
                        curr_comp,
                    )?;
                    for r in 0..chunk {
                        let global_r = emitted + r;
                        let curr_w = global_r + 1;
                        let prev_w = denom - curr_w;
                        let off = (r as usize) * row_bytes;
                        let p_slice = &mut out_chunk[off..off + row_bytes];
                        let c_slice = &curr_comp[off..off + row_bytes];

                        let src_p_mad = last_src_p.as_deref().map_or(0.0, |lp| row_rgb_mad(lp, p_slice));
                        let src_c_mad = last_src_c.as_deref().map_or(0.0, |lc| row_rgb_mad(lc, c_slice));
                        if let Some(ref mut lp) = last_src_p {
                            lp.copy_from_slice(p_slice);
                        } else {
                            last_src_p = Some(p_slice.to_vec());
                        }
                        if let Some(ref mut lc) = last_src_c {
                            lc.copy_from_slice(c_slice);
                        } else {
                            last_src_c = Some(c_slice.to_vec());
                        }

                        blend_rgb_row_in_place(p_slice, c_slice, prev_w, curr_w, denom, half_denom);

                        if let Some(ref mut prev_em) = last_emitted {
                            let natural_mad = src_p_mad.max(src_c_mad);
                            let excess = (row_rgb_mad(prev_em, p_slice) - natural_mad).max(0.0);
                            max_excess_mad = max_excess_mad.max(excess);
                            prev_em.copy_from_slice(p_slice);
                        } else {
                            last_emitted = Some(p_slice.to_vec());
                        }
                    }
                }
            }

            self.strip_store.append_rows(out_chunk)?;
            emitted += chunk;
        }

        Ok(FeatherStats {
            max_excess_mad,
            last_emitted_row: last_emitted,
            last_src_p_row: last_src_p,
            last_src_c_row: last_src_c,
        })
    }

    /// Samples up to `SEAM_NEIGHBOR_PAIRS` adjacent row pairs in `prev_committed_rgb` immediately
    /// before `prev_emit_end`, returning `(mad_sum, pair_count, boundary_row)` strictly in-memory.
    fn sample_above_seam_neighbors(
        &mut self,
        prev_emit_end: u32,
        seam_start_content_y: u64,
    ) -> Result<(f64, u32, Option<Vec<u8>>), StitchError> {
        if prev_emit_end == 0 {
            return Ok((0.0, 0, None));
        }
        let max_rows = SEAM_NEIGHBOR_PAIRS + 1;
        let win_start = prev_emit_end.saturating_sub(max_rows);
        let win_rows = prev_emit_end - win_start;
        let row_bytes = self.row_bytes;
        let win_bytes = (win_rows as usize) * row_bytes;
        let prev_rgb = &self.state.as_ref().expect("state initialized").prev_committed_rgb;

        let rows_slice: &[u8] = match &mut self.background {
            StitchBackground::Crossfade => {
                &prev_rgb[(win_start as usize) * row_bytes..(prev_emit_end as usize) * row_bytes]
            }
            StitchBackground::Mirror {
                bg_store,
                compositor,
            } => {
                let content_y = seam_start_content_y.saturating_sub(u64::from(win_rows));
                let dst = &mut self.seam_neighbor_buf[..win_bytes];
                compositor.composite_rows(
                    prev_rgb,
                    win_start,
                    win_rows,
                    CompositeTarget::Mirror {
                        output_content_y_start: content_y,
                    },
                    bg_store,
                    dst,
                )?;
                dst
            }
            StitchBackground::Solid {
                bg_store,
                compositor,
                solid_rgb,
            } => {
                let dst = &mut self.seam_neighbor_buf[..win_bytes];
                compositor.composite_rows(
                    prev_rgb,
                    win_start,
                    win_rows,
                    CompositeTarget::Solid { rgb: *solid_rgb },
                    bg_store,
                    dst,
                )?;
                dst
            }
        };

        let mut mad_sum = 0.0f64;
        let pairs = win_rows.saturating_sub(1);
        for r in 0..pairs {
            let ra = &rows_slice[(r as usize) * row_bytes..((r as usize) + 1) * row_bytes];
            let rb = &rows_slice[((r as usize) + 1) * row_bytes..((r as usize) + 2) * row_bytes];
            mad_sum += f64::from(row_rgb_mad(ra, rb));
        }
        let last_off = ((win_rows - 1) as usize) * row_bytes;
        let boundary = rows_slice[last_off..last_off + row_bytes].to_vec();
        Ok((mad_sum, pairs, Some(boundary)))
    }

    /// Samples up to `SEAM_NEIGHBOR_PAIRS` adjacent row pairs in `active_rgb_scratch` starting at
    /// `after_start`, returning `(mad_sum, pair_count, exit_excess_mad)` strictly in-memory.
    #[allow(clippy::too_many_arguments)]
    fn sample_below_seam_neighbors(
        &mut self,
        after_start: u32,
        band_h: u32,
        after_content_y: u64,
        last_emitted_row: Option<&[u8]>,
        last_src_p_row: Option<&[u8]>,
        last_src_c_row: Option<&[u8]>,
        prev_exit_row: Option<&[u8]>,
    ) -> Result<(f64, u32, f32), StitchError> {
        if after_start >= band_h {
            return Ok((0.0, 0, 0.0));
        }
        let max_rows = SEAM_NEIGHBOR_PAIRS + 1;
        let win_rows = (band_h - after_start).min(max_rows);
        let row_bytes = self.row_bytes;
        let win_bytes = (win_rows as usize) * row_bytes;
        let curr_rgb = &self.active_rgb_scratch;

        let rows_slice: &[u8] = match &mut self.background {
            StitchBackground::Crossfade => {
                &curr_rgb[(after_start as usize) * row_bytes..((after_start + win_rows) as usize) * row_bytes]
            }
            StitchBackground::Mirror {
                bg_store,
                compositor,
            } => {
                let dst = &mut self.seam_neighbor_buf[..win_bytes];
                compositor.composite_rows(
                    curr_rgb,
                    after_start,
                    win_rows,
                    CompositeTarget::Mirror {
                        output_content_y_start: after_content_y,
                    },
                    bg_store,
                    dst,
                )?;
                dst
            }
            StitchBackground::Solid {
                bg_store,
                compositor,
                solid_rgb,
            } => {
                let dst = &mut self.seam_neighbor_buf[..win_bytes];
                compositor.composite_rows(
                    curr_rgb,
                    after_start,
                    win_rows,
                    CompositeTarget::Solid { rgb: *solid_rgb },
                    bg_store,
                    dst,
                )?;
                dst
            }
        };

        let curr_exit_row = &rows_slice[..row_bytes];
        let exit_mad = last_emitted_row.map_or(0.0, |prev_em| {
            let raw_exit = row_rgb_mad(prev_em, curr_exit_row);
            let src_p_mad = match (last_src_p_row, prev_exit_row) {
                (Some(lp), Some(pe)) => row_rgb_mad(lp, pe),
                _ => 0.0,
            };
            let src_c_mad = last_src_c_row.map_or(0.0, |lc| row_rgb_mad(lc, curr_exit_row));
            let natural_exit = src_p_mad.max(src_c_mad);
            (raw_exit - natural_exit).max(0.0)
        });
        let mut mad_sum = 0.0f64;
        let pairs = win_rows.saturating_sub(1);
        for r in 0..pairs {
            let ra = &rows_slice[(r as usize) * row_bytes..((r as usize) + 1) * row_bytes];
            let rb = &rows_slice[((r as usize) + 1) * row_bytes..((r as usize) + 2) * row_bytes];
            mad_sum += f64::from(row_rgb_mad(ra, rb));
        }
        Ok((mad_sum, pairs, exit_mad))
    }

    /// Computes `seam_jump_ratio` across a non-overlapping hard cut (either a `LowConfidenceGap`
    /// or a `delta >= band_h - MIN_OVERLAP_PX` jump) strictly in-memory.
    fn compute_hard_cut_jump_ratio(
        &mut self,
        band_h: u32,
        prev_written_row: u32,
        curr_start_row: u32,
    ) -> Result<f32, StitchError> {
        let top_h = self.crop.top_chrome_height();
        let unwritten = band_h.saturating_sub(prev_written_row);
        let cut_content_y =
            u64::from(self.strip_store.height().saturating_sub(top_h)) + u64::from(unwritten);
        let (above_sum, above_pairs, prev_last) =
            self.sample_above_seam_neighbors(band_h, cut_content_y)?;
        let (below_sum, below_pairs, cut_mad) = self.sample_below_seam_neighbors(
            curr_start_row,
            band_h,
            cut_content_y,
            prev_last.as_deref(),
            None,
            None,
            None,
        )?;
        let total_pairs = above_pairs + below_pairs;
        let mean_neighbor = if total_pairs == 0 {
            0.0
        } else {
            ((above_sum + below_sum) / (total_pairs as f64)) as f32
        };
        let ratio = cut_mad / mean_neighbor.max(1.0);
        debug_assert!(ratio.is_finite() && ratio >= 0.0);
        Ok(ratio)
    }

    /// Finalizes the stitched strip with optional bottom chrome (`crop.bottom..frame_height`)
    /// supplied as packed RGBA32.
    ///
    /// Fails fast **without** setting `FLAG_FINALIZED` if fewer than 2 frames were processed,
    /// no vertical scroll progression occurred (`NoScrollDetected`), or the video was
    /// predominantly unmatchable (`UnmatchableVideo`).
    pub fn finalize_rgba(
        self,
        bottom_chrome_rgba: Option<&[u8]>,
    ) -> Result<(S, StitchResult), StitchError> {
        self.finalize_interleaved(bottom_chrome_rgba, BYTES_PER_RGBA_PIXEL as usize)
    }

    /// Finalizes the stitched strip with optional bottom chrome supplied as packed RGB24.
    pub fn finalize_rgb24(
        self,
        bottom_chrome_rgb: Option<&[u8]>,
    ) -> Result<(S, StitchResult), StitchError> {
        self.finalize_interleaved(bottom_chrome_rgb, BYTES_PER_RGB_PIXEL as usize)
    }

    fn finalize_interleaved(
        mut self,
        bottom_chrome: Option<&[u8]>,
        channels: usize,
    ) -> Result<(S, StitchResult), StitchError> {
        if self.frames_processed < 2 {
            return Err(StitchError::InsufficientFramesInTrimRange {
                frame_count: self.frames_processed,
            });
        }

        let bottom_h = self.crop.bottom_chrome_height() as usize;
        let expected_bottom_bytes =
            u64::from(self.dims.width()) * (bottom_h as u64) * (channels as u64);
        let bottom_slice = match bottom_chrome {
            Some(bytes) => {
                let actual = bytes.len() as u64;
                if actual != expected_bottom_bytes {
                    return Err(StitchError::InvalidBufferLength {
                        expected: expected_bottom_bytes,
                        actual,
                    });
                }
                bytes
            }
            None => {
                if bottom_h > 0 {
                    return Err(StitchError::InvalidBufferLength {
                        expected: expected_bottom_bytes,
                        actual: 0,
                    });
                }
                &[]
            }
        };

        // Flush any uncommitted positive high-water peak frame before evaluating match quality.
        self.flush_pending_peak()?;

        // Validate match quality BEFORE spilling final deferred tail, bottom chrome, and sealing FLAG_FINALIZED.
        if self.confident_matches == 0 && self.gap_count == 0 {
            return Err(StitchError::NoScrollDetected);
        }
        let total_transitions = u64::from(self.confident_matches) + u64::from(self.gap_count);
        if self.confident_matches == 0 || u64::from(self.gap_count) * 2 > total_transitions {
            return Err(StitchError::UnmatchableVideo {
                confident_matches: self.confident_matches,
                gap_count: self.gap_count,
            });
        }

        // Spill remaining deferred tail of prev_committed_rgb [prev_written_row .. band_h).
        let (prev_written_row, tail_rows) = {
            let st = self.state.as_ref().expect("state initialized");
            (
                st.prev_written_row,
                self.crop.active_height().saturating_sub(st.prev_written_row),
            )
        };
        let final_projected_height = self
            .strip_store
            .height()
            .checked_add(tail_rows)
            .and_then(|h| h.checked_add(self.crop.bottom_chrome_height()))
            .ok_or_else(|| {
                let limits = self.strip_store.limits();
                StitchError::OutputLimitExceeded {
                    height: u32::MAX,
                    max_height: limits.max_height_px,
                    projected_bytes: u64::MAX,
                    max_bytes: limits.max_bytes,
                }
            })?;
        self.validate_projected_total_height(final_projected_height)?;

        self.spill_prev_rows(prev_written_row, tail_rows)?;

        if bottom_h > 0 {
            self.append_interleaved_rows(bottom_slice, bottom_h, channels)?;
        }

        let meta = self.strip_store.finalize()?;

        let mean_confidence = if self.seams.is_empty() {
            0.0
        } else {
            let sum: f64 = self.seams.iter().map(|s| f64::from(s.confidence)).sum();
            (sum / self.seams.len() as f64) as f32
        };

        let stats = StitchStats {
            frames_processed: self.frames_processed,
            frames_skipped: self.frames_skipped,
            confident_matches: self.confident_matches,
            gap_count: self.gap_count,
            upward_corrections: self.upward_corrections,
            output_width: meta.width.get(),
            output_height: meta.height.get(),
            strip_bytes_written: meta.total_bytes,
            mean_confidence,
        };

        let result = StitchResult {
            stitched_width: meta.width.get(),
            stitched_height: meta.height.get(),
            seams: self.seams,
            trace: self.trace,
            stats,
        };

        Ok((self.strip_store.into_inner(), result))
    }

    /// Converts `row_count` interleaved rows into RGB24 and appends them in chunks bounded by
    /// `self.active_rgb_scratch.len()`.
    fn append_interleaved_rows(
        &mut self,
        src: &[u8],
        row_count: usize,
        channels: usize,
    ) -> Result<(), StitchError> {
        let width = self.dims.width() as usize;
        let src_row_bytes = width * channels;
        let dst_row_bytes = width * (BYTES_PER_RGB_PIXEL as usize);
        let max_chunk_rows = (self.active_rgb_scratch.len() / dst_row_bytes).max(1);

        let mut offset_rows = 0usize;
        while offset_rows < row_count {
            let chunk_rows = (row_count - offset_rows).min(max_chunk_rows);
            let src_slice =
                &src[offset_rows * src_row_bytes..(offset_rows + chunk_rows) * src_row_bytes];
            let dst_slice = &mut self.active_rgb_scratch[..chunk_rows * dst_row_bytes];
            copy_interleaved_to_rgb24(src_slice, channels, dst_slice);
            self.strip_store.append_rows(dst_slice)?;
            offset_rows += chunk_rows;
        }
        Ok(())
    }
}

#[inline]
fn row_rgb_sad(a: &[u8], b: &[u8]) -> u64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0u64;
    for (&pa, &pb) in a.iter().zip(b.iter()) {
        sum += u64::from(pa.abs_diff(pb));
    }
    sum
}

#[inline]
fn row_rgb_mad(a: &[u8], b: &[u8]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    (row_rgb_sad(&a[..len], &b[..len]) as f64 / len as f64) as f32
}

#[inline]
fn blend_rgb_row(
    prev_row: &[u8],
    curr_row: &[u8],
    prev_w: u32,
    curr_w: u32,
    denom: u32,
    half_denom: u32,
    dst_row: &mut [u8],
) {
    for ((&p, &c), d) in prev_row
        .iter()
        .zip(curr_row.iter())
        .zip(dst_row.iter_mut())
    {
        *d = ((prev_w * u32::from(p) + curr_w * u32::from(c) + half_denom) / denom) as u8;
    }
}

#[inline]
fn blend_rgb_row_in_place(
    prev_and_dst: &mut [u8],
    curr_row: &[u8],
    prev_w: u32,
    curr_w: u32,
    denom: u32,
    half_denom: u32,
) {
    for (p, &c) in prev_and_dst.iter_mut().zip(curr_row.iter()) {
        *p = ((prev_w * u32::from(*p) + curr_w * u32::from(c) + half_denom) / denom) as u8;
    }
}

fn copy_interleaved_to_rgb24(src: &[u8], channels: usize, dst: &mut [u8]) {
    if channels == BYTES_PER_RGB_PIXEL as usize {
        dst.copy_from_slice(src);
    } else {
        debug_assert_eq!(channels, BYTES_PER_RGBA_PIXEL as usize);
        for (px_in, px_out) in src
            .as_chunks::<{ BYTES_PER_RGBA_PIXEL as usize }>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<{ BYTES_PER_RGB_PIXEL as usize }>().0.iter_mut())
        {
            px_out[0] = px_in[0];
            px_out[1] = px_in[1];
            px_out[2] = px_in[2];
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CleanerSide {
    Prev,
    Curr,
}

#[derive(Debug, Clone, Copy)]
struct ScrollbarRowCandidate {
    diff_min_x: usize,
    diff_max_x: usize,
    diff_count: usize,
    row_dist_prev: u64,
    row_dist_curr: u64,
    cleaner: Option<CleanerSide>,
}

#[derive(Debug, Clone, Copy)]
enum ScrollbarRowEval {
    /// Context band `[ref_x0 .. strip_x0)` disagreed or wide left-anchored UI differences rejected.
    Excluded,
    /// Context band agreed and `diff_count == 0` in `[strip_x0 .. width)` (eligible for tip AA halo).
    AlignedNoDiff,
    /// Context band agreed with localized right-edge differences in `[strip_x0 .. width)`.
    Candidate(ScrollbarRowCandidate),
}

#[derive(Debug, Clone, Copy)]
struct ScrollbarStripGeom {
    width: usize,
    row_bytes: usize,
    strip_x0: usize,
    delta: usize,
    overlap: usize,
}

#[derive(Debug, Clone, Copy)]
struct ActiveScrollbarRun {
    start_y: usize,
    end_y: usize,
    cleaner: CleanerSide,
    prev_min_x: usize,
    prev_max_x: usize,
    run_min_x: usize,
    run_max_x: usize,
    dist_prev: u64,
    dist_curr: u64,
    total_diff_pixels: u64,
}

#[inline]
fn max_channel_diff(a: &[u8], b: &[u8]) -> u8 {
    a[0].abs_diff(b[0])
        .max(a[1].abs_diff(b[1]))
        .max(a[2].abs_diff(b[2]))
}

#[inline]
fn l1_rgb_diff(px: &[u8], reference: [u8; 3]) -> u64 {
    u64::from(px[0].abs_diff(reference[0]))
        + u64::from(px[1].abs_diff(reference[1]))
        + u64::from(px[2].abs_diff(reference[2]))
}

/// Computes the per-row clean reference color from immediate agreeing (`max_channel_diff < 16`)
/// flanking columns on either side of `[diff_min_x ..= diff_max_x]` inside `[strip_x0 .. width)`,
/// falling back to `[ref_x0 .. strip_x0)` only when no agreeing strip flanking columns exist.
fn compute_flanking_ref_rgb(
    prev_row: &[u8],
    curr_row: &[u8],
    ref_x0: usize,
    strip_x0: usize,
    width: usize,
    diff_min_x: usize,
    diff_max_x: usize,
) -> [u8; 3] {
    let mut sum = [0u64; 3];
    let mut samples = 0u64;

    // Up to 2 immediate agreeing columns left of `diff_min_x` within `[strip_x0 .. diff_min_x)`.
    let mut left_found = 0usize;
    for x in (strip_x0..diff_min_x).rev() {
        let off = x * 3;
        let p = &prev_row[off..off + 3];
        let c = &curr_row[off..off + 3];
        if max_channel_diff(p, c) < SCROLLBAR_DIFF_THRESHOLD {
            sum[0] += u64::from(p[0]) + u64::from(c[0]);
            sum[1] += u64::from(p[1]) + u64::from(c[1]);
            sum[2] += u64::from(p[2]) + u64::from(c[2]);
            samples += 2;
            left_found += 1;
            if left_found == 2 {
                break;
            }
        }
    }

    // Up to 2 immediate agreeing columns right of `diff_max_x` within `(diff_max_x .. width)`.
    let mut right_found = 0usize;
    for x in (diff_max_x + 1)..width {
        let off = x * 3;
        let p = &prev_row[off..off + 3];
        let c = &curr_row[off..off + 3];
        if max_channel_diff(p, c) < SCROLLBAR_DIFF_THRESHOLD {
            sum[0] += u64::from(p[0]) + u64::from(c[0]);
            sum[1] += u64::from(p[1]) + u64::from(c[1]);
            sum[2] += u64::from(p[2]) + u64::from(c[2]);
            samples += 2;
            right_found += 1;
            if right_found == 2 {
                break;
            }
        }
    }

    // Fallback to `[ref_x0 .. strip_x0)` only when no agreeing strip flanking columns exist.
    if samples == 0 {
        for x in ref_x0..strip_x0 {
            let off = x * 3;
            let p = &prev_row[off..off + 3];
            let c = &curr_row[off..off + 3];
            sum[0] += u64::from(p[0]) + u64::from(c[0]);
            sum[1] += u64::from(p[1]) + u64::from(c[1]);
            sum[2] += u64::from(p[2]) + u64::from(c[2]);
            samples += 2;
        }
    }

    if samples == 0 {
        return [0, 0, 0];
    }
    let half = samples / 2;
    [
        ((sum[0] + half) / samples) as u8,
        ((sum[1] + half) / samples) as u8,
        ((sum[2] + half) / samples) as u8,
    ]
}

#[inline]
fn scrub_row_span(
    p_row: &mut [u8],
    c_row: &mut [u8],
    x0: usize,
    x1: usize,
    copy_prev_to_curr: bool,
) {
    for x in x0..=x1 {
        let off = x * 3;
        if max_channel_diff(&p_row[off..off + 3], &c_row[off..off + 3])
            >= SCROLLBAR_HALO_DIFF_THRESHOLD
        {
            if copy_prev_to_curr {
                c_row[off..off + 3].copy_from_slice(&p_row[off..off + 3]);
            } else {
                p_row[off..off + 3].copy_from_slice(&c_row[off..off + 3]);
            }
        }
    }
}

fn flush_scrollbar_run(
    run: ActiveScrollbarRun,
    evals: &[ScrollbarRowEval],
    prev_rgb: &mut [u8],
    curr_rgb: &mut [u8],
    geom: ScrollbarStripGeom,
) {
    let run_len = run.end_y - run.start_y;
    if run_len < MIN_SCROLLBAR_RUN_ROWS {
        return;
    }
    let decision_margin = run
        .total_diff_pixels
        .saturating_mul(SCROLLBAR_DECISION_MARGIN);
    if run.dist_prev.abs_diff(run.dist_curr) <= decision_margin {
        return;
    }
    let copy_prev_to_curr = match run.cleaner {
        CleanerSide::Prev => true,
        CleanerSide::Curr => false,
    };

    // 1. Scrub run rows: every differing pixel plus horizontal 1-px AA halo in `[strip_x0 .. width)`.
    for (curr_y, eval) in evals.iter().enumerate().take(run.end_y).skip(run.start_y) {
        let ScrollbarRowEval::Candidate(cand) = *eval else {
            continue;
        };
        let prev_y = geom.delta + curr_y;
        let p_row = &mut prev_rgb[prev_y * geom.row_bytes..(prev_y + 1) * geom.row_bytes];
        let c_row = &mut curr_rgb[curr_y * geom.row_bytes..(curr_y + 1) * geom.row_bytes];
        let x0 = cand.diff_min_x.saturating_sub(1).max(geom.strip_x0);
        let x1 = (cand.diff_max_x + 1).min(geom.width - 1);
        scrub_row_span(p_row, c_row, x0, x1, copy_prev_to_curr);
    }

    // 2. Scrub 1..=2 vertical tip AA halo rows immediately above and below the run
    //    (strictly within `[0 .. overlap)` and `[strip_x0 .. width)`, only on AlignedNoDiff rows).
    let tip_x0 = run.run_min_x.saturating_sub(1).max(geom.strip_x0);
    let tip_x1 = (run.run_max_x + 1).min(geom.width - 1);

    for step in 1..=SCROLLBAR_TIP_HALO_ROWS {
        let Some(tip_y) = run.start_y.checked_sub(step) else {
            break;
        };
        if !matches!(evals[tip_y], ScrollbarRowEval::AlignedNoDiff) {
            break;
        }
        let prev_y = geom.delta + tip_y;
        let p_row = &mut prev_rgb[prev_y * geom.row_bytes..(prev_y + 1) * geom.row_bytes];
        let c_row = &mut curr_rgb[tip_y * geom.row_bytes..(tip_y + 1) * geom.row_bytes];
        scrub_row_span(p_row, c_row, tip_x0, tip_x1, copy_prev_to_curr);
    }

    for step in 0..SCROLLBAR_TIP_HALO_ROWS {
        let tip_y = run.end_y + step;
        if tip_y >= geom.overlap || !matches!(evals[tip_y], ScrollbarRowEval::AlignedNoDiff) {
            break;
        }
        let prev_y = geom.delta + tip_y;
        let p_row = &mut prev_rgb[prev_y * geom.row_bytes..(prev_y + 1) * geom.row_bytes];
        let c_row = &mut curr_rgb[tip_y * geom.row_bytes..(tip_y + 1) * geom.row_bytes];
        scrub_row_span(p_row, c_row, tip_x0, tip_x1, copy_prev_to_curr);
    }
}

/// Scrubs transient right-edge vertical scrollbar capsules in-place across the overlapping region
/// `prev[delta .. delta + overlap)` and `curr[0 .. overlap)` strictly within the rightmost `2.5%`
/// strip (`strip_w <= roi_margin`).
///
/// Leaves `0` pixels modified when `roi_margin < 6` (`width < 120`), when `prev` and `curr` agree
/// inside the strip (full-bleed photos, scrolling right-edge UI accents), or when differences fail
/// context-agreement, localization, vertical run-length, or clean-side margin checks.
fn scrub_scrollbar_overlap(
    prev_rgb: &mut [u8],
    curr_rgb: &mut [u8],
    width: usize,
    roi_margin: usize,
    delta: usize,
    overlap: usize,
) {
    if roi_margin < SCROLLBAR_MIN_MARGIN_PX || overlap < MIN_SCROLLBAR_RUN_ROWS {
        return;
    }
    let strip_w = (width / 40)
        .clamp(SCROLLBAR_STRIP_MIN_PX, SCROLLBAR_STRIP_MAX_PX)
        .min(roi_margin);
    let strip_x0 = width - strip_w;
    let ref_x0 = strip_x0.saturating_sub(SCROLLBAR_REF_LEFT_CONTEXT_PX);
    let row_bytes = width * (BYTES_PER_RGB_PIXEL as usize);
    debug_assert!(prev_rgb.len() >= (delta + overlap) * row_bytes);
    debug_assert!(curr_rgb.len() >= overlap * row_bytes);

    let ref_b0 = ref_x0 * 3;
    let ref_b1 = strip_x0 * 3;

    // Phase 1: Per-row candidate detection, immediate agreeing flanking reference, and polarity.
    let mut evals = Vec::with_capacity(overlap);
    for curr_y in 0..overlap {
        let prev_y = delta + curr_y;
        let p_row = &prev_rgb[prev_y * row_bytes..(prev_y + 1) * row_bytes];
        let c_row = &curr_rgb[curr_y * row_bytes..(curr_y + 1) * row_bytes];

        let ref_mean_diff = row_rgb_mad(&p_row[ref_b0..ref_b1], &c_row[ref_b0..ref_b1]);
        if ref_mean_diff > SCROLLBAR_REF_MAX_DIFF {
            evals.push(ScrollbarRowEval::Excluded);
            continue;
        }

        let mut diff_min_x = usize::MAX;
        let mut diff_max_x = 0usize;
        let mut diff_count = 0usize;
        for x in strip_x0..width {
            let off = x * 3;
            if max_channel_diff(&p_row[off..off + 3], &c_row[off..off + 3])
                >= SCROLLBAR_DIFF_THRESHOLD
            {
                if diff_min_x == usize::MAX {
                    diff_min_x = x;
                }
                diff_max_x = x;
                diff_count += 1;
            }
        }

        if diff_count == 0 {
            evals.push(ScrollbarRowEval::AlignedNoDiff);
            continue;
        }

        // Reject rows where differing pixels start at `strip_x0` and span > 75% of `strip_w`.
        if diff_min_x == strip_x0 && (diff_max_x - strip_x0 + 1) * 4 > strip_w * 3 {
            evals.push(ScrollbarRowEval::Excluded);
            continue;
        }

        let ref_rgb = compute_flanking_ref_rgb(
            p_row, c_row, ref_x0, strip_x0, width, diff_min_x, diff_max_x,
        );

        let mut row_dist_prev = 0u64;
        let mut row_dist_curr = 0u64;
        for x in diff_min_x..=diff_max_x {
            let off = x * 3;
            let p_px = &p_row[off..off + 3];
            let c_px = &c_row[off..off + 3];
            if max_channel_diff(p_px, c_px) >= SCROLLBAR_DIFF_THRESHOLD {
                row_dist_prev += l1_rgb_diff(p_px, ref_rgb);
                row_dist_curr += l1_rgb_diff(c_px, ref_rgb);
            }
        }

        let row_margin = (diff_count as u64).saturating_mul(SCROLLBAR_ROW_AMBIGUITY_MARGIN);
        let cleaner = if row_dist_prev.abs_diff(row_dist_curr) <= row_margin {
            None
        } else if row_dist_prev < row_dist_curr {
            Some(CleanerSide::Prev)
        } else {
            Some(CleanerSide::Curr)
        };

        evals.push(ScrollbarRowEval::Candidate(ScrollbarRowCandidate {
            diff_min_x,
            diff_max_x,
            diff_count,
            row_dist_prev,
            row_dist_curr,
            cleaner,
        }));
    }

    // Phase 2: Group consecutive polarity-consistent runs and scrub validated capsules in-place.
    let geom = ScrollbarStripGeom {
        width,
        row_bytes,
        strip_x0,
        delta,
        overlap,
    };
    let mut active_run: Option<ActiveScrollbarRun> = None;

    for (curr_y, &eval) in evals.iter().enumerate() {
        let ScrollbarRowEval::Candidate(cand) = eval else {
            if let Some(run) = active_run.take() {
                flush_scrollbar_run(run, &evals, prev_rgb, curr_rgb, geom);
            }
            continue;
        };
        let Some(cleaner) = cand.cleaner else {
            if let Some(run) = active_run.take() {
                flush_scrollbar_run(run, &evals, prev_rgb, curr_rgb, geom);
            }
            continue;
        };

        let can_extend = active_run.as_ref().is_some_and(|run| {
            run.cleaner == cleaner
                && run.prev_min_x <= cand.diff_max_x + 1
                && cand.diff_min_x <= run.prev_max_x + 1
        });

        if can_extend {
            let run = active_run.as_mut().expect("checked above");
            run.end_y = curr_y + 1;
            run.prev_min_x = cand.diff_min_x;
            run.prev_max_x = cand.diff_max_x;
            run.run_min_x = run.run_min_x.min(cand.diff_min_x);
            run.run_max_x = run.run_max_x.max(cand.diff_max_x);
            run.dist_prev += cand.row_dist_prev;
            run.dist_curr += cand.row_dist_curr;
            run.total_diff_pixels += cand.diff_count as u64;
        } else {
            if let Some(run) = active_run.take() {
                flush_scrollbar_run(run, &evals, prev_rgb, curr_rgb, geom);
            }
            active_run = Some(ActiveScrollbarRun {
                start_y: curr_y,
                end_y: curr_y + 1,
                cleaner,
                prev_min_x: cand.diff_min_x,
                prev_max_x: cand.diff_max_x,
                run_min_x: cand.diff_min_x,
                run_max_x: cand.diff_max_x,
                dist_prev: cand.row_dist_prev,
                dist_curr: cand.row_dist_curr,
                total_diff_pixels: cand.diff_count as u64,
            });
        }
    }

    if let Some(run) = active_run.take() {
        flush_scrollbar_run(run, &evals, prev_rgb, curr_rgb, geom);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::*;
    use crate::background::{StaticBgLuma, build_rgb_median_background};
    use crate::chrome::rgb_to_roi_downscaled_luma;
    use crate::store::{FLAG_FINALIZED, MemStore, StripHeader};

    /// Builds a deterministic non-repeating 2D RGB24 page so every vertical window has a unique
    /// fingerprint and high NCC only at its true offset.
    fn make_unique_rgb_page(width: usize, page_height: usize, mut rng: u64) -> Vec<u8> {
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut page = vec![240u8; width * page_height * 3];
        let tile_w = 8usize;
        let tile_h = 8usize;
        for ty in 0..page_height.div_ceil(tile_h) {
            let y0 = ty * tile_h;
            let y1 = (y0 + tile_h).min(page_height);
            for tx in 0..width.div_ceil(tile_w) {
                let x0 = tx * tile_w;
                let x1 = (x0 + tile_w).min(width);
                let r = (next() & 0xff) as u8;
                let g = (next() & 0xff) as u8;
                let b = (next() & 0xff) as u8;
                for yy in y0..y1 {
                    for xx in x0..x1 {
                        let idx = (yy * width + xx) * 3;
                        page[idx] = r;
                        page[idx + 1] = g;
                        page[idx + 2] = b;
                    }
                }
            }
        }
        page
    }

    fn make_solid_chrome_rgb(width: usize, height: usize, rgb: [u8; 3]) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height * 3);
        for _ in 0..(width * height) {
            out.extend_from_slice(&rgb);
        }
        out
    }

    fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity((rgb.len() / 3) * 4);
        for px in rgb.as_chunks::<3>().0 {
            out.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        out
    }

    fn slice_page_rgb(page: &[u8], width: usize, y: usize, rows: usize) -> Vec<u8> {
        let stride = width * 3;
        page[y * stride..(y + rows) * stride].to_vec()
    }

    fn compose_full_frame_rgb(
        top_chrome: &[u8],
        active_band: &[u8],
        bottom_chrome: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(top_chrome.len() + active_band.len() + bottom_chrome.len());
        out.extend_from_slice(top_chrome);
        out.extend_from_slice(active_band);
        out.extend_from_slice(bottom_chrome);
        out
    }

    fn read_all_strip_pixels(backing: MemStore) -> (u32, u32, Vec<u8>) {
        let mut reader = RgbStripStore::open_finalized(backing).expect("strip store finalized");
        let w = reader.width();
        let h = reader.height();
        let mut pixels = vec![0u8; (w as usize) * (h as usize) * 3];
        reader.read_rows(0, h, &mut pixels).unwrap();
        (w, h, pixels)
    }

    fn assert_store_unfinalized(backing: &MemStore) {
        assert!(backing.as_slice().len() >= 32);
        let raw: [u8; 32] = backing.as_slice()[0..32].try_into().unwrap();
        let hdr = StripHeader::decode(&raw).expect("valid unfinalized header");
        assert_eq!(hdr.flags & FLAG_FINALIZED, 0);
        assert!(matches!(
            RgbStripStore::open_finalized(backing.clone()),
            Err(StitchError::CorruptStripStore(_))
        ));
    }

    fn assert_trace_rle_invariant(res: &StitchResult) {
        let sum: u32 = res.trace.iter().map(|t| t.repeat_count).sum();
        assert_eq!(
            sum, res.stats.frames_processed,
            "trace RLE sum(repeat_count) must equal frames_processed"
        );
        for s in &res.seams {
            assert!(
                s.seam_jump_ratio.is_finite() && s.seam_jump_ratio >= 0.0,
                "seam_jump_ratio must be finite non-negative, got {}",
                s.seam_jump_ratio
            );
            assert!(s.runner_up_confidence.is_finite());
        }
    }

    #[test]
    fn steady_downward_scroll_with_chrome_is_pixel_perfect() {
        let width = 120usize;
        let top_h = 30usize;
        let band_h = 160usize;
        let bottom_h = 24usize;
        let frame_h = top_h + band_h + bottom_h;

        let dims = FrameDims::new(width as u32, frame_h as u32).unwrap();
        let crop = CropBand::new(top_h as u32, (top_h + band_h) as u32, frame_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1000, 0x1001);
        let top_rgb = make_solid_chrome_rgb(width, top_h, [10, 20, 30]);
        let bot_rgb = make_solid_chrome_rgb(width, bottom_h, [40, 50, 60]);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        let frame0_rgba = rgb_to_rgba(&compose_full_frame_rgb(
            &top_rgb,
            &slice_page_rgb(&page, width, 0, band_h),
            &bot_rgb,
        ));
        stitcher.push_initial_frame_rgba(&frame0_rgba, 0).unwrap();

        // band_h = 160 -> target_stride = 72; steps of 40px commit at 80, 160, and final flush at 200 (3 seams).
        let offsets = [40usize, 80, 120, 160, 200];
        for (i, &sy) in offsets.iter().enumerate() {
            let band_rgba = rgb_to_rgba(&slice_page_rgb(&page, width, sy, band_h));
            stitcher
                .push_active_band_rgba(&band_rgba, ((i + 1) as u64) * 33_333)
                .unwrap();
        }

        let bot_rgba = rgb_to_rgba(&bot_rgb);
        let (store, res) = stitcher.finalize_rgba(Some(&bot_rgba)).unwrap();
        assert_trace_rle_invariant(&res);

        let expected_h = top_h + band_h + 200 + bottom_h;
        assert_eq!(res.stitched_width, width as u32);
        assert_eq!(res.stitched_height, expected_h as u32);
        assert_eq!(res.stats.confident_matches, 3);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.seams.len(), 3);

        let (w, h, pixels) = read_all_strip_pixels(store);
        assert_eq!((w as usize, h as usize), (width, expected_h));

        let mut expected_pixels = Vec::new();
        expected_pixels.extend_from_slice(&top_rgb);
        expected_pixels.extend_from_slice(&slice_page_rgb(&page, width, 0, band_h + 200));
        expected_pixels.extend_from_slice(&bot_rgb);
        assert_eq!(pixels, expected_pixels);
    }

    #[test]
    fn real_footage_600_frame_5_swipe_trace_produces_few_seams_and_rle_pauses() {
        let width = 120usize;
        let band_h = 240usize; // target_stride = 108, pause_min = 60, max_stride = 168
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 2000, 0x600F_007A);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        // Build a 600-frame 5-swipe trace (~100px per swipe, 25 frames/swipe + 95 paused frames between swipes).
        // Total scroll = 5 * 100 = 500 px (~2.1x band_h).
        // v1 (24px threshold) would emit ~21+ seams; v2 large-stride + pause commits emit only 5 seams!
        let mut positions = Vec::with_capacity(600);
        let mut y = 0usize;
        positions.push(y);
        for _swipe in 0..5 {
            // 25 smooth frames advancing 4px each = 100px swipe (between pause_min=60 and target=108).
            for _ in 0..25 {
                y += 4;
                positions.push(y);
            }
            // 95 stationary paused frames -> sharp paused frame committed after 2 static frames,
            // remaining 93 paused frames RLE-compressed into 1 trace entry!
            for _ in 0..95 {
                positions.push(y);
            }
        }
        positions.truncate(600);
        let final_y = *positions.last().unwrap();

        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, positions[0], band_h), 0)
            .unwrap();
        for (i, &py) in positions.iter().enumerate().skip(1) {
            stitcher
                .push_active_band_rgb24(
                    &slice_page_rgb(&page, width, py, band_h),
                    (i as u64) * 16_667,
                )
                .unwrap();
        }

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.frames_processed, 600);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + final_y) as u32);
        assert!(
            (4..=6).contains(&res.seams.len()),
            "expected 4..=6 seams across 5 swipes, got {}",
            res.seams.len()
        );
        // RLE should compress the 600 frames into far fewer trace entries!
        assert!(
            res.trace.len() < 200,
            "expected RLE trace compression, got {} entries for 600 frames",
            res.trace.len()
        );
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + final_y));
    }

    #[test]
    fn white_line_touching_crop_bottom_never_stamps_into_stitched_interior() {
        let width = 120usize;
        let band_h = 200usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // High-contrast dark-mode textured scrolling content (strictly <= 180 on all channels,
        // strong luminance contrast between dark background ~18 and bright-gray text/tiles ~175)
        // so a pure white [255, 255, 255] 2-px bottom divider touching crop.bottom is unmistakably
        // detectable if it ever leaks into the stitched interior!
        let mut page = make_unique_rgb_page(width, 1400, 0xBEEF_4242);
        for px in page.as_chunks_mut::<3>().0 {
            // Preserve correlated high luminance contrast (range 15..=175).
            let v = if px[0] > 128 { 165 } else { 20 };
            px[0] = v + (px[0] % 15);
            px[1] = v + (px[1] % 15);
            px[2] = v + (px[2] % 15);
        }

        let make_frame_with_white_bottom = |sy: usize| -> Vec<u8> {
            let mut band = slice_page_rgb(&page, width, sy, band_h);
            // Paint bright pure white 2-px horizontal divider at the very bottom rows (band_h-2..band_h).
            let stride = width * 3;
            band[(band_h - 2) * stride..band_h * stride].fill(255);
            band
        };

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&make_frame_with_white_bottom(0), 0)
            .unwrap();

        let offsets = [90usize, 180, 270, 360, 450];
        for (i, &sy) in offsets.iter().enumerate() {
            stitcher
                .push_active_band_rgb24(&make_frame_with_white_bottom(sy), (i as u64 + 1) * 33_000)
                .unwrap();
        }

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.gap_count, 0);
        assert!(res.seams.len() >= 4);

        let (w, h, pixels) = read_all_strip_pixels(store);
        let stride = (w as usize) * 3;
        // Every interior row (0 .. h - 2) MUST have ZERO pure-white divider pixels!
        for y in 0..(h as usize - 2) {
            let row = &pixels[y * stride..(y + 1) * stride];
            let white_bytes = row.iter().filter(|&&b| b >= 240).count();
            assert_eq!(
                white_bytes, 0,
                "white bottom-edge divider leaked into stitched interior at row y={y} (total h={h})"
            );
        }
        // Only the very final 2 rows of the final frame retain the bottom divider.
        let last_row = &pixels[(h as usize - 1) * stride..(h as usize) * stride];
        assert!(last_row.iter().all(|&b| b == 255));
    }

    #[test]
    fn static_photo_background_succeeds_across_crossfade_mirror_and_solid_modes() {
        let width = 160usize;
        let band_h = 260usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // Textured scenic photo wallpaper.
        let mut wallpaper = vec![0u8; width * band_h * 3];
        for y in 0..band_h {
            for x in 0..width {
                let idx = (y * width + x) * 3;
                let grad = (y * 130 / band_h) as i32;
                let wave = (((x * 11 + y * 5) % 52) as i32) - 26;
                wallpaper[idx] = (55 + grad + wave).clamp(15, 215) as u8;
                wallpaper[idx + 1] = (70 + grad - wave / 2).clamp(15, 215) as u8;
                wallpaper[idx + 2] = (95 + grad + wave / 3).clamp(15, 215) as u8;
            }
        }

        let render_frame = |scroll_y: usize| -> Vec<u8> {
            let mut frame = wallpaper.clone();
            let card_pitch = 130usize;
            let card_h = 42usize;
            for y in 0..band_h {
                let doc_y = scroll_y + y;
                let card_id = (doc_y / card_pitch) as u32;
                let local_y = doc_y % card_pitch;
                if local_y >= card_h {
                    continue;
                }
                let span_w = (width * (40 + ((card_id.wrapping_mul(37) % 24) as usize))) / 100;
                let x0 = (width / 10)
                    + ((card_id.wrapping_mul(53) as usize)
                        % width.saturating_sub(span_w + width / 5).max(1));
                let x1 = (x0 + span_w).min(width - width / 12);
                for x in x0..x1 {
                    let idx = (y * width + x) * 3;
                    let is_text = (local_y % 11) >= 3
                        && (local_y % 11) <= 7
                        && (((x as u32).wrapping_mul(13) ^ card_id.wrapping_mul(71)) & 7) < 4;
                    if is_text {
                        frame[idx..idx + 3].copy_from_slice(&[18, 22, 30]);
                    } else {
                        frame[idx..idx + 3].copy_from_slice(&[246, 246, 250]);
                    }
                }
            }
            frame
        };

        // Learn StaticBgBand from 10 probe frames.
        let probe_rgb: Vec<Vec<u8>> = (0..10).map(|i| render_frame(i * 45)).collect();
        let mut layout_opt = None;
        let mut luma_frames = Vec::new();
        for rgb in &probe_rgb {
            let (layout, luma) = rgb_to_roi_downscaled_luma(rgb, dims).unwrap();
            layout_opt = Some(layout);
            luma_frames.push(luma);
        }
        let luma_refs: Vec<&[u8]> = luma_frames.iter().map(Vec::as_slice).collect();
        let bg_luma =
            StaticBgLuma::from_probe_frames(layout_opt.unwrap(), band_h as u32, &luma_refs, 9)
                .unwrap();
        let bg_band = bg_luma.slice_crop_band(crop).unwrap();
        assert!(bg_band.is_detected());

        // Build full-res bg_median store from 5 probe frames.
        let mut probe_bg_store = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width as u32).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        for f in probe_rgb.iter().take(5) {
            probe_bg_store.append_rows(f).unwrap();
        }
        probe_bg_store.finalize().unwrap();
        let (bg_median_store, bg_med_res) =
            build_rgb_median_background(&mut probe_bg_store, MemStore::new(), band_h as u32, 5)
                .unwrap();
        let bg_median_backing = bg_median_store.into_inner();

        let scroll_offsets = [0usize, 120, 240, 360, 480];

        // 1. Crossfade mode (uses wide static-bg feathering).
        {
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                StitchBackground::<MemStore>::Crossfade,
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_frame(scroll_offsets[0]), 0)
                .unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_frame(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 480) as u32);
            // Wide static-bg crossfade feathering (> 16 rows) engaged!
            assert!(
                res.seams.iter().all(|seam| seam.feather_rows > 16),
                "expected wide static-bg crossfade feathering, got {:?}",
                res.seams.iter().map(|s| s.feather_rows).collect::<Vec<_>>()
            );
        }

        // 2. Mirror mode.
        {
            let bg_store = RgbStripStore::open_finalized(bg_median_backing.clone()).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                StitchBackground::Mirror {
                    bg_store,
                    compositor: comp,
                },
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_frame(scroll_offsets[0]), 0)
                .unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_frame(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 480) as u32);
            let (_, h, _) = read_all_strip_pixels(store);
            assert_eq!(h, (band_h + 480) as u32);
        }

        // 3. Solid mode.
        {
            let bg_store = RgbStripStore::open_finalized(bg_median_backing).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band),
                StitchBackground::Solid {
                    bg_store,
                    compositor: comp,
                    solid_rgb: bg_med_res.solid_color_rgb,
                },
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_frame(scroll_offsets[0]), 0)
                .unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_frame(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 480) as u32);
            let (_, h, pixels) = read_all_strip_pixels(store);
            assert_eq!(h, (band_h + 480) as u32);
            // Pure-background corners should be replaced with solid_color_rgb!
            assert_eq!(&pixels[0..3], &bg_med_res.solid_color_rgb);
        }
    }

    #[test]
    fn odd_feather_rows_and_large_jumps_preserve_exact_row_count() {
        let width = 100usize;
        let band_h = 152usize; // overlap at delta=80 -> 72 -> 72/8 = 9 (ODD feather_rows!)
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1000, 0x0DD7_EA74);

        // 1. Odd feather_rows = 9: exact row count, zero duplicated rows, pixel-perfect output.
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 80, band_h), 10_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.seams.len(), 1);
            assert_eq!(res.seams[0].feather_rows % 2, 1, "expected odd feather_rows");
            assert_eq!(res.seams[0].feather_rows, 9);
            assert_eq!(res.stitched_height, (band_h + 80) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 80));
        }

        // 2. Large single-frame jump > 70% of band_h (delta = 112 < band_h - 32 = 120, still overlaps).
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 112, band_h), 10_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 112) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 112));
        }

        // 3. Accumulated jump >= band_h - MIN_OVERLAP_PX via intermediate tracking hop:
        //    Configure high target_stride (0.85) so hop occurs at 65px without committing (stored
        //    as pending_peak), then next frame jumps another 65px to 130px (>= 152 - 32 = 120).
        //    Commit 4 flushes pending_peak (65) first so BOTH seams overlap and feather cleanly!
        {
            let cfg = StitcherConfig {
                target_commit_stride_ratio: 0.85,
                max_commit_stride_ratio: 0.85,
                pause_commit_min_ratio: 0.85,
                track_reanchor_ratio: 0.30,
                limits: StripLimits::default(),
            };
            let mut s = ScrollStitcher::new(MemStore::new(), dims, crop, cfg).unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 65, band_h), 10_000)
                    .unwrap(),
                FrameAction::SkippedSubThreshold
            );
            // Total virtual_y = 130 >= target_stride (129) AND >= band_h - MIN_OVERLAP_PX (120)!
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 130, band_h), 20_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.seams.len(), 2);
            assert!(res.seams[0].feather_rows > 0);
            assert!(res.seams[1].feather_rows > 0);
            assert_eq!(res.stitched_height, (band_h + 130) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 130));
        }

        // 4. Accumulated jump > 100% of band_h (delta = 180 >= band_h = 152) via two tracking hops:
        //    pending_peak at 120 is flushed first (exact non-gap Case 1 cut skipping 32 overlapping
        //    rows) followed by an overlapping feathered seam 120 -> 180 -> ZERO dropped content!
        {
            let cfg = StitcherConfig {
                target_commit_stride_ratio: 0.85,
                max_commit_stride_ratio: 0.85,
                pause_commit_min_ratio: 0.85,
                track_reanchor_ratio: 0.30,
                limits: StripLimits::default(),
            };
            let mut s = ScrollStitcher::new(MemStore::new(), dims, crop, cfg).unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 60, band_h), 10_000)
                    .unwrap(),
                FrameAction::SkippedSubThreshold
            );
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 120, band_h), 20_000)
                    .unwrap(),
                FrameAction::SkippedSubThreshold
            );
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 180, band_h), 30_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.seams.len(), 2);
            assert_eq!(res.seams[0].seam_source_y, (band_h - 120) as u32);
            assert_eq!(res.seams[0].feather_rows, 0);
            assert!(res.seams[1].feather_rows > 0);
            assert_eq!(res.stitched_height, (band_h + 180) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 180));
        }
    }

    #[test]
    fn short_scroll_under_25_percent_with_rubber_band_bounce_preserves_pending_peak() {
        let width = 100usize;
        let band_h = 160usize; // 25% = 40px, 45% = 72px
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x5407_B00C);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll only +22px (< 25% of band_h!), then rubber-band bounce back toward 0px!
        // Must preserve pending_peak at 22px and NOT return NoScrollDetected!
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 22, band_h), 10_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        // Bounce back to 5px (still > committed_y=0, below pending_peak=22 -> does not overwrite peak).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 5, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 0, band_h), 30_000)
                .unwrap(),
            FrameAction::SkippedStatic
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.confident_matches, 1);
        assert_eq!(res.stitched_height, (band_h + 22) as u32);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 22));
    }

    #[test]
    fn zero_px_chrome_fullscreen_roundtrip_and_subthreshold_tail_flush() {
        let width = 100usize;
        let band_h = 128usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x2002);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();
        // Scroll 64px (>= target_stride 58 -> committed), then +11px (< target -> pending_peak).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 64, band_h), 33_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 75, band_h), 66_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stitched_height, (band_h + 75) as u32);
        assert_eq!(res.stats.confident_matches, 2);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 75));
    }

    #[test]
    fn rubber_band_bounce_commits_strictly_past_high_water_mark_without_duplicates() {
        let width = 120usize;
        let band_h = 180usize; // target_stride = 81
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 800, 0x3003);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll down to 90 (commit 90), bounce up 40px to 50 (emit 0), scroll down to 180 (strictly +90 new rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 90, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        let h_before_bounce = stitcher.current_output_height();
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 50, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedReverse
        );
        assert_eq!(stitcher.current_output_height(), h_before_bounce);

        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 180, band_h), 30_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(stitcher.current_output_height(), h_before_bounce + 90);

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stitched_height, (band_h + 180) as u32);
        assert_eq!(res.stats.upward_corrections, 1);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 180));
    }

    #[test]
    fn deep_upward_scroll_reanchors_and_avoids_false_gaps_or_duplicates() {
        let width = 120usize;
        let band_h = 160usize; // target_stride = 72
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1200, 0x4004);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll down to 400 in 80px steps.
        let mut ts = 10_000u64;
        for sy in [80usize, 160, 240, 320, 400] {
            assert_eq!(
                stitcher
                    .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                    .unwrap(),
                FrameAction::Committed
            );
            ts += 10_000;
        }
        let h_at_peak = stitcher.current_output_height();
        assert_eq!(h_at_peak, (band_h + 400) as u32);

        // Scroll deeply UP > 1.5x band_h (400 -> 300 -> 200 -> 100 -> 0).
        let mut saw_reanchor = false;
        for sy in [300usize, 200, 100, 0] {
            let act = stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                .unwrap();
            if act == FrameAction::ReanchoredUpward {
                saw_reanchor = true;
            }
            assert_eq!(stitcher.current_output_height(), h_at_peak);
            ts += 10_000;
        }
        assert!(saw_reanchor, "deep upward scroll must trigger ReanchoredUpward");

        // Scroll all the way back DOWN to high-water mark in 50px steps.
        for sy in [50usize, 100, 150, 200, 250, 300, 350] {
            let act = stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                .unwrap();
            assert!(
                matches!(act, FrameAction::SkippedReverse | FrameAction::ReanchoredUpward),
                "unexpected action {act:?} at sy={sy}"
            );
            assert_eq!(stitcher.current_output_height(), h_at_peak);
            ts += 10_000;
        }

        // Cross high-water mark 400 -> 480 (+80 new rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 480, band_h), ts)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 480) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 480));
    }

    #[test]
    fn gap_retry_against_last_committed_frame_recovers_after_upward_reanchor() {
        let width = 120usize;
        let band_h = 160usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1000, 0x4545);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Advance to committed_y = 240.
        for (i, sy) in [80usize, 160, 240].into_iter().enumerate() {
            assert_eq!(
                stitcher
                    .push_active_band_rgb24(
                        &slice_page_rgb(&page, width, sy, band_h),
                        (i as u64 + 1) * 10_000,
                    )
                    .unwrap(),
                FrameAction::Committed
            );
        }

        // Scroll deeply upward so track_anchor_y diverges from committed_y (240 -> 140 -> 40).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 140, band_h), 40_000)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 50_000)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );

        // Jump straight back to 320 (+280 from track_anchor_y=40 -> fails primary match,
        // but +80 from committed_y=240 -> succeeds via retry without false gap!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 320, band_h), 60_000)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 320) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 320));
    }

    #[test]
    fn isolated_fast_flick_gap_with_deferred_tail_and_pending_peak_succeeds() {
        let width = 120usize;
        let band_h = 160usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1500, 0x5005);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // 1. Confident commit at +80 (leaves non-zero prev_written_row!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 80, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        // 2. Sub-threshold +20 to 100 (stashed in pending_peak!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 100, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        // 3. Huge unmatchable flick (+600px to 700) -> flushes pending_peak (to 100), flushes tail, appends gap!
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 700, band_h), 30_000)
                .unwrap(),
            FrameAction::LowConfidenceGap
        );
        // 4. Confident commit after gap (+80 to 780).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 780, band_h), 40_000)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.confident_matches, 3); // 80, pending_peak(100), 780
        assert_eq!(res.stats.gap_count, 1);
        assert_eq!(res.seams[2].kind, SeamKind::LowConfidenceGap);
        assert_eq!(res.seams[2].output_y, (band_h + 100) as u32);
        // Output = [0..260] (260 rows) + [700..940] (240 rows) = 500 rows.
        assert_eq!(res.stitched_height, 500);
        let (_, h, pixels) = read_all_strip_pixels(store);
        assert_eq!(h, 500);

        let mut expected = Vec::new();
        expected.extend_from_slice(&slice_page_rgb(&page, width, 0, band_h + 100));
        expected.extend_from_slice(&slice_page_rgb(&page, width, 700, band_h + 80));
        assert_eq!(pixels, expected);
    }

    #[test]
    fn fail_fast_cases_leave_strip_store_unfinalized() {
        let width = 100usize;
        let band_h = 128usize; // target_stride = 58
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 2000, 0x6006);

        // 1. < 2 frames -> InsufficientFramesInTrimRange.
        {
            let mut backing = MemStore::new();
            let mut s = ScrollStitcher::new(&mut backing, dims, crop, StitcherConfig::default())
                .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.finalize_rgb24(None).unwrap_err(),
                StitchError::InsufficientFramesInTrimRange { frame_count: 1 }
            );
            assert_store_unfinalized(&backing);
        }

        // 2. Purely static video -> NoScrollDetected.
        {
            let mut backing = MemStore::new();
            let mut s = ScrollStitcher::new(&mut backing, dims, crop, StitcherConfig::default())
                .unwrap();
            let f0 = slice_page_rgb(&page, width, 0, band_h);
            s.push_initial_frame_rgb24(&f0, 0).unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&f0, 33_000).unwrap(),
                FrameAction::SkippedStatic
            );
            assert_eq!(
                s.push_active_band_rgb24(&f0, 66_000).unwrap(),
                FrameAction::SkippedStatic
            );
            assert_eq!(
                s.finalize_rgb24(None).unwrap_err(),
                StitchError::NoScrollDetected
            );
            assert_store_unfinalized(&backing);
        }

        // 3. Exact 50% gap ratio (1 confident, 1 gap -> 1*2 <= 2) PASSES; > 50% (1 confident, 2 gaps) FAILS.
        {
            let mut s_ok =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s_ok.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            s_ok.push_active_band_rgb24(&slice_page_rgb(&page, width, 60, band_h), 10_000)
                .unwrap();
            s_ok.push_active_band_rgb24(&slice_page_rgb(&page, width, 500, band_h), 20_000)
                .unwrap();
            let (_, ok_res) = s_ok.finalize_rgb24(None).unwrap();
            assert_eq!((ok_res.stats.confident_matches, ok_res.stats.gap_count), (1, 1));

            let mut backing = MemStore::new();
            let mut s_fail =
                ScrollStitcher::new(&mut backing, dims, crop, StitcherConfig::default()).unwrap();
            s_fail
                .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            s_fail
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 60, band_h), 10_000)
                .unwrap();
            s_fail
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 500, band_h), 20_000)
                .unwrap();
            s_fail
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 1100, band_h), 30_000)
                .unwrap();
            assert_eq!(
                s_fail.finalize_rgb24(None).unwrap_err(),
                StitchError::UnmatchableVideo {
                    confident_matches: 1,
                    gap_count: 2,
                }
            );
            assert_store_unfinalized(&backing);
        }

        // 4. Pre-append height ceiling fails closed mid-stream before writing.
        {
            let mut backing = MemStore::new();
            let cfg = StitcherConfig {
                limits: StripLimits {
                    max_height_px: 160,
                    max_bytes: 10 * 1024 * 1024,
                },
                ..StitcherConfig::default()
            };
            let mut s = ScrollStitcher::new(&mut backing, dims, crop, cfg).unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            // 128 + 60 = 188 > 160 -> OutputLimitExceeded before writing.
            assert!(matches!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 60, band_h), 10_000),
                Err(StitchError::OutputLimitExceeded { .. })
            ));
            assert_eq!(s.current_output_height(), band_h as u32);
            drop(s);
            assert_store_unfinalized(&backing);
        }

        // 5. Out-of-order calls and invalid buffer lengths fail fast.
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            let band = slice_page_rgb(&page, width, 0, band_h);
            assert!(matches!(
                s.push_active_band_rgb24(&band, 0),
                Err(StitchError::DecodeError(_))
            ));
            assert!(matches!(
                s.push_initial_frame_rgb24(&band[..10], 0),
                Err(StitchError::InvalidBufferLength { .. })
            ));
            s.push_initial_frame_rgb24(&band, 0).unwrap();
            assert!(matches!(
                s.push_initial_frame_rgb24(&band, 10_000),
                Err(StitchError::DecodeError(_))
            ));
            assert!(matches!(
                s.push_active_band_rgb24(&band[..10], 10_000),
                Err(StitchError::InvalidBufferLength { .. })
            ));
        }
    }

    #[test]
    fn seeded_randomized_differential_trace_covers_all_events_with_reference_parity() {
        let width = 120usize;
        let top_h = 20usize;
        let band_h = 160usize; // target_stride = 72
        let bottom_h = 16usize;
        let frame_h = top_h + band_h + bottom_h;

        let dims = FrameDims::new(width as u32, frame_h as u32).unwrap();
        let crop = CropBand::new(top_h as u32, (top_h + band_h) as u32, frame_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 4000, 0xDEAD_BEEF_1234_5678);
        let top_rgb = make_solid_chrome_rgb(width, top_h, [15, 25, 35]);
        let bot_rgb = make_solid_chrome_rgb(width, bottom_h, [45, 55, 65]);

        let mut rng: u64 = 0xCAFE_0123_4567_89AB;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        // Construct a deterministic seeded trace interleaving pauses, sub-threshold steps,
        // large-stride commits, small upward bounces, deep upward scroll (>1.5x band_h) & return,
        // and an isolated unmatchable gap jump.
        let mut page_y = 0usize;
        let mut trace_positions: Vec<usize> = vec![page_y];
        let mut high_water = 0usize;

        // Immediate pauses at Frame 0 -> SkippedStatic (RLE-compressed).
        trace_positions.push(page_y);
        trace_positions.push(page_y);

        for step in 0..20 {
            let roll = next_u64() % 10;
            if roll == 0 {
                trace_positions.push(page_y);
            } else if step == 4 || roll == 1 {
                // Sub-threshold step (+6..+15 past high_water)
                page_y = high_water + 6 + (next_u64() as usize % 10);
                high_water = page_y;
                trace_positions.push(page_y);
            } else if (step == 6 || roll == 2) && high_water >= 80 {
                // Small rubber-band bounce up (-15..-30, stays within track_reanchor_px=40 -> SkippedReverse)
                let back = 15 + (next_u64() as usize % 15);
                page_y = high_water - back;
                trace_positions.push(page_y);
            } else {
                // Downward scroll (+45..+95 past high_water)
                let adv = 45 + (next_u64() as usize % 50);
                page_y = high_water + adv;
                high_water = page_y;
                trace_positions.push(page_y);
            }
        }

        // Deep upward scroll (> 1.5x band_h = 240px upward) and return past high_water.
        let deep_target = high_water.saturating_sub(280);
        let mut cur = high_water;
        while cur > deep_target {
            cur = cur.saturating_sub(100).max(deep_target);
            trace_positions.push(cur);
        }
        while cur < high_water {
            cur = (cur + 75).min(high_water);
            trace_positions.push(cur);
        }
        high_water += 80;
        page_y = high_water;
        trace_positions.push(page_y);

        // Isolated fast-flick gap (+500px jump), followed by confident scrolls and a trailing sub-threshold step.
        let pre_gap_high_water = high_water;
        let gap_start_y = pre_gap_high_water + 500;
        trace_positions.push(gap_start_y);
        let mut post_gap_hw = gap_start_y;
        for _ in 0..3 {
            post_gap_hw += 76 + (next_u64() as usize % 20);
            trace_positions.push(post_gap_hw);
        }
        // Trailing sub-threshold step (+9px) that finalize() must flush via pending_peak.
        let final_post_gap_hw = post_gap_hw + 9;
        trace_positions.push(final_post_gap_hw);

        // Execute ScrollStitcher on the trace.
        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        let frame0 = compose_full_frame_rgb(
            &top_rgb,
            &slice_page_rgb(&page, width, trace_positions[0], band_h),
            &bot_rgb,
        );
        stitcher.push_initial_frame_rgb24(&frame0, 0).unwrap();

        let mut observed_actions = Vec::new();
        for (idx, &py) in trace_positions.iter().enumerate().skip(1) {
            let act = stitcher
                .push_active_band_rgb24(
                    &slice_page_rgb(&page, width, py, band_h),
                    (idx as u64) * 16_667,
                )
                .unwrap();
            observed_actions.push(act);
        }

        let (store, res) = stitcher.finalize_rgb24(Some(&bot_rgb)).unwrap();
        assert_trace_rle_invariant(&res);

        // Assert every single simulated FrameAction kind actually occurred!
        for required in [
            FrameAction::Initial,
            FrameAction::SkippedStatic,
            FrameAction::SkippedSubThreshold,
            FrameAction::SkippedReverse,
            FrameAction::ReanchoredUpward,
            FrameAction::Committed,
            FrameAction::LowConfidenceGap,
        ] {
            assert!(
                res.trace.iter().any(|t| t.action == required),
                "expected trace to exercise {required:?}, observed: {observed_actions:?}"
            );
        }

        // Reference fresh renderer:
        let mut expected_pixels = Vec::new();
        expected_pixels.extend_from_slice(&top_rgb);
        expected_pixels.extend_from_slice(&slice_page_rgb(
            &page,
            width,
            0,
            pre_gap_high_water + band_h,
        ));
        expected_pixels.extend_from_slice(&slice_page_rgb(
            &page,
            width,
            gap_start_y,
            (final_post_gap_hw - gap_start_y) + band_h,
        ));
        expected_pixels.extend_from_slice(&bot_rgb);

        let expected_h = top_h
            + (pre_gap_high_water + band_h)
            + ((final_post_gap_hw - gap_start_y) + band_h)
            + bottom_h;
        assert_eq!(res.stitched_height, expected_h as u32);
        assert_eq!(res.stats.gap_count, 1);

        let (_, actual_h, actual_pixels) = read_all_strip_pixels(store);
        assert_eq!(actual_h as usize, expected_h);
        assert_eq!(actual_pixels, expected_pixels);
    }

    #[test]
    fn retry_match_updates_anchor_for_subsequent_reverse_scroll() {
        let width = 120usize;
        let band_h = 160usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1200, 0x7777);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Advance to committed_y = 400.
        let mut ts = 10_000u64;
        for sy in [80usize, 160, 240, 320, 400] {
            assert_eq!(
                stitcher
                    .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                    .unwrap(),
                FrameAction::Committed
            );
            ts += 10_000;
        }

        // Scroll deeply up to 0 so track_anchor_y becomes 0 while committed_y stays 400.
        for sy in [300usize, 200, 100, 0] {
            let act = stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                .unwrap();
            assert_eq!(act, FrameAction::ReanchoredUpward);
            ts += 10_000;
        }

        // Jump to 380: fails primary match vs track_anchor_y=0, matches via retry vs committed_y=400 (dy=-20).
        // Must update track_anchor_y = 380 and emit ReanchoredUpward!
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 380, band_h), ts)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );
        ts += 10_000;

        // Scroll to 260: dy = -120 vs updated track_anchor_y=380 -> ReanchoredUpward (NO gap!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 260, band_h), ts)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );
        ts += 10_000;

        // Jump to 480: matches via retry vs committed_y=400 (dy=+80) -> Committed (+80 rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 480, band_h), ts)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 480) as u32);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 480));
    }

    #[test]
    fn pending_tail_preserved_across_rubber_band_bounce() {
        let width = 100usize;
        let band_h = 128usize; // target_stride = 58
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x8888);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Commit down to 64, then sub-threshold +12px to 76, then rubber-band bounce back -20px to 56, then static pause.
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 64, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 76, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 56, band_h), 30_000)
                .unwrap(),
            FrameAction::SkippedReverse
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 64, band_h), 40_000)
                .unwrap(),
            FrameAction::SkippedStatic
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stitched_height, (band_h + 76) as u32);
        assert_eq!(res.stats.confident_matches, 2);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 76));
    }

    #[test]
    fn frame_zero_pre_validation_is_side_effect_free_and_additional_error_boundaries() {
        let width = 80usize;
        let top_h = 30usize;
        let band_h = 64usize; // target_stride = 29
        let bottom_h = 20usize;
        let frame_h = top_h + band_h + bottom_h;
        let dims = FrameDims::new(width as u32, frame_h as u32).unwrap();
        let crop = CropBand::new(top_h as u32, (top_h + band_h) as u32, frame_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1500, 0x9090);
        let top_rgb = make_solid_chrome_rgb(width, top_h, [10, 10, 10]);
        let bot_rgb = make_solid_chrome_rgb(width, bottom_h, [20, 20, 20]);

        // 1. Frame 0 pre-validation: top_h (30) fits in max_height=80, but top_h + band_h (94) > 80.
        //    Must fail BEFORE writing top_chrome (backing store stays 32 bytes!).
        {
            let mut backing = MemStore::new();
            let cfg = StitcherConfig {
                limits: StripLimits {
                    max_height_px: 80,
                    max_bytes: 1024 * 1024,
                },
                ..StitcherConfig::default()
            };
            let mut s = ScrollStitcher::new(&mut backing, dims, crop, cfg).unwrap();
            let frame0 = compose_full_frame_rgb(
                &top_rgb,
                &slice_page_rgb(&page, width, 0, band_h),
                &bot_rgb,
            );
            assert!(matches!(
                s.push_initial_frame_rgb24(&frame0, 0),
                Err(StitchError::OutputLimitExceeded { .. })
            ));
            assert_eq!(s.current_output_height(), 0);
            drop(s);
            assert_eq!(backing.as_slice().len(), 32);
            assert_store_unfinalized(&backing);
        }

        // 2. ScrollStitcher::new rejects crop.frame_height() != dims.height().
        {
            let mismatched_crop = CropBand::full_frame(frame_h as u32 + 10).unwrap();
            assert!(matches!(
                ScrollStitcher::new(
                    MemStore::new(),
                    dims,
                    mismatched_crop,
                    StitcherConfig::default(),
                ),
                Err(StitchError::InvalidCropBand { .. })
            ));
        }

        // 3. confident_matches == 0, gap_count >= 1 -> UnmatchableVideo (NOT NoScrollDetected).
        {
            let mut backing = MemStore::new();
            let full_dims = FrameDims::new(width as u32, band_h as u32).unwrap();
            let full_crop = CropBand::full_frame(band_h as u32).unwrap();
            let mut s =
                ScrollStitcher::new(&mut backing, full_dims, full_crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 400, band_h), 10_000)
                    .unwrap(),
                FrameAction::LowConfidenceGap
            );
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 900, band_h), 20_000)
                    .unwrap(),
                FrameAction::LowConfidenceGap
            );
            assert_eq!(
                s.finalize_rgb24(None).unwrap_err(),
                StitchError::UnmatchableVideo {
                    confident_matches: 0,
                    gap_count: 2,
                }
            );
            assert_store_unfinalized(&backing);
        }

        // 4. Mid-stream max_bytes ceiling (OutputLimitExceeded) and backing-store QuotaExceeded (StorageQuotaExceeded).
        {
            let full_dims = FrameDims::new(width as u32, band_h as u32).unwrap();
            let full_crop = CropBand::full_frame(band_h as u32).unwrap();
            let row_bytes = (width * 3) as u64; // 240 B/row
            let frame0_bytes = 32 + (band_h as u64) * row_bytes;

            // StripLimits.max_bytes allows Frame 0 + 10 rows, rejects +30 rows mid-stream.
            let mut backing_lim = MemStore::new();
            let cfg = StitcherConfig {
                limits: StripLimits {
                    max_height_px: 1000,
                    max_bytes: frame0_bytes + 10 * row_bytes,
                },
                ..StitcherConfig::default()
            };
            let mut s_lim =
                ScrollStitcher::new(&mut backing_lim, full_dims, full_crop, cfg).unwrap();
            s_lim
                .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert!(matches!(
                s_lim.push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 10_000),
                Err(StitchError::OutputLimitExceeded { .. })
            ));
            drop(s_lim);
            assert_store_unfinalized(&backing_lim);

            // Backing MemStore::with_max_bytes triggers StorageQuotaExceeded mid-stream.
            let mut backing_q = MemStore::with_max_bytes(32 + 20 * row_bytes);
            let mut s_q =
                ScrollStitcher::new(&mut backing_q, full_dims, full_crop, StitcherConfig::default())
                    .unwrap();
            s_q.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s_q.push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 10_000),
                Err(StitchError::StorageQuotaExceeded)
            );
            drop(s_q);
            assert_store_unfinalized(&backing_q);
        }

        // 5. finalize rejects None or mismatched-length bottom_chrome when bottom_chrome_height > 0.
        {
            let mut backing = MemStore::new();
            let mut s = ScrollStitcher::new(&mut backing, dims, crop, StitcherConfig::default())
                .unwrap();
            let frame0 = compose_full_frame_rgb(
                &top_rgb,
                &slice_page_rgb(&page, width, 0, band_h),
                &bot_rgb,
            );
            s.push_initial_frame_rgb24(&frame0, 0).unwrap();
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 10_000)
                .unwrap();
            assert!(matches!(
                s.finalize_rgb24(None),
                Err(StitchError::InvalidBufferLength { .. })
            ));
            assert_store_unfinalized(&backing);

            let mut backing2 = MemStore::new();
            let mut s2 =
                ScrollStitcher::new(&mut backing2, dims, crop, StitcherConfig::default()).unwrap();
            s2.push_initial_frame_rgb24(&frame0, 0).unwrap();
            s2.push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 10_000)
                .unwrap();
            assert!(matches!(
                s2.finalize_rgb24(Some(&bot_rgb[..10])),
                Err(StitchError::InvalidBufferLength { .. })
            ));
            assert_store_unfinalized(&backing2);
        }
    }

    #[test]
    fn multi_chunk_chrome_when_top_and_bottom_exceed_active_band_height() {
        let width = 80usize;
        let top_h = 90usize; // > band_h (64) -> exercises multi-chunk append_interleaved_rows
        let band_h = 64usize;
        let bottom_h = 85usize; // > band_h (64) -> exercises multi-chunk append_interleaved_rows
        let frame_h = top_h + band_h + bottom_h;

        let dims = FrameDims::new(width as u32, frame_h as u32).unwrap();
        let crop = CropBand::new(top_h as u32, (top_h + band_h) as u32, frame_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 400, 0xAAAA);

        // Distinct row-varying chrome colors to verify exact chunk ordering without overwrite.
        let mut top_rgb = Vec::with_capacity(width * top_h * 3);
        for y in 0..top_h {
            for _ in 0..width {
                top_rgb.extend_from_slice(&[y as u8, 50, 100]);
            }
        }
        let mut bot_rgb = Vec::with_capacity(width * bottom_h * 3);
        for y in 0..bottom_h {
            for _ in 0..width {
                bot_rgb.extend_from_slice(&[100, 50, y as u8]);
            }
        }

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        let frame0_rgba = rgb_to_rgba(&compose_full_frame_rgb(
            &top_rgb,
            &slice_page_rgb(&page, width, 0, band_h),
            &bot_rgb,
        ));
        stitcher.push_initial_frame_rgba(&frame0_rgba, 0).unwrap();
        assert_eq!(
            stitcher
                .push_active_band_rgba(
                    &rgb_to_rgba(&slice_page_rgb(&page, width, 30, band_h)),
                    10_000,
                )
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgba(Some(&rgb_to_rgba(&bot_rgb))).unwrap();
        assert_trace_rle_invariant(&res);
        let expected_h = top_h + band_h + 30 + bottom_h;
        assert_eq!(res.stitched_height, expected_h as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        let mut expected = Vec::new();
        expected.extend_from_slice(&top_rgb);
        expected.extend_from_slice(&slice_page_rgb(&page, width, 0, band_h + 30));
        expected.extend_from_slice(&bot_rgb);
        assert_eq!(pixels, expected);
    }

    #[test]
    fn periodic_page_preserves_elevated_runner_up_confidence_after_commit() {
        let width = 160usize;
        let band_h = 200usize; // target_stride = 90, track_reanchor = 50
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // Build a nearly-periodic 48px repeating card list with a narrow 10%-width unique badge
        // on the left edge so the true shift wins cleanly (~1.0) while shifts ±48px away still
        // score runner_up_confidence > 0.85!
        let period = 48usize;
        let tile = make_unique_rgb_page(width, period, 0xABCD_1234_5678_90EF);
        let page_h = 1000usize;
        let mut page = Vec::with_capacity(width * page_h * 3);
        for y in 0..page_h {
            let ty = y % period;
            page.extend_from_slice(&tile[ty * width * 3..(ty + 1) * width * 3]);
            // Paint a unique 12%-wide card index stripe on columns 16..35 (inside horizontal ROI).
            let card_id = (y / period) as u32;
            let badge_v = (((card_id.wrapping_mul(73) ^ (ty as u32 * 19)) & 0xff) as u8).max(15);
            for x in 16..35 {
                let idx = (y * width + x) * 3;
                page[idx] = badge_v;
                page[idx + 1] = 255 - badge_v;
                page[idx + 2] = badge_v.wrapping_mul(3);
            }
        }

        // Case 1: Direct commit (track_anchor_y == committed_y, skips redundant match_bands_local).
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 96, band_h), 10_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.seams.len(), 1);
            assert!(
                res.seams[0].runner_up_confidence > 0.85,
                "direct commit must preserve global runner_up_confidence (> 0.85), got {}",
                res.seams[0].runner_up_confidence
            );
        }

        // Case 2: Commit after a tracking hop (track_anchor_y != committed_y -> match_bands_local runs,
        // yet global runner_up_confidence must still be preserved via max(ref_ru)!).
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            // Hop tracking anchor to 52 (< target_stride=90, >= track_reanchor=50).
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 52, band_h), 10_000)
                    .unwrap(),
                FrameAction::SkippedSubThreshold
            );
            // Advance to 100 (+48 from track_anchor=52, +100 from committed_y=0 -> match_bands_local runs!).
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 100, band_h), 20_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.seams.len(), 1);
            assert!(
                res.seams[0].runner_up_confidence > 0.85,
                "post-hop local refinement must preserve global runner_up_confidence (> 0.85), got {}",
                res.seams[0].runner_up_confidence
            );
        }
    }

    #[test]
    fn pause_commit_after_partial_bounce_preserves_higher_pending_peak() {
        let width = 120usize;
        let band_h = 200usize; // pause_min=50, target=90, track_reanchor=50
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x5EED_B00C);

        let mut s =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll to peak y = 85 (< target=90 -> pending_peak=85, track_anchor hops to 85).
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 85, band_h), 10_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        // Partial rubber-band bounce back to y = 70 (still >= pause_min=50, below peak=85).
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 70, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        // 2-frame pause at y = 70 triggers pause commit at y = 70 while pending_peak (85) > 70!
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 70, band_h), 30_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 70, band_h), 40_000)
                .unwrap(),
            FrameAction::Committed
        );

        // finalize() must flush the preserved higher pending_peak (70 -> 85) with exact pixels!
        let (store, res) = s.finalize_rgb24(None).unwrap();
        assert_trace_rle_invariant(&res);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stats.confident_matches, 2);
        assert_eq!(res.stitched_height, (band_h + 85) as u32);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 85));
    }

    #[test]
    fn new_with_background_rejects_mismatched_static_bg_and_compositor_stores() {
        let width = 80u32;
        let band_h = 100u32;
        let dims = FrameDims::new(width, band_h).unwrap();
        let crop = CropBand::full_frame(band_h).unwrap();

        // 1. Mismatched StaticBgBand dimensions -> ResolutionChangedMidStream.
        let wrong_layout = RoiHorizontalLayout::for_width(width + 40).unwrap();
        let wrong_luma = vec![128u8; wrong_layout.luma_len(band_h).unwrap()];
        let wrong_bg = StaticBgLuma::from_probe_frames(
            wrong_layout,
            band_h,
            &[wrong_luma.as_slice(), wrong_luma.as_slice()],
            2,
        )
        .unwrap()
        .slice_crop_band(crop)
        .unwrap();
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(wrong_bg),
                StitchBackground::<MemStore>::Crossfade,
            ),
            Err(StitchError::ResolutionChangedMidStream { .. })
        ));

        let make_bg_store = |w: u32, h: u32, finalize: bool| -> RgbStripStore<MemStore> {
            let mut st = RgbStripStore::create(
                MemStore::new(),
                NonZeroU32::new(w).unwrap(),
                StripLimits::default(),
            )
            .unwrap();
            st.append_rows(&vec![100u8; (w as usize) * (h as usize) * 3])
                .unwrap();
            if finalize {
                st.finalize().unwrap();
            }
            st
        };

        // 2. Unfinalized bg_store rejected in both Mirror and Solid modes.
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Mirror {
                    bg_store: make_bg_store(width, band_h, false),
                    compositor: BackgroundCompositor::new(width, band_h).unwrap(),
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Solid {
                    bg_store: make_bg_store(width, band_h, false),
                    compositor: BackgroundCompositor::new(width, band_h).unwrap(),
                    solid_rgb: [240, 240, 240],
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 3. Dimension-mismatched finalized bg_store rejected in both Mirror and Solid modes.
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Mirror {
                    bg_store: make_bg_store(width, band_h + 10, true),
                    compositor: BackgroundCompositor::new(width, band_h).unwrap(),
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Solid {
                    bg_store: make_bg_store(width + 4, band_h, true),
                    compositor: BackgroundCompositor::new(width, band_h).unwrap(),
                    solid_rgb: [240, 240, 240],
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));

        // 4. Dimension-mismatched BackgroundCompositor rejected in both Mirror and Solid modes.
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Mirror {
                    bg_store: make_bg_store(width, band_h, true),
                    compositor: BackgroundCompositor::new(width, band_h + 4).unwrap(),
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));
        assert!(matches!(
            ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                None,
                StitchBackground::Solid {
                    bg_store: make_bg_store(width, band_h, true),
                    compositor: BackgroundCompositor::new(width + 4, band_h).unwrap(),
                    solid_rgb: [240, 240, 240],
                },
            ),
            Err(StitchError::CorruptStripStore(_))
        ));
    }

    #[test]
    fn mirror_and_solid_compositing_with_nonzero_chrome_aligns_strip_coordinates() {
        let width = 120usize;
        let top_h = 28usize;
        let band_h = 160usize;
        let bottom_h = 24usize;
        let frame_h = top_h + band_h + bottom_h;
        let dims = FrameDims::new(width as u32, frame_h as u32).unwrap();
        let crop = CropBand::new(top_h as u32, (top_h + band_h) as u32, frame_h as u32).unwrap();

        let top_rgb = make_solid_chrome_rgb(width, top_h, [12, 24, 36]);
        let bot_rgb = make_solid_chrome_rgb(width, bottom_h, [48, 60, 72]);

        // Distinct row-indexed vertical gradient wallpaper so every reflected row is uniquely identifiable!
        let mut wallpaper = vec![0u8; width * band_h * 3];
        for y in 0..band_h {
            for x in 0..width {
                let idx = (y * width + x) * 3;
                wallpaper[idx] = (30 + y) as u8; // uniquely encodes row y (30..189)
                wallpaper[idx + 1] = (40 + (x % 60)) as u8;
                wallpaper[idx + 2] = (190 - y / 2) as u8;
            }
        }

        // Scrolling foreground cards strictly inside x in [30..90) so columns x = 0..8 are ALWAYS
        // pure static background (outside the 3x3 dilated foreground halo!).
        let render_band = |scroll_y: usize| -> Vec<u8> {
            let mut frame = wallpaper.clone();
            let card_pitch = 90usize;
            let card_h = 34usize;
            for y in 0..band_h {
                let doc_y = scroll_y + y;
                let card_id = (doc_y / card_pitch) as u32;
                let local_y = doc_y % card_pitch;
                if local_y >= card_h {
                    continue;
                }
                let card_w = 40 + ((card_id.wrapping_mul(19) % 24) as usize);
                let x0 = 26 + ((card_id.wrapping_mul(13) % 16) as usize);
                let x1 = (x0 + card_w).min(width - 10);
                for x in x0..x1 {
                    let idx = (y * width + x) * 3;
                    let is_text = (local_y % 10) >= 3
                        && (local_y % 10) <= 7
                        && (((x / 4) as u32).wrapping_mul(17) ^ card_id.wrapping_mul(53)) & 3 < 2;
                    if is_text {
                        frame[idx..idx + 3].copy_from_slice(&[10, 12, 18]);
                    } else {
                        frame[idx..idx + 3].copy_from_slice(&[250, 250, 255]);
                    }
                }
            }
            frame
        };

        // Learn StaticBgBand from full-height probe frames + slice [top_h..top_h+band_h).
        let probe_full: Vec<Vec<u8>> = (0..10)
            .map(|i| compose_full_frame_rgb(&top_rgb, &render_band(i * 35), &bot_rgb))
            .collect();
        let mut layout_opt = None;
        let mut luma_frames = Vec::new();
        for full in &probe_full {
            let (layout, luma) = rgb_to_roi_downscaled_luma(full, dims).unwrap();
            layout_opt = Some(layout);
            luma_frames.push(luma);
        }
        let luma_refs: Vec<&[u8]> = luma_frames.iter().map(Vec::as_slice).collect();
        let bg_band =
            StaticBgLuma::from_probe_frames(layout_opt.unwrap(), frame_h as u32, &luma_refs, 9)
                .unwrap()
                .slice_crop_band(crop)
                .unwrap();
        assert!(bg_band.is_detected());

        // Finalized exact wallpaper bg_store.
        let mut bg_store_init = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width as u32).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        bg_store_init.append_rows(&wallpaper).unwrap();
        bg_store_init.finalize().unwrap();
        let bg_backing = bg_store_init.into_inner();

        let scroll_offsets = [0usize, 80, 160, 240];
        let stride = width * 3;
        let expected_h = top_h + band_h + 240 + bottom_h;

        // 1. Mirror mode with non-zero top & bottom chrome:
        //    Verify top_chrome untouched, bottom_chrome untouched, and column x=0 across the entire
        //    400-row content span (crossing reflection fold at content_y = 159!) matches
        //    wallpaper[mirror_row_index(output_y - crop.top(), band_h)]!
        {
            let bg_store = RgbStripStore::open_finalized(bg_backing.clone()).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                StitchBackground::Mirror {
                    bg_store,
                    compositor: comp,
                },
            )
            .unwrap();
            let f0 = compose_full_frame_rgb(&top_rgb, &render_band(0), &bot_rgb);
            s.push_initial_frame_rgb24(&f0, 0).unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_band(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(Some(&bot_rgb)).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, expected_h as u32);

            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(&pixels[..top_h * stride], top_rgb.as_slice());
            assert_eq!(
                &pixels[(expected_h - bottom_h) * stride..],
                bot_rgb.as_slice()
            );

            // Check pure-background column x=0 at every single content row (0..400)!
            for content_y in 0..(band_h + 240) {
                let output_y = top_h + content_y;
                let mirrored_y =
                    crate::background::mirror_row_index(content_y as u64, band_h as u32) as usize;
                let actual_px = &pixels[output_y * stride..output_y * stride + 3];
                let expected_px = &wallpaper[mirrored_y * stride..mirrored_y * stride + 3];
                assert_eq!(
                    actual_px, expected_px,
                    "Mirror strip coordinate mismatch at output_y={output_y} (content_y={content_y}, mirrored_y={mirrored_y})"
                );
            }
        }

        // 2. Solid mode with non-zero top & bottom chrome.
        {
            let solid_rgb = [235u8, 232, 228];
            let bg_store = RgbStripStore::open_finalized(bg_backing).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band),
                StitchBackground::Solid {
                    bg_store,
                    compositor: comp,
                    solid_rgb,
                },
            )
            .unwrap();
            let f0 = compose_full_frame_rgb(&top_rgb, &render_band(0), &bot_rgb);
            s.push_initial_frame_rgb24(&f0, 0).unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_band(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(Some(&bot_rgb)).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, expected_h as u32);

            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(&pixels[..top_h * stride], top_rgb.as_slice());
            assert_eq!(
                &pixels[(expected_h - bottom_h) * stride..],
                bot_rgb.as_slice()
            );
            for content_y in 0..(band_h + 240) {
                let output_y = top_h + content_y;
                assert_eq!(&pixels[output_y * stride..output_y * stride + 3], &solid_rgb);
            }
        }
    }

    #[test]
    fn accelerating_flick_flushes_pending_peak_and_unrecoverable_gap_reports_low_confidence() {
        let width = 120usize;
        let band_h = 200usize; // default target_stride = 90 (45%), max_overlap_delta = 168
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1600, 0x4141_1234);

        // 1. Accelerating +40% (80 px) -> +65% (210 px, raw_delta = 210 > band_h = 200!) flick:
        //    Frame 1 (80 px < 90 px) hops track_anchor & sets pending_peak at 80.
        //    Frame 2 (+130 px -> virtual_y = 210 >= max_overlap_delta = 168) flushes pending_peak
        //    at 80 first, then commits 80 -> 210 (delta = 130 < 168) with full overlap & feathering!
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 80, band_h), 16_000)
                    .unwrap(),
                FrameAction::SkippedSubThreshold
            );
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 210, band_h), 32_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stats.confident_matches, 2);
            assert_eq!(res.seams.len(), 2);
            assert!(res.seams.iter().all(|seam| seam.kind == SeamKind::Confident));
            assert!(res.seams.iter().all(|seam| seam.feather_rows > 0));
            assert_eq!(res.stitched_height, (band_h + 210) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 210));
        }

        // 2. Unrecoverable Case 1 > 100% jump (even with pending_peak flushed or absent):
        //    Directly exercise commit_active_scratch Case 1 with raw_delta = 250 > band_h = 200
        //    via a large virtual_y jump on a clean stitcher -> MUST emit SeamKind::LowConfidenceGap,
        //    FrameAction::LowConfidenceGap, and increment gap_count!
        {
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            // First two normal confident commits so finalize_rgb24 stays under the 50% gap ratio.
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 100, band_h), 16_000)
                    .unwrap(),
                FrameAction::Committed
            );
            assert_eq!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 200, band_h), 32_000)
                    .unwrap(),
                FrameAction::Committed
            );
            // Force track_anchor_y ahead to simulate multi-hop drift > 100% of band_h where
            // even after pending_peak is absent, meta.virtual_y - committed_y = 260 > band_h (200).
            {
                let st = s.state.as_mut().unwrap();
                st.track_anchor_y = 360;
                st.track_anchor = DownscaledBand::from_rgb24(
                    &slice_page_rgb(&page, width, 360, band_h),
                    width as u32,
                    band_h as u32,
                )
                .unwrap();
            }
            let action = s
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 460, band_h), 48_000)
                .unwrap();
            assert_eq!(action, FrameAction::LowConfidenceGap);
            assert_eq!(s.peak_frame_index(), 3);
            assert_eq!(s.peak_timestamp_us(), 48_000);
            assert!(s.ended_at_peak());

            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_trace_rle_invariant(&res);
            assert_eq!(res.stats.confident_matches, 2);
            assert_eq!(res.stats.gap_count, 1);
            assert_eq!(res.seams.last().unwrap().kind, SeamKind::LowConfidenceGap);
            assert_eq!(res.trace.last().unwrap().action, FrameAction::LowConfidenceGap);
        }
    }

    #[test]
    fn right_5pct_scrollbar_does_not_bias_interior_seam_placement() {
        let width = 200usize; // margin = 10 px -> ROI [10..190), right scrollbar in [190..200)
        let band_h = 200usize;
        let stride = width * 3;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x5252_5678);

        let delta = 100usize; // overlap = 100, inset = 16 -> s in [16..=84]
        let s_good = 40usize;
        let prev_rgb = slice_page_rgb(&page, width, 0, band_h);
        let mut curr_rgb = slice_page_rgb(&page, width, delta, band_h);

        // Introduce slight uniform ROI mismatch (+12 luma) on every overlap row EXCEPT `s_good`,
        // making `s_good` the unique exact 0-SAD row inside the ROI [10..190).
        for y in 0..100 {
            if y == s_good {
                continue;
            }
            let row = &mut curr_rgb[y * stride..(y + 1) * stride];
            for px in &mut row[10 * 3..190 * 3] {
                *px = px.saturating_add(12);
            }
        }
        // Now paint a VIOLENT right-5% active vertical scrollbar difference (full 0 <-> 255)
        // on `s_good` ONLY inside the right margin [190..200): if seam scoring included the right
        // 5% margin, `s_good` would get a huge penalty (10*3*255 = 7650) and lose to another row!
        for x in 190..200 {
            let off = s_good * stride + x * 3;
            curr_rgb[off] = prev_rgb[(delta + s_good) * stride + x * 3].wrapping_add(128);
            curr_rgb[off + 1] = prev_rgb[(delta + s_good) * stride + x * 3 + 1].wrapping_add(128);
            curr_rgb[off + 2] = prev_rgb[(delta + s_good) * stride + x * 3 + 2].wrapping_add(128);
        }

        let mut s =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        s.push_initial_frame_rgb24(&prev_rgb, 0).unwrap();
        assert_eq!(
            s.push_active_band_rgb24(&curr_rgb, 16_000).unwrap(),
            FrameAction::Committed
        );
        let (_, res) = s.finalize_rgb24(None).unwrap();
        assert_eq!(res.seams.len(), 1);
        assert_eq!(
            res.seams[0].seam_source_y, s_good as u32,
            "right-5% scrollbar must not bias seam selection away from ROI minimum-SAD row"
        );
    }

    #[test]
    fn excess_seam_jump_ratio_ignores_natural_card_edge_and_catches_misalignment() {
        let width = 160usize;
        let band_h = 200usize;
        let stride = width * 3;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // Build a scenic dark wallpaper with crisp pure-white (250) horizontal cards on a dark
        // photo backdrop (~35) so every card border has a massive natural vertical edge (~200 MAD).
        let mut wallpaper = vec![0u8; band_h * stride];
        for y in 0..band_h {
            for x in 0..width {
                let off = y * stride + x * 3;
                let grad = ((y * 40) / band_h) as u8;
                let wave = (((x * 9 + y * 5) % 24) as i16) - 12;
                wallpaper[off] = (32 + i16::from(grad) + wave).clamp(12, 90) as u8;
                wallpaper[off + 1] = (38 + i16::from(grad) - wave / 2).clamp(12, 95) as u8;
                wallpaper[off + 2] = (50 + i16::from(grad) + wave / 3).clamp(15, 110) as u8;
            }
        }

        let render_card_band = |scroll_y: usize| -> Vec<u8> {
            let mut band = wallpaper.clone();
            // Unique cards every 64 px (height 32 px): guaranteed crisp pure-white (250) <->
            // dark photo (~35) horizontal card boundaries right across the feathered seam, with
            // unique per-card geometry & text layout so matching locks unambiguously onto dy = +96.
            for y in 0..band_h {
                let doc_y = scroll_y + y;
                let card_id = doc_y / 64;
                let local_y = doc_y % 64;
                if local_y >= 32 {
                    continue;
                }
                let card_w = 56 + ((card_id * 29) % 52);
                let x0 = 14 + ((card_id * 37) % (width - 28 - card_w).max(1));
                let x1 = (x0 + card_w).min(width - 14);
                for x in x0..x1 {
                    let off = y * stride + x * 3;
                    let h_bits = ((x / 4) * 19 + card_id * 53 + (local_y / 4) * 31) % 7;
                    let is_text = (6..26).contains(&local_y) && h_bits < 3;
                    let v = if is_text { 18 } else { 250 };
                    band[off] = v;
                    band[off + 1] = v;
                    band[off + 2] = v;
                }
            }
            band
        };

        // Build StaticBgBand + finalized bg_median store for Crossfade / Mirror / Solid tests.
        let layout = RoiHorizontalLayout::for_width(width as u32).unwrap();
        let probe_lumas: Vec<Vec<u8>> = (0..10)
            .map(|i| crate::chrome::rgb_to_roi_downscaled_luma(&render_card_band(i * 40), dims).unwrap().1)
            .collect();
        let probe_refs: Vec<&[u8]> = probe_lumas.iter().map(Vec::as_slice).collect();
        let full_bg =
            crate::background::StaticBgLuma::from_probe_frames(layout, band_h as u32, &probe_refs, 9)
                .unwrap();
        let bg_band = full_bg.slice_crop_band(crop).unwrap();
        assert!(bg_band.is_detected());

        let mut bg_store = RgbStripStore::create(
            MemStore::new(),
            dims.width_nz(),
            StripLimits::default(),
        )
        .unwrap();
        bg_store.append_rows(&wallpaper).unwrap();
        bg_store.finalize().unwrap();
        let bg_backing = bg_store.into_inner();

        // 1. Aligned seam across crisp white-card-on-dark-photo horizontal borders MUST report
        //    excess `seam_jump_ratio < 1.5` in Crossfade, Mirror, AND Solid modes!
        for mode in [0u8, 1, 2] {
            let background = match mode {
                0 => StitchBackground::Crossfade,
                1 => StitchBackground::Mirror {
                    bg_store: RgbStripStore::open_finalized(bg_backing.clone()).unwrap(),
                    compositor: BackgroundCompositor::new(width as u32, band_h as u32).unwrap(),
                },
                _ => StitchBackground::Solid {
                    bg_store: RgbStripStore::open_finalized(bg_backing.clone()).unwrap(),
                    compositor: BackgroundCompositor::new(width as u32, band_h as u32).unwrap(),
                    solid_rgb: [40, 44, 52],
                },
            };
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                background,
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_card_band(0), 0).unwrap();
            assert_eq!(
                s.push_active_band_rgb24(&render_card_band(96), 16_000)
                    .unwrap(),
                FrameAction::Committed
            );
            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.seams.len(), 1);
            assert!(
                res.seams[0].seam_jump_ratio < 1.5,
                "mode={mode}: natural horizontal card edge inflated seam_jump_ratio to {}",
                res.seams[0].seam_jump_ratio
            );
        }

        // 2. Direct white-box verification of `actual_feather == 0`:
        //    (a) Aligned crisp white-on-black horizontal edge across row s-1 -> s yields 0.0 excess.
        //    (b) Misaligned seam (prev dark -> curr bright while both sources are locally flat)
        //        yields huge excess exit MAD!
        {
            let mut aligned_prev = vec![20u8; band_h * stride];
            let mut aligned_curr = vec![20u8; band_h * stride];
            // Crisp horizontal card boundary between row 99 (dark 20) and row 100 (bright 240).
            for y in 100..band_h {
                aligned_prev[y * stride..(y + 1) * stride].fill(240);
            }
            for y in 50..band_h {
                aligned_curr[y * stride..(y + 1) * stride].fill(240);
            }
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&aligned_prev, 0).unwrap();
            s.active_rgb_scratch.copy_from_slice(&aligned_curr);
            let (_, _, prev_boundary) = s.sample_above_seam_neighbors(100, 100).unwrap();
            let fstats = s
                .spill_feather_rows(100, 50, 0, 100, prev_boundary)
                .unwrap();
            let prev_exit = ScrollStitcher::<MemStore, MemStore>::composite_single_row(
                &mut s.background,
                &s.state.as_ref().unwrap().prev_committed_rgb,
                100,
                100,
                stride,
            )
            .unwrap();
            let (_, _, aligned_exit_excess) = s
                .sample_below_seam_neighbors(
                    50,
                    band_h as u32,
                    100,
                    fstats.last_emitted_row.as_deref(),
                    fstats.last_src_p_row.as_deref(),
                    fstats.last_src_c_row.as_deref(),
                    Some(prev_exit.as_slice()),
                )
                .unwrap();
            assert_eq!(fstats.max_excess_mad, 0.0);
            assert_eq!(aligned_exit_excess, 0.0);

            // Now misalign curr: prev is flat dark (20) across 99->100, curr is flat bright (240)
            // across 49->50 -> natural edge in both sources is 0.0, raw jump is 220.0!
            let flat_dark = vec![20u8; band_h * stride];
            let flat_bright = vec![240u8; band_h * stride];
            s.state.as_mut().unwrap().prev_committed_rgb = flat_dark;
            s.active_rgb_scratch.copy_from_slice(&flat_bright);
            let (_, _, mis_prev_boundary) = s.sample_above_seam_neighbors(100, 100).unwrap();
            let mis_fstats = s
                .spill_feather_rows(100, 50, 0, 100, mis_prev_boundary)
                .unwrap();
            let mis_prev_exit = ScrollStitcher::<MemStore, MemStore>::composite_single_row(
                &mut s.background,
                &s.state.as_ref().unwrap().prev_committed_rgb,
                100,
                100,
                stride,
            )
            .unwrap();
            let (_, _, misaligned_exit_excess) = s
                .sample_below_seam_neighbors(
                    50,
                    band_h as u32,
                    100,
                    mis_fstats.last_emitted_row.as_deref(),
                    mis_fstats.last_src_p_row.as_deref(),
                    mis_fstats.last_src_c_row.as_deref(),
                    Some(mis_prev_exit.as_slice()),
                )
                .unwrap();
            assert!(
                misaligned_exit_excess > 200.0,
                "expected large excess MAD on misaligned seam, got {misaligned_exit_excess}"
            );
        }
    }

    #[test]
    fn peak_frame_tracking_across_scroll_bounce_return_and_finalize() {
        let width = 120usize;
        let band_h = 200usize; // target = 90, pause_min = 50
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1200, 0x6363_9abc);

        let mut s =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 1000)
            .unwrap();
        assert_eq!(s.peak_frame_index(), 0);
        assert_eq!(s.peak_timestamp_us(), 1000);
        assert!(s.ended_at_peak());

        // Frame 1: committed downward scroll (+100 px) -> new peak!
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 100, band_h), 2000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(s.peak_frame_index(), 1);
        assert_eq!(s.peak_timestamp_us(), 2000);
        assert!(s.ended_at_peak());

        // Frame 2: uncommitted sub-threshold peak (+80 px -> virtual_y = 180, pending_peak = 180).
        assert_eq!(
            s.push_active_band_rgb24(&slice_page_rgb(&page, width, 180, band_h), 3000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(s.ended_at_peak());

        // Frame 3 & 4: rubber-band bounce back to y = 155 (+55 >= pause_min = 50), then pause
        // commit at 155 while pending_peak (Frame 2 at 180) is HIGHER!
        // Peak MUST remain Frame 2 (ts=3000) and ended_at_peak MUST stay false!
        s.push_active_band_rgb24(&slice_page_rgb(&page, width, 155, band_h), 4000)
            .unwrap();
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(!s.ended_at_peak());

        s.push_active_band_rgb24(&slice_page_rgb(&page, width, 155, band_h), 5000)
            .unwrap();
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(!s.ended_at_peak());

        // Frame 5: bounce further up to y = 120 -> still below peak 180.
        s.push_active_band_rgb24(&slice_page_rgb(&page, width, 120, band_h), 6000)
            .unwrap();
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(!s.ended_at_peak());

        // Frame 6: scroll back DOWN to exact high-water peak y = 180 -> ended_at_peak becomes true!
        s.push_active_band_rgb24(&slice_page_rgb(&page, width, 180, band_h), 7000)
            .unwrap();
        assert!(s.ended_at_peak());

        // Frame 7: trailing bounce back to y = 140 -> ended_at_peak returns to false, peak still preserved.
        s.push_active_band_rgb24(&slice_page_rgb(&page, width, 140, band_h), 8000)
            .unwrap();
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(!s.ended_at_peak());

        let (_, res) = s.finalize_rgb24(None).unwrap();
        assert_eq!(res.stitched_height, (band_h + 180) as u32);
    }

    #[test]
    fn micro_scroll_periodic_grid_and_sparse_retina_text_stitching() {
        let width = 160usize;
        let band_h = 200usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // 1. Micro-scroll (< 25% of band_h: total 30 px = 15%, flush_pending_peak()-only commit).
        {
            let page = make_unique_rgb_page(width, 400, 0x7474_def0);
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            for (i, &sy) in [10usize, 20, 30].iter().enumerate() {
                assert_eq!(
                    s.push_active_band_rgb24(
                        &slice_page_rgb(&page, width, sy, band_h),
                        ((i + 1) as u64) * 16_000,
                    )
                    .unwrap(),
                    FrameAction::SkippedSubThreshold
                );
            }
            assert_eq!(s.peak_frame_index(), 3);
            assert!(s.ended_at_peak());
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stats.confident_matches, 1);
            assert_eq!(res.stitched_height, (band_h + 30) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 30));
        }

        // 2. Periodic multi-column grid with per-tile unique thumbnail content (verifies accurate dy
        //    and elevated runner_up_confidence telemetry from the repeating grid geometry).
        {
            let page_h = 800usize;
            let stride = width * 3;
            let mut grid = vec![246u8; page_h * stride];
            for y in 0..page_h {
                let row_id = y / 40;
                let ry = y % 40;
                for x in 0..width {
                    let col = x / 40;
                    let cx = x % 40;
                    let off = y * stride + x * 3;
                    if (3..37).contains(&ry) && (3..37).contains(&cx) {
                        // Identical periodic tile frame + unique per-(row_id, col) inner thumbnail.
                        let border = ry <= 4 || ry >= 35 || cx <= 4 || cx >= 35;
                        let tile_seed = (row_id * 31 + col * 17) as u8;
                        let thumb_base = 80 + (tile_seed.wrapping_mul(53) % 130);
                        let inner_mark = (8..32).contains(&ry)
                            && (8..32).contains(&cx)
                            && (cx / 4 + row_id * 7 + col * 5 + ry / 5).is_multiple_of(3);
                        let v = if border {
                            40
                        } else if inner_mark {
                            thumb_base.saturating_sub(55)
                        } else {
                            thumb_base
                        };
                        grid[off] = v;
                        grid[off + 1] = v;
                        grid[off + 2] = v;
                    }
                }
            }
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&grid, width, 0, band_h), 0)
                .unwrap();
            for (i, &sy) in [96usize, 192, 288].iter().enumerate() {
                assert_eq!(
                    s.push_active_band_rgb24(
                        &slice_page_rgb(&grid, width, sy, band_h),
                        ((i + 1) as u64) * 33_000,
                    )
                    .unwrap(),
                    FrameAction::Committed
                );
            }
            let (_, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 288) as u32);
            assert!(res.seams.iter().all(|seam| seam.runner_up_confidence > 0.2));
        }

        // 3. Sparse Retina text over wide white margins + tall solid hero section.
        {
            let page_h = 900usize;
            let stride = width * 3;
            let mut doc = vec![252u8; page_h * stride];
            // Tall solid hero block (y = 0..70) + sparse dark 2px text lines below (y = 70..900).
            for y in 0..70 {
                for x in 12..(width - 12) {
                    let off = y * stride + x * 3;
                    doc[off] = 24;
                    doc[off + 1] = 36;
                    doc[off + 2] = 64;
                }
            }
            for y in 70..page_h {
                let line_id = (y - 70) / 18;
                let ly = (y - 70) % 18;
                if (4..11).contains(&ly) {
                    let line_w = 48 + ((line_id * 31) % 76);
                    for x in 18..(18 + line_w).min(width - 18) {
                        // Realistic multi-pixel word runs separated by word spaces (survives 4x
                        // horizontal downscaling cleanly while remaining sparse dark text on white).
                        let word_slot = (x + (line_id * 17) % 23) / 10;
                        let in_word = !(word_slot * 13 + line_id * 5).is_multiple_of(5);
                        if in_word {
                            let off = y * stride + x * 3;
                            doc[off] = 20;
                            doc[off + 1] = 22;
                            doc[off + 2] = 26;
                        }
                    }
                }
            }
            let mut s =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s.push_initial_frame_rgb24(&slice_page_rgb(&doc, width, 0, band_h), 0)
                .unwrap();
            for (i, &sy) in [95usize, 190, 285].iter().enumerate() {
                assert_eq!(
                    s.push_active_band_rgb24(
                        &slice_page_rgb(&doc, width, sy, band_h),
                        ((i + 1) as u64) * 33_000,
                    )
                    .unwrap(),
                    FrameAction::Committed
                );
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            assert_eq!(res.stitched_height, (band_h + 285) as u32);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, slice_page_rgb(&doc, width, 0, band_h + 285));
        }
    }

    #[test]
    fn post_flush_tight_boundary_and_local_refinement_preserves_peak_without_underflow() {
        // White-box test at the exact minimum band height (band_h = 64, max_overlap_delta = 32):
        // Frame 1 (pending_peak) has drifted virtual_y = 25 while its true image is at y = 31
        // (exact maximum refined_dy = max_overlap_delta - 1 = 31).
        // Frame 2 arrives with drifted virtual_y = 32 (raw_delta = 32 >= max_overlap_delta = 32),
        // triggering `flush_pending_peak()`, which commits Frame 1 at committed_y = 31 ->
        // post-flush raw_delta = 32 - 31 = 1 (the exact tightest reachable post-flush boundary
        // since Case 2 caps refined_dy < max_overlap_delta and Case 1 enforces peak < meta),
        // and `flushed_peak == true` forces `match_bands_local` to refine Frame 2 directly against
        // newly committed Frame 1 (y = 31 -> y = 36, dy = +5) with zero panic or underflow!
        let width = 120usize;
        let band_h = 64usize; // MIN_ACTIVE_BAND_PX -> max_overlap_delta = 32
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 300, 0x8888_cafe);

        let mut s =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        s.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 1000)
            .unwrap();

        // Install Frame 1 as pending_peak with drifted virtual_y = 25, true image at y = 31,
        // and diverged track_anchor_y = 25 so flush_pending_peak() runs match_bands_local (25 -> 31).
        let peak_rgb = slice_page_rgb(&page, width, 31, band_h);
        let peak_band =
            DownscaledBand::from_rgb24(&peak_rgb, width as u32, band_h as u32).unwrap();
        {
            let st = s.state.as_mut().unwrap();
            st.track_anchor = peak_band.clone();
            st.track_anchor_y = 25;
            st.virtual_y = 25;
            st.pending_peak = Some(PendingPeak {
                rgb: peak_rgb,
                band: peak_band,
                meta: CommitMeta {
                    virtual_y: 25,
                    frame_index: 1,
                    timestamp_us: 2000,
                    confidence: 0.99,
                    runner_up_confidence: 0.1,
                },
            });
        }
        s.peak_frame_index = 1;
        s.peak_timestamp_us = 2000;
        s.ended_at_peak = true;
        s.frames_processed = 2;

        // Frame 2 has true image at y = 38 (+7 px past peak's true y = 31, so match against
        // track_anchor at y=31 returns dy=+7 -> virtual_y = 25 + 7 = 32 == max_overlap_delta!).
        let action = s
            .push_active_band_rgb24(&slice_page_rgb(&page, width, 38, band_h), 3000)
            .unwrap();
        assert_eq!(action, FrameAction::Committed);
        assert_eq!(s.peak_frame_index(), 2);
        assert_eq!(s.peak_timestamp_us(), 3000);
        assert!(s.ended_at_peak());

        let (store, res) = s.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stats.confident_matches, 2);
        assert_eq!(res.seams.len(), 2);
        assert_eq!(res.seams[0].dy, 31);
        assert_eq!(res.seams[1].dy, 7);
        assert_eq!(res.stitched_height, (band_h + 38) as u32);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 38));
    }

    // -------------------------------------------------------------------------
    // Wave 2 Commit 1: Overlap-based right-edge vertical scrollbar erasure tests
    // -------------------------------------------------------------------------

    /// Alpha-blends a single RGB pixel onto `dst` with rounded integer blending.
    fn alpha_blend_px(dst: &mut [u8], src: [u8; 3], alpha: f32) {
        let a = alpha.clamp(0.0, 1.0);
        let inv = 1.0 - a;
        for c in 0..3 {
            let v = (f32::from(dst[c]) * inv + f32::from(src[c]) * a).round();
            dst[c] = v.clamp(0.0, 255.0) as u8;
        }
    }

    /// Paints a realistic vertical iOS scrollbar capsule (with 1-px horizontal AA edges and 2-row
    /// rounded AA tips) onto an RGB24 frame band `[0..band_h)`.
    #[allow(clippy::too_many_arguments)]
    fn paint_scrollbar_capsule(
        band_rgb: &mut [u8],
        width: usize,
        band_h: usize,
        x_start: usize,
        bar_w: usize,
        y_start: usize,
        bar_h: usize,
        color: [u8; 3],
        alpha: f32,
        with_aa: bool,
    ) {
        if alpha <= 0.0 || bar_h == 0 || bar_w == 0 {
            return;
        }
        let stride = width * 3;
        let y_end = (y_start + bar_h).min(band_h);
        for y in y_start..y_end {
            let dist_from_top = y - y_start;
            let dist_from_bot = y_end - 1 - y;
            let row_alpha = if with_aa && (dist_from_top == 0 || dist_from_bot == 0) {
                alpha * 0.25
            } else if with_aa && (dist_from_top == 1 || dist_from_bot == 1) {
                alpha * 0.55
            } else {
                alpha
            };
            for x in x_start..(x_start + bar_w).min(width) {
                let off = y * stride + x * 3;
                alpha_blend_px(&mut band_rgb[off..off + 3], color, row_alpha);
            }
            if with_aa && dist_from_top >= 2 && dist_from_bot >= 2 {
                if x_start > 0 {
                    let off = y * stride + (x_start - 1) * 3;
                    alpha_blend_px(&mut band_rgb[off..off + 3], color, alpha * 0.14);
                }
                if x_start + bar_w < width {
                    let off = y * stride + (x_start + bar_w) * 3;
                    alpha_blend_px(&mut band_rgb[off..off + 3], color, alpha * 0.14);
                }
            }
        }
    }

    /// Builds a realistic light- or dark-mode feed page (`402×page_h`) with unique textured cards
    /// and horizontal card borders extending into the right-edge margin behind the scrollbar.
    fn make_realistic_feed_page(
        width: usize,
        page_h: usize,
        dark_mode: bool,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = seed;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let bg = if dark_mode { [10u8, 10, 12] } else { [248u8, 248, 250] };
        let card_bg = if dark_mode { [26u8, 26, 30] } else { [255u8, 255, 255] };
        let border = if dark_mode { [56u8, 56, 64] } else { [204u8, 206, 212] };
        let stride = width * 3;
        let mut page = vec![0u8; page_h * stride];

        for y in 0..page_h {
            for x in 0..width {
                let off = y * stride + x * 3;
                page[off..off + 3].copy_from_slice(&bg);
            }
        }

        // Paint distinct cards + full-width hairline separators that pass behind the right scrollbar.
        let card_pitch = 96usize;
        let card_left = 14usize;
        let card_right = width.saturating_sub(14);
        for card_id in 0..page_h.div_ceil(card_pitch) {
            let cy0 = card_id * card_pitch + 8;
            let cy1 = (cy0 + card_pitch - 16).min(page_h);
            // Full-width hairline divider at card top crossing the entire width including right margin.
            if cy0 > 2 && cy0 - 2 < page_h {
                let hy = cy0 - 2;
                for x in 0..width {
                    let off = hy * stride + x * 3;
                    page[off..off + 3].copy_from_slice(&border);
                }
            }
            // Card interior & unique 8x8 tiles so NCC matching locks cleanly at exact dy.
            for y in cy0..cy1 {
                for x in card_left..card_right {
                    let off = y * stride + x * 3;
                    let is_border = y == cy0 || y + 1 == cy1 || x == card_left || x + 1 == card_right;
                    page[off..off + 3].copy_from_slice(if is_border { &border } else { &card_bg });
                }
            }
            for ty in ((cy0 + 6)..cy1.saturating_sub(6)).step_by(8) {
                for tx in ((card_left + 8)..card_right.saturating_sub(8)).step_by(8) {
                    let v = next();
                    let tone = if dark_mode {
                        [
                            60 + ((v & 0x7f) as u8),
                            60 + (((v >> 8) & 0x7f) as u8),
                            60 + (((v >> 16) & 0x7f) as u8),
                        ]
                    } else {
                        [
                            40 + ((v & 0x9f) as u8),
                            40 + (((v >> 8) & 0x9f) as u8),
                            40 + (((v >> 16) & 0x9f) as u8),
                        ]
                    };
                    for yy in ty..(ty + 6).min(cy1.saturating_sub(4)) {
                        for xx in tx..(tx + 6).min(card_right.saturating_sub(4)) {
                            let off = yy * stride + xx * 3;
                            page[off..off + 3].copy_from_slice(&tone);
                        }
                    }
                }
            }
        }
        page
    }

    /// Computes `(mad_rgb, max_vertical_diff_run_ge_16)` over `[y0..y1) × [x0..x1)`.
    fn measure_rect_diff_stats(
        actual: &[u8],
        expected: &[u8],
        width: usize,
        x0: usize,
        x1: usize,
        y0: usize,
        y1: usize,
    ) -> (f64, usize) {
        let stride = width * 3;
        let mut sad = 0u64;
        let mut count = 0u64;
        let mut cur_run = 0usize;
        let mut max_run = 0usize;
        for y in y0..y1 {
            let mut row_has_diff = false;
            for x in x0..x1 {
                let off = y * stride + x * 3;
                let a = &actual[off..off + 3];
                let b = &expected[off..off + 3];
                sad += u64::from(a[0].abs_diff(b[0]))
                    + u64::from(a[1].abs_diff(b[1]))
                    + u64::from(a[2].abs_diff(b[2]));
                count += 3;
                if max_channel_diff(a, b) >= SCROLLBAR_DIFF_THRESHOLD {
                    row_has_diff = true;
                }
            }
            if row_has_diff {
                cur_run += 1;
                max_run = max_run.max(cur_run);
            } else {
                cur_run = 0;
            }
        }
        let mad = if count == 0 {
            0.0
        } else {
            sad as f64 / count as f64
        };
        (mad, max_run)
    }

    #[test]
    fn scrollbar_erasure_light_mode_continuous_scroll_matches_ground_truth() {
        let width = 402usize;
        let band_h = 500usize;
        let max_scroll = 900usize;
        let page = make_realistic_feed_page(width, band_h + max_scroll + 64, false, 0x5C80_0001);
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let strip_x0 = width - 10; // width / 40 = 10 <= margin 20

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        let render_frame = |sy: usize| -> Vec<u8> {
            let mut band = slice_page_rgb(&page, width, sy, band_h);
            // Opposite-moving thumb in page coordinates (moves downward in viewport as sy increases).
            let thumb_h = 72usize;
            let track = band_h - thumb_h - 16;
            let thumb_y = 8 + (sy * track) / max_scroll;
            paint_scrollbar_capsule(
                &mut band,
                width,
                band_h,
                width - 5,
                3,
                thumb_y,
                thumb_h,
                [0, 0, 0],
                0.38,
                true,
            );
            band
        };

        stitcher.push_initial_frame_rgb24(&render_frame(0), 0).unwrap();
        let mut sy = 0usize;
        let mut idx = 1u64;
        while sy < max_scroll {
            sy = (sy + 30).min(max_scroll);
            stitcher
                .push_active_band_rgb24(&render_frame(sy), idx * 33_333)
                .unwrap();
            idx += 1;
        }

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + max_scroll) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        let ground_truth = slice_page_rgb(&page, width, 0, band_h + max_scroll);

        // Interior rows (covered by overlapping commits) in the rightmost 2.5% strip:
        let interior_y0 = band_h / 2;
        let interior_y1 = band_h + max_scroll - band_h / 2;
        let (strip_mad, max_capsule_run) = measure_rect_diff_stats(
            &pixels,
            &ground_truth,
            width,
            strip_x0,
            width,
            interior_y0,
            interior_y1,
        );
        assert!(
            strip_mad < 1.0,
            "expected light-mode right-edge strip MAD < 1.0, got {strip_mad:.4}"
        );
        assert_eq!(
            max_capsule_run, 0,
            "expected zero remaining scrollbar capsule rows in interior, got run of {max_capsule_run}"
        );
        // Pixels left of strip_x0 must be untouched (exact match with ground truth).
        let (left_mad, _) = measure_rect_diff_stats(
            &pixels,
            &ground_truth,
            width,
            0,
            strip_x0,
            0,
            band_h + max_scroll,
        );
        assert_eq!(left_mad, 0.0);
    }

    #[test]
    fn scrollbar_erasure_oled_dark_mode_continuous_scroll_is_polarity_agnostic() {
        let width = 402usize;
        let band_h = 500usize;
        let max_scroll = 900usize;
        let page = make_realistic_feed_page(width, band_h + max_scroll + 64, true, 0xDA8C_0002);
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let strip_x0 = width - 10;

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        let render_frame = |sy: usize| -> Vec<u8> {
            let mut band = slice_page_rgb(&page, width, sy, band_h);
            let thumb_h = 72usize;
            let track = band_h - thumb_h - 16;
            let thumb_y = 8 + (sy * track) / max_scroll;
            paint_scrollbar_capsule(
                &mut band,
                width,
                band_h,
                width - 5,
                3,
                thumb_y,
                thumb_h,
                [255, 255, 255],
                0.45,
                true,
            );
            band
        };

        stitcher.push_initial_frame_rgb24(&render_frame(0), 0).unwrap();
        let mut sy = 0usize;
        let mut idx = 1u64;
        while sy < max_scroll {
            sy = (sy + 30).min(max_scroll);
            stitcher
                .push_active_band_rgb24(&render_frame(sy), idx * 33_333)
                .unwrap();
            idx += 1;
        }

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + max_scroll) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        let ground_truth = slice_page_rgb(&page, width, 0, band_h + max_scroll);
        let interior_y0 = band_h / 2;
        let interior_y1 = band_h + max_scroll - band_h / 2;
        let (strip_mad, max_capsule_run) = measure_rect_diff_stats(
            &pixels,
            &ground_truth,
            width,
            strip_x0,
            width,
            interior_y0,
            interior_y1,
        );
        assert!(
            strip_mad < 1.0,
            "expected OLED dark-mode right-edge strip MAD < 1.0, got {strip_mad:.4}"
        );
        assert_eq!(
            max_capsule_run, 0,
            "expected zero remaining dark-mode scrollbar capsules, got run of {max_capsule_run}"
        );
    }

    #[test]
    fn scrollbar_erasure_scroll_and_pause_auto_hide_fade() {
        let width = 402usize;
        let band_h = 460usize;
        let max_scroll = 720usize;
        let page = make_realistic_feed_page(width, band_h + max_scroll + 64, false, 0xFA0E_0003);
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let strip_x0 = width - 10;

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();

        // 4 swipes of 180 px each, with auto-hide pause fade (0.40 -> 0.24 -> 0.10 -> 0.0) between
        // swipes and re-appearance at 0.40 on each swipe.
        let mut frames: Vec<(usize, f32)> = Vec::new();
        frames.push((0, 0.40));
        let mut sy = 0usize;
        for swipe in 0..4 {
            for _ in 0..6 {
                sy += 30;
                frames.push((sy, 0.40));
            }
            // Pause with gradual opacity fade to hidden (triggers pause commit on clean/faded pairs).
            for &alpha in &[0.24f32, 0.10, 0.0, 0.0] {
                frames.push((sy, alpha));
            }
            if swipe < 3 {
                // Brief re-appear right before next swipe starts.
                frames.push((sy, 0.36));
            }
        }

        let render = |scroll_y: usize, alpha: f32| -> Vec<u8> {
            let mut band = slice_page_rgb(&page, width, scroll_y, band_h);
            let thumb_h = 68usize;
            let track = band_h - thumb_h - 16;
            let thumb_y = 8 + (scroll_y * track) / max_scroll;
            paint_scrollbar_capsule(
                &mut band,
                width,
                band_h,
                width - 5,
                3,
                thumb_y,
                thumb_h,
                [0, 0, 0],
                alpha,
                true,
            );
            band
        };

        stitcher
            .push_initial_frame_rgb24(&render(frames[0].0, frames[0].1), 0)
            .unwrap();
        for (i, &(scroll_y, alpha)) in frames.iter().enumerate().skip(1) {
            stitcher
                .push_active_band_rgb24(&render(scroll_y, alpha), (i as u64) * 33_333)
                .unwrap();
        }

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + max_scroll) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        let ground_truth = slice_page_rgb(&page, width, 0, band_h + max_scroll);
        let interior_y0 = band_h / 2;
        let interior_y1 = band_h + max_scroll - band_h / 2;
        let (strip_mad, max_capsule_run) = measure_rect_diff_stats(
            &pixels,
            &ground_truth,
            width,
            strip_x0,
            width,
            interior_y0,
            interior_y1,
        );
        assert!(
            strip_mad < 1.0,
            "expected scroll-and-pause auto-hide strip MAD < 1.0, got {strip_mad:.4}"
        );
        assert_eq!(max_capsule_run, 0);
    }

    #[test]
    fn scrollbar_erasure_partial_self_overlap_and_opacity_fade_splits_polarity() {
        let width = 402usize;
        let roi_margin = RoiHorizontalLayout::for_width(width as u32)
            .unwrap()
            .margin() as usize;
        let band_h = 600usize;
        let delta = 150usize;
        let overlap = band_h - delta; // 450
        let stride = width * 3;
        let bg = [245u8, 245, 245];

        let make_clean = || {
            let mut buf = vec![0u8; band_h * stride];
            for px in buf.as_chunks_mut::<3>().0 {
                *px = bg;
            }
            buf
        };

        // Case A: prev at alpha = 0.38 on curr_y [0..145), curr fading at alpha = 0.15 on [100..425).
        {
            let mut prev = make_clean();
            let mut curr = make_clean();
            paint_scrollbar_capsule(
                &mut prev,
                width,
                band_h,
                width - 5,
                3,
                delta,
                145,
                [0, 0, 0],
                0.38,
                false,
            );
            paint_scrollbar_capsule(
                &mut curr,
                width,
                band_h,
                width - 5,
                3,
                100,
                325,
                [0, 0, 0],
                0.15,
                false,
            );

            scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

            // Clean half [0..100): curr was clean, prev had 0.38 -> BOTH must now be exact clean bg!
            for curr_y in 0..100 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    let p = &prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3];
                    let c = &curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3];
                    assert_eq!(p, &bg, "prev not cleaned on [0..100) at curr_y={curr_y}, x={x}");
                    assert_eq!(c, &bg, "curr corrupted on [0..100) at curr_y={curr_y}, x={x}");
                }
            }

            // Clean half [145..425): prev was clean, curr had 0.15 -> BOTH must now be exact clean bg!
            // (Also verifies zero tip-halo bleed across the polarity boundary at y=145, 146!)
            for curr_y in 145..425 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    let p = &prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3];
                    let c = &curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3];
                    assert_eq!(p, &bg, "prev corrupted on [145..425) at curr_y={curr_y}, x={x}");
                    assert_eq!(c, &bg, "curr not cleaned on [145..425) at curr_y={curr_y}, x={x}");
                }
            }

            // Overlap zone [100..145): prev (0.38 -> 152) was improved to curr's fainter (0.15 -> 208).
            let mut expected_faint = bg;
            alpha_blend_px(&mut expected_faint, [0, 0, 0], 0.15);
            for curr_y in 100..145 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    let p = &prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3];
                    let c = &curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3];
                    assert_eq!(p, &expected_faint);
                    assert_eq!(c, &expected_faint);
                }
            }
        }

        // Case B: Ambiguous overlap rows break runs cleanly (nearly equal opposing diffs on [100..145)).
        {
            let mut prev = make_clean();
            let mut curr = make_clean();
            paint_scrollbar_capsule(
                &mut prev,
                width,
                band_h,
                width - 5,
                3,
                delta,
                145,
                [0, 0, 0],
                0.38,
                false,
            );
            paint_scrollbar_capsule(
                &mut curr,
                width,
                band_h,
                width - 5,
                3,
                100,
                325,
                [0, 0, 0],
                0.37,
                false,
            );
            // Make [100..145) symmetrically differ by +/- 10 around bg=245 (235 vs 255 -> diff = 20 >= 16,
            // dist_prev = 30 == dist_curr = 30 -> exact Ambiguous!).
            for curr_y in 100..145 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    let p = &mut prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3];
                    let c = &mut curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3];
                    p.copy_from_slice(&[235, 235, 235]);
                    c.copy_from_slice(&[255, 255, 255]);
                }
            }

            scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

            // Both clean halves [0..100) and [145..425) are scrubbed to clean bg; ambiguous zone untouched.
            for curr_y in 0..100 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    assert_eq!(&prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3], &bg);
                    assert_eq!(&curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3], &bg);
                }
            }
            for curr_y in 100..145 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    assert_eq!(
                        &prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3],
                        &[235, 235, 235]
                    );
                    assert_eq!(
                        &curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3],
                        &[255, 255, 255]
                    );
                }
            }
            for curr_y in 145..425 {
                let prev_y = delta + curr_y;
                for x in (width - 5)..(width - 2) {
                    assert_eq!(&prev[prev_y * stride + x * 3..prev_y * stride + x * 3 + 3], &bg);
                    assert_eq!(&curr[curr_y * stride + x * 3..curr_y * stride + x * 3 + 3], &bg);
                }
            }
        }
    }

    #[test]
    fn scrollbar_erasure_card_boundary_at_strip_x0_never_inverts_clean_frame() {
        let width = 402usize;
        let roi_margin = RoiHorizontalLayout::for_width(width as u32)
            .unwrap()
            .margin() as usize;
        let strip_w = (width / 40).clamp(6, 36).min(roi_margin);
        let strip_x0 = width - strip_w; // 392
        let band_h = 200usize;
        let delta = 60usize;
        let overlap = band_h - delta;
        let stride = width * 3;

        // Test both polarities:
        // 1. Dark card (luma ~30) ending right at strip_x0 beside white margin (245) + light-mode scrollbar.
        // 2. Bright card (250) ending right at strip_x0 beside OLED dark margin (10) + dark-mode scrollbar.
        struct CardBoundaryCase {
            card_rgb: [u8; 3],
            margin_rgb: [u8; 3],
            bar_rgb: [u8; 3],
            bar_alpha: f32,
        }
        let scenarios = [
            CardBoundaryCase {
                card_rgb: [30, 30, 32],
                margin_rgb: [245, 245, 245],
                bar_rgb: [0, 0, 0],
                bar_alpha: 0.38,
            },
            CardBoundaryCase {
                card_rgb: [250, 250, 250],
                margin_rgb: [10, 10, 10],
                bar_rgb: [255, 255, 255],
                bar_alpha: 0.45,
            },
        ];

        for CardBoundaryCase {
            card_rgb,
            margin_rgb,
            bar_rgb,
            bar_alpha,
        } in scenarios
        {
            // Test both typical inset (`width - 5`) and tight-to-`strip_x0` (`strip_x0 + 1`),
            // and both `prev` carrying the scrollbar and `curr` carrying the scrollbar.
            for bar_x in [width - 5, strip_x0 + 1] {
                for bar_in_curr in [false, true] {
                    let make_band = || {
                        let mut buf = vec![0u8; band_h * stride];
                        for y in 0..band_h {
                            for x in 0..width {
                                let off = y * stride + x * 3;
                                let c = if x < strip_x0 { card_rgb } else { margin_rgb };
                                buf[off..off + 3].copy_from_slice(&c);
                            }
                        }
                        buf
                    };

                    let mut prev = make_band();
                    let mut curr = make_band();
                    let expected_clean = make_band();

                    if bar_in_curr {
                        paint_scrollbar_capsule(
                            &mut curr, width, band_h, bar_x, 3, 20, 48, bar_rgb, bar_alpha, true,
                        );
                    } else {
                        paint_scrollbar_capsule(
                            &mut prev,
                            width,
                            band_h,
                            bar_x,
                            3,
                            delta + 20,
                            48,
                            bar_rgb,
                            bar_alpha,
                            true,
                        );
                    }

                    scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

                    // Both prev[delta..band_h) and curr[0..overlap) must match clean margin/card exactly!
                    for curr_y in 0..overlap {
                        let prev_y = delta + curr_y;
                        assert_eq!(
                            &prev[prev_y * stride..(prev_y + 1) * stride],
                            &expected_clean[prev_y * stride..(prev_y + 1) * stride],
                            "prev inverted or left residue (card={card_rgb:?}, bar_x={bar_x}, bar_in_curr={bar_in_curr}, curr_y={curr_y})"
                        );
                        assert_eq!(
                            &curr[curr_y * stride..(curr_y + 1) * stride],
                            &expected_clean[curr_y * stride..(curr_y + 1) * stride],
                            "curr inverted or left residue (card={card_rgb:?}, bar_x={bar_x}, bar_in_curr={bar_in_curr}, curr_y={curr_y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scrollbar_erasure_full_bleed_photo_modifies_zero_pixels() {
        let width = 402usize;
        let band_h = 300usize;
        let max_scroll = 600usize;
        let page = make_unique_rgb_page(width, band_h + max_scroll + 32, 0xF011_B1EE);
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();
        for (i, sy) in (30..=max_scroll).step_by(30).enumerate() {
            stitcher
                .push_active_band_rgb24(
                    &slice_page_rgb(&page, width, sy, band_h),
                    ((i + 1) as u64) * 33_333,
                )
                .unwrap();
        }
        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + max_scroll));
    }

    #[test]
    fn scrollbar_erasure_preserves_scrolling_right_edge_ui_accent_stripe() {
        let width = 402usize;
        let band_h = 400usize;
        let max_scroll = 600usize;
        let mut page = make_realistic_feed_page(width, band_h + max_scroll + 64, false, 0xACCE_0007);
        let stride = width * 3;
        let bar_x = width - 5;

        // Paint scrolling 3-px colored right-edge UI accent stripes at the exact scrollbar x!
        let accents: [(usize, usize, [u8; 3]); 3] = [
            (180, 260, [230, 52, 78]),
            (460, 540, [28, 138, 240]),
            (720, 800, [36, 180, 92]),
        ];
        for &(y0, y1, rgb) in &accents {
            for y in y0..y1 {
                for x in bar_x..(bar_x + 3) {
                    let off = y * stride + x * 3;
                    page[off..off + 3].copy_from_slice(&rgb);
                }
            }
        }

        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let ground_truth = slice_page_rgb(&page, width, 0, band_h + max_scroll);

        // 1. Without any scrollbar: exact byte-for-byte equality with ground truth (0 pixels erased).
        {
            let mut stitcher =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            stitcher
                .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            for (i, sy) in (30..=max_scroll).step_by(30).enumerate() {
                stitcher
                    .push_active_band_rgb24(
                        &slice_page_rgb(&page, width, sy, band_h),
                        ((i + 1) as u64) * 33_333,
                    )
                    .unwrap();
            }
            let (store, res) = stitcher.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            let (_, _, pixels) = read_all_strip_pixels(store);
            assert_eq!(pixels, ground_truth);
        }

        // 2. With a real translucent scrollbar ALSO moving on the same page: every scrolling
        //    accent stripe stays exact byte-for-byte intact while the scrollbar is erased!
        {
            let mut stitcher =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            let render = |sy: usize| -> Vec<u8> {
                let mut band = slice_page_rgb(&page, width, sy, band_h);
                let thumb_h = 56usize;
                let track = band_h - thumb_h - 16;
                let thumb_y = 8 + (sy * track) / max_scroll;
                paint_scrollbar_capsule(
                    &mut band, width, band_h, bar_x, 3, thumb_y, thumb_h, [0, 0, 0], 0.38, true,
                );
                band
            };
            stitcher.push_initial_frame_rgb24(&render(0), 0).unwrap();
            for (i, sy) in (30..=max_scroll).step_by(30).enumerate() {
                stitcher
                    .push_active_band_rgb24(&render(sy), ((i + 1) as u64) * 33_333)
                    .unwrap();
            }
            let (store, res) = stitcher.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            let (_, _, pixels) = read_all_strip_pixels(store);
            for &(y0, y1, _) in &accents {
                for y in y0..y1 {
                    let off0 = y * stride + bar_x * 3;
                    let off1 = off0 + 3 * 3;
                    assert_eq!(
                        &pixels[off0..off1],
                        &ground_truth[off0..off1],
                        "scrolling right-edge accent stripe damaged at y={y}"
                    );
                }
            }
        }
    }

    #[test]
    fn scrollbar_erasure_narrow_width_and_run_length_boundaries() {
        let band_h = 200usize;
        let delta = 60usize;
        let overlap = band_h - delta;

        // 1. width = 79 (margin = 3 < 6) and width = 119 (margin = 5 < 6) -> strictly skipped (0 bytes touched).
        for width in [79usize, 119] {
            let layout = RoiHorizontalLayout::for_width(width as u32).unwrap();
            assert!(layout.margin() < 6);
            let stride = width * 3;
            let mut prev = vec![245u8; band_h * stride];
            let mut curr = vec![245u8; band_h * stride];
            paint_scrollbar_capsule(
                &mut curr,
                width,
                band_h,
                width - 4,
                3,
                20,
                40,
                [0, 0, 0],
                0.40,
                false,
            );
            let prev_before = prev.clone();
            let curr_before = curr.clone();
            scrub_scrollbar_overlap(
                &mut prev,
                &mut curr,
                width,
                layout.margin() as usize,
                delta,
                overlap,
            );
            assert_eq!(prev, prev_before, "width={width} must skip scrubbing prev");
            assert_eq!(curr, curr_before, "width={width} must skip scrubbing curr");
        }

        // 2. width = 120 (margin = 6 == strip_w, strip_x0 = 114): active, zero writes left of strip_x0.
        {
            let width = 120usize;
            let layout = RoiHorizontalLayout::for_width(width as u32).unwrap();
            assert_eq!(layout.margin(), 6);
            let strip_x0 = width - 6; // 114
            let stride = width * 3;
            let mut prev = vec![245u8; band_h * stride];
            let mut curr = vec![245u8; band_h * stride];

            // Paint scrollbar inside [114..120) at x = 116..=118 (rows 20..60).
            paint_scrollbar_capsule(
                &mut curr, width, band_h, 116, 3, 20, 40, [0, 0, 0], 0.38, true,
            );
            // Plant a subtle differing pixel at x = 113 (1 px left of strip_x0) keeping
            // [ref_x0..strip_x0) mean_rgb_diff = 18 / 12 = 1.5 <= 14.0!
            for curr_y in 20..60 {
                let off = curr_y * stride + (strip_x0 - 1) * 3;
                curr[off] = 227;
            }
            let curr_left_before: Vec<u8> = (0..band_h)
                .flat_map(|y| curr[y * stride..y * stride + strip_x0 * 3].iter().copied())
                .collect();
            let prev_left_before: Vec<u8> = (0..band_h)
                .flat_map(|y| prev[y * stride..y * stride + strip_x0 * 3].iter().copied())
                .collect();

            scrub_scrollbar_overlap(
                &mut prev,
                &mut curr,
                width,
                layout.margin() as usize,
                delta,
                overlap,
            );

            // Scrollbar inside [strip_x0..width) is completely erased.
            for curr_y in 18..62 {
                for x in strip_x0..width {
                    let off = curr_y * stride + x * 3;
                    assert_eq!(&curr[off..off + 3], &[245, 245, 245]);
                }
            }
            // Zero bytes left of strip_x0 were modified in either prev or curr!
            let curr_left_after: Vec<u8> = (0..band_h)
                .flat_map(|y| curr[y * stride..y * stride + strip_x0 * 3].iter().copied())
                .collect();
            let prev_left_after: Vec<u8> = (0..band_h)
                .flat_map(|y| prev[y * stride..y * stride + strip_x0 * 3].iter().copied())
                .collect();
            assert_eq!(curr_left_after, curr_left_before);
            assert_eq!(prev_left_after, prev_left_before);
        }

        // 3. Exact run-length boundary (7 rows -> untouched vs 8 rows -> erased) and wide >75% guard.
        {
            let width = 402usize;
            let roi_margin = RoiHorizontalLayout::for_width(width as u32)
                .unwrap()
                .margin() as usize;
            let strip_w = 10usize;
            let strip_x0 = width - strip_w;
            let stride = width * 3;

            // 7 rows (< MIN_SCROLLBAR_RUN_ROWS = 8) -> untouched.
            let mut prev7 = vec![245u8; band_h * stride];
            let mut curr7 = vec![245u8; band_h * stride];
            paint_scrollbar_capsule(
                &mut curr7, width, band_h, width - 5, 3, 30, 7, [0, 0, 0], 0.38, false,
            );
            let curr7_before = curr7.clone();
            scrub_scrollbar_overlap(&mut prev7, &mut curr7, width, roi_margin, delta, overlap);
            assert_eq!(curr7, curr7_before, "7-row run must not be erased");

            // 8 rows (== MIN_SCROLLBAR_RUN_ROWS) -> erased cleanly.
            let mut prev8 = vec![245u8; band_h * stride];
            let mut curr8 = vec![245u8; band_h * stride];
            paint_scrollbar_capsule(
                &mut curr8, width, band_h, width - 5, 3, 30, 8, [0, 0, 0], 0.38, false,
            );
            scrub_scrollbar_overlap(&mut prev8, &mut curr8, width, roi_margin, delta, overlap);
            assert_eq!(curr8, prev8, "8-row run must be cleanly erased");

            // Wide left-anchored UI starting at strip_x0 spanning 8/10 (> 75%) -> untouched.
            let mut prev_wide = vec![245u8; band_h * stride];
            let mut curr_wide = vec![245u8; band_h * stride];
            paint_scrollbar_capsule(
                &mut curr_wide, width, band_h, strip_x0, 8, 30, 40, [0, 0, 0], 0.38, false,
            );
            let curr_wide_before = curr_wide.clone();
            scrub_scrollbar_overlap(
                &mut prev_wide,
                &mut curr_wide,
                width,
                roi_margin,
                delta,
                overlap,
            );
            assert_eq!(
                curr_wide, curr_wide_before,
                "wide left-anchored >75% strip diff must not be erased"
            );
        }
    }

    #[test]
    fn scrollbar_erasure_skipped_for_static_photo_wallpaper_in_crossfade_mirror_and_solid() {
        let width = 160usize; // margin = 8 >= 6, strip_w = 6, strip_x0 = 154
        let band_h = 200usize;
        let strip_x0 = width - 6;
        let stride = width * 3;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // Rich textured static wallpaper with high spatial variance across the ROI AND a localized
        // high-contrast vertical feature inside `[strip_x0..width)` (so `wallpaper[delta + y]` vs
        // `wallpaper[y]` WOULD trigger scrubbing if `!static_bg_detected` were missing!).
        let mut wallpaper = vec![0u8; band_h * stride];
        for y in 0..band_h {
            for x in 0..width {
                let off = y * stride + x * 3;
                let r = (30 + (y * 190) / band_h) as u8;
                let g = (40 + ((x * 3 + y) % 120)) as u8;
                let b = (210 - (y * 140) / band_h) as u8;
                wallpaper[off] = r;
                wallpaper[off + 1] = g;
                wallpaper[off + 2] = b;
            }
        }
        // Make `[strip_x0 - 4 .. width)` smooth cream EXCEPT a localized dark 3-px vertical photo
        // highlight at y=40..85 inside `[width - 4 .. width - 1)` so `prev[delta + y]` vs `curr[y]`
        // looks like a scrollbar capsule if wallpaper is mistakenly scrubbed!
        for y in 0..band_h {
            for x in (strip_x0 - 4)..width {
                let off = y * stride + x * 3;
                wallpaper[off] = 220;
                wallpaper[off + 1] = 215;
                wallpaper[off + 2] = 210;
            }
        }
        for y in 40..85 {
            for x in (width - 4)..(width - 1) {
                let off = y * stride + x * 3;
                wallpaper[off] = 90;
                wallpaper[off + 1] = 85;
                wallpaper[off + 2] = 80;
            }
        }

        // Scrolling chat bubbles strictly inside x in [24..116) with realistic spacing so >50% of
        // the ROI shows the textured static wallpaper while keeping crisp foreground motion.
        let total_scroll = 270usize;
        let cards_page = make_unique_rgb_page(width, band_h + total_scroll + 64, 0x57A7_1C09);
        let render_band = |sy: usize| -> Vec<u8> {
            let mut frame = wallpaper.clone();
            let card_pitch = 88usize;
            let card_h = 34usize;
            for y in 0..band_h {
                let page_y = sy + y;
                let card_id = page_y / card_pitch;
                let local_y = page_y % card_pitch;
                if local_y >= card_h {
                    continue;
                }
                let x0 = 24 + ((card_id * 17) % 24);
                let x1 = (x0 + 64).min(strip_x0 - 16);
                for x in x0..x1 {
                    let dst = y * stride + x * 3;
                    let src = page_y * stride + x * 3;
                    frame[dst..dst + 3].copy_from_slice(&cards_page[src..src + 3]);
                }
            }
            frame
        };

        // Build StaticBgLuma over 10 distinct scroll positions and confirm detection.
        let layout = RoiHorizontalLayout::for_width(width as u32).unwrap();
        let probe_offsets = [0usize, 30, 60, 90, 120, 150, 180, 210, 240, 270];
        let mut luma_frames = Vec::with_capacity(probe_offsets.len());
        for &sy in &probe_offsets {
            let b = render_band(sy);
            let (_, luma) = rgb_to_roi_downscaled_luma(&b, dims).unwrap();
            luma_frames.push(luma);
        }
        let luma_refs: Vec<&[u8]> = luma_frames.iter().map(Vec::as_slice).collect();
        let bg_luma = StaticBgLuma::from_probe_frames(
            layout,
            band_h as u32,
            &luma_refs,
            probe_offsets.len() - 1,
        )
        .unwrap();
        let bg_band = bg_luma.slice_crop_band(crop).unwrap();
        assert!(bg_band.is_detected(), "textured static wallpaper must be detected");

        let mut bg_store_init = RgbStripStore::create(
            MemStore::new(),
            NonZeroU32::new(width as u32).unwrap(),
            StripLimits::default(),
        )
        .unwrap();
        bg_store_init.append_rows(&wallpaper).unwrap();
        bg_store_init.finalize().unwrap();
        let bg_backing = bg_store_init.into_inner();

        let scroll_offsets = [0usize, 90, 180, 270];

        // 1. Crossfade mode: verify the right-edge wallpaper highlight at y=40..85 in Frame 0
        //    is preserved intact (never scrubbed out as a false scrollbar!).
        {
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                StitchBackground::<MemStore>::Crossfade,
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_band(0), 0).unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_band(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            let (_, _, pixels) = read_all_strip_pixels(store);

            // In Crossfade without scrubbing, Frame 0's unfeathered top rows [40..85) and the
            // final frame's unfeathered tail rows keep the exact dark highlight `[90, 85, 80]`,
            // AND specifically in the first commit's prev_only / final tail overlap (`y = 40..85`
            // of the second committed frame around output_y = 90 + 40 = 130..175 or first frame),
            // let's check rows `[40..60)` in Frame 0 AND `[total_scroll + 40 .. total_scroll + 85)`
            // in the final frame (which WAS inside the last commit's overlap `curr[40..85)`!).
            let final_highlight_y0 = total_scroll + 40;
            let final_highlight_y1 = total_scroll + 85;
            let mut intact_rows = 0usize;
            for y in final_highlight_y0..final_highlight_y1 {
                let off = y * stride + (width - 3) * 3;
                if pixels[off..off + 3] == [90, 85, 80] {
                    intact_rows += 1;
                }
            }
            assert!(
                intact_rows >= 20,
                "Crossfade static-bg right-edge wallpaper highlight was erroneously scrubbed (intact_rows={intact_rows})"
            );
        }

        // 2. Mirror mode: EVERY pixel in [strip_x0..width) across the entire output must equal
        //    wallpaper[mirror_row_index(content_y, band_h)] with ZERO false foreground artifacts!
        {
            let bg_store = RgbStripStore::open_finalized(bg_backing.clone()).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band.clone()),
                StitchBackground::Mirror {
                    bg_store,
                    compositor: comp,
                },
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_band(0), 0).unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_band(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            let (_, _, pixels) = read_all_strip_pixels(store);
            for content_y in 0..(band_h + total_scroll) {
                let mirrored_y =
                    crate::background::mirror_row_index(content_y as u64, band_h as u32) as usize;
                assert_eq!(
                    &pixels[content_y * stride + strip_x0 * 3..(content_y + 1) * stride],
                    &wallpaper[mirrored_y * stride + strip_x0 * 3..(mirrored_y + 1) * stride],
                    "Mirror mode right-edge wallpaper corrupted at content_y={content_y}"
                );
            }
        }

        // 3. Solid mode: EVERY pixel in [strip_x0..width) across the entire output must equal
        //    solid_rgb with ZERO false foreground artifacts!
        {
            let solid_rgb = [232u8, 228, 224];
            let bg_store = RgbStripStore::open_finalized(bg_backing).unwrap();
            let comp = BackgroundCompositor::new(width as u32, band_h as u32).unwrap();
            let mut s = ScrollStitcher::new_with_background(
                MemStore::new(),
                dims,
                crop,
                StitcherConfig::default(),
                Some(bg_band),
                StitchBackground::Solid {
                    bg_store,
                    compositor: comp,
                    solid_rgb,
                },
            )
            .unwrap();
            s.push_initial_frame_rgb24(&render_band(0), 0).unwrap();
            for (i, &sy) in scroll_offsets.iter().enumerate().skip(1) {
                s.push_active_band_rgb24(&render_band(sy), (i as u64) * 33_000)
                    .unwrap();
            }
            let (store, res) = s.finalize_rgb24(None).unwrap();
            assert_eq!(res.stats.gap_count, 0);
            let (_, _, pixels) = read_all_strip_pixels(store);
            for content_y in 0..(band_h + total_scroll) {
                for x in strip_x0..width {
                    let off = content_y * stride + x * 3;
                    assert_eq!(
                        &pixels[off..off + 3],
                        &solid_rgb,
                        "Solid mode right-edge wallpaper produced false foreground at content_y={content_y}, x={x}"
                    );
                }
            }
        }
    }

    #[test]
    fn scrollbar_erasure_atomic_failure_safety_on_output_limit_exceeded() {
        let width = 402usize;
        let band_h = 200usize;
        let page = make_realistic_feed_page(width, 400, false, 0xA70B_0010);
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();

        // Allow Frame 0 (200 rows) to succeed, while Frame 1 (delta = 100 -> projected 300 > 260)
        // triggers an overlapping Case 2 commit that fails with OutputLimitExceeded.
        let config = StitcherConfig {
            limits: StripLimits {
                max_height_px: 260,
                max_bytes: u64::MAX,
            },
            ..StitcherConfig::default()
        };
        let mut stitcher = ScrollStitcher::new(MemStore::new(), dims, crop, config).unwrap();

        // Frame 0 carries a prominent right-edge scrollbar capsule in rows [120..180) (inside
        // Frame 1's overlap `prev[100..200)`), which WOULD be scrubbed if scrubbing ran before
        // `validate_projected_total_height`.
        let mut f0 = slice_page_rgb(&page, width, 0, band_h);
        paint_scrollbar_capsule(
            &mut f0, width, band_h, width - 5, 3, 120, 60, [0, 0, 0], 0.38, true,
        );
        stitcher.push_initial_frame_rgb24(&f0, 0).unwrap();

        let prev_before = stitcher.state.as_ref().unwrap().prev_committed_rgb.clone();

        // Frame 1 at sy = 100 (target_stride = 90 -> immediate Case 2 commit, projected = 300 > 260)
        // has the scrollbar moved to rows [140..190), leaving rows [20..80) clean.
        let mut f1 = slice_page_rgb(&page, width, 100, band_h);
        paint_scrollbar_capsule(
            &mut f1, width, band_h, width - 5, 3, 140, 50, [0, 0, 0], 0.38, true,
        );
        let err = stitcher
            .push_active_band_rgb24(&f1, 33_333)
            .expect_err("projected height 300 > 260 must fail with OutputLimitExceeded");
        assert!(matches!(
            err,
            StitchError::OutputLimitExceeded {
                height: 300,
                max_height: 260,
                ..
            }
        ));

        // Atomic failure safety: `prev_committed_rgb` MUST be completely untouched!
        assert_eq!(
            stitcher.state.as_ref().unwrap().prev_committed_rgb,
            prev_before,
            "OutputLimitExceeded must leave prev_committed_rgb completely untouched"
        );
    }

    #[test]
    fn scrollbar_erasure_vertical_tip_aa_halo_boundaries() {
        let width = 402usize;
        let roi_margin = RoiHorizontalLayout::for_width(width as u32)
            .unwrap()
            .margin() as usize;
        let strip_w = (width / 40).clamp(6, 36).min(roi_margin);
        let strip_x0 = width - strip_w; // 392
        let ref_x0 = strip_x0 - 4; // 388
        let band_h = 160usize;
        let delta = 40usize;
        let overlap = band_h - delta; // 120
        let stride = width * 3;
        let bg = [245u8, 245, 245];

        let set_px = |buf: &mut [u8], y: usize, x: usize, rgb: [u8; 3]| {
            let off = y * stride + x * 3;
            buf[off..off + 3].copy_from_slice(&rgb);
        };
        let get_px = |buf: &[u8], y: usize, x: usize| -> [u8; 3] {
            let off = y * stride + x * 3;
            [buf[off], buf[off + 1], buf[off + 2]]
        };

        // (a) & (b): 1–2 AlignedNoDiff rows (6 <= diff < 16) above/below are cleaned, while the
        // 3rd adjacent row (step = 3) is left untouched.
        {
            let mut prev = vec![245u8; band_h * stride];
            let mut curr = vec![245u8; band_h * stride];
            let bar_x = width - 5; // 397..=399
            // Validated run at curr_y ∈ [30..50) (20 rows >= 8) in curr.
            paint_scrollbar_capsule(
                &mut curr, width, band_h, bar_x, 3, 30, 20, [0, 0, 0], 0.38, false,
            );
            // Plant AlignedNoDiff AA halo rows (diff = 12, 8, 10 — all in [6..16)) at steps 1, 2, 3
            // above (y = 29, 28, 27) and below (y = 50, 51, 52), including 1-px horizontal expansion.
            for (y, diff) in [(29, 12u8), (28, 8), (27, 10), (50, 12), (51, 8), (52, 10)] {
                let v = 245 - diff;
                for x in (bar_x - 1)..=(bar_x + 3) {
                    set_px(&mut curr, y, x, [v, v, v]);
                }
            }

            scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

            // Steps 1 & 2 above (29, 28) and below (50, 51) MUST be cleaned to exact bg.
            for y in [28usize, 29, 50, 51] {
                for x in (bar_x - 1)..=(bar_x + 3) {
                    assert_eq!(get_px(&curr, y, x), bg, "tip halo step 1..=2 not cleaned at y={y}, x={x}");
                }
            }
            // Step 3 above (27) and below (52) MUST remain untouched ([235, 235, 235]).
            for y in [27usize, 52] {
                for x in (bar_x - 1)..=(bar_x + 3) {
                    assert_eq!(
                        get_px(&curr, y, x),
                        [235, 235, 235],
                        "tip halo step 3 must not be touched at y={y}, x={x}"
                    );
                }
            }
        }

        // (c): An Excluded row (`ref_mean_diff > 14.0`) immediately adjacent to the run stops tip
        // halo expansion (neither step 1 Excluded nor step 2 AlignedNoDiff behind it is touched).
        {
            let mut prev = vec![245u8; band_h * stride];
            let mut curr = vec![245u8; band_h * stride];
            let bar_x = width - 5;
            paint_scrollbar_capsule(
                &mut curr, width, band_h, bar_x, 3, 30, 20, [0, 0, 0], 0.38, false,
            );
            // Make y = 29 (step 1 above) and y = 50 (step 1 below) Excluded via ref_mean_diff = 40 > 14.
            for y in [29usize, 50] {
                for x in ref_x0..strip_x0 {
                    set_px(&mut curr, y, x, [205, 205, 205]);
                }
            }
            // Plant diff = 10 halo pixels on both step 1 (Excluded: 29, 50) and step 2 (AlignedNoDiff: 28, 51).
            for y in [28usize, 29, 50, 51] {
                for x in bar_x..(bar_x + 3) {
                    set_px(&mut curr, y, x, [235, 235, 235]);
                }
            }

            scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

            for y in [28usize, 29, 50, 51] {
                for x in bar_x..(bar_x + 3) {
                    assert_eq!(
                        get_px(&curr, y, x),
                        [235, 235, 235],
                        "Excluded row must block tip halo expansion at y={y}, x={x}"
                    );
                }
            }
        }

        // (d): `run.start_y == 0` / `run.end_y == overlap` and `run.run_min_x == strip_x0` clamp
        // cleanly without out-of-bounds panic or bleed left of `strip_x0`.
        {
            let mut prev = vec![245u8; band_h * stride];
            let mut curr = vec![245u8; band_h * stride];

            // Run 1 starting right at curr_y = 0 (rows [0..16)) at x = strip_x0..strip_x0+3
            // (3/10 = 30% <= 75%, so accepted!) — exercises `start_y == 0` underflow clamp and
            // `tip_x0 = run_min_x.saturating_sub(1).max(strip_x0) == strip_x0`.
            paint_scrollbar_capsule(
                &mut curr, width, band_h, strip_x0, 3, 0, 16, [0, 0, 0], 0.38, false,
            );
            // Plant diff = 10 on tip row y = 16 at x = strip_x0 - 1 (left of strip_x0, ref_mean_diff = 10/4 = 2.5 <= 14)
            // AND at x = strip_x0 (inside strip).
            set_px(&mut curr, 16, strip_x0 - 1, [235, 235, 235]);
            set_px(&mut curr, 16, strip_x0, [235, 235, 235]);

            // Run 2 ending right at `run.end_y == overlap` (rows [overlap-16 .. overlap)) at x = strip_x0..strip_x0+3.
            paint_scrollbar_capsule(
                &mut curr,
                width,
                band_h,
                strip_x0,
                3,
                overlap - 16,
                16,
                [0, 0, 0],
                0.38,
                false,
            );
            // Plant diff = 10 on tip row y = overlap - 17 at x = strip_x0 - 1 (must stay untouched)
            // and x = strip_x0 (must be cleaned).
            set_px(&mut curr, overlap - 17, strip_x0 - 1, [235, 235, 235]);
            set_px(&mut curr, overlap - 17, strip_x0, [235, 235, 235]);

            scrub_scrollbar_overlap(&mut prev, &mut curr, width, roi_margin, delta, overlap);

            // Both boundary runs and their in-strip tip pixels are cleaned without panic.
            assert_eq!(get_px(&curr, 0, strip_x0), bg);
            assert_eq!(get_px(&curr, 16, strip_x0), bg);
            assert_eq!(get_px(&curr, overlap - 1, strip_x0), bg);
            assert_eq!(get_px(&curr, overlap - 17, strip_x0), bg);

            // Zero bleed left of `strip_x0` on either tip row!
            assert_eq!(get_px(&curr, 16, strip_x0 - 1), [235, 235, 235]);
            assert_eq!(get_px(&curr, overlap - 17, strip_x0 - 1), [235, 235, 235]);
        }
    }
}
