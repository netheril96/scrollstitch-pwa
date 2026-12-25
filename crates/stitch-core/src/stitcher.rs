use crate::matcher::{DownscaledBand, match_bands};
use crate::store::{ByteStore, RgbStripStore};
use crate::types::{
    BYTES_PER_RGBA_PIXEL, BYTES_PER_RGB_PIXEL, CropBand, FrameDims, MIN_OVERLAP_PX, MatchOutcome,
    SeamKind, SeamRecord, StitchError, StitchStats, StripLimits,
};

/// Default minimum downward pixel advance past `committed_max_y` before committing rows.
pub const DEFAULT_MIN_COMMIT_STEP_PX: u32 = 24;

/// Default minimum overlap ratio (`40%`) with the active anchor before forcing a commit or
/// upward re-anchor.
pub const DEFAULT_ANCHOR_MIN_OVERLAP_RATIO: f32 = 0.40;

/// Tuning and resource-ceiling parameters for [`ScrollStitcher`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StitcherConfig {
    pub min_commit_step_px: u32,
    pub anchor_min_overlap_ratio: f32,
    pub limits: StripLimits,
}

impl Default for StitcherConfig {
    fn default() -> Self {
        Self {
            min_commit_step_px: DEFAULT_MIN_COMMIT_STEP_PX,
            anchor_min_overlap_ratio: DEFAULT_ANCHOR_MIN_OVERLAP_RATIO,
            limits: StripLimits::default(),
        }
    }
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

#[derive(Debug, Clone)]
struct PendingTail {
    rows_rgb: Vec<u8>,
    target_virtual_y: i64,
    frame_index: u32,
    timestamp_us: u64,
    dy: i32,
    confidence: f32,
}

#[derive(Debug)]
struct ActiveState {
    anchor_frame: DownscaledBand,
    anchor_y: i64,
    last_committed_frame: DownscaledBand,
    last_committed_y: i64,
    virtual_y: i64,
    committed_max_y: i64,
    pending_tail: Option<PendingTail>,
}

/// Stateful, memory-bounded vertical scroll stitcher that spills committed RGB24 rows
/// sequentially into an [`RgbStripStore`].
#[derive(Debug)]
pub struct ScrollStitcher<S: ByteStore> {
    strip_store: RgbStripStore<S>,
    dims: FrameDims,
    crop: CropBand,
    min_commit_step_px: u32,
    min_anchor_overlap_px: u32,
    reverse_reanchor_drift_px: u32,
    active_rgb_scratch: Vec<u8>,
    state: Option<ActiveState>,
    frames_processed: u32,
    frames_skipped: u32,
    confident_matches: u32,
    gap_count: u32,
    upward_corrections: u32,
    seams: Vec<SeamRecord>,
    trace: Vec<FrameTraceSample>,
}

impl<S: ByteStore> ScrollStitcher<S> {
    /// Initializes a new stitcher and creates its unfinalized [`RgbStripStore`].
    pub fn new(
        store: S,
        dims: FrameDims,
        crop: CropBand,
        config: StitcherConfig,
    ) -> Result<Self, StitchError> {
        if crop.frame_height() != dims.height() {
            return Err(StitchError::InvalidCropBand {
                top: crop.top(),
                bottom: crop.bottom(),
                frame_height: dims.height(),
                min_active_band_px: crate::types::MIN_ACTIVE_BAND_PX,
            });
        }

        let strip_store = RgbStripStore::create(store, dims.width_nz(), config.limits)?;

        let band_h = crop.active_height();
        let min_commit_step_px = config.min_commit_step_px.clamp(1, band_h);
        let ratio = if config.anchor_min_overlap_ratio.is_finite() {
            config.anchor_min_overlap_ratio.clamp(0.10, 0.90)
        } else {
            DEFAULT_ANCHOR_MIN_OVERLAP_RATIO
        };
        let min_anchor_overlap_px = ((f64::from(band_h) * f64::from(ratio)).round() as u32)
            .clamp(MIN_OVERLAP_PX, band_h);
        // Ensure at least 50% of the matcher's search range remains as headroom during
        // reverse/return scrolling so fast back-and-forth flicks never jump over the
        // re-anchor window straight into a false gap.
        let max_search_shift = ((u64::from(band_h) * 85) / 100)
            .min(u64::from(band_h.saturating_sub(MIN_OVERLAP_PX))) as u32;
        let reverse_reanchor_drift_px = (max_search_shift / 2).max(1);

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

        Ok(Self {
            strip_store,
            dims,
            crop,
            min_commit_step_px,
            min_anchor_overlap_px,
            reverse_reanchor_drift_px,
            active_rgb_scratch: vec![0u8; scratch_len],
            state: None,
            frames_processed: 0,
            frames_skipped: 0,
            confident_matches: 0,
            gap_count: 0,
            upward_corrections: 0,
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

    pub const fn current_output_height(&self) -> u32 {
        self.strip_store.height()
    }

    pub const fn frames_processed(&self) -> u32 {
        self.frames_processed
    }

    /// Feeds Frame 0 as a full-frame packed RGBA32 buffer (`width * height * 4`).
    ///
    /// Spills top chrome (`0..crop.top`, if non-empty) and the initial active band
    /// (`crop.top..crop.bottom`) to the backing strip store and initializes the anchor.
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
        let limits = self.strip_store.limits();
        let initial_rows = self
            .crop
            .top_chrome_height()
            .checked_add(self.crop.active_height())
            .ok_or(StitchError::OutputLimitExceeded {
                height: u32::MAX,
                max_height: limits.max_height_px,
                projected_bytes: u64::MAX,
                max_bytes: limits.max_bytes,
            })?;
        let projected_bytes =
            crate::store::strip_total_bytes(self.dims.width(), initial_rows).map_err(|_| {
                StitchError::OutputLimitExceeded {
                    height: initial_rows,
                    max_height: limits.max_height_px,
                    projected_bytes: u64::MAX,
                    max_bytes: limits.max_bytes,
                }
            })?;
        if initial_rows > limits.max_height_px || projected_bytes > limits.max_bytes {
            return Err(StitchError::OutputLimitExceeded {
                height: initial_rows,
                max_height: limits.max_height_px,
                projected_bytes,
                max_bytes: limits.max_bytes,
            });
        }

        // Spill top chrome in chunks reusing `active_rgb_scratch` so no extra full-frame buffer is allocated.
        if top_h > 0 {
            self.append_interleaved_rows(&full_frame[..top_h * src_row_bytes], top_h, channels)?;
        }

        // Convert and spill the initial active band [crop.top..crop.bottom).
        let active_start = top_h * src_row_bytes;
        let active_end = (top_h + band_h) * src_row_bytes;
        copy_interleaved_to_rgb24(
            &full_frame[active_start..active_end],
            channels,
            &mut self.active_rgb_scratch,
        );
        self.strip_store.append_rows(&self.active_rgb_scratch)?;

        let anchor = DownscaledBand::from_rgb24(
            &self.active_rgb_scratch,
            self.dims.width(),
            self.crop.active_height(),
        )?;
        let last_committed = anchor.clone();

        self.state = Some(ActiveState {
            anchor_frame: anchor,
            anchor_y: 0,
            last_committed_frame: last_committed,
            last_committed_y: 0,
            virtual_y: 0,
            committed_max_y: 0,
            pending_tail: None,
        });

        self.trace.push(FrameTraceSample {
            frame_index: 0,
            timestamp_us,
            dy: 0,
            virtual_y: 0,
            committed_max_y: 0,
            confidence: 1.0,
            action: FrameAction::Initial,
            repeat_count: 1,
        });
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
        let width = self.dims.width();
        let band_h = self.crop.active_height();
        let curr_band = DownscaledBand::from_rgb24(&self.active_rgb_scratch, width, band_h)?;

        // Match against current anchor first; if low-confidence and anchor diverged from
        // last_committed (e.g. after upward re-anchoring), retry against last_committed_frame.
        let (outcome, ref_y, matched_via_retry) = {
            let st = self.state.as_ref().expect("checked above");
            let primary = match_bands(&st.anchor_frame, &curr_band)?;
            match primary {
                MatchOutcome::LowConfidenceGap { .. } if st.anchor_y != st.last_committed_y => {
                    let retry = match_bands(&st.last_committed_frame, &curr_band)?;
                    match retry {
                        MatchOutcome::Static | MatchOutcome::Matched { .. } => {
                            (retry, st.last_committed_y, true)
                        }
                        MatchOutcome::LowConfidenceGap { .. } => (primary, st.anchor_y, false),
                    }
                }
                other => (other, st.anchor_y, false),
            }
        };

        let row_bytes = self.dims.rgb_row_bytes_usize()?;

        let action = match outcome {
            MatchOutcome::Static => {
                let st = self.state.as_mut().expect("checked above");
                st.virtual_y = ref_y;
                if matched_via_retry {
                    st.anchor_frame = curr_band;
                    st.anchor_y = st.virtual_y;
                }
                self.frames_skipped += 1;
                self.trace.push(FrameTraceSample {
                    frame_index,
                    timestamp_us,
                    dy: 0,
                    virtual_y: st.virtual_y,
                    committed_max_y: st.committed_max_y,
                    confidence: 1.0,
                    action: FrameAction::SkippedStatic,
                    repeat_count: 1,
                });
                FrameAction::SkippedStatic
            }
            MatchOutcome::Matched {
                dy,
                confidence,
                runner_up_confidence,
            } => {
                let st = self.state.as_mut().expect("checked above");
                let virtual_y = ref_y.saturating_add(i64::from(dy));
                st.virtual_y = virtual_y;

                let overlap = band_h.saturating_sub(dy.unsigned_abs());
                let low_overlap = overlap < self.min_anchor_overlap_px;

                if virtual_y > st.committed_max_y {
                    let delta_new = virtual_y - st.committed_max_y;
                    if delta_new >= i64::from(self.min_commit_step_px) || low_overlap {
                        let new_rows = delta_new.min(i64::from(band_h)) as u32;
                        let start_row = (band_h - new_rows) as usize;
                        let seam_y = self.strip_store.height();

                        self.strip_store
                            .append_rows(&self.active_rgb_scratch[start_row * row_bytes..])?;

                        self.seams.push(SeamRecord {
                            output_y: seam_y,
                            frame_index,
                            timestamp_us,
                            dy,
                            confidence,
                            kind: SeamKind::Confident,
                            seam_source_y: start_row as u32,
                            feather_rows: 0,
                            seam_jump_ratio: 0.0,
                            runner_up_confidence,
                        });
                        self.confident_matches += 1;

                        st.committed_max_y = virtual_y;
                        st.anchor_y = virtual_y;
                        st.last_committed_y = virtual_y;
                        st.last_committed_frame = curr_band.clone();
                        st.anchor_frame = curr_band;
                        st.pending_tail = None;

                        self.trace.push(FrameTraceSample {
                            frame_index,
                            timestamp_us,
                            dy,
                            virtual_y,
                            committed_max_y: st.committed_max_y,
                            confidence,
                            action: FrameAction::Committed,
                            repeat_count: 1,
                        });
                        FrameAction::Committed
                    } else {
                        // Sub-threshold positive advance: stash only the trailing `delta_new` rows
                        // so `finalize()` can flush them without retaining a full second frame.
                        let should_update = st
                            .pending_tail
                            .as_ref()
                            .is_none_or(|prev| virtual_y > prev.target_virtual_y);
                        if should_update {
                            let new_rows = delta_new as usize;
                            let start_row = (band_h as usize) - new_rows;
                            st.pending_tail = Some(PendingTail {
                                rows_rgb: self.active_rgb_scratch[start_row * row_bytes..].to_vec(),
                                target_virtual_y: virtual_y,
                                frame_index,
                                timestamp_us,
                                dy,
                                confidence,
                            });
                        }

                        if matched_via_retry {
                            st.anchor_frame = curr_band;
                            st.anchor_y = virtual_y;
                        }

                        self.frames_skipped += 1;
                        self.trace.push(FrameTraceSample {
                            frame_index,
                            timestamp_us,
                            dy,
                            virtual_y,
                            committed_max_y: st.committed_max_y,
                            confidence,
                            action: FrameAction::SkippedSubThreshold,
                            repeat_count: 1,
                        });
                        FrameAction::SkippedSubThreshold
                    }
                } else {
                    // Upward scroll, rubber-band bounce, or scrolling back up/down while still
                    // below the high-water mark: emit zero rows, never decrease committed_max_y,
                    // and preserve any previously reached sub-threshold pending_tail high-water mark.
                    if dy < 0 {
                        self.upward_corrections += 1;
                    }
                    self.frames_skipped += 1;

                    let action = if matched_via_retry
                        || low_overlap
                        || dy.unsigned_abs() >= self.reverse_reanchor_drift_px
                    {
                        st.anchor_frame = curr_band;
                        st.anchor_y = virtual_y;
                        FrameAction::ReanchoredUpward
                    } else {
                        FrameAction::SkippedReverse
                    };

                    self.trace.push(FrameTraceSample {
                        frame_index,
                        timestamp_us,
                        dy,
                        virtual_y,
                        committed_max_y: st.committed_max_y,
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
                // Flush any pending positive tail before recording the visual discontinuity.
                self.flush_pending_tail()?;

                let seam_y = self.strip_store.height();
                self.strip_store.append_rows(&self.active_rgb_scratch)?;

                self.seams.push(SeamRecord {
                    output_y: seam_y,
                    frame_index,
                    timestamp_us,
                    dy: best_dy,
                    confidence,
                    kind: SeamKind::LowConfidenceGap,
                    seam_source_y: 0,
                    feather_rows: 0,
                    seam_jump_ratio: 0.0,
                    runner_up_confidence: 0.0,
                });
                self.gap_count += 1;

                let st = self.state.as_mut().expect("checked above");
                st.committed_max_y = st.committed_max_y.saturating_add(i64::from(band_h));
                st.virtual_y = st.committed_max_y;
                st.anchor_y = st.committed_max_y;
                st.last_committed_y = st.committed_max_y;
                st.last_committed_frame = curr_band.clone();
                st.anchor_frame = curr_band;
                st.pending_tail = None;

                self.trace.push(FrameTraceSample {
                    frame_index,
                    timestamp_us,
                    dy: best_dy,
                    virtual_y: st.virtual_y,
                    committed_max_y: st.committed_max_y,
                    confidence,
                    action: FrameAction::LowConfidenceGap,
                    repeat_count: 1,
                });
                FrameAction::LowConfidenceGap
            }
        };

        self.frames_processed = self.frames_processed.saturating_add(1);
        Ok(action)
    }

    fn flush_pending_tail(&mut self) -> Result<(), StitchError> {
        let Some(tail) = self.state.as_mut().and_then(|st| st.pending_tail.take()) else {
            return Ok(());
        };

        let seam_y = self.strip_store.height();
        if let Err(err) = self.strip_store.append_rows(&tail.rows_rgb) {
            if let Some(st) = self.state.as_mut() {
                st.pending_tail = Some(tail);
            }
            return Err(err);
        }

        let row_bytes = self.dims.rgb_row_bytes_usize()?;
        let tail_rows = (tail.rows_rgb.len() / row_bytes) as u32;
        let seam_source_y = self.crop.active_height().saturating_sub(tail_rows);

        self.seams.push(SeamRecord {
            output_y: seam_y,
            frame_index: tail.frame_index,
            timestamp_us: tail.timestamp_us,
            dy: tail.dy,
            confidence: tail.confidence,
            kind: SeamKind::Confident,
            seam_source_y,
            feather_rows: 0,
            seam_jump_ratio: 0.0,
            runner_up_confidence: 0.0,
        });
        self.confident_matches += 1;

        if let Some(st) = self.state.as_mut() {
            st.committed_max_y = tail.target_virtual_y;
            st.virtual_y = tail.target_virtual_y;
        }
        Ok(())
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

        // Flush any remaining sub-threshold positive tail before evaluating match quality.
        self.flush_pending_tail()?;

        // Validate match quality BEFORE appending bottom chrome and sealing FLAG_FINALIZED.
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

#[cfg(test)]
mod tests {
    use super::*;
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

        let offsets = [40usize, 80, 120, 160, 200];
        for (i, &sy) in offsets.iter().enumerate() {
            let band_rgba = rgb_to_rgba(&slice_page_rgb(&page, width, sy, band_h));
            let action = stitcher
                .push_active_band_rgba(&band_rgba, ((i + 1) as u64) * 33_333)
                .unwrap();
            assert_eq!(action, FrameAction::Committed);
        }

        let bot_rgba = rgb_to_rgba(&bot_rgb);
        let (store, res) = stitcher.finalize_rgba(Some(&bot_rgba)).unwrap();

        let expected_h = top_h + band_h + 200 + bottom_h;
        assert_eq!(res.stitched_width, width as u32);
        assert_eq!(res.stitched_height, expected_h as u32);
        assert_eq!(res.stats.confident_matches, 5);
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.seams.len(), 5);

        let (w, h, pixels) = read_all_strip_pixels(store);
        assert_eq!((w as usize, h as usize), (width, expected_h));

        let mut expected_pixels = Vec::new();
        expected_pixels.extend_from_slice(&top_rgb);
        expected_pixels.extend_from_slice(&slice_page_rgb(&page, width, 0, band_h + 200));
        expected_pixels.extend_from_slice(&bot_rgb);
        assert_eq!(pixels, expected_pixels);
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
        // Scroll 30px (committed), then 11px (< min_commit_step_px=24 -> stashed in pending_tail).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 33_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 41, band_h), 66_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stitched_height, (band_h + 41) as u32);
        assert_eq!(res.stats.confident_matches, 2);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 41));
    }

    #[test]
    fn rubber_band_bounce_commits_strictly_past_high_water_mark_without_duplicates() {
        let width = 120usize;
        let band_h = 180usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 800, 0x3003);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll down to 80 (commit 80), bounce up 50px to 30 (emit 0), scroll down to 110 (strictly 30 new rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 80, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        let h_before_bounce = stitcher.current_output_height();
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedReverse
        );
        assert_eq!(stitcher.current_output_height(), h_before_bounce);

        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 110, band_h), 30_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(stitcher.current_output_height(), h_before_bounce + 30);

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stitched_height, (band_h + 110) as u32);
        assert_eq!(res.stats.upward_corrections, 1);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 110));
    }

    #[test]
    fn deep_upward_scroll_reanchors_and_avoids_false_gaps_or_duplicates() {
        let width = 120usize;
        let band_h = 160usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 1200, 0x4004);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Scroll down to 360 in 60px steps.
        let mut ts = 10_000u64;
        for sy in [60usize, 120, 180, 240, 300, 360] {
            assert_eq!(
                stitcher
                    .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                    .unwrap(),
                FrameAction::Committed
            );
            ts += 10_000;
        }
        let h_at_peak = stitcher.current_output_height();
        assert_eq!(h_at_peak, (band_h + 360) as u32);

        // Scroll deeply UP > 1.5x band_h (360 -> 260 -> 160 -> 60 -> 0).
        // Each -100px step leaves 60px overlap (< 40% of 160 = 64px) -> triggers ReanchoredUpward!
        let mut saw_reanchor = false;
        for sy in [260usize, 160, 60, 0] {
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

        // Scroll all the way back DOWN past committed_max_y in 50px steps (~31% of band per frame).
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

        // Cross high-water mark 360 -> 410 (+50 new rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 410, band_h), ts)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 410) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 410));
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

        // Advance to committed_max_y = 240.
        for (i, sy) in [80usize, 160, 240].into_iter().enumerate() {
            assert_eq!(
                stitcher
                    .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), (i as u64 + 1) * 10_000)
                    .unwrap(),
                FrameAction::Committed
            );
        }

        // Scroll deeply upward so anchor_y diverges from last_committed_y (240 -> 140 -> 40).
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

        // Now jump straight back to 280 (+240 from anchor_y=40 -> fails primary match,
        // but +40 from last_committed_y=240 -> succeeds via retry without false gap!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 280, band_h), 60_000)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 280) as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 280));
    }

    #[test]
    fn isolated_fast_flick_gap_is_flagged_and_succeeds() {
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

        // 2 confident scrolls, 1 huge unmatchable flick (+600px), 1 confident scroll after gap.
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 50, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 100, band_h), 20_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 700, band_h), 30_000)
                .unwrap(),
            FrameAction::LowConfidenceGap
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 750, band_h), 40_000)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.confident_matches, 3);
        assert_eq!(res.stats.gap_count, 1);
        assert_eq!(res.seams[2].kind, SeamKind::LowConfidenceGap);
        assert_eq!(res.seams[2].output_y, (band_h + 100) as u32);
        // Output = initial(160) + 50 + 50 + gap_band(160) + 50 = 470.
        assert_eq!(res.stitched_height, 470);
        let (_, h, _) = read_all_strip_pixels(store);
        assert_eq!(h, 470);
    }

    #[test]
    fn fail_fast_cases_leave_strip_store_unfinalized() {
        let width = 100usize;
        let band_h = 128usize;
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

        // 3. Exact 50% gap ratio (1 confident, 1 gap -> 1*2 <= 2) PASSES; > 50% (1 confident, 2 gaps -> 2*2 > 3) FAILS.
        {
            let mut s_ok =
                ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default())
                    .unwrap();
            s_ok.push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            s_ok.push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 10_000)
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
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 10_000)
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

        // 4. Pre-append height and byte ceilings fail closed mid-stream.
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
            // 128 + 40 = 168 > 160 -> OutputLimitExceeded before writing.
            assert!(matches!(
                s.push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 10_000),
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
        let band_h = 160usize;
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

        // Construct a deterministic seeded trace that interleaves pauses, sub-threshold steps,
        // downward commits, small upward bounces, a deep upward scroll (>1.5x band_h) & return,
        // and an isolated unmatchable gap jump.
        let mut page_y = 0usize;
        let mut trace_positions: Vec<(usize, bool)> = Vec::new(); // (page_y, is_forced_gap)
        trace_positions.push((page_y, false));

        // 1. Initial seeded mix of pauses (at anchor), commits, sub-threshold moves, and small bounces.
        let mut high_water = 0usize;
        // Immediate pause at Frame 0 (matches anchor at y=0 -> SkippedStatic).
        trace_positions.push((page_y, false));
        for step in 0..20 {
            let roll = next_u64() % 10;
            if roll == 0 {
                // Pause at current position
                trace_positions.push((page_y, false));
            } else if step == 4 || roll == 1 {
                // Sub-threshold step (+6..+15 past high_water)
                page_y = high_water + 6 + (next_u64() as usize % 10);
                trace_positions.push((page_y, false));
            } else if (step == 6 || roll == 2) && high_water >= 50 {
                // Small rubber-band bounce up (-25..-45)
                let back = 25 + (next_u64() as usize % 20);
                page_y = high_water - back;
                trace_positions.push((page_y, false));
            } else {
                // Normal downward scroll (+35..+85 past high_water)
                let adv = 35 + (next_u64() as usize % 50);
                page_y = high_water + adv;
                high_water = page_y;
                trace_positions.push((page_y, false));
            }
        }

        // 2. Deep upward scroll (> 1.5x band_h = 240px upward in 105px steps) and return past high_water.
        let deep_target = high_water.saturating_sub(280);
        let mut cur = high_water;
        while cur > deep_target {
            cur = cur.saturating_sub(105).max(deep_target);
            trace_positions.push((cur, false));
        }
        while cur < high_water {
            cur = (cur + 75).min(high_water);
            trace_positions.push((cur, false));
        }
        high_water += 48;
        page_y = high_water;
        trace_positions.push((page_y, false));

        // 3. Isolated fast-flick gap (+500px jump), followed by 3 confident scrolls and a trailing sub-threshold step.
        let pre_gap_high_water = high_water;
        let gap_start_y = pre_gap_high_water + 500;
        trace_positions.push((gap_start_y, true));
        let mut post_gap_hw = gap_start_y;
        for _ in 0..3 {
            post_gap_hw += 36 + (next_u64() as usize % 30);
            trace_positions.push((post_gap_hw, false));
        }
        // Trailing sub-threshold step (+9px) that finalize() must flush.
        let final_post_gap_hw = post_gap_hw + 9;
        trace_positions.push((final_post_gap_hw, false));

        // Execute ScrollStitcher on the trace.
        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        let frame0 = compose_full_frame_rgb(
            &top_rgb,
            &slice_page_rgb(&page, width, trace_positions[0].0, band_h),
            &bot_rgb,
        );
        stitcher.push_initial_frame_rgb24(&frame0, 0).unwrap();

        let mut observed_actions = Vec::new();
        for (idx, &(py, _)) in trace_positions.iter().enumerate().skip(1) {
            let act = stitcher
                .push_active_band_rgb24(
                    &slice_page_rgb(&page, width, py, band_h),
                    (idx as u64) * 16_667,
                )
                .unwrap();
            observed_actions.push(act);
        }

        let (store, res) = stitcher.finalize_rgb24(Some(&bot_rgb)).unwrap();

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
        // top_chrome + page[0 .. pre_gap_high_water + band_h] + page[gap_start_y .. final_post_gap_hw + band_h] + bottom_chrome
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

        // Advance to committed_max_y = 400.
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

        // Scroll deeply up to 0 so anchor_y becomes 0 while last_committed_y stays 400.
        for sy in [300usize, 200, 100, 0] {
            let act = stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, sy, band_h), ts)
                .unwrap();
            assert_eq!(act, FrameAction::ReanchoredUpward);
            ts += 10_000;
        }

        // Jump to 380: fails primary match vs anchor_y=0, matches via retry vs last_committed_y=400 (dy=-20).
        // Must update anchor_y = 380 and emit ReanchoredUpward!
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 380, band_h), ts)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );
        ts += 10_000;

        // Scroll to 260: dy = -120 vs updated anchor_y=380 (within max_shift=128) -> ReanchoredUpward (NO gap!).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 260, band_h), ts)
                .unwrap(),
            FrameAction::ReanchoredUpward
        );
        ts += 10_000;

        // Jump to 440: matches via retry vs last_committed_y=400 (dy=+40) -> Committed (+40 rows).
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 440, band_h), ts)
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stats.gap_count, 0);
        assert_eq!(res.stitched_height, (band_h + 440) as u32);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 440));
    }

    #[test]
    fn pending_tail_preserved_across_rubber_band_bounce() {
        let width = 100usize;
        let band_h = 128usize;
        let dims = FrameDims::new(width as u32, band_h as u32).unwrap();
        let crop = CropBand::full_frame(band_h as u32).unwrap();
        let page = make_unique_rgb_page(width, 600, 0x8888);

        let mut stitcher =
            ScrollStitcher::new(MemStore::new(), dims, crop, StitcherConfig::default()).unwrap();
        stitcher
            .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
            .unwrap();

        // Commit down to 40, then sub-threshold +12px to 52, then rubber-band bounce back -20px to 32, then static pause.
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 10_000)
                .unwrap(),
            FrameAction::Committed
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 52, band_h), 20_000)
                .unwrap(),
            FrameAction::SkippedSubThreshold
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 32, band_h), 30_000)
                .unwrap(),
            FrameAction::SkippedReverse
        );
        assert_eq!(
            stitcher
                .push_active_band_rgb24(&slice_page_rgb(&page, width, 40, band_h), 40_000)
                .unwrap(),
            FrameAction::SkippedStatic
        );

        let (store, res) = stitcher.finalize_rgb24(None).unwrap();
        assert_eq!(res.stitched_height, (band_h + 52) as u32);
        assert_eq!(res.stats.confident_matches, 2);
        let (_, _, pixels) = read_all_strip_pixels(store);
        assert_eq!(pixels, slice_page_rgb(&page, width, 0, band_h + 52));
    }

    #[test]
    fn frame_zero_pre_validation_is_side_effect_free_and_additional_error_boundaries() {
        let width = 80usize;
        let top_h = 30usize;
        let band_h = 64usize;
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
                ScrollStitcher::new(MemStore::new(), dims, mismatched_crop, StitcherConfig::default()),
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

            // StripLimits.max_bytes allows Frame 0 + 10 rows, rejects +30 rows.
            let mut backing_lim = MemStore::new();
            let cfg = StitcherConfig {
                limits: StripLimits {
                    max_height_px: 1000,
                    max_bytes: frame0_bytes + 10 * row_bytes,
                },
                ..StitcherConfig::default()
            };
            let mut s_lim = ScrollStitcher::new(&mut backing_lim, full_dims, full_crop, cfg).unwrap();
            s_lim
                .push_initial_frame_rgb24(&slice_page_rgb(&page, width, 0, band_h), 0)
                .unwrap();
            assert!(matches!(
                s_lim.push_active_band_rgb24(&slice_page_rgb(&page, width, 30, band_h), 10_000),
                Err(StitchError::OutputLimitExceeded { .. })
            ));
            drop(s_lim);
            assert_store_unfinalized(&backing_lim);

            // Backing MemStore::with_max_bytes triggers StorageQuotaExceeded.
            let mut backing_q = MemStore::with_max_bytes(frame0_bytes + 10 * row_bytes);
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
                    &rgb_to_rgba(&slice_page_rgb(&page, width, 28, band_h)),
                    10_000,
                )
                .unwrap(),
            FrameAction::Committed
        );

        let (store, res) = stitcher.finalize_rgba(Some(&rgb_to_rgba(&bot_rgb))).unwrap();
        let expected_h = top_h + band_h + 28 + bottom_h;
        assert_eq!(res.stitched_height, expected_h as u32);

        let (_, _, pixels) = read_all_strip_pixels(store);
        let mut expected = Vec::new();
        expected.extend_from_slice(&top_rgb);
        expected.extend_from_slice(&slice_page_rgb(&page, width, 0, band_h + 28));
        expected.extend_from_slice(&bot_rgb);
        assert_eq!(pixels, expected);
    }
}
