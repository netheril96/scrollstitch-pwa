import type { FrameTraceSample, SeamRecord } from '../protocol.ts';

export interface SparklinePoint {
  readonly x: number;
  readonly yDy: number;
  readonly yConf: number;
  readonly isGap: boolean;
  readonly frameIndex: number;
  readonly repeatCount: number;
}

export interface SparklineGeometry {
  readonly width: number;
  readonly height: number;
  readonly padX: number;
  readonly padY: number;
  readonly midY: number;
  readonly points: readonly SparklinePoint[];
}

export interface SeamQualitySummary {
  readonly seamCount: number;
  readonly maxJumpRatio: number | null;
  readonly minConfidence: number | null;
  readonly maxRunnerUpConfidence: number | null;
}

export function summarizeSeamMetrics(seams: readonly SeamRecord[]): SeamQualitySummary {
  if (seams.length === 0) {
    return {
      seamCount: 0,
      maxJumpRatio: null,
      minConfidence: null,
      maxRunnerUpConfidence: null,
    };
  }

  let maxJumpRatio = 0;
  let minConfidence = 1;
  let maxRunnerUpConfidence = 0;
  for (const s of seams) {
    if (Number.isFinite(s.seamJumpRatio) && s.seamJumpRatio > maxJumpRatio) {
      maxJumpRatio = s.seamJumpRatio;
    }
    if (Number.isFinite(s.confidence) && s.confidence < minConfidence) {
      minConfidence = s.confidence;
    }
    if (
      Number.isFinite(s.runnerUpConfidence) &&
      s.runnerUpConfidence > maxRunnerUpConfidence
    ) {
      maxRunnerUpConfidence = s.runnerUpConfidence;
    }
  }

  return {
    seamCount: seams.length,
    maxJumpRatio,
    minConfidence,
    maxRunnerUpConfidence,
  };
}

/**
 * Pure timeline-scaled sparkline coordinate generator mapping X by `frameIndex` (and emitting
 * plateau endpoints for RLE-compressed pauses where `repeatCount > 1`) so pauses span their
 * true duration on the timeline instead of collapsing to 1 array step.
 */
export function computeSparklineGeometry(
  trace: readonly FrameTraceSample[],
  totalFramesProcessed?: number,
): SparklineGeometry {
  const width = 480;
  const height = 120;
  const padX = 8;
  const padY = 10;
  const plotW = width - padX * 2;
  const plotH = height - padY * 2;
  const midY = padY + plotH / 2;

  if (trace.length === 0) {
    return { width, height, padX, padY, midY, points: [] };
  }

  interface SanitizedSample {
    readonly frameIndex: number;
    readonly dy: number;
    readonly confidence: number;
    readonly repeatCount: number;
    readonly isGap: boolean;
  }

  let maxAbsDy = 1;
  let minFrame = Number.POSITIVE_INFINITY;
  let maxFrame = 0;
  const sanitized: SanitizedSample[] = [];

  for (const sample of trace) {
    const safeFrame = Number.isFinite(sample.frameIndex)
      ? Math.max(0, Math.floor(sample.frameIndex))
      : 0;
    const safeDy = Number.isFinite(sample.dy) ? sample.dy : 0;
    const safeConf = Number.isFinite(sample.confidence)
      ? Math.max(0, Math.min(1, sample.confidence))
      : 0;
    const rep = Math.max(
      1,
      Number.isFinite(sample.repeatCount) ? Math.floor(sample.repeatCount) : 1,
    );

    const absDy = Math.abs(safeDy);
    if (absDy > maxAbsDy) {
      maxAbsDy = absDy;
    }
    if (safeFrame < minFrame) {
      minFrame = safeFrame;
    }
    const endFrame = safeFrame + rep - 1;
    if (endFrame > maxFrame) {
      maxFrame = endFrame;
    }

    sanitized.push({
      frameIndex: safeFrame,
      dy: safeDy,
      confidence: safeConf,
      repeatCount: rep,
      isGap: sample.action === 'LowConfidenceGap',
    });
  }

  if (!Number.isFinite(minFrame)) {
    minFrame = 0;
  }

  if (
    totalFramesProcessed !== undefined &&
    Number.isFinite(totalFramesProcessed) &&
    totalFramesProcessed - 1 > maxFrame
  ) {
    maxFrame = Math.floor(totalFramesProcessed) - 1;
  }

  const frameSpan = Math.max(1, maxFrame - minFrame);
  const points: SparklinePoint[] = [];

  for (const s of sanitized) {
    const dyNorm = Math.max(-1, Math.min(1, s.dy / maxAbsDy)); // [-1, 1]
    const yDy = midY - dyNorm * (plotH * 0.45);
    const yConf = padY + (1 - s.confidence) * plotH;

    const xStart = padX + ((s.frameIndex - minFrame) / frameSpan) * plotW;
    points.push({
      x: xStart,
      yDy,
      yConf,
      isGap: s.isGap,
      frameIndex: s.frameIndex,
      repeatCount: s.repeatCount,
    });

    if (s.repeatCount > 1) {
      const endFrame = s.frameIndex + s.repeatCount - 1;
      const xEnd = padX + ((endFrame - minFrame) / frameSpan) * plotW;
      points.push({
        x: xEnd,
        yDy,
        yConf,
        isGap: false,
        frameIndex: endFrame,
        repeatCount: s.repeatCount,
      });
    }
  }

  return { width, height, padX, padY, midY, points };
}
