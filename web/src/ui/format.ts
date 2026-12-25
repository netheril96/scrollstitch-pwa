import type { ErrorCode } from '../protocol.ts';

export function formatErrorMessage(code: ErrorCode, detail?: string): string {
  const base = mapErrorCodeToMessage(code);
  if (detail && detail.trim().length > 0 && !base.includes(detail)) {
    return `${base} (${detail})`;
  }
  return base;
}

function mapErrorCodeToMessage(code: ErrorCode): string {
  switch (code) {
    case 'UNSUPPORTED_BROWSER':
      return 'This browser is missing required features (WebCodecs, OPFS, or Web Locks). Please use Safari on iOS 16.4+ or a modern Chromium browser.';
    case 'STORAGE_UNAVAILABLE':
      return 'Local OPFS storage is unavailable. If you are in Private Browsing mode, switch to a normal tab and try again.';
    case 'UNSUPPORTED_MEDIA':
      return 'This file could not be read as a supported MP4 or MOV screen recording.';
    case 'FRAME_DIMENSIONS_UNSUPPORTED':
      return 'Video frame dimensions exceed the 16-megapixel single-frame safety limit or are invalid.';
    case 'RESOLUTION_CHANGED_MID_STREAM':
      return 'The recording changed resolution or screen orientation mid-video. Trim the video to a single orientation and try again.';
    case 'DECODE_ERROR':
      return 'Video decoding failed mid-stream. The recording may be corrupted or truncated.';
    case 'INVALID_CROP_BAND':
      return 'The selected crop region is too narrow. Leave at least 64 pixels between the top and bottom crop lines.';
    case 'INVALID_TRIM_RANGE':
      return 'The selected trim range is invalid. Ensure start time is strictly before end time within the video duration.';
    case 'INSUFFICIENT_FRAMES_IN_TRIM_RANGE':
      return 'The trimmed section has fewer than 2 video frames. Widen the trim range and try again.';
    case 'INVALID_JPEG_QUALITY':
      return 'JPEG quality must be an integer between 1 and 100.';
    case 'INVALID_DIMENSION':
      return 'Output image dimensions cannot be zero.';
    case 'NO_SCROLL_DETECTED':
      return 'No vertical scrolling was detected in this recording. Try trimming out static pauses or picking a scrolling screen recording.';
    case 'UNMATCHABLE_VIDEO':
      return 'Most frames could not be matched vertically (for example, horizontal scrolling, rapid app switching, or non-scrolling footage).';
    case 'JPEG_DIMENSION_LIMIT_EXCEEDED':
      return 'This screenshot exceeds JPEG’s 65,535 px height limit. Switch to PNG or choose a smaller export scale.';
    case 'OUTPUT_LIMIT_EXCEEDED':
      return 'The stitched screenshot exceeded the 200,000 px height or 1 GiB storage safety limit. Trim the recording to a shorter range.';
    case 'STORAGE_QUOTA_EXCEEDED':
      return 'Device browser storage quota was exceeded. Free up space or trim the video to a shorter section.';
    case 'STORAGE_IO_ERROR':
      return 'A local OPFS disk read/write error occurred. Please try again.';
    case 'CORRUPT_STRIP_STORE':
      return 'The temporary stitched strip data is missing or incomplete. Please re-stitch the video.';
    case 'INVALID_BUFFER_LENGTH':
      return 'Internal frame buffer length mismatch while processing pixels.';
    case 'INVALID_ROW_RANGE':
      return 'Requested preview tile row range was out of bounds.';
    case 'STORE_ALREADY_FINALIZED':
      return 'The stitch session was already finalized.';
    case 'ENCODE_ERROR':
      return 'Failed to encode the output image. Try switching format or export scale.';
    case 'INVALID_CONFIG':
      return 'Invalid stitching configuration was provided. Please check your settings and try again.';
    case 'INSUFFICIENT_MOVING_FRAMES_FOR_BACKGROUND':
      return 'Mirror and Solid background modes require at least 3 distinct scrolling frames to extract the background. Try Crossfade mode or widen the trim range.';
    case 'CANCELLED':
      return 'Operation cancelled.';
    case 'INTERNAL_ERROR':
      return 'An unexpected internal error occurred while processing the recording.';
    default: {
      const exhaustive: never = code;
      return exhaustive;
    }
  }
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return '0 B';
  }
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDurationSec(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) {
    return '0.0s';
  }
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const rem = seconds - mins * 60;
  return `${mins}:${rem.toFixed(1).padStart(4, '0')}`;
}

export function formatMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) {
    return '0 ms';
  }
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${Math.round(ms)} ms`;
}
