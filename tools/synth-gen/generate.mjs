#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';

const WIDTH = 320;
const HEIGHT = 480;
const FPS = 15;

// ---------------------------------------------------------------------------
// Minimal pure-Node PNG writer using built-in node:zlib (zero native deps)
// ---------------------------------------------------------------------------
const CRC_TABLE = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? (0xedb88320 ^ (c >>> 1)) >>> 0 : c >>> 1;
  }
  CRC_TABLE[n] = c >>> 0;
}

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 4, 'ascii');
  data.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

export function encodePngRgb(width, height, rgb) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // 8-bit depth
  ihdr[9] = 2; // RGB24
  const stride = width * 3;
  const raw = Buffer.alloc(height * (1 + stride));
  for (let y = 0; y < height; y++) {
    const dst = y * (1 + stride);
    raw[dst] = 0;
    rgb.copy(raw, dst + 1, y * stride, (y + 1) * stride);
  }
  const idat = zlib.deflateSync(raw, { level: 6 });
  return Buffer.concat([
    sig,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', idat),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

// ---------------------------------------------------------------------------
// Deterministic synthetic page & chrome renderers
// ---------------------------------------------------------------------------
function makePrng(seed) {
  let s = seed >>> 0;
  return () => {
    s ^= (s << 13) >>> 0;
    s ^= s >>> 17;
    s ^= (s << 5) >>> 0;
    return s >>> 0;
  };
}

function fillRect(buf, width, height, x0, y0, rw, rh, r, g, b) {
  const xStart = Math.max(0, x0);
  const yStart = Math.max(0, y0);
  const xEnd = Math.min(width, x0 + rw);
  const yEnd = Math.min(height, y0 + rh);
  for (let y = yStart; y < yEnd; y++) {
    let idx = (y * width + xStart) * 3;
    for (let x = xStart; x < xEnd; x++) {
      buf[idx] = r;
      buf[idx + 1] = g;
      buf[idx + 2] = b;
      idx += 3;
    }
  }
}

function renderScrollingPage(width, pageHeight, { darkMode = false, seed = 0x51a7c401 } = {}) {
  const rng = makePrng(seed);
  const buf = Buffer.alloc(width * pageHeight * 3);
  const bg = darkMode ? [11, 13, 18] : [244, 246, 250];
  const cardBg = darkMode ? [24, 30, 42] : [255, 255, 255];
  const border = darkMode ? [52, 64, 86] : [206, 214, 228];

  fillRect(buf, width, pageHeight, 0, 0, width, pageHeight, bg[0], bg[1], bg[2]);

  const cardH = 72;
  const gap = 12;
  const step = cardH + gap;
  const numCards = Math.ceil(pageHeight / step);

  for (let c = 0; c < numCards; c++) {
    const cy = c * step + 6;
    const cardW = width - 24;
    fillRect(buf, width, pageHeight, 12, cy, cardW, cardH, border[0], border[1], border[2]);
    fillRect(
      buf,
      width,
      pageHeight,
      14,
      cy + 2,
      cardW - 4,
      cardH - 4,
      cardBg[0],
      cardBg[1],
      cardBg[2],
    );

    // Distinct high-contrast avatar badge per card (unique RGB + position).
    const ar = darkMode ? 90 + (rng() % 150) : 30 + (rng() % 180);
    const ag = darkMode ? 90 + (rng() % 150) : 30 + (rng() % 180);
    const ab = darkMode ? 90 + (rng() % 150) : 30 + (rng() % 180);
    fillRect(buf, width, pageHeight, 22, cy + 12, 32, 32, ar, ag, ab);

    // Unique deterministic horizontal "text barcode" stripes so every vertical offset is unambiguous.
    for (let line = 0; line < 4; line++) {
      const ly = cy + 10 + line * 14;
      let lx = 64;
      while (lx < width - 26) {
        const segW = 10 + (rng() % 34);
        const spaceW = 5 + (rng() % 14);
        const lum = darkMode ? 170 + (rng() % 80) : 25 + (rng() % 90);
        const tint = rng() % 40;
        fillRect(
          buf,
          width,
          pageHeight,
          lx,
          ly,
          Math.min(segW, width - 24 - lx),
          6,
          Math.min(255, lum + (line === 0 ? tint : 0)),
          lum,
          Math.max(0, lum - (line === 2 ? tint : 0)),
        );
        lx += segW + spaceW;
      }
    }

    // Distinct colored bottom micro-blocks for high-frequency NCC lock.
    for (let bx = 22; bx < width - 26; bx += 16) {
      const val = rng();
      const br = darkMode ? 70 + (val & 0x7f) : 40 + (val & 0x9f);
      const bgc = darkMode ? 70 + ((val >>> 8) & 0x7f) : 40 + ((val >>> 8) & 0x9f);
      const bb = darkMode ? 70 + ((val >>> 16) & 0x7f) : 40 + ((val >>> 16) & 0x9f);
      fillRect(buf, width, pageHeight, bx, cy + 54, 10, 8, br, bgc, bb);
    }
  }

  return buf;
}

function renderOpaqueChrome(width, height, { darkMode = false, isTop = true } = {}) {
  const buf = Buffer.alloc(width * height * 3);
  const bg = darkMode ? [18, 24, 36] : [26, 36, 54];
  const fg = darkMode ? [226, 232, 240] : [241, 245, 249];
  const accent = [56, 189, 248];
  fillRect(buf, width, height, 0, 0, width, height, bg[0], bg[1], bg[2]);

  if (isTop) {
    // Status-bar clock / signal blocks + title pill + bottom hairline.
    fillRect(buf, width, height, 18, 12, 42, 10, fg[0], fg[1], fg[2]);
    fillRect(buf, width, height, width - 64, 12, 46, 10, fg[0], fg[1], fg[2]);
    fillRect(buf, width, height, Math.floor(width / 2) - 48, 34, 96, 14, accent[0], accent[1], accent[2]);
    fillRect(buf, width, height, 0, height - 2, width, 2, 71, 85, 105);
  } else {
    // Top divider + 4 tab icons + iOS home indicator.
    fillRect(buf, width, height, 0, 0, width, 2, 71, 85, 105);
    for (let i = 0; i < 4; i++) {
      const tx = Math.floor(((i + 0.5) * width) / 4) - 10;
      fillRect(buf, width, height, tx, 10, 20, 14, fg[0], fg[1], fg[2]);
    }
    fillRect(buf, width, height, Math.floor(width / 2) - 44, height - 10, 88, 4, fg[0], fg[1], fg[2]);
  }
  return buf;
}

function composeFrame(
  page,
  width,
  frameHeight,
  topH,
  bottomH,
  scrollY,
  { topChrome, bottomChrome, frostedTop = false },
) {
  const frame = Buffer.alloc(width * frameHeight * 3);
  const stride = width * 3;
  const bandH = frameHeight - topH - bottomH;

  // Active scrolling band.
  for (let y = 0; y < bandH; y++) {
    const srcY = scrollY + y;
    page.copy(frame, (topH + y) * stride, srcY * stride, (srcY + 1) * stride);
  }

  // Top chrome (opaque or frosted translucent glass over blurred live page behind it).
  if (frostedTop) {
    // Simulate a 2D-blurred iOS UIVisualEffectView frosted bar whose ambient tint shifts smoothly
    // (~14-22 luma levels between probe frames, strictly exercising the translucent frosted detector
    // rather than the opaque static threshold) while foreground status/nav glyphs stay pinned.
    const shift = Math.round(20 * Math.sin(scrollY * 0.045));
    const r = Math.max(170, Math.min(240, 210 + shift));
    const g = Math.max(176, Math.min(244, 216 + shift));
    const b = Math.max(188, Math.min(250, 228 + shift));
    fillRect(frame, width, frameHeight, 0, 0, width, topH, r, g, b);

    // Pinned crisp foreground header glyphs + icons + bottom hairline border on top of frosted glass.
    for (let gx = 96; gx <= 208; gx += 16) {
      fillRect(frame, width, frameHeight, gx, 22, 10, 18, Math.max(0, r - 125), Math.max(0, g - 125), Math.max(0, b - 125));
    }
    fillRect(frame, width, frameHeight, 18, 22, 18, 18, Math.max(0, r - 140), Math.max(0, g - 80), Math.max(0, b - 20));
    fillRect(frame, width, frameHeight, width - 38, 22, 18, 18, Math.max(0, r - 140), Math.max(0, g - 80), Math.max(0, b - 20));
    fillRect(frame, width, frameHeight, 0, topH - 2, width, 2, Math.max(0, r - 60), Math.max(0, g - 60), Math.max(0, b - 55));
  } else if (topH > 0) {
    topChrome.copy(frame, 0, 0, topH * stride);
  }

  if (bottomH > 0) {
    bottomChrome.copy(frame, (topH + bandH) * stride, 0, bottomH * stride);
  }

  return frame;
}

export async function encodeFramesToVideo(
  frames,
  width,
  height,
  fps,
  outVideoPath,
  containerFormat,
  options = {},
) {
  const {
    inputArgs = [],
    extraInputs = [],
    videoFilters = [],
    mapArgs = [],
    codecArgs = [
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-profile:v',
      'baseline',
      '-level',
      '3.1',
      '-crf',
      '18',
      '-preset',
      'ultrafast',
    ],
    fpsMode = null,
    faststart = true,
    outputArgs = [],
  } = options;

  const args = [
    '-y',
    '-hide_banner',
    '-loglevel',
    'error',
    ...inputArgs,
    '-f',
    'rawvideo',
    '-pix_fmt',
    'rgb24',
    '-s',
    `${width}x${height}`,
    '-r',
    String(fps),
    '-i',
    'pipe:0',
    ...extraInputs,
  ];

  if (videoFilters.length > 0) {
    args.push('-vf', videoFilters.join(','));
  }
  if (mapArgs.length > 0) {
    args.push(...mapArgs);
  }
  args.push(...codecArgs);
  if (fpsMode !== null) {
    args.push('-fps_mode', fpsMode);
  }
  if (faststart) {
    args.push('-movflags', '+faststart');
  }
  args.push(...outputArgs, '-f', containerFormat, outVideoPath);

  const expectedFrameBytes = width * height * 3;
  const child = spawn('ffmpeg', args, { stdio: ['pipe', 'ignore', 'pipe'] });

  const stderrChunks = [];
  child.stderr.on('data', (chunk) => {
    stderrChunks.push(chunk);
  });

  let spawnError = null;
  let stdinError = null;
  let childClosed = false;
  let exitCode = null;
  let exitSignal = null;

  let wakeDrain = null;
  const notifyDrainWaiter = () => {
    if (wakeDrain !== null) {
      const fn = wakeDrain;
      wakeDrain = null;
      fn();
    }
  };

  const closePromise = new Promise((resolve) => {
    child.once('error', (err) => {
      spawnError = err;
      childClosed = true;
      notifyDrainWaiter();
      resolve();
    });
    child.once('close', (code, signal) => {
      exitCode = code;
      exitSignal = signal;
      childClosed = true;
      notifyDrainWaiter();
      resolve();
    });
  });

  child.stdin.on('error', (err) => {
    stdinError = err;
    notifyDrainWaiter();
  });
  child.stdin.once('close', () => {
    notifyDrainWaiter();
  });

  const waitForDrainOrClose = () =>
    new Promise((resolve) => {
      if (childClosed || stdinError !== null || child.stdin.destroyed) {
        resolve();
        return;
      }
      const onDrain = () => {
        wakeDrain = null;
        resolve();
      };
      wakeDrain = () => {
        child.stdin.off('drain', onDrain);
        resolve();
      };
      child.stdin.once('drain', onDrain);
    });

  let frameCount = 0;
  let writeAborted = false;
  try {
    for await (const frame of frames) {
      if (childClosed || stdinError !== null || child.stdin.destroyed) {
        writeAborted = true;
        break;
      }
      if (!Buffer.isBuffer(frame) || frame.byteLength !== expectedFrameBytes) {
        throw new Error(
          `Invalid RGB24 frame buffer for ${outVideoPath}: got ${frame?.byteLength ?? 0} bytes, expected ${expectedFrameBytes}`,
        );
      }
      const ok = child.stdin.write(frame);
      frameCount += 1;
      if (!ok) {
        await waitForDrainOrClose();
      }
    }
  } catch (err) {
    child.stdin.destroy();
    if (!childClosed) {
      child.kill('SIGKILL');
    }
    await closePromise;
    throw err;
  }

  if (!child.stdin.destroyed && !child.stdin.writableEnded) {
    child.stdin.end();
  }
  await closePromise;

  if (spawnError !== null || stdinError !== null || exitCode !== 0 || writeAborted) {
    const stderr = Buffer.concat(stderrChunks).toString('utf8').trim();
    const details = [
      spawnError ? `spawn error: ${spawnError.message}` : null,
      exitSignal ? `signal ${exitSignal}` : null,
      stdinError ? `stdin: ${stdinError.code ?? stdinError.message}` : null,
      stderr || null,
    ]
      .filter(Boolean)
      .join(' | ');
    throw new Error(
      `ffmpeg failed for ${outVideoPath} (status ${exitCode}, wrote ${frameCount} frames): ${details}`.trim(),
    );
  }

  return frameCount;
}

function buildGroundTruthRgb(page, width, topH, bandH, bottomH, maxScrollY, topChrome, bottomChrome, frostedTop) {
  const totalH = topH + bandH + maxScrollY + bottomH;
  const out = Buffer.alloc(width * totalH * 3);
  const stride = width * 3;
  if (topH > 0) {
    if (frostedTop) {
      const firstFrame = composeFrame(page, width, topH + bandH + bottomH, topH, bottomH, 0, {
        topChrome,
        bottomChrome,
        frostedTop: true,
      });
      firstFrame.copy(out, 0, 0, topH * stride);
    } else {
      topChrome.copy(out, 0, 0, topH * stride);
    }
  }
  const activeRows = bandH + maxScrollY;
  page.copy(out, topH * stride, 0, activeRows * stride);
  if (bottomH > 0) {
    bottomChrome.copy(out, (topH + activeRows) * stride, 0, bottomH * stride);
  }
  return { totalH, rgb: out };
}

function buildScenarios() {
  // 1. normal-scroll.mp4: opaque top+bottom chrome, pauses at ends, steady scroll 0..704.
  const normalOffsets = [0, 0];
  for (let y = 32; y <= 704; y += 32) normalOffsets.push(y);
  normalOffsets.push(704, 704);

  // 2. frosted-header.mp4: translucent frosted top header + opaque bottom chrome, scroll 0..704.
  const frostedOffsets = [0];
  for (let y = 32; y <= 704; y += 32) frostedOffsets.push(y);

  // 3. dark-mode.mp4: OLED dark theme, scroll 0..704.
  const darkOffsets = [0];
  for (let y = 32; y <= 704; y += 32) darkOffsets.push(y);

  // 4. rubber-band-deep-up.mp4: down 0..640 -> deep up 640..40 (>1.6x 368px band) -> down 40..960.
  const deepUpOffsets = [0];
  for (let y = 40; y <= 640; y += 40) deepUpOffsets.push(y);
  for (let y = 580; y >= 40; y -= 60) deepUpOffsets.push(y);
  for (let y = 80; y <= 960; y += 40) deepUpOffsets.push(y);

  // 5. fast-flick-gap.mp4: smooth 0..320 -> extreme jump +440 (>119% of 368px band) -> smooth 760..1080.
  const gapOffsets = [0];
  for (let y = 32; y <= 320; y += 32) gapOffsets.push(y);
  for (let y = 760; y <= 1080; y += 32) gapOffsets.push(y);

  // 6. static-fail-fast.mp4: 20 stationary frames (scrollY = 0).
  const staticOffsets = new Array(20).fill(0);

  return [
    {
      name: 'normal-scroll',
      topH: 64,
      bottomH: 48,
      darkMode: false,
      frostedTop: false,
      seed: 0x11112222,
      offsets: normalOffsets,
      expectedMaxScrollY: 704,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'frosted-header',
      topH: 64,
      bottomH: 48,
      darkMode: false,
      frostedTop: true,
      seed: 0x33334444,
      offsets: frostedOffsets,
      expectedMaxScrollY: 704,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'dark-mode',
      container: 'mov',
      topH: 56,
      bottomH: 40,
      darkMode: true,
      frostedTop: false,
      seed: 0x55556666,
      offsets: darkOffsets,
      expectedMaxScrollY: 704,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'rubber-band-deep-up',
      topH: 64,
      bottomH: 48,
      darkMode: false,
      frostedTop: false,
      seed: 0x77778888,
      offsets: deepUpOffsets,
      expectedMaxScrollY: 960,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'fast-flick-gap',
      topH: 64,
      bottomH: 48,
      darkMode: false,
      frostedTop: false,
      seed: 0x9999aaaa,
      offsets: gapOffsets,
      expectedMaxScrollY: 1080,
      expectedGapCount: 1,
      expectErrorCode: null,
    },
    {
      name: 'static-fail-fast',
      topH: 64,
      bottomH: 48,
      darkMode: false,
      frostedTop: false,
      seed: 0xbbbbcccc,
      offsets: staticOffsets,
      expectedMaxScrollY: 0,
      expectedGapCount: 0,
      expectErrorCode: 'NO_SCROLL_DETECTED',
    },
  ];
}

function renderDistinctSectionBlocks(buf, width, pageHeight, startY, seed) {
  const rng = makePrng(seed);
  // Dark inverted background with non-periodic random geometric blocks so a jump from the
  // light-card section to this section has zero spurious macro-structure cross-correlation.
  fillRect(buf, width, pageHeight, 0, startY, width, pageHeight - startY, 16, 20, 30);
  let y = startY + 4;
  while (y < pageHeight - 16) {
    const rowH = 12 + (rng() % 28);
    let x = 8;
    while (x < width - 16) {
      const bw = 14 + (rng() % 48);
      const val = rng();
      const r = 60 + (val & 0xbf);
      const g = 60 + ((val >>> 8) & 0xbf);
      const b = 60 + ((val >>> 16) & 0xbf);
      fillRect(buf, width, pageHeight, x, y, Math.min(bw, width - 8 - x), rowH - 3, r, g, b);
      x += bw + 4 + (rng() % 10);
    }
    y += rowH + 3;
  }
}

/**
 * Generates a fixed textured colorful photo wallpaper (`width × bandH`, RGB24) with strong
 * spatial texture (high luma std) and channel values capped below 210 so a bright white 255
 * bottom-edge divider is unmistakably distinguishable.
 */
function renderStaticPhotoWallpaper(width, bandH) {
  const buf = Buffer.alloc(width * bandH * 3);
  for (let y = 0; y < bandH; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 3;
      const gradY = Math.floor((y * 115) / bandH);
      const gradX = Math.floor((x * 45) / width);
      const wave1 = Math.round(28 * Math.sin((x * 0.055) + (y * 0.032)));
      const wave2 = Math.round(20 * Math.cos((x * 0.025) - (y * 0.048)));
      // Subtle geometric "scenic" bands/mountains to boost spatial std well above 20.
      const ridge = y > Math.floor(bandH * 0.55) + Math.round(24 * Math.sin(x * 0.04)) ? -30 : 12;
      buf[idx] = Math.max(25, Math.min(205, 68 + gradY + wave1 + ridge));
      buf[idx + 1] = Math.max(25, Math.min(205, 84 + Math.floor(gradY * 0.7) + wave2 - Math.floor(ridge / 2)));
      buf[idx + 2] = Math.max(30, Math.min(205, 118 + gradX - Math.floor(wave1 / 2) + ridge));
    }
  }
  return buf;
}

/**
 * Renders one frame of `static-photo-bg.mp4`: static photo wallpaper + scrolling chat bubbles
 * (~40% width) + static top/bottom bars + a 2-px bright white (255) horizontal divider line right
 * at `cropBottom - 2 .. cropBottom` (with a small pulsing pill on the rightmost 20% so chrome
 * detection leaves `cropBottom` intact and the interior-seam stitcher is strictly exercised!).
 */
function renderStaticPhotoBgFrame(
  wallpaper,
  topChrome,
  bottomChrome,
  width,
  frameHeight,
  topH,
  bottomH,
  scrollY,
  frameIdx,
) {
  const frame = Buffer.alloc(width * frameHeight * 3);
  const stride = width * 3;
  const bandH = frameHeight - topH - bottomH;

  topChrome.copy(frame, 0, 0, topH * stride);
  wallpaper.copy(frame, topH * stride, 0, bandH * stride);
  bottomChrome.copy(frame, (topH + bandH) * stride, 0, bottomH * stride);

  // Draw deterministic scrolling chat bubbles over the fixed wallpaper (~38-44% width).
  const cardPitch = 116;
  const cardH = 58;
  const firstCard = Math.floor(scrollY / cardPitch);
  const lastCard = Math.floor((scrollY + bandH) / cardPitch);

  for (let cardId = firstCard; cardId <= lastCard; cardId++) {
    const rng = makePrng((0x9e3779b1 ^ (cardId * 2654435761)) >>> 0);
    const cardW = 122 + (rng() % 24); // 122..145 px (~38-45% of 320px width)
    const isRight = (cardId & 1) === 1;
    const x0 = isRight ? width - 20 - cardW : 20;
    const y0Doc = cardId * cardPitch + 12;
    const y0Screen = topH + (y0Doc - scrollY);

    const clipY0 = Math.max(topH, y0Screen);
    const clipY1 = Math.min(topH + bandH, y0Screen + cardH);
    if (clipY1 <= clipY0) continue;

    // Bubble border + fill (distinct from wallpaper, capped below 235 so it never looks like a 255 white stripe).
    const fillR = isRight ? 30 : 228;
    const fillG = isRight ? 118 : 232;
    const fillB = isRight ? 210 : 238;
    fillRect(frame, width, frameHeight, x0, clipY0, cardW, clipY1 - clipY0, 24, 34, 48);
    const innerY0 = Math.max(topH, y0Screen + 2);
    const innerY1 = Math.min(topH + bandH, y0Screen + cardH - 2);
    if (innerY1 > innerY0) {
      fillRect(frame, width, frameHeight, x0 + 2, innerY0, cardW - 4, innerY1 - innerY0, fillR, fillG, fillB);
    }

    // High-contrast unique avatar + text barcode inside each bubble.
    const avY0 = Math.max(topH, y0Screen + 10);
    const avY1 = Math.min(topH + bandH, y0Screen + 32);
    if (avY1 > avY0) {
      const ar = 40 + (rng() % 175);
      const ag = 40 + (rng() % 175);
      const ab = 40 + (rng() % 175);
      fillRect(frame, width, frameHeight, x0 + 8, avY0, 20, avY1 - avY0, ar, ag, ab);
    }
    for (let line = 0; line < 3; line++) {
      const ly0 = Math.max(topH, y0Screen + 10 + line * 14);
      const ly1 = Math.min(topH + bandH, y0Screen + 17 + line * 14);
      if (ly1 <= ly0) continue;
      let lx = x0 + 34;
      const maxX = x0 + cardW - 8;
      while (lx < maxX - 6) {
        const segW = 8 + (rng() % 22);
        const gapW = 4 + (rng() % 10);
        const lum = isRight ? 225 : 22 + (rng() % 35);
        fillRect(frame, width, frameHeight, lx, ly0, Math.min(segW, maxX - lx), ly1 - ly0, lum, lum, lum);
        lx += segW + gapW;
      }
    }
  }

  // Bright white (255,255,255) 2-px horizontal divider line right at cropBottom - 2 .. cropBottom
  // spanning 80% width, paired with an oscillating 20% pill so autoCropBottom stays at exact
  // `topH + bandH` and v2 interior seam selection must avoid stamping this white line mid-image!
  const dividerY = topH + bandH - 2;
  const whiteW = Math.floor(width * 0.8);
  fillRect(frame, width, frameHeight, 0, dividerY, whiteW, 2, 255, 255, 255);
  const pulse = (frameIdx % 2) === 0 ? 220 : 30;
  fillRect(frame, width, frameHeight, whiteW, dividerY, width - whiteW, 2, pulse, 40, 255 - pulse);

  return frame;
}

async function generateStaticPhotoBgFixture(outDir) {
  const topH = 56;
  const bottomH = 44;
  const bandH = HEIGHT - topH - bottomH; // 380
  const wallpaper = renderStaticPhotoWallpaper(WIDTH, bandH);
  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 3 distinct downward swipes separated by brief pauses -> maxScrollY = 780.
  const offsets = [0, 0, 0];
  for (let y = 30; y <= 240; y += 30) offsets.push(y);
  offsets.push(240, 240, 240, 240);
  for (let y = 270; y <= 510; y += 30) offsets.push(y);
  offsets.push(510, 510, 510, 510);
  for (let y = 540; y <= 780; y += 30) offsets.push(y);
  offsets.push(780, 780, 780, 780);

  function* frameStream() {
    for (let idx = 0; idx < offsets.length; idx++) {
      yield renderStaticPhotoBgFrame(
        wallpaper,
        topChrome,
        bottomChrome,
        WIDTH,
        HEIGHT,
        topH,
        bottomH,
        offsets[idx],
        idx,
      );
    }
  }

  const videoFile = 'static-photo-bg.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  return {
    videoFile,
    truthPngFile: null,
    width: WIDTH,
    height: HEIGHT,
    fps: FPS,
    frameCount,
    cropTop: topH,
    cropBottom: HEIGHT - bottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: HEIGHT + 780,
    expectedGapCount: 0,
    expectErrorCode: null,
    expectedStaticBg: true,
  };
}

async function generateStopRecordingEndFixture(outDir) {
  const topH = 64;
  const bottomH = 48;
  const bandH = HEIGHT - topH - bottomH; // 368
  const maxScrollY = 672;
  const pageHeight = maxScrollY + bandH + topH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x5709ec01,
  });
  const topChromeBase = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 75 frames @ 15fps = 5.0s:
  // - Frames 0..2: pause at y=0
  // - Frames 3..50: steady scroll 0 -> 672 (+14 px/frame)
  // - Frames 51..56: clean pause at y=672 (t=3.40s .. 3.73s)
  // - Frames 57..74: trailing dimmed "Stop Recording" sheet (t=3.80s .. 4.93s, 1.2s = 24% of video)
  const cleanOffsets = [0, 0, 0];
  for (let y = 14; y <= maxScrollY; y += 14) cleanOffsets.push(y); // 48 steps -> index 50
  for (let i = 0; i < 6; i++) cleanOffsets.push(maxScrollY); // indices 51..56
  const stopOverlayStartIdx = cleanOffsets.length; // 57 (t = 3.80s)
  const totalFrames = 75;

  function* frameStream() {
    for (let i = 0; i < totalFrames; i++) {
      const scrollY = i < cleanOffsets.length ? cleanOffsets[i] : maxScrollY;
      const topChrome = Buffer.from(topChromeBase);
      // Pulsing red recording indicator pill (10% of width = 32px) toggling every frame inside top bar!
      const isBright = (i % 2) === 0;
      fillRect(
        topChrome,
        WIDTH,
        topH,
        16,
        10,
        32,
        14,
        isBright ? 245 : 30,
        isBright ? 36 : 24,
        isBright ? 36 : 32,
      );

      const frame = composeFrame(page, WIDTH, HEIGHT, topH, bottomH, scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });

      if (i >= stopOverlayStartIdx) {
        // Simulate iOS "Stop Recording" modal / Control Center dimming over last 1.2s.
        for (let p = 0; p < frame.length; p++) {
          frame[p] = Math.floor(frame[p] * 0.36);
        }
        // Dark sheet across bottom 35% with centered red Stop button.
        const sheetY = Math.floor(HEIGHT * 0.65);
        fillRect(frame, WIDTH, HEIGHT, 0, sheetY, WIDTH, HEIGHT - sheetY, 24, 26, 32);
        fillRect(frame, WIDTH, HEIGHT, 60, sheetY + 40, WIDTH - 120, 44, 210, 42, 42);
        // Darkened top bar banner.
        fillRect(frame, WIDTH, HEIGHT, 0, 0, WIDTH, 36, 18, 20, 26);
      }

      yield frame;
    }
  }

  const videoFile = 'stop-recording-end.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth matches the clean stitched image (with initial frame's bright red recording pill on top bar).
  const firstTop = Buffer.from(topChromeBase);
  fillRect(firstTop, WIDTH, topH, 16, 10, 32, 14, 245, 36, 36);
  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    firstTop,
    bottomChrome,
    false,
  );
  const truthPngFile = 'stop-recording-end.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, truth.totalH, truth.rgb));

  return {
    videoFile,
    truthPngFile,
    width: WIDTH,
    height: HEIGHT,
    fps: FPS,
    frameCount,
    cropTop: topH,
    cropBottom: HEIGHT - bottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: truth.totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
    expectedAutoTrimEndMaxSec: Number((stopOverlayStartIdx / FPS).toFixed(3)),
  };
}

export async function generateFixtures(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const manifest = {};

  for (const sc of buildScenarios()) {
    const bandH = HEIGHT - sc.topH - sc.bottomH;
    const maxOffset = Math.max(...sc.offsets);
    const pageHeight = maxOffset + bandH + sc.topH + 64;
    const page = renderScrollingPage(WIDTH, pageHeight, {
      darkMode: sc.darkMode,
      seed: sc.seed,
    });
    if (sc.name === 'fast-flick-gap') {
      // Transition to a completely distinct dark non-periodic section after the +440px flick
      // so the jump is guaranteed to produce a LowConfidenceGap while still matching cleanly afterward.
      renderDistinctSectionBlocks(page, WIDTH, pageHeight, 720, 0xf11c0001);
    }
    const topChrome = renderOpaqueChrome(WIDTH, sc.topH, { darkMode: sc.darkMode, isTop: true });
    const bottomChrome = renderOpaqueChrome(WIDTH, sc.bottomH, {
      darkMode: sc.darkMode,
      isTop: false,
    });

    function* frameStream() {
      for (const scrollY of sc.offsets) {
        yield composeFrame(page, WIDTH, HEIGHT, sc.topH, sc.bottomH, scrollY, {
          topChrome,
          bottomChrome,
          frostedTop: sc.frostedTop,
        });
      }
    }

    const container = sc.container ?? 'mp4';
    const videoFile = `${sc.name}.${container}`;
    const videoPath = path.join(outDir, videoFile);
    const frameCount = await encodeFramesToVideo(
      frameStream(),
      WIDTH,
      HEIGHT,
      FPS,
      videoPath,
      container,
    );

    let truthPngFile = null;
    let expectedStitchedHeight = HEIGHT + sc.expectedMaxScrollY;
    if (sc.expectErrorCode === null && sc.expectedGapCount === 0) {
      const truth = buildGroundTruthRgb(
        page,
        WIDTH,
        sc.topH,
        bandH,
        sc.bottomH,
        sc.expectedMaxScrollY,
        topChrome,
        bottomChrome,
        sc.frostedTop,
      );
      expectedStitchedHeight = truth.totalH;
      truthPngFile = `${sc.name}.truth.png`;
      fs.writeFileSync(
        path.join(outDir, truthPngFile),
        encodePngRgb(WIDTH, truth.totalH, truth.rgb),
      );
    }

    manifest[sc.name] = {
      videoFile,
      truthPngFile,
      width: WIDTH,
      height: HEIGHT,
      fps: FPS,
      frameCount,
      cropTop: sc.topH,
      cropBottom: HEIGHT - sc.bottomH,
      expectedStitchedWidth: WIDTH,
      expectedStitchedHeight,
      expectedGapCount: sc.expectedGapCount,
      expectErrorCode: sc.expectErrorCode,
    };
  }

  manifest['static-photo-bg'] = await generateStaticPhotoBgFixture(outDir);
  manifest['stop-recording-end'] = await generateStopRecordingEndFixture(outDir);

  fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifest, null, 2));
  return manifest;
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  const outDir = process.argv[2] ?? '/tmp/synth-fixtures';
  generateFixtures(outDir)
    .then((manifest) => {
      console.log(
        `Generated ${Object.keys(manifest).length} synthetic fixtures in ${outDir}:`,
        Object.keys(manifest).join(', '),
      );
    })
    .catch((err) => {
      console.error(err);
      process.exitCode = 1;
    });
}
