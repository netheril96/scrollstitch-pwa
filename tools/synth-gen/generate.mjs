#!/usr/bin/env node
import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import zlib from 'node:zlib';

// Exact 1/3 iPhone 16 Pro scale (1206x2622 / 3 = 402x874):
// - 402 % 4 == 2 (exercises non-4-aligned width & roi_width = 362)
// - band_h > 400 px (unlocks row_step = 2 & full 160 px static-bg feathering)
const WIDTH = 402;
const HEIGHT = 874;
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
  const xStart = Math.max(0, Math.floor(x0));
  const yStart = Math.max(0, Math.floor(y0));
  const xEnd = Math.min(width, Math.floor(x0 + rw));
  const yEnd = Math.min(height, Math.floor(y0 + rh));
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

function blendRectAlpha(buf, width, height, x0, y0, rw, rh, r, g, b, alpha) {
  if (alpha <= 0) return;
  const a = Math.min(1, alpha);
  const inv = 1 - a;
  const xStart = Math.max(0, Math.floor(x0));
  const yStart = Math.max(0, Math.floor(y0));
  const xEnd = Math.min(width, Math.floor(x0 + rw));
  const yEnd = Math.min(height, Math.floor(y0 + rh));
  for (let y = yStart; y < yEnd; y++) {
    let idx = (y * width + xStart) * 3;
    for (let x = xStart; x < xEnd; x++) {
      buf[idx] = Math.round(buf[idx] * inv + r * a);
      buf[idx + 1] = Math.round(buf[idx + 1] * inv + g * a);
      buf[idx + 2] = Math.round(buf[idx + 2] * inv + b * a);
      idx += 3;
    }
  }
}

function drawRoundedScrollbar(buf, width, height, x0, thumbY, thumbW, thumbH, r, g, b, alpha) {
  if (alpha <= 0.005 || thumbH < 4 || thumbW < 2) return;
  // Soft 1-px anti-aliased top & bottom rounded caps.
  blendRectAlpha(buf, width, height, x0 + 1, thumbY, Math.max(1, thumbW - 2), 1, r, g, b, alpha * 0.5);
  blendRectAlpha(buf, width, height, x0, thumbY + 1, thumbW, thumbH - 2, r, g, b, alpha);
  blendRectAlpha(
    buf,
    width,
    height,
    x0 + 1,
    thumbY + thumbH - 1,
    Math.max(1, thumbW - 2),
    1,
    r,
    g,
    b,
    alpha * 0.5,
  );
}

function drawDynamicIslandStatusBar(frame, width, height, { darkMode = false } = {}) {
  const islandW = 124;
  const islandX = Math.floor((width - islandW) / 2);
  fillRect(frame, width, height, islandX + 4, 10, islandW - 8, 24, 6, 8, 12);
  fillRect(frame, width, height, islandX, 14, islandW, 16, 6, 8, 12);

  const fg = darkMode ? [234, 238, 246] : [20, 24, 34];
  for (let d = 0; d < 4; d++) {
    const gx = 24 + d * 11;
    fillRect(frame, width, height, gx, 15, 3, 12, fg[0], fg[1], fg[2]);
    fillRect(frame, width, height, gx + 4, 15, 3, 12, fg[0], fg[1], fg[2]);
    fillRect(frame, width, height, gx, 15, 7, 3, fg[0], fg[1], fg[2]);
    fillRect(frame, width, height, gx, 24, 7, 3, fg[0], fg[1], fg[2]);
  }
  for (let b = 0; b < 4; b++) {
    const bh = 4 + b * 2;
    fillRect(frame, width, height, width - 82 + b * 5, 27 - bh, 3, bh, fg[0], fg[1], fg[2]);
  }
  fillRect(frame, width, height, width - 54, 16, 26, 2, fg[0], fg[1], fg[2]);
  fillRect(frame, width, height, width - 54, 26, 26, 2, fg[0], fg[1], fg[2]);
  fillRect(frame, width, height, width - 54, 16, 2, 12, fg[0], fg[1], fg[2]);
  fillRect(frame, width, height, width - 30, 16, 2, 12, fg[0], fg[1], fg[2]);
  fillRect(frame, width, height, width - 50, 19, 16, 6, 24, 148, 72);
}

function renderScrollingPage(
  width,
  pageHeight,
  { darkMode = false, seed = 0x51a7c401, brightSection = null } = {},
) {
  const rng = makePrng(seed);
  const buf = Buffer.alloc(width * pageHeight * 3);
  const bg = darkMode ? [18, 22, 30] : [244, 246, 250];
  const cardBg = darkMode ? [32, 38, 52] : [255, 255, 255];
  const border = darkMode ? [60, 74, 98] : [206, 214, 228];

  fillRect(buf, width, pageHeight, 0, 0, width, pageHeight, bg[0], bg[1], bg[2]);

  const cardH = 80;
  const gap = 14;
  const step = cardH + gap;
  const numCards = Math.ceil(pageHeight / step);

  for (let c = 0; c < numCards; c++) {
    const cy = c * step + 6;
    const isBrightHero =
      brightSection !== null && cy + cardH > brightSection.startY && cy < brightSection.endY;
    const curBg = isBrightHero ? [242, 245, 252] : bg;
    const curCardBg = isBrightHero ? [252, 253, 255] : cardBg;
    const curBorder = isBrightHero ? [196, 206, 224] : border;
    const curDark = darkMode && !isBrightHero;

    if (isBrightHero) {
      fillRect(buf, width, pageHeight, 0, cy - 6, width, step, curBg[0], curBg[1], curBg[2]);
    }

    const cardW = width - 28;
    fillRect(buf, width, pageHeight, 14, cy, cardW, cardH, curBorder[0], curBorder[1], curBorder[2]);
    fillRect(
      buf,
      width,
      pageHeight,
      16,
      cy + 2,
      cardW - 4,
      cardH - 4,
      curCardBg[0],
      curCardBg[1],
      curCardBg[2],
    );

    // Distinct high-contrast avatar badge per card (unique RGB + position).
    const ar = curDark ? 90 + (rng() % 150) : 30 + (rng() % 180);
    const ag = curDark ? 90 + (rng() % 150) : 30 + (rng() % 180);
    const ab = curDark ? 90 + (rng() % 150) : 30 + (rng() % 180);
    fillRect(buf, width, pageHeight, 24, cy + 12, 36, 36, ar, ag, ab);

    // Unique deterministic horizontal "text barcode" stripes so every vertical offset is unambiguous.
    for (let line = 0; line < 4; line++) {
      const ly = cy + 10 + line * 15;
      let lx = 70;
      while (lx < width - 30) {
        const segW = 12 + (rng() % 40);
        const spaceW = 5 + (rng() % 16);
        const lum = curDark ? 170 + (rng() % 80) : 25 + (rng() % 90);
        const tint = rng() % 40;
        fillRect(
          buf,
          width,
          pageHeight,
          lx,
          ly,
          Math.min(segW, width - 28 - lx),
          6,
          Math.min(255, lum + (line === 0 ? tint : 0)),
          lum,
          Math.max(0, lum - (line === 2 ? tint : 0)),
        );
        lx += segW + spaceW;
      }
    }

    // Distinct colored bottom micro-blocks for high-frequency NCC lock.
    for (let bx = 24; bx < width - 30; bx += 18) {
      const val = rng();
      const br = curDark ? 70 + (val & 0x7f) : 40 + (val & 0x9f);
      const bgc = curDark ? 70 + ((val >>> 8) & 0x7f) : 40 + ((val >>> 8) & 0x9f);
      const bb = curDark ? 70 + ((val >>> 16) & 0x7f) : 40 + ((val >>> 16) & 0x9f);
      fillRect(buf, width, pageHeight, bx, cy + 60, 12, 9, br, bgc, bb);
    }
  }

  return buf;
}

function renderOpaqueChrome(width, height, { darkMode = false, isTop = true, bgOverride = null } = {}) {
  const buf = Buffer.alloc(width * height * 3);
  const bg = bgOverride ?? (darkMode ? [18, 22, 32] : [26, 36, 54]);
  const fg = darkMode ? [232, 238, 246] : [241, 245, 249];
  const accent = [56, 189, 248];
  fillRect(buf, width, height, 0, 0, width, height, bg[0], bg[1], bg[2]);

  if (isTop) {
    // Status-bar clock / signal blocks + title pill + bottom hairline.
    fillRect(buf, width, height, 22, 14, 52, 12, fg[0], fg[1], fg[2]);
    fillRect(buf, width, height, width - 76, 14, 54, 12, fg[0], fg[1], fg[2]);
    const titleY = Math.min(height - 20, Math.max(32, Math.floor(height * 0.52)));
    fillRect(buf, width, height, Math.floor(width / 2) - 58, titleY, 116, 14, accent[0], accent[1], accent[2]);
    fillRect(buf, width, height, 0, height - 2, width, 2, 71, 85, 105);
  } else {
    // Top divider + 4 tab icons + iOS home indicator.
    fillRect(buf, width, height, 0, 0, width, 2, 71, 85, 105);
    const iconY = Math.max(8, Math.floor(height * 0.2));
    for (let i = 0; i < 4; i++) {
      const tx = Math.floor(((i + 0.5) * width) / 4) - 12;
      fillRect(buf, width, height, tx, iconY, 24, 18, fg[0], fg[1], fg[2]);
    }
    fillRect(buf, width, height, Math.floor(width / 2) - 64, height - 12, 128, 5, fg[0], fg[1], fg[2]);
  }
  return buf;
}

/**
 * Copies `[scrollY .. scrollY + bandH)` from `page` into `dst` starting at `dstOffset`,
 * using exact vertical linear interpolation whenever `scrollY` is fractional (UIScrollView momentum).
 */
function renderPageBandInterpolated(page, width, pageHeight, bandH, scrollY, dst, dstOffset) {
  const stride = width * 3;
  const maxStart = Math.max(0, pageHeight - bandH - 1);
  const clampedY = Math.max(0, Math.min(scrollY, maxStart));
  const yFloor = Math.floor(clampedY);
  const frac = clampedY - yFloor;

  if (frac < 1e-6) {
    for (let y = 0; y < bandH; y++) {
      const srcY = Math.min(pageHeight - 1, yFloor + y);
      page.copy(dst, dstOffset + y * stride, srcY * stride, (srcY + 1) * stride);
    }
    return;
  }

  const w0 = 1 - frac;
  const w1 = frac;
  for (let y = 0; y < bandH; y++) {
    const sy0 = Math.min(pageHeight - 1, yFloor + y);
    const sy1 = Math.min(pageHeight - 1, sy0 + 1);
    const off0 = sy0 * stride;
    const off1 = sy1 * stride;
    const outOff = dstOffset + y * stride;
    for (let i = 0; i < stride; i++) {
      dst[outOff + i] = Math.round(page[off0 + i] * w0 + page[off1 + i] * w1);
    }
  }
}

/**
 * Fast O(W*H) separable 2D box blur over an RGB24 strip for realistic spatially varying
 * iOS UIVisualEffectView frosted glass backdrops.
 */
function boxBlurRgb(src, width, height, radiusX, radiusY) {
  const stride = width * 3;
  const horiz = Buffer.allocUnsafe(width * height * 3);
  const winX = radiusX * 2 + 1;

  for (let y = 0; y < height; y++) {
    const rowOff = y * stride;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let dx = -radiusX; dx <= radiusX; dx++) {
      const sx = Math.max(0, Math.min(width - 1, dx));
      const idx = rowOff + sx * 3;
      sumR += src[idx];
      sumG += src[idx + 1];
      sumB += src[idx + 2];
    }
    for (let x = 0; x < width; x++) {
      const dstIdx = rowOff + x * 3;
      horiz[dstIdx] = Math.round(sumR / winX);
      horiz[dstIdx + 1] = Math.round(sumG / winX);
      horiz[dstIdx + 2] = Math.round(sumB / winX);

      const remX = Math.max(0, x - radiusX);
      const addX = Math.min(width - 1, x + radiusX + 1);
      const remIdx = rowOff + remX * 3;
      const addIdx = rowOff + addX * 3;
      sumR += src[addIdx] - src[remIdx];
      sumG += src[addIdx + 1] - src[remIdx + 1];
      sumB += src[addIdx + 2] - src[remIdx + 2];
    }
  }

  const out = Buffer.allocUnsafe(width * height * 3);
  const winY = radiusY * 2 + 1;
  for (let x = 0; x < width; x++) {
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    for (let dy = -radiusY; dy <= radiusY; dy++) {
      const sy = Math.max(0, Math.min(height - 1, dy));
      const idx = sy * stride + x * 3;
      sumR += horiz[idx];
      sumG += horiz[idx + 1];
      sumB += horiz[idx + 2];
    }
    for (let y = 0; y < height; y++) {
      const dstIdx = y * stride + x * 3;
      out[dstIdx] = Math.round(sumR / winY);
      out[dstIdx + 1] = Math.round(sumG / winY);
      out[dstIdx + 2] = Math.round(sumB / winY);

      const remY = Math.max(0, y - radiusY);
      const addY = Math.min(height - 1, y + radiusY + 1);
      const remIdx = remY * stride + x * 3;
      const addIdx = addY * stride + x * 3;
      sumR += horiz[addIdx] - horiz[remIdx];
      sumG += horiz[addIdx + 1] - horiz[remIdx + 1];
      sumB += horiz[addIdx + 2] - horiz[remIdx + 2];
    }
  }

  return out;
}

/**
 * Renders a translucent frosted glass strip by taking the real scrolling page content
 * behind `[pageStartY .. pageStartY + stripH)`, applying a 2D box blur, and alpha-blending
 * a bright iOS frosted veil so the glass exhibits realistic spatially varying background leakage.
 */
function renderFrostedGlassBackdrop(page, width, pageHeight, pageStartY, stripH) {
  const raw = Buffer.allocUnsafe(width * stripH * 3);
  const stride = width * 3;
  const baseY = Math.floor(pageStartY);
  for (let y = 0; y < stripH; y++) {
    const sy = Math.max(0, Math.min(pageHeight - 1, baseY + y));
    page.copy(raw, y * stride, sy * stride, (sy + 1) * stride);
  }
  const blurred = boxBlurRgb(raw, width, stripH, 20, 16);
  // Alpha-blend translucent frosted veil (78% iOS material veil, 22% spatially blurred live page).
  const veilR = 236;
  const veilG = 240;
  const veilB = 248;
  for (let i = 0; i < blurred.length; i += 3) {
    blurred[i] = Math.round(blurred[i] * 0.22 + veilR * 0.78);
    blurred[i + 1] = Math.round(blurred[i + 1] * 0.22 + veilG * 0.78);
    blurred[i + 2] = Math.round(blurred[i + 2] * 0.22 + veilB * 0.78);
  }
  return blurred;
}

/**
 * Composes a realistic iOS 16 Pro (402x874) frame with:
 * - Spatially blurred frosted top bar: leading frosted margin + solid black Dynamic Island pill
 *   (~31% width) + thin 2-4 px Retina status glyphs + frosted gap + sparse centered nav title +
 *   back chevron + hairline divider.
 * - Spatially blurred frosted bottom bar: hairline + crisp tab icons + Home Indicator pill.
 * - Active right-5% vertical scrollbar moving proportionally with `scrollY`.
 * - Optional fractional `scrollY` interpolation (`UIScrollView` momentum).
 */
function composeRealisticIosFrame(
  page,
  width,
  frameHeight,
  pageHeight,
  topH,
  bottomH,
  scrollY,
  maxScrollY,
  { drawScrollbar = true } = {},
) {
  const frame = Buffer.alloc(width * frameHeight * 3);
  const stride = width * 3;
  const bandH = frameHeight - topH - bottomH;

  // 1. Active scrolling band (interpolated for fractional UIScrollView momentum).
  renderPageBandInterpolated(page, width, pageHeight, bandH, scrollY, frame, topH * stride);

  // 2. Spatially blurred frosted top chrome (topH = 112 on 402x874).
  const topGlass = renderFrostedGlassBackdrop(page, width, pageHeight, scrollY, topH);
  topGlass.copy(frame, 0, 0, topH * stride);

  // Rows 10..34: Solid black Dynamic Island pill (~31% width = 124px centered).
  const islandW = 124;
  const islandX = Math.floor((width - islandW) / 2);
  fillRect(frame, width, frameHeight, islandX + 4, 10, islandW - 8, 24, 6, 8, 12);
  fillRect(frame, width, frameHeight, islandX, 14, islandW, 16, 6, 8, 12);

  // Thin 2-4 px Retina status glyphs flanking Dynamic Island (left "9:41", right signal/wifi/battery).
  for (let d = 0; d < 4; d++) {
    const gx = 24 + d * 11;
    fillRect(frame, width, frameHeight, gx, 15, 3, 12, 20, 24, 34);
    fillRect(frame, width, frameHeight, gx + 4, 15, 3, 12, 20, 24, 34);
    fillRect(frame, width, frameHeight, gx, 15, 7, 3, 20, 24, 34);
    fillRect(frame, width, frameHeight, gx, 24, 7, 3, 20, 24, 34);
  }
  // Right signal bars (thin 3px vertical strokes) + battery outline.
  for (let b = 0; b < 4; b++) {
    const bh = 4 + b * 2;
    fillRect(frame, width, frameHeight, width - 82 + b * 5, 27 - bh, 3, bh, 20, 24, 34);
  }
  fillRect(frame, width, frameHeight, width - 54, 16, 26, 2, 20, 24, 34);
  fillRect(frame, width, frameHeight, width - 54, 26, 26, 2, 20, 24, 34);
  fillRect(frame, width, frameHeight, width - 54, 16, 2, 12, 20, 24, 34);
  fillRect(frame, width, frameHeight, width - 30, 16, 2, 12, 20, 24, 34);
  fillRect(frame, width, frameHeight, width - 50, 19, 16, 6, 24, 148, 72);

  // Rows 56..110: Sparse navigation bar: "<" chevron + centered thin title + action icon + hairline.
  for (let k = 0; k < 10; k++) {
    const cy = 68 + k;
    const cx = 26 - Math.abs(k - 5) * 2;
    fillRect(frame, width, frameHeight, cx, cy, 3, 2, 18, 96, 214);
  }
  for (let tx = 136; tx <= 258; tx += 12) {
    fillRect(frame, width, frameHeight, tx, 68, 4, 16, 22, 28, 40);
    fillRect(frame, width, frameHeight, tx + 4, 68, 5, 3, 22, 28, 40);
    fillRect(frame, width, frameHeight, tx + 4, 81, 5, 3, 22, 28, 40);
  }
  fillRect(frame, width, frameHeight, width - 40, 68, 16, 3, 18, 96, 214);
  fillRect(frame, width, frameHeight, width - 34, 62, 4, 16, 18, 96, 214);
  // Subtle crisp bottom hairline divider.
  fillRect(frame, width, frameHeight, 0, topH - 2, width, 2, 142, 152, 170);

  // 3. Spatially blurred frosted bottom chrome (bottomH = 82 on 402x874).
  const botStartY = topH + bandH;
  const botGlass = renderFrostedGlassBackdrop(page, width, pageHeight, scrollY + bandH, bottomH);
  botGlass.copy(frame, botStartY * stride, 0, bottomH * stride);

  // Crisp top hairline divider.
  fillRect(frame, width, frameHeight, 0, botStartY, width, 2, 142, 152, 170);
  // 4 thin Retina tab icons.
  for (let t = 0; t < 4; t++) {
    const ix = Math.floor(((t + 0.5) * width) / 4) - 12;
    const iy = botStartY + 14;
    const col = t === 0 ? [18, 96, 214] : [48, 56, 72];
    fillRect(frame, width, frameHeight, ix, iy, 24, 3, col[0], col[1], col[2]);
    fillRect(frame, width, frameHeight, ix, iy + 21, 24, 3, col[0], col[1], col[2]);
    fillRect(frame, width, frameHeight, ix, iy, 3, 24, col[0], col[1], col[2]);
    fillRect(frame, width, frameHeight, ix + 21, iy, 3, 24, col[0], col[1], col[2]);
    fillRect(frame, width, frameHeight, ix + 8, iy + 8, 8, 8, col[0], col[1], col[2]);
    // Thin multi-stroke Retina tab label glyphs (like "Home", "Feed", "Chat", "More").
    for (let ch = 0; ch < 5; ch++) {
      fillRect(frame, width, frameHeight, ix - 4 + ch * 6, iy + 29, 3, 7, col[0], col[1], col[2]);
    }
  }
  // Centered Home Indicator pill.
  fillRect(frame, width, frameHeight, Math.floor((width - 144) / 2), frameHeight - 13, 144, 5, 22, 26, 36);

  // 4. Active right-5% vertical scrollbar (strictly inside rightmost 5%, x = width - 8 .. width - 3).
  if (drawScrollbar && maxScrollY > 0) {
    const trackTop = topH + 10;
    const trackH = bandH - 20;
    const thumbH = 56;
    const frac = Math.max(0, Math.min(1, scrollY / maxScrollY));
    const thumbY = trackTop + Math.round(frac * Math.max(0, trackH - thumbH));
    fillRect(frame, width, frameHeight, width - 8, thumbY, 5, thumbH, 100, 110, 128);
  }

  return frame;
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
  const pageHeight = Math.floor(page.length / stride);

  // Active scrolling band.
  renderPageBandInterpolated(page, width, pageHeight, bandH, scrollY, frame, topH * stride);

  // Top chrome (opaque or spatially blurred frosted glass over live scrolling page).
  if (frostedTop) {
    const topGlass = renderFrostedGlassBackdrop(page, width, pageHeight, scrollY, topH);
    topGlass.copy(frame, 0, 0, topH * stride);
    // Pinned crisp foreground header glyphs + icons + bottom hairline border on top of frosted glass.
    for (let gx = 120; gx <= 268; gx += 18) {
      fillRect(frame, width, frameHeight, gx, 36, 10, 22, 32, 40, 56);
    }
    fillRect(frame, width, frameHeight, 22, 36, 22, 22, 18, 96, 214);
    fillRect(frame, width, frameHeight, width - 44, 36, 22, 22, 18, 96, 214);
    fillRect(frame, width, frameHeight, 0, topH - 2, width, 2, 138, 148, 166);
  } else if (topH > 0) {
    topChrome.copy(frame, 0, 0, topH * stride);
  }

  if (bottomH > 0) {
    bottomChrome.copy(frame, (topH + bandH) * stride, 0, bottomH * stride);
  }

  return frame;
}

/**
 * Exact inverse of QuickTime/FFmpeg `display_rotation 90` (which displays coded frames rotated
 * 90 deg CCW): maps desired upright portrait `(displayW x displayH)` -> coded landscape `(displayH x displayW)`.
 */
function rotatePortraitToCodedLandscape90(portraitBuf, displayW, displayH) {
  const codedW = displayH;
  const codedH = displayW;
  const out = Buffer.allocUnsafe(codedW * codedH * 3);
  for (let dy = 0; dy < displayH; dy++) {
    const cx = displayH - 1 - dy;
    const srcRow = dy * displayW * 3;
    for (let dx = 0; dx < displayW; dx++) {
      const cy = dx;
      const srcIdx = srcRow + dx * 3;
      const dstIdx = (cy * codedW + cx) * 3;
      out[dstIdx] = portraitBuf[srcIdx];
      out[dstIdx + 1] = portraitBuf[srcIdx + 1];
      out[dstIdx + 2] = portraitBuf[srcIdx + 2];
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Streaming FFmpeg encoder & ffprobe metadata verification
// ---------------------------------------------------------------------------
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

function runFfprobeJson(args) {
  const res = spawnSync('ffprobe', ['-v', 'error', '-of', 'json', ...args], {
    encoding: 'utf8',
    maxBuffer: 16 * 1024 * 1024,
  });
  if (res.error || res.status !== 0) {
    throw new Error(
      `ffprobe failed (status ${res.status}): ${res.error?.message ?? ''} ${res.stderr ?? ''}`.trim(),
    );
  }
  return JSON.parse(res.stdout);
}

function assertVfrMovMetadata(videoPath) {
  const streamsInfo = runFfprobeJson(['-show_streams', videoPath]);
  const streams = streamsInfo.streams ?? [];
  const hasVideo = streams.some((s) => s.codec_type === 'video');
  const hasAudio = streams.some((s) => s.codec_type === 'audio');
  if (!hasVideo || !hasAudio) {
    throw new Error(
      `Expected both video and audio streams in ${videoPath}, got ${JSON.stringify(streams.map((s) => s.codec_type))}`,
    );
  }

  const pktInfo = runFfprobeJson([
    '-select_streams',
    'v:0',
    '-show_entries',
    'packet=pts_time',
    videoPath,
  ]);
  const ptsList = (pktInfo.packets ?? [])
    .map((p) => Number(p.pts_time))
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);

  if (ptsList.length < 10) {
    throw new Error(`Expected >= 10 video packets in ${videoPath}, got ${ptsList.length}`);
  }
  const firstPts = ptsList[0];
  if (firstPts < 0.25) {
    throw new Error(`Expected non-zero firstTimestampSec >= 0.25 in ${videoPath}, got ${firstPts}`);
  }

  const deltas = [];
  for (let i = 1; i < ptsList.length; i++) {
    const d = ptsList[i] - ptsList[i - 1];
    if (d > 1e-6) deltas.push(d);
  }
  const minDelta = Math.min(...deltas);
  const maxDelta = Math.max(...deltas);
  if (!(maxDelta > minDelta * 2.0)) {
    throw new Error(
      `Expected true VFR non-uniform PTS deltas in ${videoPath}, got min=${minDelta.toFixed(4)}s max=${maxDelta.toFixed(4)}s`,
    );
  }

  return { packetCount: ptsList.length, firstPts, minDelta, maxDelta };
}

function assertRotatedMovMetadata(videoPath, expectedCodedW, expectedCodedH) {
  const info = runFfprobeJson([
    '-select_streams',
    'v:0',
    '-show_entries',
    'stream=width,height:stream_side_data=rotation',
    videoPath,
  ]);
  const stream = info.streams?.[0];
  if (!stream) {
    throw new Error(`No video stream found in ${videoPath}`);
  }
  const rotation = (stream.side_data_list ?? []).find((sd) => sd.rotation !== undefined)?.rotation;
  if (
    stream.width !== expectedCodedW ||
    stream.height !== expectedCodedH ||
    stream.width === stream.height ||
    rotation !== 90
  ) {
    throw new Error(
      `Expected coded ${expectedCodedW}x${expectedCodedH} with rotation=90 in ${videoPath}, got ${stream.width}x${stream.height} rotation=${rotation}`,
    );
  }
  return { codedWidth: stream.width, codedHeight: stream.height, rotation };
}

function buildGroundTruthRgb(
  page,
  width,
  topH,
  bandH,
  bottomH,
  maxScrollY,
  topChrome,
  bottomChrome,
  frostedTop,
) {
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

// ---------------------------------------------------------------------------
// Baseline scenarios (upgraded to 402x874)
// ---------------------------------------------------------------------------
function buildScenarios() {
  // 1. normal-scroll.mp4: opaque top+bottom chrome, pauses at ends, steady scroll 0..1536 (multi-tile!).
  const normalOffsets = [0, 0];
  for (let y = 64; y <= 1536; y += 64) normalOffsets.push(y);
  normalOffsets.push(1536, 1536);

  // 2. frosted-header.mp4: spatially blurred frosted top header + opaque bottom chrome, scroll 0..1152.
  const frostedOffsets = [0];
  for (let y = 48; y <= 1152; y += 48) frostedOffsets.push(y);

  // 3. dark-mode.mov: OLED dark theme, scroll 0..1152.
  const darkOffsets = [0];
  for (let y = 48; y <= 1152; y += 48) darkOffsets.push(y);

  // 4. rubber-band-deep-up.mp4: down 0..1120 -> deep up 1120..40 (>1.5x 680px band) -> down 40..1600.
  const deepUpOffsets = [0];
  for (let y = 70; y <= 1120; y += 70) deepUpOffsets.push(y);
  for (let y = 1030; y >= 40; y -= 90) deepUpOffsets.push(y);
  for (let y = 100; y <= 1600; y += 75) deepUpOffsets.push(y);

  // 5. fast-flick-gap.mp4: smooth 0..480 -> extreme jump +800 (>117% of 680px band) -> smooth 1280..1760.
  const gapOffsets = [0];
  for (let y = 48; y <= 480; y += 48) gapOffsets.push(y);
  for (let y = 1280; y <= 1760; y += 48) gapOffsets.push(y);

  // 6. static-fail-fast.mp4: 20 stationary frames (scrollY = 0).
  const staticOffsets = new Array(20).fill(0);

  return [
    {
      name: 'normal-scroll',
      topH: 112,
      bottomH: 82,
      darkMode: false,
      frostedTop: false,
      seed: 0x11112222,
      offsets: normalOffsets,
      expectedMaxScrollY: 1536,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'frosted-header',
      topH: 112,
      bottomH: 82,
      darkMode: false,
      frostedTop: true,
      seed: 0x33334444,
      offsets: frostedOffsets,
      expectedMaxScrollY: 1152,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'dark-mode',
      container: 'mov',
      topH: 104,
      bottomH: 76,
      darkMode: true,
      frostedTop: false,
      seed: 0x55556666,
      offsets: darkOffsets,
      expectedMaxScrollY: 1152,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'rubber-band-deep-up',
      topH: 112,
      bottomH: 82,
      darkMode: false,
      frostedTop: false,
      seed: 0x77778888,
      offsets: deepUpOffsets,
      expectedMaxScrollY: 1600,
      expectedGapCount: 0,
      expectErrorCode: null,
    },
    {
      name: 'fast-flick-gap',
      topH: 112,
      bottomH: 82,
      darkMode: false,
      frostedTop: false,
      seed: 0x9999aaaa,
      offsets: gapOffsets,
      expectedMaxScrollY: 1760,
      expectedGapCount: 1,
      expectErrorCode: null,
    },
    {
      name: 'static-fail-fast',
      topH: 112,
      bottomH: 82,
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
    const rowH = 14 + (rng() % 32);
    let x = 8;
    while (x < width - 16) {
      const bw = 16 + (rng() % 56);
      const val = rng();
      const r = 60 + (val & 0xbf);
      const g = 60 + ((val >>> 8) & 0xbf);
      const b = 60 + ((val >>> 16) & 0xbf);
      fillRect(buf, width, pageHeight, x, y, Math.min(bw, width - 8 - x), rowH - 3, r, g, b);
      x += bw + 4 + (rng() % 12);
    }
    y += rowH + 3;
  }
}

/**
 * Generates a fixed textured colorful photo wallpaper (`width x bandH`, RGB24) with strong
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
      const wave1 = Math.round(28 * Math.sin(x * 0.055 + y * 0.032));
      const wave2 = Math.round(20 * Math.cos(x * 0.025 - y * 0.048));
      const ridge = y > Math.floor(bandH * 0.55) + Math.round(24 * Math.sin(x * 0.04)) ? -30 : 12;
      buf[idx] = Math.max(25, Math.min(205, 68 + gradY + wave1 + ridge));
      buf[idx + 1] = Math.max(
        25,
        Math.min(205, 84 + Math.floor(gradY * 0.7) + wave2 - Math.floor(ridge / 2)),
      );
      buf[idx + 2] = Math.max(30, Math.min(205, 118 + gradX - Math.floor(wave1 / 2) + ridge));
    }
  }
  return buf;
}

/**
 * Renders one frame of a static photo wallpaper chat screen with deterministic scrolling bubbles
 * (~38-44% width) and optional bright white bottom-edge divider test line.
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
  { drawBottomWhiteDivider = true } = {},
) {
  const frame = Buffer.alloc(width * frameHeight * 3);
  const stride = width * 3;
  const bandH = frameHeight - topH - bottomH;

  topChrome.copy(frame, 0, 0, topH * stride);
  wallpaper.copy(frame, topH * stride, 0, bandH * stride);
  bottomChrome.copy(frame, (topH + bandH) * stride, 0, bottomH * stride);

  const cardPitch = 140;
  const cardH = 72;
  const firstCard = Math.floor(scrollY / cardPitch);
  const lastCard = Math.floor((scrollY + bandH) / cardPitch);

  for (let cardId = firstCard; cardId <= lastCard; cardId++) {
    const rng = makePrng((0x9e3779b1 ^ (cardId * 2654435761)) >>> 0);
    const cardW = 152 + (rng() % 26); // ~38-44% of 402px width
    const isRight = (cardId & 1) === 1;
    const x0 = isRight ? width - 22 - cardW : 22;
    const y0Doc = cardId * cardPitch + 14;
    const y0Screen = topH + (y0Doc - scrollY);

    const clipY0 = Math.max(topH, y0Screen);
    const clipY1 = Math.min(topH + bandH, y0Screen + cardH);
    if (clipY1 <= clipY0) continue;

    const fillR = isRight ? 30 : 228;
    const fillG = isRight ? 118 : 232;
    const fillB = isRight ? 210 : 238;
    fillRect(frame, width, frameHeight, x0, clipY0, cardW, clipY1 - clipY0, 24, 34, 48);
    const innerY0 = Math.max(topH, y0Screen + 2);
    const innerY1 = Math.min(topH + bandH, y0Screen + cardH - 2);
    if (innerY1 > innerY0) {
      fillRect(
        frame,
        width,
        frameHeight,
        x0 + 2,
        innerY0,
        cardW - 4,
        innerY1 - innerY0,
        fillR,
        fillG,
        fillB,
      );
    }

    const avY0 = Math.max(topH, y0Screen + 12);
    const avY1 = Math.min(topH + bandH, y0Screen + 38);
    if (avY1 > avY0) {
      const ar = 40 + (rng() % 175);
      const ag = 40 + (rng() % 175);
      const ab = 40 + (rng() % 175);
      fillRect(frame, width, frameHeight, x0 + 10, avY0, 24, avY1 - avY0, ar, ag, ab);
    }
    for (let line = 0; line < 3; line++) {
      const ly0 = Math.max(topH, y0Screen + 12 + line * 17);
      const ly1 = Math.min(topH + bandH, y0Screen + 20 + line * 17);
      if (ly1 <= ly0) continue;
      let lx = x0 + 42;
      const maxX = x0 + cardW - 10;
      while (lx < maxX - 6) {
        const segW = 10 + (rng() % 26);
        const gapW = 4 + (rng() % 12);
        const lum = isRight ? 225 : 22 + (rng() % 35);
        fillRect(
          frame,
          width,
          frameHeight,
          lx,
          ly0,
          Math.min(segW, maxX - lx),
          ly1 - ly0,
          lum,
          lum,
          lum,
        );
        lx += segW + gapW;
      }
    }
  }

  if (drawBottomWhiteDivider) {
    // Bright white (255,255,255) 2-px horizontal divider line right at cropBottom - 2 .. cropBottom
    // spanning 80% width, paired with an oscillating 20% pill so autoCropBottom stays at exact
    // `topH + bandH` and v2 interior seam selection must avoid stamping this white line mid-image!
    const dividerY = topH + bandH - 2;
    const whiteW = Math.floor(width * 0.8);
    fillRect(frame, width, frameHeight, 0, dividerY, whiteW, 2, 255, 255, 255);
    const pulse = frameIdx % 2 === 0 ? 220 : 30;
    fillRect(frame, width, frameHeight, whiteW, dividerY, width - whiteW, 2, pulse, 40, 255 - pulse);
  }

  return frame;
}

async function generateStaticPhotoBgFixture(outDir) {
  const topH = 104;
  const bottomH = 80;
  const bandH = HEIGHT - topH - bottomH; // 690
  const wallpaper = renderStaticPhotoWallpaper(WIDTH, bandH);
  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 3 distinct downward swipes separated by brief pauses -> maxScrollY = 1440.
  const offsets = [0, 0, 0];
  for (let y = 60; y <= 480; y += 60) offsets.push(y);
  offsets.push(480, 480, 480, 480);
  for (let y = 540; y <= 960; y += 60) offsets.push(y);
  offsets.push(960, 960, 960, 960);
  for (let y = 1020; y <= 1440; y += 60) offsets.push(y);
  offsets.push(1440, 1440, 1440, 1440);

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
    expectedStitchedHeight: HEIGHT + 1440,
    expectedGapCount: 0,
    expectErrorCode: null,
    expectedStaticBg: true,
  };
}

async function generateStopRecordingEndFixture(outDir) {
  const topH = 112;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 680
  const maxScrollY = 1152;
  const pageHeight = maxScrollY + bandH + topH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x5709ec01,
  });
  const topChromeBase = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 75 frames @ 15fps = 5.0s:
  // - Frames 0..2: pause at y=0
  // - Frames 3..50: steady scroll 0 -> 1152 (+24 px/frame)
  // - Frames 51..56: clean pause at y=1152 (t=3.40s .. 3.73s)
  // - Frames 57..74: trailing dimmed "Stop Recording" sheet (t=3.80s .. 4.93s, 1.2s = 24% of video)
  const cleanOffsets = [0, 0, 0];
  for (let y = 24; y <= maxScrollY; y += 24) cleanOffsets.push(y); // 48 steps -> index 50
  for (let i = 0; i < 6; i++) cleanOffsets.push(maxScrollY); // indices 51..56
  const stopOverlayStartIdx = cleanOffsets.length; // 57 (t = 3.80s)
  const totalFrames = 75;

  function* frameStream() {
    for (let i = 0; i < totalFrames; i++) {
      const scrollY = i < cleanOffsets.length ? cleanOffsets[i] : maxScrollY;
      const topChrome = Buffer.from(topChromeBase);
      // Pulsing red recording indicator pill (10% of width = 40px) toggling every frame inside top bar!
      const isBright = i % 2 === 0;
      fillRect(
        topChrome,
        WIDTH,
        topH,
        20,
        14,
        40,
        16,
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
        fillRect(frame, WIDTH, HEIGHT, 70, sheetY + 56, WIDTH - 140, 56, 210, 42, 42);
        // Darkened top bar banner.
        fillRect(frame, WIDTH, HEIGHT, 0, 0, WIDTH, 48, 18, 20, 26);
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
  fillRect(firstTop, WIDTH, topH, 20, 14, 40, 16, 245, 36, 36);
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

// ---------------------------------------------------------------------------
// Wave 1 realistic iOS scenarios
// ---------------------------------------------------------------------------

/**
 * 1. frosted-ios-realistic.mp4:
 * Spatially blurred frosted top bar (Dynamic Island + thin Retina glyphs + sparse nav title) +
 * frosted bottom bar (Home Indicator) + fractional UIScrollView exponential momentum +
 * active right-5% vertical scrollbar.
 */
async function generateFrostedIosRealisticFixture(outDir) {
  const topH = 112;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 680
  const maxScrollY = 1320;
  const pageHeight = maxScrollY + bandH + topH + bottomH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x105f7057,
  });

  // 2 smooth UIScrollView exponential-decay flicks producing realistic fractional sub-pixel offsets.
  const offsets = [0, 0];
  const flick1Steps = 16;
  const flick1Target = 660;
  for (let i = 1; i <= flick1Steps; i++) {
    const t = i / flick1Steps;
    const eased = 1 - Math.pow(1 - t, 2.35);
    offsets.push(Number((flick1Target * eased).toFixed(2)));
  }
  offsets.push(660, 660);
  const flick2Steps = 16;
  for (let i = 1; i <= flick2Steps; i++) {
    const t = i / flick2Steps;
    const eased = 1 - Math.pow(1 - t, 2.35);
    offsets.push(Number((flick1Target + (maxScrollY - flick1Target) * eased).toFixed(2)));
  }
  offsets.push(maxScrollY, maxScrollY);

  function* frameStream() {
    for (const scrollY of offsets) {
      yield composeRealisticIosFrame(
        page,
        WIDTH,
        HEIGHT,
        pageHeight,
        topH,
        bottomH,
        scrollY,
        maxScrollY,
        { drawScrollbar: true },
      );
    }
  }

  const videoFile = 'frosted-ios-realistic.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Build ground truth using frame 0's frosted top chrome and final frame's frosted bottom chrome.
  const firstFrame = composeRealisticIosFrame(
    page,
    WIDTH,
    HEIGHT,
    pageHeight,
    topH,
    bottomH,
    0,
    maxScrollY,
    { drawScrollbar: false },
  );
  const lastFrame = composeRealisticIosFrame(
    page,
    WIDTH,
    HEIGHT,
    pageHeight,
    topH,
    bottomH,
    maxScrollY,
    maxScrollY,
    { drawScrollbar: false },
  );
  const stride = WIDTH * 3;
  const totalH = topH + bandH + maxScrollY + bottomH;
  const truthRgb = Buffer.alloc(WIDTH * totalH * 3);
  firstFrame.copy(truthRgb, 0, 0, topH * stride);
  page.copy(truthRgb, topH * stride, 0, (bandH + maxScrollY) * stride);
  lastFrame.copy(truthRgb, (topH + bandH + maxScrollY) * stride, (topH + bandH) * stride, HEIGHT * stride);

  const truthPngFile = 'frosted-ios-realistic.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, totalH, truthRgb));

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
    expectedStitchedHeight: totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
  };
}

/**
 * 2. stop-recording-dark-animated.mp4:
 * OLED dark-mode app (luma ~28) with <15% (~9.4%) bottom tab bar, bright hero section mid-page
 * (must NOT be falsely trimmed!), and a 0.4s animated trailing Stop Recording dimming + sheet ramp.
 */
async function generateStopRecordingDarkAnimatedFixture(outDir) {
  const topH = 96; // 11.0% (<12%)
  const bottomH = 82; // 9.4% (<15%)
  const bandH = HEIGHT - topH - bottomH; // 696
  const maxScrollY = 1152;
  const pageHeight = maxScrollY + bandH + topH + 64;
  // Include a bright light hero section mid-scroll [420..760] inside the dark-mode page!
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: true,
    seed: 0xd4a45709,
    brightSection: { startY: 420, endY: 760 },
  });
  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: true, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: true, isTop: false });

  // 75 frames @ 15fps = 5.0s:
  // - Frames 0..2: pause at y=0
  // - Frames 3..50: steady scroll 0 -> 1152 (+24 px/frame, passing through bright hero!)
  // - Frames 51..58: clean pause at y=1152 (t=3.40s .. 3.87s)
  // - Frames 59..64: 0.40s animated fade + bottom Stop sheet slide-up + Dynamic Island Stop expansion
  // - Frames 65..74: held dimmed Stop Recording modal
  const cleanOffsets = [0, 0, 0];
  for (let y = 24; y <= maxScrollY; y += 24) cleanOffsets.push(y);
  for (let i = 0; i < 8; i++) cleanOffsets.push(maxScrollY);
  const rampStartIdx = cleanOffsets.length; // 59 (t = 3.933s)
  const rampLen = 6; // 0.40s @ 15fps
  const totalFrames = 75;

  function* frameStream() {
    for (let i = 0; i < totalFrames; i++) {
      const scrollY = i < cleanOffsets.length ? cleanOffsets[i] : maxScrollY;
      const frame = composeFrame(page, WIDTH, HEIGHT, topH, bottomH, scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });

      if (i >= rampStartIdx) {
        const progress = Math.min(1, (i - rampStartIdx + 1) / rampLen);
        const dim = 1 - progress * 0.65; // 1.0 -> 0.35
        for (let p = 0; p < frame.length; p++) {
          frame[p] = Math.floor(frame[p] * dim);
        }
        // Bottom Stop sheet sliding smoothly upward from HEIGHT -> 580.
        const sheetY = Math.round(HEIGHT - progress * (HEIGHT - 580));
        fillRect(frame, WIDTH, HEIGHT, 0, sheetY, WIDTH, HEIGHT - sheetY, 24, 28, 36);
        if (HEIGHT - sheetY > 60) {
          fillRect(frame, WIDTH, HEIGHT, 70, sheetY + 42, WIDTH - 140, 52, 212, 44, 44);
        }
        // Dynamic Island Stop Recording pill expanding across top 6%.
        const pillW = Math.round(120 + progress * 140);
        const pillH = Math.round(20 + progress * 24);
        fillRect(
          frame,
          WIDTH,
          HEIGHT,
          Math.floor((WIDTH - pillW) / 2),
          8,
          pillW,
          pillH,
          208,
          38,
          44,
        );
      }

      yield frame;
    }
  }

  const videoFile = 'stop-recording-dark-animated.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    bottomChrome,
    false,
  );
  const truthPngFile = 'stop-recording-dark-animated.truth.png';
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
    expectedAutoTrimEndMaxSec: Number(((rampStartIdx + 3) / FPS).toFixed(3)),
  };
}

/**
 * 3. rubber-band-end.mp4:
 * Downward scroll to peak + trailing upward rubber-band bounce ending scrolled back up.
 * Peak frame carries a distinct teal bottom bar while bounced-back frames carry a crimson bottom bar
 * (verifying Commit 4 + Commit 6 peak-frame bottomChrome capture!).
 */
async function generateRubberBandEndFixture(outDir) {
  const topH = 104;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 688
  const maxScrollY = 1152;
  const pageHeight = maxScrollY + bandH + topH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x0b0bce01,
  });
  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const peakBottomChrome = renderOpaqueChrome(WIDTH, bottomH, {
    darkMode: false,
    isTop: false,
    bgOverride: [24, 150, 140], // distinctive teal peak footer
  });
  const bouncedBottomChrome = renderOpaqueChrome(WIDTH, bottomH, {
    darkMode: false,
    isTop: false,
    bgOverride: [196, 44, 44], // distinctive crimson bounced-back footer
  });

  // Scroll 0 -> 1152 (+48/frame), hold peak for 1 frame, then bounce back upward 1152 -> 912 (-40/frame).
  const offsets = [0, 0];
  for (let y = 48; y <= maxScrollY; y += 48) offsets.push(y);
  const peakIdx = offsets.length - 1;
  for (let y = maxScrollY - 40; y >= 912; y -= 40) offsets.push(y);

  function* frameStream() {
    for (let i = 0; i < offsets.length; i++) {
      const bottomChrome = i <= peakIdx ? peakBottomChrome : bouncedBottomChrome;
      yield composeFrame(page, WIDTH, HEIGHT, topH, bottomH, offsets[i], {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });
    }
  }

  const videoFile = 'rubber-band-end.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    peakBottomChrome,
    false,
  );
  const truthPngFile = 'rubber-band-end.truth.png';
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
  };
}

/**
 * 4. vfr-mov-ios.mov:
 * True VFR QuickTime .mov (mpdecimate + -fps_mode vfr) with ~75% stationary pauses, moov-at-EOF
 * (faststart: false), AAC audio track, non-zero firstTimestampSec (-output_ts_offset 0.4),
 * High Profile B-frames (-bf 2), BT.709 color tags, and CRF 28 compression.
 */
async function generateVfrMovIosFixture(outDir) {
  const topH = 104;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 688
  const maxScrollY = 1152;
  const pageHeight = maxScrollY + bandH + topH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x0f120105,
  });
  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 30fps input with bursty ~75% stationary pauses interspersed with 3 scrolling bursts -> mpdecimate drops duplicates!
  const vfrInputFps = 30;
  const offsets = [];
  for (let i = 0; i < 20; i++) offsets.push(0); // 0.67s pause
  for (let y = 48; y <= 384; y += 48) offsets.push(y);
  for (let i = 0; i < 24; i++) offsets.push(384); // 0.80s pause
  for (let y = 432; y <= 768; y += 48) offsets.push(y);
  for (let i = 0; i < 24; i++) offsets.push(768); // 0.80s pause
  for (let y = 816; y <= maxScrollY; y += 48) offsets.push(y);
  for (let i = 0; i < 20; i++) offsets.push(maxScrollY); // 0.67s pause

  function* frameStream() {
    for (const scrollY of offsets) {
      yield composeFrame(page, WIDTH, HEIGHT, topH, bottomH, scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });
    }
  }

  const videoFile = 'vfr-mov-ios.mov';
  const videoPath = path.join(outDir, videoFile);
  await encodeFramesToVideo(frameStream(), WIDTH, HEIGHT, vfrInputFps, videoPath, 'mov', {
    extraInputs: ['-f', 'lavfi', '-i', 'anullsrc=r=44100:cl=mono'],
    videoFilters: ['mpdecimate'],
    mapArgs: ['-map', '0:v:0', '-map', '1:a:0'],
    codecArgs: [
      '-c:v',
      'libx264',
      '-pix_fmt',
      'yuv420p',
      '-profile:v',
      'high',
      '-bf',
      '2',
      '-crf',
      '28',
      '-preset',
      'superfast',
      '-colorspace',
      'bt709',
      '-color_primaries',
      'bt709',
      '-color_trc',
      'bt709',
      '-c:a',
      'aac',
      '-b:a',
      '32k',
      '-shortest',
    ],
    fpsMode: 'vfr',
    faststart: false,
    outputArgs: ['-output_ts_offset', '0.4'],
  });

  const vfrMeta = assertVfrMovMetadata(videoPath);

  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    bottomChrome,
    false,
  );
  const truthPngFile = 'vfr-mov-ios.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, truth.totalH, truth.rgb));

  return {
    videoFile,
    truthPngFile,
    width: WIDTH,
    height: HEIGHT,
    fps: vfrInputFps,
    frameCount: vfrMeta.packetCount,
    cropTop: topH,
    cropBottom: HEIGHT - bottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: truth.totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
    expectedFirstTimestampMinSec: 0.25,
  };
}

/**
 * 5. rotated-landscape.mov:
 * Coded landscape 874x402 frames with tkhd `display_rotation 90` matrix so players display
 * upright 402x874 portrait video. Verified via ffprobe.
 */
async function generateRotatedLandscapeFixture(outDir) {
  const displayW = WIDTH; // 402
  const displayH = HEIGHT; // 874
  const codedW = displayH; // 874
  const codedH = displayW; // 402
  const topH = 104;
  const bottomH = 82;
  const bandH = displayH - topH - bottomH; // 688
  const maxScrollY = 1056;
  const pageHeight = maxScrollY + bandH + topH + 64;
  const page = renderScrollingPage(displayW, pageHeight, {
    darkMode: false,
    seed: 0x0907a7ed,
  });
  const topChrome = renderOpaqueChrome(displayW, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(displayW, bottomH, { darkMode: false, isTop: false });

  const offsets = [0, 0];
  for (let y = 48; y <= maxScrollY; y += 48) offsets.push(y);
  offsets.push(maxScrollY, maxScrollY);

  function* frameStream() {
    for (const scrollY of offsets) {
      const upright = composeFrame(page, displayW, displayH, topH, bottomH, scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });
      yield rotatePortraitToCodedLandscape90(upright, displayW, displayH);
    }
  }

  const videoFile = 'rotated-landscape.mov';
  const videoPath = path.join(outDir, videoFile);
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    codedW,
    codedH,
    FPS,
    videoPath,
    'mov',
    {
      inputArgs: ['-noautorotate', '-display_rotation', '90'],
    },
  );

  assertRotatedMovMetadata(videoPath, codedW, codedH);

  const truth = buildGroundTruthRgb(
    page,
    displayW,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    bottomChrome,
    false,
  );
  const truthPngFile = 'rotated-landscape.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(displayW, truth.totalH, truth.rgb));

  return {
    videoFile,
    truthPngFile,
    width: displayW,
    height: displayH,
    fps: FPS,
    frameCount,
    cropTop: topH,
    cropBottom: displayH - bottomH,
    expectedStitchedWidth: displayW,
    expectedStitchedHeight: truth.totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
  };
}

/**
 * 6. trim-recalc-preference-b.mp4:
 * 6.0s (90 frames @ 15fps):
 * - First 57.8% (frames 0..51, t=0.0..3.40s): poisoned leading junk with full-height mid-tone
 *   scrolling content / app-switcher motion (0-px static chrome: topH=0, bottomH=0, no static
 *   wallpaper), exceeding AUTOTRIM_MAX_TRIM_PCT (35%) and dominating >50% of probe pairs so
 *   initial probe yields poisoned [0..874] crop and staticBackground.detected = false.
 * - Second 42.2% (frames 52..89, t=3.47..5.93s): clean scrolling chat over STATIC PHOTO WALLPAPER
 *   with opaque chrome (topH=64, bottomH=52 -> band [64..822]).
 * Dragging Trim Start past 3.6s triggers Preference B live recalculation, snapping Top/Bottom
 * Crop sliders from [0..874] -> [64..822] and flipping staticBackground badge to detected!
 */
async function generateTrimRecalcPreferenceBFixture(outDir) {
  const seg1TopH = 0;
  const seg1BottomH = 0;
  const seg1BandH = HEIGHT; // 874 (0-px static chrome)
  const seg1Frames = 52; // 57.8% of 90 frames (t = 0.0 .. 3.40s, >50% of probe pairs despite 8 trailing samples)
  const seg1MaxScroll = (seg1Frames - 1) * 24;
  // Scale page luma into the mid-tone range (~120) matching seg2's photo wallpaper so auto-trim
  // does not classify the scene split as globalDimming.
  const seg1Page = renderScrollingPage(WIDTH, seg1MaxScroll + seg1BandH + 64, {
    darkMode: false,
    seed: 0x0b100001,
  });
  for (let i = 0; i < seg1Page.length; i++) {
    seg1Page[i] = Math.round(seg1Page[i] * 0.54);
  }
  const emptyChrome = Buffer.alloc(0);

  const seg2TopH = 64;
  const seg2BottomH = 52;
  const seg2BandH = HEIGHT - seg2TopH - seg2BottomH; // 758
  const seg2Frames = 38; // 42.2% of 90 frames (t = 3.47 .. 5.93s)
  const seg2Wallpaper = renderStaticPhotoWallpaper(WIDTH, seg2BandH);
  const seg2TopChrome = renderOpaqueChrome(WIDTH, seg2TopH, {
    darkMode: true,
    isTop: true,
    bgOverride: [22, 32, 48],
  });
  const seg2BottomChrome = renderOpaqueChrome(WIDTH, seg2BottomH, {
    darkMode: true,
    isTop: false,
    bgOverride: [22, 32, 48],
  });

  function* frameStream() {
    for (let i = 0; i < seg1Frames; i++) {
      yield composeFrame(seg1Page, WIDTH, HEIGHT, seg1TopH, seg1BottomH, i * 24, {
        topChrome: emptyChrome,
        bottomChrome: emptyChrome,
        frostedTop: false,
      });
    }
    for (let j = 0; j < seg2Frames; j++) {
      yield renderStaticPhotoBgFrame(
        seg2Wallpaper,
        seg2TopChrome,
        seg2BottomChrome,
        WIDTH,
        HEIGHT,
        seg2TopH,
        seg2BottomH,
        j * 28,
        j,
        { drawBottomWhiteDivider: false },
      );
    }
  }

  const videoFile = 'trim-recalc-preference-b.mp4';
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
    cropTop: seg1TopH,
    cropBottom: HEIGHT - seg1BottomH,
    reprobedTrimStartSec: 3.6,
    reprobedCropTop: seg2TopH,
    reprobedCropBottom: HEIGHT - seg2BottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: HEIGHT + (seg2Frames - 1) * 28,
    expectedGapCount: 0,
    expectErrorCode: null,
    expectedStaticBg: true,
  };
}

// ---------------------------------------------------------------------------
// Wave 2 realistic collapsing-bars & auto-hiding vertical scrollbar scenarios
// ---------------------------------------------------------------------------

/**
 * 7. collapsing-safari.mp4:
 * Spatially blurred frosted top address bar (104 -> 56 px) + auto-hiding frosted bottom toolbar
 * (84 -> 0 px with tab icons + 10 px plain padding + Home Indicator). Smooth barProgress in [0..1]
 * collapses on initial downward scroll, re-expands smoothly to 1.0 on a mid-scroll upward nudge,
 * then collapses back to 0.0 as downward scroll resumes.
 */
async function generateCollapsingSafariFixture(outDir) {
  const compactTopH = 56;
  const expandedTopH = 104;
  const expandedBottomH = 84;
  const maxScrollY = 1488;
  const pageHeight = maxScrollY + HEIGHT + 96;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x5afa4101,
  });

  // 76 frames @ 15 fps (~5.07s):
  // - Frames 0..1: expanded rest at y=0 (barProgress=1.0)
  // - Frames 2..7: smooth collapse while scrolling down (barProgress 0.85 -> 0.0)
  // - Frames 8..32: steady downward scroll (barProgress=0.0) up to y=720
  // - Frames 33..42: mid-scroll upward nudge re-expanding both bars to 1.0, then collapsing back to 0.0
  // - Frames 43..73: steady downward scroll (barProgress=0.0) up to y=1488
  // - Frames 74..75: rest at maxScrollY=1488 (barProgress=0.0)
  const schedule = [
    { scrollY: 0, barProgress: 1.0 },
    { scrollY: 0, barProgress: 1.0 },
    { scrollY: 18, barProgress: 0.82 },
    { scrollY: 38, barProgress: 0.6 },
    { scrollY: 58, barProgress: 0.38 },
    { scrollY: 80, barProgress: 0.16 },
    { scrollY: 102, barProgress: 0.0 },
    { scrollY: 124, barProgress: 0.0 },
  ];
  for (let y = 148; y <= 724; y += 24) {
    schedule.push({ scrollY: y, barProgress: 0.0 });
  }
  // Mid-scroll upward nudge re-expanding both Safari bars back to 1.0 (held ~0.40s), then resuming downward scroll!
  schedule.push(
    { scrollY: 704, barProgress: 0.35 },
    { scrollY: 684, barProgress: 0.7 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 664, barProgress: 1.0 },
    { scrollY: 686, barProgress: 0.68 },
    { scrollY: 710, barProgress: 0.34 },
    { scrollY: 734, barProgress: 0.0 },
  );
  for (let y = 768; y <= maxScrollY; y += 24) {
    schedule.push({ scrollY: y, barProgress: 0.0 });
  }
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });

  const renderSafariFrame = (scrollY, barProgress) => {
    const frame = Buffer.alloc(WIDTH * HEIGHT * 3);
    const stride = WIDTH * 3;

    // 1. Full-viewport scrolling page underneath frosted bars.
    renderPageBandInterpolated(page, WIDTH, pageHeight, HEIGHT, scrollY, frame, 0);

    // 2. Spatially blurred frosted top address bar (56 .. 104 px).
    const curTopH = Math.round(compactTopH + (expandedTopH - compactTopH) * barProgress);
    const topGlass = renderFrostedGlassBackdrop(page, WIDTH, pageHeight, scrollY, curTopH);
    topGlass.copy(frame, 0, 0, curTopH * stride);
    drawDynamicIslandStatusBar(frame, WIDTH, HEIGHT, { darkMode: false });

    // Compact URL domain pill in rows 38..52 (always visible when compact, morphs with barProgress).
    if (barProgress < 0.35) {
      fillRect(frame, WIDTH, HEIGHT, 128, 39, 146, 11, 212, 220, 232);
      for (let gx = 142; gx <= 254; gx += 12) {
        fillRect(frame, WIDTH, HEIGHT, gx, 42, 6, 5, 42, 50, 66);
      }
    } else {
      // Expanded Safari address bar capsule + icons in [44 .. curTopH - 10).
      const pillY = Math.min(curTopH - 26, 48);
      const pillH = Math.max(18, curTopH - pillY - 12);
      fillRect(frame, WIDTH, HEIGHT, 18, pillY, WIDTH - 36, pillH, 216, 224, 236);
      // Lock icon + URL text glyphs + reload glyph inside expanded address bar.
      fillRect(frame, WIDTH, HEIGHT, 30, pillY + Math.floor(pillH / 2) - 5, 10, 10, 32, 118, 72);
      for (let gx = 54; gx <= WIDTH - 74; gx += 14) {
        fillRect(frame, WIDTH, HEIGHT, gx, pillY + Math.floor(pillH / 2) - 4, 8, 9, 28, 34, 48);
      }
      fillRect(frame, WIDTH, HEIGHT, WIDTH - 44, pillY + Math.floor(pillH / 2) - 6, 12, 12, 18, 96, 214);
    }
    // Crisp bottom hairline divider at curTopH - 2 .. curTopH.
    fillRect(frame, WIDTH, HEIGHT, 0, curTopH - 2, WIDTH, 2, 138, 148, 168);

    // 3. Auto-hiding frosted bottom toolbar (0 .. 84 px, with 10 px plain padding + tab icons + Home Indicator).
    const curBotH = Math.round(expandedBottomH * barProgress);
    if (curBotH >= 4) {
      const botStartY = HEIGHT - curBotH;
      const botGlass = renderFrostedGlassBackdrop(page, WIDTH, pageHeight, scrollY + botStartY, curBotH);
      botGlass.copy(frame, botStartY * stride, 0, curBotH * stride);
      fillRect(frame, WIDTH, HEIGHT, 0, botStartY, WIDTH, 2, 138, 148, 168);
      // 10 px plain frosted padding below top hairline before toolbar icons!
      const iconY = botStartY + 12;
      if (iconY + 20 < HEIGHT - 12) {
        for (let t = 0; t < 5; t++) {
          const ix = Math.floor(((t + 0.5) * WIDTH) / 5) - 10;
          const col = t === 2 ? [18, 96, 214] : [36, 44, 62];
          fillRect(frame, WIDTH, HEIGHT, ix, iconY, 20, 3, col[0], col[1], col[2]);
          fillRect(frame, WIDTH, HEIGHT, ix, iconY + 17, 20, 3, col[0], col[1], col[2]);
          fillRect(frame, WIDTH, HEIGHT, ix, iconY, 3, 20, col[0], col[1], col[2]);
          fillRect(frame, WIDTH, HEIGHT, ix + 17, iconY, 3, 20, col[0], col[1], col[2]);
          fillRect(frame, WIDTH, HEIGHT, ix + 6, iconY + 6, 8, 8, col[0], col[1], col[2]);
        }
      }
      if (curBotH >= 24) {
        fillRect(frame, WIDTH, HEIGHT, Math.floor((WIDTH - 144) / 2), HEIGHT - 12, 144, 5, 22, 26, 36);
      }
    }

    return frame;
  };

  function* frameStream() {
    for (const step of schedule) {
      yield renderSafariFrame(step.scrollY, step.barProgress);
    }
  }

  const videoFile = 'collapsing-safari.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth: Frame 0 expanded top [0..104) + clean scrolling body [104..HEIGHT + maxScrollY) (final frame collapsed!).
  const firstFrame = renderSafariFrame(0, 1.0);
  const stride = WIDTH * 3;
  const totalH = HEIGHT + maxScrollY;
  const truthRgb = Buffer.alloc(WIDTH * totalH * 3);
  firstFrame.copy(truthRgb, 0, 0, expandedTopH * stride);
  page.copy(truthRgb, expandedTopH * stride, expandedTopH * stride, totalH * stride);

  const truthPngFile = 'collapsing-safari.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, totalH, truthRgb));

  return {
    videoFile,
    truthPngFile,
    width: WIDTH,
    height: HEIGHT,
    fps: FPS,
    frameCount,
    cropTop: compactTopH,
    cropBottom: HEIGHT,
    expandedCropTop: expandedTopH,
    expandedCropBottom: HEIGHT - expandedBottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
  };
}

/**
 * 8. collapsing-large-titles.mp4:
 * iOS `prefersLargeTitles` (Settings / Notes / Mail): fixed compact bar (58 px) + bold left-aligned
 * large title band (58..106 px) smoothly collapsing/cross-fading into centered compact title over
 * the first ~0.35 s, followed by steady downward scroll.
 */
async function generateCollapsingLargeTitlesFixture(outDir) {
  const compactTopH = 58;
  const expandedTopH = 106;
  const bottomH = 74;
  const maxScrollY = 1240;
  const pageHeight = maxScrollY + HEIGHT + 96;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x1a49e717,
  });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 69 frames @ 15 fps (~4.60s):
  // Smooth acceleration during first ~0.33s while large title collapses 1.0 -> 0.0, then steady scroll.
  const schedule = [
    { scrollY: 0, barProgress: 1.0 },
    { scrollY: 10, barProgress: 0.72 },
    { scrollY: 20, barProgress: 0.42 },
    { scrollY: 30, barProgress: 0.14 },
    { scrollY: 42, barProgress: 0.0 },
    { scrollY: 60, barProgress: 0.0 },
  ];
  for (let y = 80; y <= maxScrollY; y += 20) {
    schedule.push({ scrollY: y, barProgress: 0.0 });
  }
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });

  const renderLargeTitlesFrame = (scrollY, barProgress) => {
    const frame = Buffer.alloc(WIDTH * HEIGHT * 3);
    const stride = WIDTH * 3;
    const contentH = HEIGHT - bottomH;

    // Scrolling body below compact bar.
    renderPageBandInterpolated(page, WIDTH, pageHeight, contentH, scrollY, frame, 0);

    // Fixed compact navigation bar [0..58) + collapsing large-title band [58..curTopH).
    const curTopH = Math.round(compactTopH + (expandedTopH - compactTopH) * barProgress);
    fillRect(frame, WIDTH, HEIGHT, 0, 0, WIDTH, curTopH, 236, 240, 248);
    drawDynamicIslandStatusBar(frame, WIDTH, HEIGHT, { darkMode: false });

    // Back chevron on compact bar.
    for (let k = 0; k < 10; k++) {
      const cx = 24 - Math.abs(k - 5) * 2;
      fillRect(frame, WIDTH, HEIGHT, cx, 38 + k, 3, 2, 18, 96, 214);
    }

    // Centered compact title fades IN as barProgress -> 0.
    const compactAlpha = Math.max(0, Math.min(1, 1 - barProgress));
    for (let tx = 142; tx <= 250; tx += 12) {
      blendRectAlpha(frame, WIDTH, HEIGHT, tx, 38, 6, 13, 18, 24, 36, compactAlpha);
    }

    // Bold left-aligned large title inside [58..curTopH) cross-fades OUT as barProgress -> 0.
    if (curTopH > compactTopH + 4) {
      const titleH = Math.min(26, curTopH - compactTopH - 10);
      const titleY = compactTopH + 8;
      if (titleH >= 6) {
        for (let lx = 20; lx <= 212; lx += 22) {
          blendRectAlpha(frame, WIDTH, HEIGHT, lx, titleY, 14, titleH, 16, 22, 34, barProgress);
        }
      }
    }
    fillRect(frame, WIDTH, HEIGHT, 0, curTopH - 2, WIDTH, 2, 148, 158, 178);

    // Fixed opaque bottom bar [HEIGHT - bottomH .. HEIGHT).
    bottomChrome.copy(frame, contentH * stride, 0, bottomH * stride);
    return frame;
  };

  function* frameStream() {
    for (const step of schedule) {
      yield renderLargeTitlesFrame(step.scrollY, step.barProgress);
    }
  }

  const videoFile = 'collapsing-large-titles.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth: Frame 0 top [0..106) + clean scrolling body [106..HEIGHT - bottomH + maxScrollY) + fixed bottom bar.
  const firstFrame = renderLargeTitlesFrame(0, 1.0);
  const stride = WIDTH * 3;
  const totalH = HEIGHT + maxScrollY;
  const activeEndRow = totalH - bottomH;
  const truthRgb = Buffer.alloc(WIDTH * totalH * 3);
  firstFrame.copy(truthRgb, 0, 0, expandedTopH * stride);
  page.copy(truthRgb, expandedTopH * stride, expandedTopH * stride, activeEndRow * stride);
  bottomChrome.copy(truthRgb, activeEndRow * stride, 0, bottomH * stride);

  const truthPngFile = 'collapsing-large-titles.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, totalH, truthRgb));

  return {
    videoFile,
    truthPngFile,
    width: WIDTH,
    height: HEIGHT,
    fps: FPS,
    frameCount,
    cropTop: compactTopH,
    cropBottom: HEIGHT - bottomH,
    expandedCropTop: expandedTopH,
    expandedCropBottom: HEIGHT - bottomH,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
  };
}

/**
 * 9. collapsing-slide-hide.mp4:
 * X / Reddit scroll-linked slide-hide header: fixed status bar (44 px) + secondary nav/tabs strip
 * (44..96 px) translating 1:1 upward on downward scroll and sliding smoothly back down on a
 * mid-scroll upward nudge, then hiding again as downward scroll resumes.
 */
async function generateCollapsingSlideHideFixture(outDir) {
  const statusBarH = 44;
  const secondaryStripH = 52;
  const expandedTopH = statusBarH + secondaryStripH; // 96
  const maxScrollY = 1466;
  const pageHeight = maxScrollY + HEIGHT + 96;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x511de41d,
  });

  // Render the 52 px secondary tabs/search strip once so it translates rigidly upward behind statusBarH.
  const navStrip = Buffer.alloc(WIDTH * secondaryStripH * 3);
  fillRect(navStrip, WIDTH, secondaryStripH, 0, 0, WIDTH, secondaryStripH, 248, 250, 253);
  // Search pill in top half + "For You | Following" tab indicators + blue active underline + divider.
  fillRect(navStrip, WIDTH, secondaryStripH, 16, 6, WIDTH - 32, 16, 224, 230, 240);
  for (let gx = 30; gx <= 160; gx += 14) {
    fillRect(navStrip, WIDTH, secondaryStripH, gx, 11, 8, 6, 86, 98, 118);
  }
  fillRect(navStrip, WIDTH, secondaryStripH, 42, 30, 88, 10, 24, 30, 44);
  fillRect(navStrip, WIDTH, secondaryStripH, 230, 30, 102, 10, 96, 108, 128);
  fillRect(navStrip, WIDTH, secondaryStripH, 42, 46, 88, 4, 18, 130, 235);
  fillRect(navStrip, WIDTH, secondaryStripH, 0, secondaryStripH - 2, WIDTH, 2, 178, 188, 204);

  // 76 frames @ 15 fps (~5.07s)
  const schedule = [
    { scrollY: 0, barProgress: 1.0 },
    { scrollY: 0, barProgress: 1.0 },
    { scrollY: 12, barProgress: 0.76 },
    { scrollY: 24, barProgress: 0.5 },
    { scrollY: 36, barProgress: 0.24 },
    { scrollY: 50, barProgress: 0.0 },
  ];
  for (let y = 74; y <= 674; y += 24) {
    schedule.push({ scrollY: y, barProgress: 0.0 });
  }
  // Mid-scroll upward nudge slides secondary nav strip back down to 1.0 (held ~0.40s), then hides again.
  schedule.push(
    { scrollY: 654, barProgress: 0.35 },
    { scrollY: 634, barProgress: 0.7 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 614, barProgress: 1.0 },
    { scrollY: 638, barProgress: 0.65 },
    { scrollY: 662, barProgress: 0.3 },
    { scrollY: 686, barProgress: 0.0 },
  );
  for (let y = 722; y <= maxScrollY; y += 24) {
    schedule.push({ scrollY: y, barProgress: 0.0 });
  }
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });
  schedule.push({ scrollY: maxScrollY, barProgress: 0.0 });

  const renderSlideHideFrame = (scrollY, barProgress) => {
    const frame = Buffer.alloc(WIDTH * HEIGHT * 3);
    const stride = WIDTH * 3;

    // 1. Full-viewport scrolling page.
    renderPageBandInterpolated(page, WIDTH, pageHeight, HEIGHT, scrollY, frame, 0);

    // 2. Secondary nav strip sliding 1:1 upward behind fixed status bar.
    const visibleStripH = Math.round(secondaryStripH * barProgress);
    if (visibleStripH > 0) {
      const srcStartRow = secondaryStripH - visibleStripH;
      navStrip.copy(
        frame,
        statusBarH * stride,
        srcStartRow * stride,
        secondaryStripH * stride,
      );
    }

    // 3. Fixed opaque status bar [0..44) on top.
    fillRect(frame, WIDTH, HEIGHT, 0, 0, WIDTH, statusBarH, 248, 250, 253);
    drawDynamicIslandStatusBar(frame, WIDTH, HEIGHT, { darkMode: false });
    fillRect(frame, WIDTH, HEIGHT, 0, statusBarH - 2, WIDTH, 2, 186, 196, 212);

    return frame;
  };

  function* frameStream() {
    for (const step of schedule) {
      yield renderSlideHideFrame(step.scrollY, step.barProgress);
    }
  }

  const videoFile = 'collapsing-slide-hide.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth: Frame 0 top [0..96) + clean scrolling body [96..HEIGHT + maxScrollY).
  const firstFrame = renderSlideHideFrame(0, 1.0);
  const stride = WIDTH * 3;
  const totalH = HEIGHT + maxScrollY;
  const truthRgb = Buffer.alloc(WIDTH * totalH * 3);
  firstFrame.copy(truthRgb, 0, 0, expandedTopH * stride);
  page.copy(truthRgb, expandedTopH * stride, expandedTopH * stride, totalH * stride);

  const truthPngFile = 'collapsing-slide-hide.truth.png';
  fs.writeFileSync(path.join(outDir, truthPngFile), encodePngRgb(WIDTH, totalH, truthRgb));

  return {
    videoFile,
    truthPngFile,
    width: WIDTH,
    height: HEIGHT,
    fps: FPS,
    frameCount,
    cropTop: statusBarH,
    cropBottom: HEIGHT,
    expandedCropTop: expandedTopH,
    expandedCropBottom: HEIGHT,
    expectedStitchedWidth: WIDTH,
    expectedStitchedHeight: totalH,
    expectedGapCount: 0,
    expectErrorCode: null,
  };
}

/**
 * 10. scrollbar-erasure.mp4:
 * Light-mode scroll-and-pause recording with translucent dark-gray (rgba(0,0,0,0.38)) 3 px
 * rounded opposite-moving vertical scrollbar at x in [396..399) with smooth pause fade-out,
 * PLUS vivid coral/orange [240, 88, 36] scrolling 3 px right-edge accent badges at x in [396..399)
 * that MUST stay 100% intact in the stitched output!
 */
async function generateScrollbarErasureFixture(outDir) {
  const topH = 104;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 688
  const maxScrollY = 1320;
  const pageHeight = maxScrollY + bandH + 64;
  const page = renderScrollingPage(WIDTH, pageHeight, {
    darkMode: false,
    seed: 0x5c401101,
  });

  // Paint vivid coral/orange [240, 88, 36] 3 px right-edge accent badges at x in [396..399) on cards!
  const accentColor = [240, 88, 36];
  const accentBadgePageRows = [];
  const cardStep = 94; // 80 + 14 from renderScrollingPage
  for (let c = 4; c <= 18; c += 3) {
    const by = c * cardStep + 22;
    const bh = 44;
    if (by + bh < bandH + maxScrollY - 120) {
      fillRect(page, WIDTH, pageHeight, 396, by, 3, bh, accentColor[0], accentColor[1], accentColor[2]);
      accentBadgePageRows.push({ startY: topH + by, endY: topH + by + bh });
    }
  }

  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: false, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: false, isTop: false });

  // 70 frames @ 15 fps (~4.67s): 3 active swipes separated by pauses with smooth scrollbar fade-out.
  const schedule = [
    { scrollY: 0, alpha: 0.0 },
    { scrollY: 0, alpha: 0.0 },
  ];
  for (let y = 30; y <= 450; y += 30) {
    schedule.push({ scrollY: y, alpha: 0.38 });
  }
  // Pause #1 with smooth fade-out 0.38 -> 0.0
  for (const a of [0.38, 0.3, 0.22, 0.14, 0.06, 0.0, 0.0]) {
    schedule.push({ scrollY: 450, alpha: a });
  }
  for (let y = 480; y <= 900; y += 30) {
    schedule.push({ scrollY: y, alpha: 0.38 });
  }
  // Pause #2 with smooth fade-out 0.38 -> 0.0
  for (const a of [0.38, 0.3, 0.22, 0.14, 0.06, 0.0, 0.0]) {
    schedule.push({ scrollY: 900, alpha: a });
  }
  for (let y = 930; y <= maxScrollY; y += 30) {
    schedule.push({ scrollY: y, alpha: 0.38 });
  }
  // Final pause with smooth fade-out 0.38 -> 0.0
  for (const a of [0.38, 0.28, 0.18, 0.08, 0.0, 0.0]) {
    schedule.push({ scrollY: maxScrollY, alpha: a });
  }

  const trackTop = topH + 10;
  const trackH = bandH - 20;
  const thumbH = 54;

  function* frameStream() {
    for (const step of schedule) {
      const frame = composeFrame(page, WIDTH, HEIGHT, topH, bottomH, step.scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });
      if (step.alpha > 0) {
        const frac = Math.max(0, Math.min(1, step.scrollY / maxScrollY));
        const thumbY = trackTop + Math.round(frac * Math.max(0, trackH - thumbH));
        drawRoundedScrollbar(frame, WIDTH, HEIGHT, 396, thumbY, 3, thumbH, 0, 0, 0, step.alpha);
      }
      yield frame;
    }
  }

  const videoFile = 'scrollbar-erasure.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth: exact scrollbar-free page WITH scrolling orange right-edge accent badges intact!
  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    bottomChrome,
    false,
  );
  const truthPngFile = 'scrollbar-erasure.truth.png';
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
    accentBadgeRows: accentBadgePageRows,
  };
}

/**
 * 11. scrollbar-dark.mp4:
 * OLED dark-mode (margin luma ~10) continuous scroll with bright cards (luma ~245) ending right
 * at strip_x0 = 392 and a translucent light-gray (rgba(255,255,255,0.45)) 3 px opposite-moving
 * vertical scrollbar at x in [396..399).
 */
async function generateScrollbarDarkFixture(outDir) {
  const topH = 104;
  const bottomH = 82;
  const bandH = HEIGHT - topH - bottomH; // 688
  const maxScrollY = 1320;
  const pageHeight = maxScrollY + bandH + 64;

  // Build OLED dark margin (RGB [10, 12, 16]) with bright cards (RGB [244, 246, 250]) extending
  // right up to strip_x0 = 392 (x in [14..392)) so [ref_x0..strip_x0) is bright while [392..402) is OLED dark!
  const rng = makePrng(0xd4a45c01);
  const page = Buffer.alloc(WIDTH * pageHeight * 3);
  fillRect(page, WIDTH, pageHeight, 0, 0, WIDTH, pageHeight, 10, 12, 16);
  const cardH = 80;
  const gap = 14;
  const step = cardH + gap;
  const numCards = Math.ceil(pageHeight / step);
  for (let c = 0; c < numCards; c++) {
    const cy = c * step + 6;
    // Bright card extending strictly to x = 392 (adjacent to strip_x0 = width - 10 = 392!).
    fillRect(page, WIDTH, pageHeight, 14, cy, 378, cardH, 244, 246, 250);
    // Distinct colored avatar + deterministic text stripes inside bright card.
    const ar = 30 + (rng() % 180);
    const ag = 30 + (rng() % 180);
    const ab = 30 + (rng() % 180);
    fillRect(page, WIDTH, pageHeight, 24, cy + 12, 36, 36, ar, ag, ab);
    for (let line = 0; line < 4; line++) {
      const ly = cy + 10 + line * 15;
      let lx = 70;
      while (lx < 376) {
        const segW = 12 + (rng() % 38);
        const spaceW = 5 + (rng() % 14);
        const lum = 25 + (rng() % 85);
        fillRect(page, WIDTH, pageHeight, lx, ly, Math.min(segW, 378 - lx), 6, lum, lum, lum);
        lx += segW + spaceW;
      }
    }
    for (let bx = 24; bx < 372; bx += 18) {
      const val = rng();
      fillRect(
        page,
        WIDTH,
        pageHeight,
        bx,
        cy + 60,
        12,
        9,
        40 + (val & 0x9f),
        40 + ((val >>> 8) & 0x9f),
        40 + ((val >>> 16) & 0x9f),
      );
    }
  }

  const topChrome = renderOpaqueChrome(WIDTH, topH, { darkMode: true, isTop: true });
  const bottomChrome = renderOpaqueChrome(WIDTH, bottomH, { darkMode: true, isTop: false });

  // 70 frames @ 15 fps (~4.67s): smooth continuous scroll with translucent light scrollbar rgba(255,255,255,0.45).
  const schedule = [
    { scrollY: 0, alpha: 0.0 },
    { scrollY: 0, alpha: 0.0 },
  ];
  for (let y = 20; y <= maxScrollY; y += 20) {
    schedule.push({ scrollY: y, alpha: 0.45 });
  }
  schedule.push({ scrollY: maxScrollY, alpha: 0.0 });
  schedule.push({ scrollY: maxScrollY, alpha: 0.0 });

  const trackTop = topH + 10;
  const trackH = bandH - 20;
  const thumbH = 54;

  function* frameStream() {
    for (const stepItem of schedule) {
      const frame = composeFrame(page, WIDTH, HEIGHT, topH, bottomH, stepItem.scrollY, {
        topChrome,
        bottomChrome,
        frostedTop: false,
      });
      if (stepItem.alpha > 0) {
        const frac = Math.max(0, Math.min(1, stepItem.scrollY / maxScrollY));
        const thumbY = trackTop + Math.round(frac * Math.max(0, trackH - thumbH));
        drawRoundedScrollbar(
          frame,
          WIDTH,
          HEIGHT,
          396,
          thumbY,
          3,
          thumbH,
          255,
          255,
          255,
          stepItem.alpha,
        );
      }
      yield frame;
    }
  }

  const videoFile = 'scrollbar-dark.mp4';
  const frameCount = await encodeFramesToVideo(
    frameStream(),
    WIDTH,
    HEIGHT,
    FPS,
    path.join(outDir, videoFile),
    'mp4',
  );

  // Ground truth: exact scrollbar-free OLED dark-mode page!
  const truth = buildGroundTruthRgb(
    page,
    WIDTH,
    topH,
    bandH,
    bottomH,
    maxScrollY,
    topChrome,
    bottomChrome,
    false,
  );
  const truthPngFile = 'scrollbar-dark.truth.png';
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
      // Transition to a completely distinct dark non-periodic section after the +800px flick
      // so the jump is guaranteed to produce a LowConfidenceGap while still matching cleanly afterward.
      renderDistinctSectionBlocks(page, WIDTH, pageHeight, 1220, 0xf11c0001);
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
  manifest['frosted-ios-realistic'] = await generateFrostedIosRealisticFixture(outDir);
  manifest['stop-recording-dark-animated'] = await generateStopRecordingDarkAnimatedFixture(outDir);
  manifest['rubber-band-end'] = await generateRubberBandEndFixture(outDir);
  manifest['vfr-mov-ios'] = await generateVfrMovIosFixture(outDir);
  manifest['rotated-landscape'] = await generateRotatedLandscapeFixture(outDir);
  manifest['trim-recalc-preference-b'] = await generateTrimRecalcPreferenceBFixture(outDir);
  manifest['collapsing-safari'] = await generateCollapsingSafariFixture(outDir);
  manifest['collapsing-large-titles'] = await generateCollapsingLargeTitlesFixture(outDir);
  manifest['collapsing-slide-hide'] = await generateCollapsingSlideHideFixture(outDir);
  manifest['scrollbar-erasure'] = await generateScrollbarErasureFixture(outDir);
  manifest['scrollbar-dark'] = await generateScrollbarDarkFixture(outDir);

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
