import zlib from 'node:zlib';

export const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10] as const;

export interface DecodedPngRgb {
  readonly width: number;
  readonly height: number;
  readonly rgb: Uint8Array;
}

export interface PngComparisonResult {
  readonly actualWidth: number;
  readonly actualHeight: number;
  readonly truthWidth: number;
  readonly truthHeight: number;
  readonly heightDiff: number;
  readonly madRgb: number;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

export function readPngDims(bytes: Uint8Array): { readonly width: number; readonly height: number } {
  if (bytes.length < 24) {
    throw new Error(`PNG too short (${bytes.length} bytes)`);
  }
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIGNATURE[i]) {
      throw new Error('Invalid PNG signature');
    }
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + 16, 8);
  return {
    width: view.getUint32(0, false),
    height: view.getUint32(4, false),
  };
}

export function decodePngRgb(bytes: Uint8Array): DecodedPngRgb {
  const { width, height } = readPngDims(bytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

  let bitDepth = 0;
  let colorType = 0;
  const idatChunks: Uint8Array[] = [];
  let offset = 8;

  while (offset + 12 <= bytes.length) {
    const chunkLen = view.getUint32(offset, false);
    const type = String.fromCharCode(
      bytes[offset + 4]!,
      bytes[offset + 5]!,
      bytes[offset + 6]!,
      bytes[offset + 7]!,
    );
    const dataStart = offset + 8;
    const dataEnd = dataStart + chunkLen;
    if (dataEnd + 4 > bytes.length) {
      throw new Error(`Truncated PNG chunk '${type}'`);
    }

    if (type === 'IHDR') {
      bitDepth = bytes[dataStart + 8]!;
      colorType = bytes[dataStart + 9]!;
    } else if (type === 'IDAT') {
      idatChunks.push(bytes.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }

    offset = dataEnd + 4;
  }

  if (bitDepth !== 8 || (colorType !== 2 && colorType !== 6)) {
    throw new Error(`Unsupported PNG format (bitDepth=${bitDepth}, colorType=${colorType})`);
  }

  const bpp = colorType === 2 ? 3 : 4;
  const compressed = Buffer.concat(idatChunks);
  const raw = zlib.inflateSync(compressed);
  const rowBytes = width * bpp;
  const expectedRawLen = height * (1 + rowBytes);
  if (raw.length !== expectedRawLen) {
    throw new Error(`Unexpected inflated PNG size ${raw.length} (expected ${expectedRawLen})`);
  }

  const recon = new Uint8Array(height * rowBytes);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (1 + rowBytes)]!;
    const srcOff = y * (1 + rowBytes) + 1;
    const dstOff = y * rowBytes;
    const prevOff = (y - 1) * rowBytes;

    for (let x = 0; x < rowBytes; x++) {
      const filt = raw[srcOff + x]!;
      const left = x >= bpp ? recon[dstOff + x - bpp]! : 0;
      const up = y > 0 ? recon[prevOff + x]! : 0;
      const upLeft = y > 0 && x >= bpp ? recon[prevOff + x - bpp]! : 0;

      let val: number;
      switch (filter) {
        case 0:
          val = filt;
          break;
        case 1:
          val = (filt + left) & 0xff;
          break;
        case 2:
          val = (filt + up) & 0xff;
          break;
        case 3:
          val = (filt + ((left + up) >>> 1)) & 0xff;
          break;
        case 4:
          val = (filt + paethPredictor(left, up, upLeft)) & 0xff;
          break;
        default:
          throw new Error(`Unknown PNG filter type ${filter}`);
      }
      recon[dstOff + x] = val;
    }
  }

  if (bpp === 3) {
    return { width, height, rgb: recon };
  }

  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < recon.length; i += 4, j += 3) {
    rgb[j] = recon[i]!;
    rgb[j + 1] = recon[i + 1]!;
    rgb[j + 2] = recon[i + 2]!;
  }
  return { width, height, rgb };
}

export function comparePngRgb(
  actualBytes: Uint8Array,
  truthBytes: Uint8Array,
): PngComparisonResult {
  const actual = decodePngRgb(actualBytes);
  const truth = decodePngRgb(truthBytes);

  if (actual.width !== truth.width) {
    throw new Error(`PNG width mismatch: actual=${actual.width}, truth=${truth.width}`);
  }

  const overlapHeight = Math.min(actual.height, truth.height);
  const sampleCount = overlapHeight * actual.width * 3;
  let sumAbsDiff = 0;
  for (let i = 0; i < sampleCount; i++) {
    sumAbsDiff += Math.abs(actual.rgb[i]! - truth.rgb[i]!);
  }

  return {
    actualWidth: actual.width,
    actualHeight: actual.height,
    truthWidth: truth.width,
    truthHeight: truth.height,
    heightDiff: Math.abs(actual.height - truth.height),
    madRgb: sampleCount > 0 ? sumAbsDiff / sampleCount : 0,
  };
}

export function readJpegDims(bytes: Uint8Array): { readonly width: number; readonly height: number } {
  if (bytes.length <= 64 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    throw new Error('Invalid JPEG SOI header');
  }
  if (bytes[bytes.length - 2] !== 0xff || bytes[bytes.length - 1] !== 0xd9) {
    throw new Error('Invalid JPEG EOI trailer');
  }

  let i = 2;
  while (i + 9 < bytes.length) {
    if (bytes[i] !== 0xff) {
      break;
    }
    while (i < bytes.length && bytes[i] === 0xff) {
      i += 1;
    }
    const marker = bytes[i++]!;
    if (marker === 0xd9 || marker === 0xda) {
      break;
    }
    const segLen = (bytes[i]! << 8) | bytes[i + 1]!;
    if (segLen < 2) {
      break;
    }
    if (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) {
      const height = (bytes[i + 3]! << 8) | bytes[i + 4]!;
      const width = (bytes[i + 5]! << 8) | bytes[i + 6]!;
      return { width, height };
    }
    i += segLen;
  }
  throw new Error('JPEG SOF0/SOF2 marker not found');
}
