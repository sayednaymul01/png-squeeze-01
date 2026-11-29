// Squeeze — a lossless PNG re-encoder that hunts for small bytes.
//
// For every screenshot in the input set it decodes the stored PNG to raw
// RGBA pixels, picks the tightest lossless pixel layout the PNG format
// allows (palette when the image holds few colours, grey when every
// pixel is grey, RGB when nothing is transparent, RGBA otherwise),
// filters each row with the predictor that leaves the least signal, and
// deflates the result with the strongest settings Node's zlib offers,
// trying a small fixed menu of filter/strategy combinations and keeping
// the smallest valid file. Every choice is a pure function of the input
// bytes, so two runs write byte-identical answers.
//
// Node 22, standard library only. Reads /input/<id>/image.png and writes
// /output/<id>/image.png for each instance id found in the input dir.

import { deflateSync, inflateSync, constants } from "node:zlib";
import {
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || "/output";

// ---------------------------------------------------------------- CRC-32
// PNG chunk checksums are CRC-32 (ISO 3309, polynomial 0xEDB88320), the
// table-driven form: one table built once, then a byte at a time.

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

// ------------------------------------------------------------ PNG decode
// The set's screenshots arrive as colour-type-6 PNGs whose rows are
// stored unfiltered, but the decoder below is a general one: it joins
// the IDAT chunks, inflates the one zlib stream and reverses any of the
// five row filters, so it stays correct whatever encoder wrote the file.

const PNG_SIGNATURE = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

// Decodes a PNG buffer to { width, height, rgba } with rgba a Buffer of
// width*height*4 bytes. Only 8-bit colour type 6 input is supported,
// which is the format the set is stated to arrive in.
function decodePng(buf) {
  if (!buf.subarray(0, 8).equals(PNG_SIGNATURE)) {
    throw new Error("input is not a PNG file");
  }
  let width = 0;
  let height = 0;
  let colourType = -1;
  let bitDepth = 0;
  const idatParts = [];
  let offset = 8;
  while (offset < buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.toString("ascii", offset + 4, offset + 8);
    const dataStart = offset + 8;
    if (type === "IHDR") {
      width = buf.readUInt32BE(dataStart);
      height = buf.readUInt32BE(dataStart + 4);
      bitDepth = buf[dataStart + 8];
      colourType = buf[dataStart + 9];
    } else if (type === "IDAT") {
      idatParts.push(buf.subarray(dataStart, dataStart + length));
    } else if (type === "IEND") {
      break;
    }
    offset = dataStart + length + 4;
  }
  if (colourType !== 6 || bitDepth !== 8) {
    throw new Error("expected an 8-bit RGBA input PNG");
  }
  const raw = inflateSync(Buffer.concat(idatParts));
  const bpp = 4;
  const rowBytes = width * bpp;
  const rgba = Buffer.alloc(rowBytes * height);
  let pos = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[pos++];
    const rowStart = y * rowBytes;
    const prevStart = rowStart - rowBytes;
    for (let i = 0; i < rowBytes; i++) {
      const value = raw[pos++];
      const left = i >= bpp ? rgba[rowStart + i - bpp] : 0;
      const up = y > 0 ? rgba[prevStart + i] : 0;
      const upLeft = y > 0 && i >= bpp ? rgba[prevStart + i - bpp] : 0;
      let out;
      switch (filter) {
        case 0:
          out = value;
          break;
        case 1:
          out = value + left;
          break;
        case 2:
          out = value + up;
          break;
        case 3:
          out = value + ((left + up) >> 1);
          break;
        case 4:
          out = value + paeth(left, up, upLeft);
          break;
        default:
          throw new Error("unknown PNG row filter " + filter);
      }
      rgba[rowStart + i] = out & 0xff;
    }
  }
  return { width, height, rgba };
}

// ------------------------------------------------------- Layout analysis
// One pass over the pixels learns everything the layout choice needs:
// how many distinct colours there are (with the first-seen palette kept
// while it could still fit), whether every pixel is grey, and whether
// every pixel is opaque. Fully transparent pixels keep their colour
// here — the checker compares all four channels, so nothing is zeroed.

function analyse(rgba, pixelCount) {
  const palette = [];
  const paletteIndex = new Map();
  let allGrey = true;
  let allOpaque = true;
  let tooManyColours = false;
  for (let p = 0; p < pixelCount; p++) {
    const o = p * 4;
    const r = rgba[o];
    const g = rgba[o + 1];
    const b = rgba[o + 2];
    const a = rgba[o + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) allOpaque = false;
    if (!tooManyColours) {
      const key = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      if (!paletteIndex.has(key)) {
        if (palette.length === 256) {
          tooManyColours = true;
          paletteIndex.clear();
        } else {
          paletteIndex.set(key, palette.length);
          palette.push(key);
        }
      }
    }
  }
  return { palette, paletteIndex, tooManyColours, allGrey, allOpaque };
}

// Packs the RGBA pixels into the tightest lossless layout:
//   palette  colour type 3, one index byte a pixel (few-colour images)
//   grey     colour type 0, one byte a pixel (grey and opaque)
//   grey+A   colour type 4, two bytes a pixel (grey with transparency)
//   RGB      colour type 2, three bytes a pixel (opaque, full colour)
//   RGBA     colour type 6, four bytes a pixel (the general case)
// Returns { colourType, bpp, rows, palette } with rows the unpacked
// per-row pixel bytes (no filter bytes yet) and palette the list of
// 32-bit RGBA colours for colour type 3, else null.
function packPixels(width, height, rgba, info) {
  const pixelCount = width * height;
  const { palette, paletteIndex, tooManyColours, allGrey, allOpaque } =
    info;

  if (!tooManyColours && !(allGrey && allOpaque)) {
    // Palette: one byte a pixel, and the colour table rides along.
    const rows = Buffer.alloc(pixelCount);
    for (let p = 0; p < pixelCount; p++) {
      const o = p * 4;
      const key =
        ((rgba[o] << 24) |
          (rgba[o + 1] << 16) |
          (rgba[o + 2] << 8) |
          rgba[o + 3]) >>>
        0;
      rows[p] = paletteIndex.get(key);
    }
    return { colourType: 3, bpp: 1, rows, palette };
  }

  if (allGrey && allOpaque) {
    const rows = Buffer.alloc(pixelCount);
    for (let p = 0; p < pixelCount; p++) rows[p] = rgba[p * 4];
    return { colourType: 0, bpp: 1, rows, palette: null };
  }

  if (allGrey) {
    const rows = Buffer.alloc(pixelCount * 2);
    for (let p = 0; p < pixelCount; p++) {
      rows[p * 2] = rgba[p * 4];
      rows[p * 2 + 1] = rgba[p * 4 + 3];
    }
    return { colourType: 4, bpp: 2, rows, palette: null };
  }

  if (allOpaque) {
    const rows = Buffer.alloc(pixelCount * 3);
    for (let p = 0; p < pixelCount; p++) {
      rows[p * 3] = rgba[p * 4];
      rows[p * 3 + 1] = rgba[p * 4 + 1];
      rows[p * 3 + 2] = rgba[p * 4 + 2];
    }
    return { colourType: 2, bpp: 3, rows, palette: null };
  }

  return { colourType: 6, bpp: 4, rows: rgba, palette: null };
}

// ------------------------------------------------------------- Filtering
// A filtered row is the raw row minus a per-byte predictor; the five PNG
// filters differ only in the predictor. The adaptive mode scores every
// filter on every row by the sum of the absolute values of the filtered
// bytes read as signed (the MSAD heuristic: what is left after a good
// prediction is small numbers, which deflate loves) and keeps the best
// row by row. Fixed modes pin one filter for the whole image; they are
// cheap extra candidates because a single filter sometimes deflates
// better than the locally-greedy mix.

function filterRowInto(src, prev, bpp, filter, out) {
  const n = src.length;
  for (let i = 0; i < n; i++) {
    const x = src[i];
    const left = i >= bpp ? src[i - bpp] : 0;
    const up = prev ? prev[i] : 0;
    const upLeft = prev && i >= bpp ? prev[i - bpp] : 0;
    let predicted;
    switch (filter) {
      case 0:
        predicted = 0;
        break;
      case 1:
        predicted = left;
        break;
      case 2:
        predicted = up;
        break;
      case 3:
        predicted = (left + up) >> 1;
        break;
      default:
        predicted = paeth(left, up, upLeft);
        break;
    }
    out[i] = (x - predicted) & 0xff;
  }
}

function msadScore(buf) {
  let score = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    score += v < 128 ? v : 256 - v;
  }
  return score;
}

// A second row score: the row's byte entropy. A filtered row whose
// bytes concentrate on a few values carries less information, and
// deflate's Huffman stage prices it by exactly that concentration, so
// for some images this picks better rows than the magnitude score.
// Returned as a concentration sum (higher is tighter): for a row of n
// bytes with value counts c, entropy = log2(n) - sum(c*log2(c))/n, so
// maximising sum(c*log2(c)) minimises the entropy.
const CLOG = (() => {
  const table = new Float64Array(8192);
  for (let c = 2; c < table.length; c++) table[c] = c * Math.log2(c);
  return table;
})();

function concentrationScore(buf) {
  const counts = new Uint32Array(256);
  for (let i = 0; i < buf.length; i++) counts[buf[i]]++;
  let score = 0;
  for (let v = 0; v < 256; v++) {
    if (counts[v] > 1) score += CLOG[counts[v]];
  }
  return score;
}

const FIXED_FILTERS = { none: 0, sub: 1, up: 2, avg: 3, paeth: 4 };

// Builds the filtered stream (a filter byte before each row) for the
// packed rows. mode is "adaptive" or one of the fixed filter names.
function buildFilteredStream(rows, width, height, bpp, mode) {
  const rowBytes = width * bpp;
  const stream = Buffer.alloc(height * (rowBytes + 1));
  const scratch = Buffer.alloc(rowBytes);
  const best = Buffer.alloc(rowBytes);
  for (let y = 0; y < height; y++) {
    const src = rows.subarray(y * rowBytes, (y + 1) * rowBytes);
    const prev = y > 0 ? rows.subarray((y - 1) * rowBytes, y * rowBytes) : null;
    const outPos = y * (rowBytes + 1);
    if (mode === "adaptive" || mode === "entropy") {
      let bestFilter = 0;
      let bestScore = mode === "adaptive" ? Infinity : -Infinity;
      for (let f = 0; f < 5; f++) {
        filterRowInto(src, prev, bpp, f, scratch);
        const score =
          mode === "adaptive" ? msadScore(scratch) : concentrationScore(scratch);
        const better =
          mode === "adaptive" ? score < bestScore : score > bestScore;
        if (better) {
          bestScore = score;
          bestFilter = f;
          scratch.copy(best);
        }
      }
      stream[outPos] = bestFilter;
      best.copy(stream, outPos + 1);
    } else {
      const filter = FIXED_FILTERS[mode];
      stream[outPos] = filter;
      filterRowInto(src, prev, bpp, filter, stream.subarray(outPos + 1, outPos + 1 + rowBytes));
    }
  }
  return stream;
}

// ------------------------------------------------------------ PNG encode

function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, "ascii");
  data.copy(out, 8);
  const crc = crc32(out.subarray(4, 8 + data.length));
  out.writeUInt32BE(crc, 8 + data.length);
  return out;
}

// Encodes one packed image as a complete PNG file, trying a fixed menu
// of (filtering, deflate strategy) combinations and keeping the
// smallest. The menu is fixed — sized by the data, never by the clock —
// so the output is a pure function of the pixels.
function encodePng(width, height, packed) {
  const { colourType, bpp, rows, palette } = packed;

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = colourType;
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter method
  ihdr[12] = 0; // no interlace

  const parts = [PNG_SIGNATURE, chunk("IHDR", ihdr)];
  if (colourType === 3) {
    const plte = Buffer.alloc(palette.length * 3);
    palette.forEach((key, i) => {
      plte[i * 3] = (key >>> 24) & 0xff;
      plte[i * 3 + 1] = (key >>> 16) & 0xff;
      plte[i * 3 + 2] = (key >>> 8) & 0xff;
    });
    parts.push(chunk("PLTE", plte));
    // tRNS carries the palette's alpha values, trimmed after the last
    // entry that is not fully opaque; omitted when all are opaque.
    let lastAlpha = -1;
    palette.forEach((key, i) => {
      if ((key & 0xff) !== 255) lastAlpha = i;
    });
    if (lastAlpha >= 0) {
      const trns = Buffer.alloc(lastAlpha + 1);
      palette.forEach((key, i) => {
        if (i <= lastAlpha) trns[i] = key & 0xff;
      });
      parts.push(chunk("tRNS", trns));
    }
  }

  const headerBytes = parts.reduce((sum, part) => sum + part.length, 0);
  // The attempt menu: every fixed filter and the adaptive mix, each at
  // the strongest deflate settings, plus the filtered-data strategy on
  // the two strongest streams. One-byte layouts, whose rows are long
  // runs of a few values, also try run-length and Huffman-only coding.
  // The menu is the same for every image, so the output stays a pure
  // function of the pixels.
  const attempts = [
    { mode: "adaptive", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "adaptive", strategy: constants.Z_FILTERED },
    { mode: "entropy", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "entropy", strategy: constants.Z_FILTERED },
    { mode: "paeth", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "paeth", strategy: constants.Z_FILTERED },
    { mode: "sub", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "up", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "avg", strategy: constants.Z_DEFAULT_STRATEGY },
    // Unfiltered rows are a real candidate, not a formality: where a
    // screenshot repeats exact byte patterns (drawn windows, glyphs,
    // flat transparent fields), prediction scrambles the repeats that
    // deflate's matcher feeds on, and the raw stream can win outright.
    { mode: "none", strategy: constants.Z_DEFAULT_STRATEGY },
    { mode: "none", strategy: constants.Z_FILTERED },
  ];
  if (bpp === 1) {
    attempts.push(
      { mode: "adaptive", strategy: constants.Z_RLE },
      { mode: "adaptive", strategy: constants.Z_HUFFMAN_ONLY },
    );
  }
  const streamCache = new Map();
  const streamFor = (mode) => {
    if (!streamCache.has(mode)) {
      streamCache.set(mode, buildFilteredStream(rows, width, height, bpp, mode));
    }
    return streamCache.get(mode);
  };
  let bestIdat = null;
  for (const attempt of attempts) {
    const deflated = deflateSync(streamFor(attempt.mode), {
      level: 9,
      memLevel: 9,
      strategy: attempt.strategy,
    });
    if (bestIdat === null || deflated.length < bestIdat.length) {
      bestIdat = deflated;
    }
  }

  const total = headerBytes + 12 + bestIdat.length + 12;
  const png = Buffer.alloc(total);
  let pos = 0;
  for (const part of parts) {
    part.copy(png, pos);
    pos += part.length;
  }
  chunk("IDAT", bestIdat).copy(png, pos);
  pos += 12 + bestIdat.length;
  chunk("IEND", Buffer.alloc(0)).copy(png, pos);
  return png;
}

// Reorders a palette-packed image so the most frequent colours take
// the lowest indices (ties keep first-seen order): frequent indices
// then cost fewer bits in the deflate stream's Huffman coding, and the
// filtered rows see smaller jumps. A pure relabelling — same pixels.
function paletteByFrequency(packed) {
  const counts = new Array(packed.palette.length).fill(0);
  for (let i = 0; i < packed.rows.length; i++) counts[packed.rows[i]]++;
  const order = packed.palette.map((_, i) => i);
  order.sort((a, b) => counts[b] - counts[a] || a - b);
  const remap = new Array(packed.palette.length);
  const palette = order.map((oldIndex, newIndex) => {
    remap[oldIndex] = newIndex;
    return packed.palette[oldIndex];
  });
  const rows = Buffer.alloc(packed.rows.length);
  for (let i = 0; i < packed.rows.length; i++) rows[i] = remap[packed.rows[i]];
  return { colourType: 3, bpp: 1, rows, palette };
}

// ----------------------------------------------------------------- Driver

function main() {
  const entries = readdirSync(INPUT_DIR, { withFileTypes: true });
  const ids = entries
    .filter((entry) => entry.isDirectory())
    .map((entry) => entry.name)
    .sort();
  for (const id of ids) {
    const input = readFileSync(join(INPUT_DIR, id, "image.png"));
    const { width, height, rgba } = decodePng(input);
    const info = analyse(rgba, width * height);
    const packed = packPixels(width, height, rgba, info);
    let png = encodePng(width, height, packed);
    if (packed.colourType === 3) {
      // A palette image is encoded twice, once per palette order, and
      // the smaller file wins.
      const variant = encodePng(width, height, paletteByFrequency(packed));
      if (variant.length < png.length) png = variant;
    }
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "image.png"), png);
  }
}

main();
