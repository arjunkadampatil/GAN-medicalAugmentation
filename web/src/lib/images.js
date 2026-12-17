export const SIZE = 28;
export const SPRITE_COLS = 16;

// Seeded PRNG (mulberry32) + Box-Muller: the same seed always gives the same latent vectors.
export function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gaussian(seed, count) {
  const next = rng(seed);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - next()));
    const theta = 2 * Math.PI * next();
    out[i] = r * Math.cos(theta);
    if (i + 1 < count) out[i + 1] = r * Math.sin(theta);
  }
  return out;
}

// [-1, 1] model values -> 0..255 grayscale
export function toGray(values) {
  const out = new Uint8ClampedArray(values.length);
  for (let i = 0; i < values.length; i++) out[i] = Math.round((values[i] + 1) * 127.5);
  return out;
}

// 0..255 grayscale -> [-1, 1] model input
export function toModelInput(gray) {
  const out = new Float32Array(gray.length);
  for (let i = 0; i < gray.length; i++) out[i] = gray[i] / 127.5 - 1;
  return out;
}

// RGBA pixels -> grayscale (mean of R, G, B, like the Python demo)
export function rgbaToGray(rgba) {
  const out = new Float32Array(rgba.length / 4);
  for (let i = 0; i < out.length; i++) out[i] = (rgba[4 * i] + rgba[4 * i + 1] + rgba[4 * i + 2]) / 3;
  return out;
}

// Area (box) resampling of a w x h grayscale image to 28x28, same as torch interpolate(mode="area")
export function resizeArea(gray, w, h, size = SIZE) {
  const out = new Float32Array(size * size);
  for (let oy = 0; oy < size; oy++) {
    const y0 = (oy * h) / size, y1 = ((oy + 1) * h) / size;
    for (let ox = 0; ox < size; ox++) {
      const x0 = (ox * w) / size, x1 = ((ox + 1) * w) / size;
      let sum = 0, area = 0;
      for (let y = Math.floor(y0); y < Math.ceil(y1); y++) {
        const wy = Math.min(y + 1, y1) - Math.max(y, y0);
        for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
          const wx = Math.min(x + 1, x1) - Math.max(x, x0);
          sum += gray[y * w + x] * wx * wy;
          area += wx * wy;
        }
      }
      out[oy * size + ox] = sum / area;
    }
  }
  return out;
}

// Tile i of a sprite sheet (row-major, 16 tiles per row) out of the sheet's grayscale pixels
export function spriteTile(sheet, sheetWidth, index) {
  const row = Math.floor(index / SPRITE_COLS), col = index % SPRITE_COLS;
  const out = new Uint8ClampedArray(SIZE * SIZE);
  for (let y = 0; y < SIZE; y++) {
    const start = (row * SIZE + y) * sheetWidth + col * SIZE;
    out.set(sheet.subarray(start, start + SIZE), y * SIZE);
  }
  return out;
}

// Grayscale 28x28 -> PNG data URL (browser only)
export function grayToDataUrl(gray) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = SIZE;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(SIZE, SIZE);
  for (let i = 0; i < gray.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = gray[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas.toDataURL('image/png');
}

// Image URL -> grayscale pixels of the whole image (browser only)
export async function loadGray(url) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const { data } = ctx.getImageData(0, 0, canvas.width, canvas.height);
  return { gray: rgbaToGray(data), width: canvas.width, height: canvas.height };
}

const sprites = new Map();
export async function sprite(dataset, split) {
  const key = `${dataset}_${split}`;
  if (!sprites.has(key)) {
    sprites.set(key, loadGray(`/samples/${key}.png`).then(({ gray, width }) => ({ gray: Uint8ClampedArray.from(gray), width })));
  }
  return sprites.get(key);
}
