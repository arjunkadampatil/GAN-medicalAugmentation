import { SIZE, gaussian, toGray } from './images.js';

export const Z_DIM = 100;
export const MODELS = [
  { id: 'real', label: 'Model A', detail: 'real images only' },
  { id: 'gan_final_100', label: 'Model B', detail: 'real + 100% GAN images' },
];

let ortPromise;
function ort() {
  ortPromise ??= import('onnxruntime-web/wasm').then((mod) => {
    mod.env.wasm.numThreads = 1; // no cross-origin isolation needed
    return mod;
  });
  return ortPromise;
}

const sessions = new Map();
export function session(file) {
  if (!sessions.has(file)) {
    const promise = ort().then((o) => o.InferenceSession.create(`/models/${file}`, { executionProviders: ['wasm'] }));
    promise.catch(() => sessions.delete(file));
    sessions.set(file, promise);
  }
  return sessions.get(file);
}

// n images of one class from a generator; returns n grayscale 28x28 arrays
export async function generate(dataset, quality, classIndex, n, seed) {
  const o = await ort();
  const s = await session(`${dataset}_G_${quality}.onnx`);
  const z = new o.Tensor('float32', gaussian(seed, n * Z_DIM), [n, Z_DIM]);
  const y = new o.Tensor('int64', BigInt64Array.from({ length: n }, () => BigInt(classIndex)), [n]);
  const { image } = await s.run({ z, y });
  const px = SIZE * SIZE;
  return Array.from({ length: n }, (_, i) => toGray(image.data.subarray(i * px, (i + 1) * px)));
}

// one 28x28 input in [-1, 1] through both classifiers -> [[p0, p1], [p0, p1]]
export async function classify(dataset, input) {
  const o = await ort();
  return Promise.all(MODELS.map(async (m) => {
    const s = await session(`${dataset}_clf_${m.id}.onnx`);
    const { probs } = await s.run({ x: new o.Tensor('float32', input, [1, 1, SIZE, SIZE]) });
    return Array.from(probs.data);
  }));
}
