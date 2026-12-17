import { describe, expect, it } from 'vitest';
import { SIZE, SPRITE_COLS, gaussian, resizeArea, rgbaToGray, rng, spriteTile, toGray, toModelInput } from './images.js';
import { answer, newGame, percent, startRound } from './game.js';
import { DATASETS, demo, keyResults } from './results.js';

describe('latent noise', () => {
  it('is deterministic per seed and different across seeds', () => {
    expect(gaussian(7, 300)).toEqual(gaussian(7, 300));
    expect(gaussian(7, 300)).not.toEqual(gaussian(8, 300));
    expect(rng(1)()).toBeGreaterThanOrEqual(0);
  });

  it('is roughly standard normal', () => {
    const z = gaussian(42, 100_000);
    const mean = z.reduce((a, b) => a + b, 0) / z.length;
    const variance = z.reduce((a, b) => a + (b - mean) ** 2, 0) / z.length;
    expect(Math.abs(mean)).toBeLessThan(0.02);
    expect(Math.abs(variance - 1)).toBeLessThan(0.02);
    expect(z.every(Number.isFinite)).toBe(true);
  });

  it('handles odd lengths', () => {
    expect(gaussian(3, 101)).toHaveLength(101);
  });
});

describe('pixel conversions', () => {
  it('maps model range [-1, 1] to 0..255 and back', () => {
    expect(Array.from(toGray(new Float32Array([-1, 0, 1, 2])))).toEqual([0, 128, 255, 255]);
    const back = toModelInput(new Uint8ClampedArray([0, 255]));
    expect(back[0]).toBeCloseTo(-1);
    expect(back[1]).toBeCloseTo(1);
  });

  it('averages RGB channels and ignores alpha', () => {
    expect(Array.from(rgbaToGray(new Uint8ClampedArray([30, 60, 90, 0, 255, 255, 255, 255])))).toEqual([60, 255]);
  });
});

describe('resizeArea', () => {
  it('keeps a 28x28 image unchanged', () => {
    const img = Float32Array.from({ length: SIZE * SIZE }, (_, i) => i % 256);
    expect(resizeArea(img, SIZE, SIZE)).toEqual(img);
  });

  it('box-averages an integer downscale (an x6 example image maps back exactly)', () => {
    const small = Float32Array.from({ length: SIZE * SIZE }, (_, i) => (i * 7) % 256);
    const big = new Float32Array(168 * 168);
    for (let y = 0; y < 168; y++) for (let x = 0; x < 168; x++) big[y * 168 + x] = small[Math.floor(y / 6) * SIZE + Math.floor(x / 6)];
    const out = resizeArea(big, 168, 168);
    out.forEach((v, i) => expect(v).toBeCloseTo(small[i], 4));
  });

  it('handles non-square, non-integer ratios', () => {
    const out = resizeArea(new Float32Array(50 * 31).fill(200), 50, 31);
    expect(out).toHaveLength(SIZE * SIZE);
    out.forEach((v) => expect(v).toBeCloseTo(200, 4));
  });
});

describe('spriteTile', () => {
  it('cuts the right 28x28 tile out of a row-major sheet', () => {
    const width = SPRITE_COLS * SIZE;
    const sheet = new Uint8ClampedArray(width * 2 * SIZE);
    const index = SPRITE_COLS + 3; // second row, fourth column
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) sheet[(SIZE + y) * width + 3 * SIZE + x] = 9;
    expect(spriteTile(sheet, width, index).every((v) => v === 9)).toBe(true);
    expect(spriteTile(sheet, width, 0).every((v) => v === 0)).toBe(true);
  });
});

describe('Spot the Fake scoring', () => {
  it('scores answers once per round', () => {
    let game = newGame();
    expect(answer(game, true).correct).toBeNull();
    game = startRound(game, true);
    let result = answer(game, true);
    expect(result.correct).toBe(true);
    expect(answer(result.game, true).correct).toBeNull();
    game = startRound(result.game, false);
    result = answer(game, true);
    expect(result.correct).toBe(false);
    expect(result.game).toMatchObject({ score: 1, rounds: 2 });
    expect(percent(result.game)).toBe(50);
    expect(percent(newGame())).toBe(0);
  });
});

describe('bundled results', () => {
  it('match the committed metrics', () => {
    expect(DATASETS).toEqual(['breastmnist', 'pneumoniamnist']);
    const breast = keyResults('breastmnist');
    expect(breast.realF1).toBeCloseTo(0.812, 3);
    expect(breast.bestGanF1).toMatchObject({ setting: 'gan_final_balance' });
    expect(breast.bestGanAuc.setting).toBe('gan_final_200');
    expect(breast.fidFinal).toBeCloseTo(86.4, 1);
    expect(keyResults('pneumoniamnist').bestGanAuc.setting).toBe('gan_final_200');
  });

  it('keep sprite labels in step with the sprite sheets', () => {
    for (const d of DATASETS) {
      const info = demo.datasets[d];
      expect(info.train_labels.length).toBe(192);
      expect(info.test_labels.length).toBe(24);
      expect(new Set(info.test_labels)).toEqual(new Set([0, 1]));
      expect(info.figures.length).toBe(6);
    }
  });
});
