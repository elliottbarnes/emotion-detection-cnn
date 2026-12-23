import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { createModel } from '../demo/inference.js';

const bytes = Uint8Array.from(readFileSync(new URL('../demo/weights.bin', import.meta.url)));
const predict = createModel(bytes.buffer);

function image(value) {
  return Float32Array.from({ length: 48 * 48 }, (_, i) => value(Math.floor(i / 48), i % 48));
}

function near(actual, expected, tolerance = 1e-6) {
  assert.ok(Math.abs(actual - expected) < tolerance, `expected ${actual} ≈ ${expected}`);
}

test('distribution contains only the pinned inference tensors', () => {
  assert.equal(bytes.length, 156898 * 4);
  assert.equal(createHash('sha256').update(bytes).digest('hex'),
    '399b94323cd75afe6b50ce4424203d7144222328bb01b4e5052baf1b3f752323');
});

// Goldens computed directly from the HDF5 tensors with NumPy float64.
// test_ml/inference_test.py compares every pooled activation to Keras.
const textured = (y, x) => (y * 17 + x * 31 + y * x) % 256;
const cases = [
  ['black', () => 0, 0.3897964436],
  ['white', () => 255, 0.6121481221],
  ['asymmetric texture', textured, 0.3119086999],
  ['coarse checks', (y, x) => ((Math.floor(y / 4) + Math.floor(x / 7)) % 2) * 255, 0.4362250693],
];
for (const [name, value, first] of cases) {
  test('softmax matches the independent reference for ' + name, () => {
    const pixels = image(value);
    const original = pixels.slice();
    const { scores } = predict(pixels);
    assert.deepEqual(original, pixels);
    assert.equal(scores.length, 2);
    near(scores[0], first);
    near(scores[1], 1 - first);
    near(scores[0] + scores[1], 1, 1e-12);
  });
}

test('NHWC maps show all four pooling outputs before normalization', () => {
  const { maps } = predict(image(textured));
  const fixtures = [
    // width, channels, index of a maximum, value at that index, mean
    [23, 32, 819, 0.45279838, 0.05083418],
    [10, 64, 4, 7.35655027, 0.34691718],
    [4, 64, 202, 9.86200391, 0.55642746],
    [1, 128, 1, 7.06367042, 0.88680690],
  ];
  assert.equal(maps.length, fixtures.length);
  for (const [i, [size, channels, index, maximum, mean]] of fixtures.entries()) {
    const map = maps[i];
    assert.equal(map.size, size);
    assert.equal(map.channels, channels);
    assert.ok(map.values instanceof Float32Array);
    assert.equal(map.values.length, size * size * channels);
    assert.ok(map.values.every(x => Number.isFinite(x) && x >= 0));
    near(map.values[index], maximum, 1e-5);
    near(map.values.reduce((a, b) => a + b, 0) / map.values.length, mean);
  }
});

test('one prediction cannot alter weights or another result', () => {
  const source = bytes.slice();
  const model = createModel(source.buffer);
  source.fill(0);
  const old = model(image(textured));
  old.maps[0].values.fill(0);
  const next = model(image(textured));
  near(next.scores[0], 0.3119086999);
  near(next.maps[0].values[819], 0.45279838);
  assert.ok(old.maps[0].values.every(x => x === 0));
});

test('reject malformed tensors and invalid pixels rather than scoring', () => {
  assert.throws(() => createModel(bytes.buffer.slice(0, -4)), TypeError);
  const damaged = bytes.slice();
  new DataView(damaged.buffer).setFloat32(0, NaN, true);
  assert.throws(() => createModel(damaged.buffer), RangeError);
  assert.throws(() => predict(new Float32Array(2303)), TypeError);
  assert.throws(() => predict(new Uint8Array(2304)), TypeError);
  for (const value of [Number.NaN, Infinity, -1, 256]) {
    const bad = new Float32Array(2304);
    bad[2303] = value;
    assert.throws(() => predict(bad), RangeError);
  }
});
