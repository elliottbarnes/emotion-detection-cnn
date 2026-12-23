// Fixed inference graph from src/model.py. No serialized code or runtime dependencies.
const WEIGHT_COUNT = 156898;
const WIDTH = 48;

// Keras performs valid cross-correlation, ReLU, then 2 × 2 max pooling.
// Skip the right/bottom edge when an odd number of positions cannot fill a pool.
function convPool(input, width, { kernel, bias, inputs, outputs }) {
  const size = Math.floor((width - 2) / 2);
  const values = new Float32Array(size * size * outputs);
  const sums = new Float64Array(outputs);
  for (let y = 0; y < size * 2; y++) {
    for (let x = 0; x < size * 2; x++) {
      sums.set(bias);
      let weight = 0;
      for (let dy = 0; dy < 3; dy++) {
        const start = ((y + dy) * width + x) * inputs;
        const end = start + 3 * inputs;
        for (let i = start; i < end; i++) {
          const v = input[i];
          for (let c = 0; c < outputs; c++) sums[c] += v * kernel[weight++];
        }
      }
      const base = ((y >> 1) * size + (x >> 1)) * outputs;
      // The zero-initialized maximum also applies ReLU.
      for (let c = 0; c < outputs; c++) {
        if (sums[c] > values[base + c]) values[base + c] = sums[c];
      }
    }
  }
  return { size, channels: outputs, values };
}

function normalize(map, { mean, scale, beta }) {
  const result = new Float32Array(map.values.length);
  for (let i = 0; i < result.length; i++) {
    const c = i % map.channels;
    result[i] = (map.values[i] - mean[c]) * scale[c] + beta[c];
  }
  return result;
}

function dense(input, { kernel, bias, outputs }, relu) {
  const result = new Float32Array(outputs);
  for (let c = 0; c < outputs; c++) {
    let sum = bias[c];
    for (let i = 0; i < input.length; i++) sum += input[i] * kernel[i * outputs + c];
    result[c] = relu ? Math.max(0, sum) : sum;
  }
  return result;
}

/**
 * Parse the 24 tensors emitted by scripts/export-weights.py.
 * Returns a synchronous function accepting 48 × 48 grayscale pixels in [0, 255].
 * Scores are ordered by the training code's remapped labels [Happy, Neutral].
 * Maps are post-pool, before batch normalization. Index with (y * size + x) * channels + c.
 */
export function createModel(bytes) {
  if (!(bytes instanceof ArrayBuffer) || bytes.byteLength !== WEIGHT_COUNT * 4) {
    throw new TypeError('Expected the exported 627592-byte weights file.');
  }
  const view = new DataView(bytes);
  const weights = new Float32Array(WEIGHT_COUNT);
  for (let i = 0; i < WEIGHT_COUNT; i++) {
    const value = view.getFloat32(i * 4, true);
    if (!Number.isFinite(value)) throw new RangeError('Invalid model weights.');
    weights[i] = value;
  }

  let offset = 0;
  function take(count) {
    const tensor = weights.subarray(offset, offset + count);
    offset += count;
    return tensor;
  }
  function layer(inputs, outputs, area = 1) {
    return { inputs, outputs, kernel: take(area * inputs * outputs), bias: take(outputs) };
  }
  function batchNorm(channels) {
    const gamma = take(channels), beta = take(channels), mean = take(channels), variance = take(channels);
    const scale = new Float64Array(channels);
    for (let c = 0; c < channels; c++) {
      if (variance[c] < 0) throw new RangeError('Invalid batch normalization variance.');
      scale[c] = gamma[c] / Math.sqrt(variance[c] + 0.001);
    }
    return { mean, scale, beta };
  }

  const blocks = [
    { conv: layer(1, 32, 9), norm: batchNorm(32) },
    { conv: layer(32, 64, 9) },
    { conv: layer(64, 64, 9), norm: batchNorm(64) },
    { conv: layer(64, 128, 9) },
  ];
  const head = [layer(128, 128), layer(128, 64), layer(64, 32), layer(32, 2)];
  if (offset !== WEIGHT_COUNT) throw new Error('Unexpected tensor layout.');

  return function predict(pixels) {
    if (!(pixels instanceof Float32Array) || pixels.length !== WIDTH * WIDTH) {
      throw new TypeError('Expected a Float32Array with 2304 grayscale pixels.');
    }
    let activations = new Float32Array(pixels.length);
    for (let i = 0; i < pixels.length; i++) {
      const value = pixels[i];
      if (!Number.isFinite(value) || value < 0 || value > 255) {
        throw new RangeError('Pixels must be finite values in the range 0 to 255.');
      }
      activations[i] = value / 255;
    }

    // In inference mode Dropout is an identity. NHWC is already in Flatten order.
    let width = WIDTH;
    const maps = [];
    for (const { conv, norm } of blocks) {
      const map = convPool(activations, width, conv);
      maps.push(map);
      width = map.size;
      activations = norm ? normalize(map, norm) : map.values;
    }
    for (let i = 0; i < head.length; i++) {
      activations = dense(activations, head[i], i < head.length - 1);
    }

    const [a, b] = activations;
    const peak = Math.max(a, b);
    const left = Math.exp(a - peak), right = Math.exp(b - peak);
    const total = left + right;
    if (!Number.isFinite(total)) throw new RangeError('Invalid model output.');
    return { scores: [left / total, right / total], maps };
  };
}
