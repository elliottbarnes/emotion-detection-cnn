// FaceExpressionNet 0.22.2 parameters, MIT. See credits.txt.
// Caller verifies the published digests before passing the two ArrayBuffers.
const order = [3, 5, 4, 1, 0, 2, 6] // angry, disgust, fearful, happy, neutral, sad, surprised
const pixels = 3 * 112 * 112

function unpack(buffer, params) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength !== 330060) throw Error('Bad model size')
  const data = new DataView(buffer)
  if (data.getUint32(0) !== 0x46584e31) throw Error('Bad model version')
  let p = 592, k = 0
  for (let offset = 4; offset < 592; offset += 12) {
    const n = data.getUint32(offset, true)
    const zero = data.getUint32(offset + 4, true)
    const scale = data.getFloat32(offset + 8, true)
    if (!n || k + n > params.length || zero > 255 || !(scale >= 0 && scale < 1)) throw Error('Bad scale table')
    if (scale) {
      for (let j = 0; j < n; j++) params[k++] = (data.getUint8(p++) - zero) * scale
    } else {
      for (let j = 0; j < n; j++, p += 4) params[k++] = data.getFloat32(p, true)
    }
  }
  if (k !== params.length || p !== buffer.byteLength) throw Error('Bad model layout')
}

export async function createTiny(wasmBytes, weights) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {})
  const cpu = instance.exports
  const buffer = cpu.memory.buffer
  unpack(weights, new Float32Array(buffer, cpu.weights(), 323687))
  // All transient tensors and stack spill space follow the fixed parameters.
  const scratch = new Float32Array(buffer, cpu.scratch())
  return function predict(rgb) {
    if (!(rgb instanceof Float32Array) || rgb.length !== pixels) throw TypeError('Expected [3,112,112] RGB')
    try {
      for (let i = 0; i < pixels; i++) {
        const value = rgb[i]
        if (!(value >= 0 && value <= 255)) throw RangeError('RGB outside 0..255')
        scratch[i] = value
      }
      cpu.run()
      let peak = -Infinity
      for (let i = 0; i < 7; i++) peak = Math.max(peak, scratch[i])
      const scores = new Float32Array(7)
      let total = 0
      for (let i = 0; i < 7; i++) total += scores[i] = Math.exp(scratch[order[i]] - peak)
      if (!(total > 0)) throw Error('Invalid model output')
      for (let i = 0; i < 7; i++) scores[i] /= total
      return scores
    } finally {
      scratch.fill(0)
    }
  }
}

// Reproduce the two separable, rounded bilinear passes used at calibration.
// At reductions, the triangle widens to low-pass before sampling.
function taps(length) {
  const scale = length / 112, support = Math.max(1, scale)
  const rows = []
  for (let i = 0; i < 112; i++) {
    const center = (i + .5) * scale
    const first = Math.max(0, Math.floor(center - support + .5))
    const end = Math.min(length, Math.floor(center + support + .5))
    const weights = []
    let sum = 0
    for (let j = first; j < end; j++) {
      const value = Math.max(0, 1 - Math.abs(j + .5 - center) / support)
      weights.push(value)
      sum += value
    }
    rows.push({first, weights: weights.map(v => Math.round(v / sum * 4194304))})
  }
  return rows
}

function edge(value) {
  const n = Math.fround(value * 256)
  const integral = Math.floor(n)
  const pixel = n - integral === .5 && integral % 2 === 0 ? integral : Math.round(n)
  return Math.max(0, Math.min(256, pixel))
}

export function cropRGB(rgba, box) {
  const [x,y,w,h] = box.map(Math.fround)
  const left = edge(x), top = edge(y)
  const width = edge(x+w) - left, height = edge(y+h) - top
  if (!(width > 0 && height > 0 && rgba.length === 256*256*4)) throw Error('Invalid crop')
  const horizontal = taps(width), vertical = taps(height)
  const line = new Uint8Array(height * 112 * 3)
  const rgb = new Float32Array(pixels)
  try {
    for (let row = 0; row < height; row++) {
      for (let col = 0; col < 112; col++) {
        const { first, weights } = horizontal[col]
        const start = ((top + row) * 256 + left + first) * 4
        for (let ch = 0; ch < 3; ch++) {
          let total = 2097152
          for (let i = 0; i < weights.length; i++) total += rgba[start + i*4 + ch] * weights[i]
          line[(row*112 + col)*3 + ch] = total >> 22
        }
      }
    }
    for (let row = 0; row < 112; row++) {
      const { first, weights } = vertical[row]
      for (let col = 0; col < 112; col++) {
        for (let ch = 0; ch < 3; ch++) {
          let total = 2097152
          for (let i = 0; i < weights.length; i++) total += line[((first+i)*112 + col)*3 + ch] * weights[i]
          rgb[(ch*112 + row)*112 + col] = total >> 22
        }
      }
    }
    return rgb
  } finally {
    line.fill(0)
  }
}

// Fitted on separate validation actors. See scripts/ensemble for the protocol.
const correction = [
  [0.1379930903, -0.0393473112, -0.0389493525, -0.0493415105, 0.0489667769, -0.059321693],
  [-0.0095482668, 0.1311534084, -0.0353137857, -0.1568234571, 0.0637549936, 0.0067771075],
  [0.0467421155, -0.0433353712, 0.0639551846, -0.0949010072, 0.068044374, -0.0405052958],
  [-0.1156941366, 0.0321397601, -0.0679416434, 0.160810214, 0.0290921593, -0.0384063535],
  [-0.0553432653, -0.0447807817, -0.0226436338, -0.1291164067, 0.2155970488, 0.0362870387],
  [0.0283855321, -0.0176126777, -0.0391331585, -0.1528669761, 0.1494852999, 0.0317419804],
  [0.574732556, -0.0697666002, 0.3619071511, -0.0665309944, -0.6977057389, -0.1026363737],
  [-0.0521772895, -0.0145559456, 0.044445437, -0.0087716129, 0.0205016335, 0.0105577775],
  [0.0525613559, -0.1522064001, -0.0070947001, -0.0248785389, 0.0525823002, 0.079035983],
  [0.0095186325, -0.0273699808, 0.0051333201, 0.0333251458, 0.0069032668, -0.0275103844],
  [0.3702428103, 0.098348699, -0.1277365548, -0.495085757, 0.2040435674, -0.0498127649],
  [0.0922562376, -0.0185850658, 0.2770211318, 0.0706404295, -0.6342991014, 0.2129663683],
  [0.1006465551, 0.0380320129, 0.0515866093, -0.0505530374, 0.1809771157, -0.3206892556],
  [0.0342193279, 0.0247870958, -0.0214744796, -0.0134467309, 0.0465260845, -0.0706112977],
  [0.6072676204, -0.0515495792, 0.221880767, -0.488770138, -0.1227650798, -0.1660635903]
]

export function blend(prior, second) {
  const inputs = [...prior, ...second, 1]
  const surprise = (prior[6] + second[6]) / 2
  const scores = []
  for (let i = 0; i < 6; i++) {
    let z = Math.log((prior[i] + second[i]) / 2 + 1e-7)
    for (let j = 0; j < 15; j++) z += inputs[j] * correction[j][i]
    scores.push(z)
  }
  const peak = Math.max(...scores)
  let sum = 0
  for (let i = 0; i < 6; i++) sum += scores[i] = Math.exp(scores[i] - peak)
  if (!(sum > 0 && surprise >= 0 && surprise <= 1)) throw Error('Invalid scores')
  return [...scores.map(v => v * (1 - surprise) / sum), surprise]
}
