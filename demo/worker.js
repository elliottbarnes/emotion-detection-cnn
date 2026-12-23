import { createModel } from './inference.js'

async function load() {
  const response = await fetch('./weights.bin', {
    mode: 'same-origin', redirect: 'error', credentials: 'omit', referrerPolicy: 'no-referrer'
  })
  if (!response.ok) throw new Error('Missing checkpoint')
  const bytes = await response.arrayBuffer()
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  const actual = Array.from(digest, x => x.toString(16).padStart(2, '0')).join('')
  if (actual !== '399b94323cd75afe6b50ce4424203d7144222328bb01b4e5052baf1b3f752323') {
    throw new Error('Unexpected model')
  }
  return createModel(bytes)
}

// Discard stale scans between tiles. No image is retained between requests.
let current
const model = load().catch(() => null)
self.onmessage = async ({ data }) => {
  const { id, pixels, scan } = data
  current = id
  const run = await model
  if (id !== current) return
  try {
    const { scores, maps } = run(pixels)
    for (const map of maps) {
      const peaks = new Float32Array(map.channels)
      map.values.forEach((v, i) => { peaks[i % map.channels] = Math.max(peaks[i % map.channels], v) })
      map.peaks = peaks
      map.top = Array.from(peaks.keys()).sort((a,b) => peaks[b]-peaks[a]).slice(0,16)
    }
    // Transfer without cloning. The main thread keeps at most the latest maps.
    self.postMessage({ id, scores, maps }, maps.flatMap(m => [m.values.buffer, m.peaks.buffer]))
    if (!scan) return
    const mean = pixels.reduce((a,b) => a+b, 0) / pixels.length
    for (let box = 0; box < 36; box++) {
      await new Promise(resolve => setTimeout(resolve, 0))
      if (id !== current) return
      const masked = pixels.slice()
      const first = Math.floor(box / 6) * 384 + (box % 6) * 8
      for (let y = first; y < first + 384; y += 48) masked.fill(mean, y, y + 8)
      const change = run(masked).scores[0] - scores[0]
      self.postMessage({ id, box, change })
    }
  } catch {
    self.postMessage({ id, error: true })
  }
}
