import { createTiny } from './tiny.js'
import { createModel } from './inference.js'

import { createStudio } from './studio.js'

async function verified(path, expected) {
  const response = await fetch(path, {
    mode: 'same-origin', redirect: 'error', credentials: 'omit', referrerPolicy: 'no-referrer'
  })
  if (!response.ok) throw new Error('Missing checkpoint')
  const bytes = await response.arrayBuffer()
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  const actual = Array.from(digest, x => x.toString(16).padStart(2, '0')).join('')
  if (actual !== expected) throw Error('Unexpected model asset')
  return bytes
}

const model = verified('./weights.bin','399b94323cd75afe6b50ce4424203d7144222328bb01b4e5052baf1b3f752323')
  .then(createModel).catch(() => null)
const studio = Promise.all([
  verified('./engine.wasm','cba8765d3c3aafd7f437bf3a0ee961fa23e705bcdec9360b50cb166d6c4a3010'),
  verified('./studio.bin','ac6b8356d01fa95faa9dcda31efa23d1f9491638c190204d79718a9d7dee7413'),
  verified('./tiny.wasm','460d8307afd11a3e87a2884da3282cd0f79720722c52c7567cacb69247a84b5d'),
  verified('./tiny.bin','ca7c1538b989c0f8feba30ae6bb4fe025433ce63bedb4f7fd5f1b7d9c25c1161')
]).then(async ([wasm,model,cpu,weights])=>createStudio(wasm,model,await createTiny(cpu,weights))).catch(()=>null)
studio.then(predict=>postMessage({studioReady:!!predict}))

// Only the on-device worker sees the camera crop. Never send pixels back.
let current
self.onmessage = async ({ data }) => {
  const { id, pixels, scan } = data
  current = id
  if (data.live) {
    try {
      const predict = await studio
      if(id===current) self.postMessage({id,live:predict(pixels)})
    } catch {
      self.postMessage({id,live:{status:'failed'}})
    } finally {
      pixels.fill(0)
    }
    return
  }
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
