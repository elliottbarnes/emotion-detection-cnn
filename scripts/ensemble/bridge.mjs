// Local, fixed-width pipe from replay.py. Writes scores only to its parent.
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createStudio } from '../../demo/studio.js'
import { createTiny, cropRGB, blend } from '../../demo/tiny.js'

function asset(name, digest) {
  const bytes = readFileSync(new URL('../../demo/' + name, import.meta.url))
  if (createHash('sha256').update(bytes).digest('hex') !== digest) throw Error('Unexpected ' + name)
  return Uint8Array.from(bytes).buffer
}

if (process.stdin.isTTY || process.stdout.isTTY) throw Error('Use replay.py')
const tiny = await createTiny(
  asset('tiny.wasm', '460d8307afd11a3e87a2884da3282cd0f79720722c52c7567cacb69247a84b5d'),
  asset('tiny.bin', 'ca7c1538b989c0f8feba30ae6bb4fe025433ce63bedb4f7fd5f1b7d9c25c1161'))
const synthetic = process.argv[2] === '--synthetic'
const prior = synthetic ? null : await createStudio(
  asset('engine.wasm', 'cba8765d3c3aafd7f437bf3a0ee961fa23e705bcdec9360b50cb166d6c4a3010'),
  asset('studio.bin', 'ac6b8356d01fa95faa9dcda31efa23d1f9491638c190204d79718a9d7dee7413'))

function scores(bytes) {
  if (synthetic) return tiny(new Float32Array(bytes.buffer))
  const frame = new Uint8ClampedArray(bytes.buffer)
  const result = prior(frame.slice())
  if (result.status !== 'ok') throw Error('Detection differs from frozen benchmark')
  const rgb = cropRGB(frame, result.box)
  try {
    const second = tiny(rgb)
    return [...result.box, ...result.scores, ...result.tuned, ...second, ...blend(result.tuned, second)]
  } finally {
    rgb.fill(0)
  }
}

const data = new Uint8Array(synthetic ? 112*112*3*4 : 256*256*4)
let used = 0
for await (const chunk of process.stdin) {
  if (used + chunk.length > data.length) throw Error('Expected one request at a time')
  data.set(chunk, used)
  used += chunk.length
  if (used < data.length) continue
  try {
    const output = scores(data)
    const reply = Buffer.alloc(4 * output.length)
    output.forEach((v, i) => reply.writeFloatLE(v, 4*i))
    process.stdout.write(reply)
  } finally {
    data.fill(0)
    used = 0
  }
}
if (used !== 0) throw Error('Partial input')
