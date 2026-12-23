// Internal binary pipe for collect.py. No network access or frame files.
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createStudio } from '../../demo/studio.js'

function pinned(path, digest) {
  const data = readFileSync(path)
  if (createHash('sha256').update(data).digest('hex') !== digest) throw Error('Unexpected frozen asset')
  return Uint8Array.from(data).buffer
}

if (process.stdout.isTTY || process.stdin.isTTY) throw Error('Run collect.py')
const engine = pinned(new URL('../../demo/engine.wasm', import.meta.url),
  'cba8765d3c3aafd7f437bf3a0ee961fa23e705bcdec9360b50cb166d6c4a3010')
const historical = pinned(process.argv[2],
  '619d8ce0e3a0b13cfbab1b178f0121c8533897365eecbce8b6435a0158488baf')
const predict = await createStudio(engine, historical)
const size = 256 * 256 * 4
let buffer = Buffer.alloc(0)
for await (const piece of process.stdin) {
  buffer = Buffer.concat([buffer, piece])
  while (buffer.length >= size) {
    const frame = new Uint8ClampedArray(buffer.buffer, buffer.byteOffset, size)
    const result = predict(frame, true)
    const reply = Buffer.alloc(527 * 4)
    if (result.status === 'ok') {
      if (result.features?.length !== 512 || result.label?.length !== 7 || result.adapted?.length !== 7) {
        throw Error('Unexpected Studio outputs')
      }
      let offset = reply.writeFloatLE(1)
      for (const values of [result.features, result.label, result.adapted]) {
        for (const value of values) offset = reply.writeFloatLE(value, offset)
      }
    }
    process.stdout.write(reply)
    buffer = buffer.subarray(size)
  }
}
if (buffer.length) throw Error('Incomplete frame')
