// Internal helper for samples.py. Restrict diagnostic output to the exact
// synthetic sample, independent of the PNG encoder or compression version.
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { buffer } from 'node:stream/consumers'
import { createStudio } from '../../demo/studio.js'

if (process.stdout.isTTY || process.stdin.isTTY) throw Error('Run samples.py instead')
const payload = await buffer(process.stdin)
const digest = createHash('sha256').update(payload).digest('hex')
if (digest !== '771efefa7aa1cc91ed3f654e93a2af78dfef9914fc8d842f224afc6fb25ef26c') {
  throw Error('Expected the 210 original UIBVFEDPlus-Light poses in manifest order')
}

const bytes = name => Uint8Array.from(readFileSync(join(process.argv[2], name))).buffer
const predict = await createStudio(bytes('engine.wasm'), bytes('base.bin'))
const rows = []
for (let pos = 0; pos < payload.length;) {
  const end = payload.indexOf(58, pos) // Header is "subject-label:" in ASCII.
  const [subject, label] = payload.toString('ascii', pos, end).split('-')
  const frame = new Uint8ClampedArray(payload.buffer, payload.byteOffset + end + 1, 256 * 256 * 4)
  pos = end + 1 + frame.length
  const result = predict(frame, true)
  rows.push(result.status === 'ok'
    ? { subject, label, features: [...result.features], logits: [...result.label] }
    : { subject, label, detected: false })
}
process.stdout.write(JSON.stringify(rows))
