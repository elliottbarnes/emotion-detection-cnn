import { readFile, writeFile } from 'node:fs/promises'
import { createModel } from '../demo/inference.js'
import { portrait } from '../demo/portrait.js'

const weights = await readFile(new URL('../demo/weights.bin', import.meta.url))
const predict = createModel(Uint8Array.from(weights).buffer)
const data = [0, 100].map(light => Array.from({length: 41}, (_, index) =>
  Number(predict(portrait(index * 5 - 100, light)).scores[0].toFixed(6))))
const url = new URL('../demo/curve.json', import.meta.url)
const contents = JSON.stringify(data) + '\n'
if (process.argv.includes('--check')) {
  if ((await readFile(url, 'utf8')) !== contents) throw new Error('Rebuild the experiment with node scripts/export-curve.mjs')
} else {
  await writeFile(url, contents)
}
