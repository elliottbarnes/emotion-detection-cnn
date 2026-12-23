import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { createStudio, adaptScores } from '../demo/studio.js'

const bytes = async name => Uint8Array.from(await readFile(new URL('../demo/'+name,import.meta.url))).buffer
test('the published runtime and graph match the worker pins and have no host imports', async()=>{
  const source=new TextDecoder().decode(await bytes('worker.js'))
  for(const file of ['engine.wasm','studio.bin','weights.bin']){
    const data=await bytes(file)
    assert.ok(source.includes(createHash('sha256').update(new Uint8Array(data)).digest('hex')))
    if(file.endsWith('.wasm')) assert.deepEqual(WebAssembly.Module.imports(await WebAssembly.compile(data)),[])
  }
})
test('blank frames yield no classification and the local crop is cleared',async()=>{
  const predict=await createStudio(await bytes('engine.wasm'),await bytes('studio.bin'))
  for(const gray of [0,128,255]){
    const frame=new Uint8ClampedArray(256*256*4).fill(gray)
    assert.deepEqual(predict(frame),{status:'empty'})
    assert.equal(frame.some(v=>v!==0),false)
  }
})

test('the new head only redistributes the mass outside Surprise', () => {
  const logits = new Float32Array([1001, 999, 1000, 999, -1000, 1001, 1e7])
  for (const surprise of [0, 0.31, 1]) {
    const scores = adaptScores(logits, surprise)
    assert.equal(scores.length, 7)
    assert.equal(scores[6], surprise)
    assert.ok(scores.every(p => Number.isFinite(p) && p >= 0 && p <= 1))
    assert.ok(Math.abs(scores.reduce((a,b) => a+b) - 1) < 1e-12)
    assert.equal(scores[0], scores[5])
    if (surprise < 1) assert.ok(scores[0] > scores[1])
  }
  logits[1] = NaN
  assert.throws(() => adaptScores(logits, 0), /Invalid scores/)
})
