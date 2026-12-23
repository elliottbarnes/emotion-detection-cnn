import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { createStudio, adaptScores } from '../demo/studio.js'
import { createTiny, cropRGB, blend } from '../demo/tiny.js'

const bytes = async name => Uint8Array.from(await readFile(new URL('../demo/'+name,import.meta.url))).buffer
test('the published runtime and graph match the worker pins and have no host imports', async()=>{
  const source=new TextDecoder().decode(await bytes('worker.js'))
  for(const file of ['engine.wasm','studio.bin','weights.bin','tiny.wasm','tiny.bin']){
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

test('box crop clips to the frame and preserves planar RGB without alpha', () => {
  const frame = new Uint8ClampedArray(256 * 256 * 4)
  for (let i = 0; i < frame.length; i += 4) frame.set([7, 79, 214, 33], i)
  const crop = cropRGB(frame, [-0.25, 0, 1.5, 1])
  const area = 112 * 112
  assert.equal(crop.length, 3 * area)
  for (const [ch, value] of [7,79,214].entries()) {
    assert.ok(crop.subarray(area*ch,area*(ch+1)).every(v => v === value))
  }
  assert.throws(() => cropRGB(frame, [0,0,0,0]))
})

test('compact engine matches upstream CPU scores and rejects invalid data', async () => {
  const wasm = await bytes('tiny.wasm'), weights = await bytes('tiny.bin')
  await assert.rejects(createTiny(wasm, weights.slice(0,-1)))
  const predict = await createTiny(wasm, weights)
  const rgb = new Float32Array(112*112*3)
  assert.throws(() => predict(rgb.subarray(1)))
  assert.throws(() => predict(rgb.fill(NaN)))
  // FaceExpressionNet 0.22.2, TensorFlow.js CPU, all-black synthetic input.
  const expected = [.009211889, .001291025, .000600535, .117684521, .529546320, .337226063, .004439669]
  const scores = predict(rgb.fill(0))
  scores.forEach((value,i) => assert.ok(Math.abs(value - expected[i]) < .00001))
  const prior = [0,0,0,.9,0,0,.1]
  const combined = blend(prior, scores)
  assert.equal(combined[6], (.1 + scores[6])/2)
  assert.ok(combined.every(v => v >= 0 && v <= 1))
  assert.ok(Math.abs(combined.reduce((a,b) => a + b) - 1) < 1e-10)
  assert.throws(() => blend(prior, scores.fill(NaN)))
})
