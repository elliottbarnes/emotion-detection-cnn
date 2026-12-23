import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { createStudio } from '../demo/studio.js'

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
