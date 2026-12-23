import assert from 'node:assert/strict'
import test from 'node:test'
import { alignFace, prepareDetector } from '../demo/studio.js'

const rgba = new Uint8ClampedArray(256*256*4)
for (let i = 0; i < rgba.length; i += 4) {
  rgba[i] = i/4 % 256
  rgba[i+1] = Math.floor(i/1024)
  rgba[i+2] = 255-rgba[i]
  rgba[i+3] = 255
}
function blank() {
  const heads = {}
  for (const stride of [8,16,32]) {
    for (const [key, channels] of Object.entries({ cls:1, obj:1, bbox:4, kps:10 })) {
      heads[key+'_'+stride] = new Float32Array((192/stride)**2 * channels)
    }
  }
  return heads
}
function put(heads, stride, shift = 0, score = .93) {
  // Off-grid box with a rotated, shifted and scaled landmark pattern.
  const c = Math.floor((62+shift)/stride), r = Math.floor(88/stride)
  const i = c + r*192/stride
  heads['cls_'+stride][i] = score
  heads['obj_'+stride][i] = score
  heads['bbox_'+stride].set([(62+shift)/stride-c, 88/stride-r, Math.log(72/stride), Math.log(86/stride)], i*4)
  const landmarks = [[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],[41.5493,92.3655],[70.7299,92.2041]]
  for (const [j,[x,y]] of landmarks.entries()) {
    heads['kps_'+stride].set([(32+shift+.75*x-.15*y)/stride-c,(27+.15*x+.75*y)/stride-r], i*10+j*2)
  }
  return i
}
function near(actual, expected) {
  assert.ok(Math.abs(actual-expected) < 1e-5, actual+' vs '+expected)
}

test('detector bilinear sampling uses BGR with half-pixel resize geometry', () => {
  const result = prepareDetector(rgba)
  assert.ok(result instanceof Float32Array)
  assert.equal(result.length, 192*192*3)
  near(result[0], 255-1/6)
  near(result[1], 1/6)
  near(result[2], 1/6)
  near(result.at(-1), 255-1/6)
})

test('all strides, duplicate suppression, normalized box and inverse colour warp', () => {
  const heads = blank()
  for (const stride of [8,16,32]) {
    put(heads,stride)
    const result = alignFace(rgba, heads)
    assert.equal(result.status, 'ok')
    assert.ok(result.input instanceof Float32Array)
    assert.equal(result.input.length,112*112*3)
    result.box.forEach((v,i) => near(v, [26,45,72,86][i]/192))
    for (const [x,y] of [[0,0],[16,97],[86,22],[111,111]]) {
      const offset = 3*(y*112+x)
      const u = 42+5/6+x-.2*y, v = 36+1/6+.2*x+y
      near(result.input[offset], u/127.5-1)
      near(result.input[offset+1], v/127.5-1)
      near(result.input[offset+2], 1-u/127.5)
    }
    heads['cls_'+stride].fill(0)
  }
  put(heads,8,0,.95)
  put(heads,16,4,.91)
  const result = alignFace(rgba,heads)
  assert.equal(result.status,'ok')
  near(result.box[0],26/192)
  put(heads,32,88)
  assert.deepEqual(alignFace(rgba,heads),{status:'multiple'})
})

test('empty, low-confidence, tiny and malformed detections yield no input', () => {
  const heads = blank()
  const empty = () => assert.deepEqual(alignFace(rgba,heads),{status:'empty'})
  empty()
  const i = put(heads,8,0,.4)
  empty()
  put(heads,8)
  heads.bbox_8[i*4+2] = 0
  empty()
  put(heads,8)
  heads.kps_8[i*10+4] = NaN
  empty()
  heads.kps_8.fill(0)
  empty()
})
