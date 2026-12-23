import { cropRGB, blend } from './tiny.js'

// Decoder geometry: OpenCV modules/objdetect/src/face_detect.cpp.
// Five-point target and RGB normalization: OpenCV Zoo facial_fer_model.py.
const ferTemplate = [38.2946,51.6963, 73.5318,51.5014, 56.0252,71.7366, 41.5493,92.3655, 70.7299,92.2041]

// Inverse warp: (x,y) maps to (a*x - b*y + tx, b*x + a*y + ty).
// The preview is already mirrored. Use zero outside it, as in warpAffine.
function samplePreview(rgba, size, a, b, tx, ty, bgr) {
  const out = new Float32Array(size * size * 3)
  let i = 0
  for (let y = 0; y < size; y++) {
    let u = tx - b*y, v = ty + a*y
    for (let x = 0; x < size; x++, u += a, v += b) {
      const left = Math.floor(u), top = Math.floor(v)
      const dx = u - left, dy = v - top
      const p = (top * 256 + left) * 4
      const l = left >= 0 && left < 256, r = left >= -1 && left < 255
      const t = top >= 0 && top < 256, d = top >= -1 && top < 255
      for (let j = 0; j < 3; j++) {
        const k = p + (bgr ? 2 - j : j)
        const hi = (l && t ? rgba[k] * (1-dx) : 0) + (r && t ? rgba[k+4] * dx : 0)
        const lo = (l && d ? rgba[k+1024] * (1-dx) : 0) + (r && d ? rgba[k+1028] * dx : 0)
        const value = hi + (lo-hi)*dy
        out[i++] = bgr ? value : value / 127.5 - 1
      }
    }
  }
  return out
}

export function prepareDetector(rgba) {
  if (rgba?.length !== 256*256*4) throw new RangeError('Expected a 256 × 256 RGBA preview')
  const scale = 256/192, offset = (scale-1)/2
  return samplePreview(rgba, 192, scale, 0, offset, offset, true)
}

// Least-squares nonreflecting similarity, fitted from the template to
// detector landmarks so the output grid can sample the preview directly.
function fitLandmarks(points) {
  let mx = 0, my = 0, mu = 0, mv = 0
  for (let i = 0; i < 10; i += 2) {
    mx += ferTemplate[i]/5
    my += ferTemplate[i+1]/5
    mu += points[i]/5
    mv += points[i+1]/5
  }
  let dot = 0, cross = 0, norm = 0
  for (let i = 0; i < 10; i += 2) {
    const x = ferTemplate[i] - mx, y = ferTemplate[i+1] - my
    const u = points[i] - mu, v = points[i+1] - mv
    dot += x*u + y*v
    cross += x*v - y*u
    norm += x*x + y*y
  }
  const a = dot/norm, b = cross/norm
  const tx = mu - a*mx + b*my, ty = mv - b*mx - a*my
  let error = 0
  for (let i = 0; i < 10; i += 2) {
    const x = ferTemplate[i], y = ferTemplate[i+1]
    error += (a*x - b*y + tx - points[i])**2 + (b*x + a*y + ty - points[i+1])**2
  }
  // RMS residual in template pixels, independent of the size of the face.
  if (!(a > 0 && error < 5 * 10**2 * (a*a + b*b))) return null
  return { a, b, tx, ty }
}

function faceCandidates(heads) {
  const candidates = []
  for (const stride of [8, 16, 32]) {
    const cols = 192 / stride, count = cols * cols
    const cls = heads?.['cls_' + stride], obj = heads?.['obj_' + stride]
    const box = heads?.['bbox_' + stride], kps = heads?.['kps_' + stride]
    if (cls?.length !== count || obj?.length !== count ||
        box?.length !== count*4 || kps?.length !== count*10) return []
    for (let i = 0; i < count; i++) {
      const score = Math.sqrt(cls[i] * obj[i])
      if (!(score >= .80 && cls[i] > 0 && obj[i] > 0 && cls[i] <= 1 && obj[i] <= 1)) continue
      const c = i % cols, r = Math.floor(i / cols)
      const cx = (c + box[i*4]) * stride, cy = (r + box[i*4+1]) * stride
      const w = Math.exp(box[i*4+2]) * stride, h = Math.exp(box[i*4+3]) * stride
      if (!(w >= 26 && h >= 28 && w >= .45*h && w <= 1.5*h)) continue
      const x1 = Math.max(0, cx-w/2), x2 = Math.min(192, cx+w/2)
      const y1 = Math.max(0, cy-h/2), y2 = Math.min(192, cy+h/2)
      const area = (x2-x1)*(y2-y1)
      if (!(x2 > x1 && y2 > y1 && area >= .6*w*h)) continue
      const p = new Float32Array(10)
      for (let j = 0; j < 10; j += 2) {
        p[j] = (c + kps[i*10+j]) * stride
        p[j+1] = (r + kps[i*10+j+1]) * stride
      }
      // YuNet orders eyes and mouth corners from image left to right.
      if (!(p[2]-p[0] > w*.15 && p[8]-p[6] > w*.08 &&
            p[7]+p[9] - p[1]-p[3] > h*.25)) continue
      if (p.some((v, j) => j%2 ? v < y1 || v > y2 : v < x1 || v > x2)) continue
      const fit = fitLandmarks(p)
      if (fit) candidates.push({ score, x1, y1, x2, y2, area, fit })
    }
  }
  return candidates.sort((a,b) => b.score - a.score)
}

export function alignFace(rgba, heads) {
  if (rgba?.length !== 256*256*4) return { status: 'empty' }
  const [face, ...others] = faceCandidates(heads)
  if (!face) return { status: 'empty' }

  // Greedy NMS at IoU .30. A second survivor already determines the result.
  const { x1, y1, x2, y2, area, fit } = face
  for (const other of others) {
    const w = Math.max(0, Math.min(x2, other.x2) - Math.max(x1, other.x1))
    const h = Math.max(0, Math.min(y2, other.y2) - Math.max(y1, other.y1))
    const iou = w*h / (area + other.area - w*h)
    if (iou <= .30) return { status: 'multiple' }
  }

  const scale = 256/192, offset = (scale-1)/2
  const input = samplePreview(rgba, 112, fit.a*scale, fit.b*scale,
    fit.tx*scale + offset, fit.ty*scale + offset, false)
  return { status: 'ok', input, box: [x1/192, y1/192, (x2-x1)/192, (y2-y1)/192] }
}

// Both networks share one bounded scratch arena. Only the model parameters
// survive between calls. The caller verifies both published digests first.
export async function createStudio(wasm, bytes, second = null) {
  const {instance:{exports:cpu}} = await WebAssembly.instantiate(wasm,{})
  const view = new DataView(bytes)
  const len = view.getUint32(0,true)
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,4,len)))
  const floats = new Float32Array(cpu.memory.buffer)
  const work = 6 * 1024 * 1024 / 4
  if (meta.base < cpu.__heap_base.value) throw Error('Invalid model layout')
  let offset = 4+len, at=meta.base/4
  const half = new Float32Array(65536)
  for (let j=0;j<65536;j++) {
    const sign = j & 32768 ? -1 : 1, e=(j>>10)&31, m=j&1023
    half[j] = sign*(e===0 ? m*2**-24 : (1+m/1024)*2**(e-15))
  }
  for(const [size,width] of meta.blocks){
    if (width){
      const scale = new Float32Array(width)
      for(let j=0;j<width;j++,offset+=4) scale[j]=view.getFloat32(offset,true)
      for(let i=0;i<size;i++) floats[at++]=view.getInt8(offset++)*scale[i%width]
    } else {
      for(let i=0;i<size;i++,offset+=2) floats[at++]=half[view.getUint16(offset,true)]
    }
  }
  if (offset!==bytes.byteLength || at>work) throw Error('Incomplete studio model')
  function run(graph,input) {
    floats.set(input,graph.entry/4)
    for (const [name,...args] of graph.ops) cpu[name](...args)
    const result={}
    for (const [name,[ptr,n,sigmoid]] of Object.entries(graph.outputs)){
      const v = floats.slice(ptr/4,ptr/4+n)
      if(sigmoid) for(let i=0;i<n;i++) v[i]=1/(1+Math.exp(-v[i]))
      result[name]=v
    }
    return result
  }
  function predict(rgba, debug=false){
    try {
      const detectorInput=prepareDetector(rgba)
      const heads=run(meta.face,detectorInput)
      const found=alignFace(rgba,heads)
      if(found.status!=='ok') return {status:found.status}
      const {label,features,adapted}=run(meta.fer,found.input)
      const result={status:'ok',box:found.box,scores:softmax(label)}
      if(adapted) result.tuned=adaptScores(adapted,result.scores[6])
      if (second && adapted) {
        const rgb = cropRGB(rgba, found.box)
        try {
          result.tuned = blend(result.tuned, second(rgb))
        } finally {
          rgb.fill(0)
        }
      }
      if(debug) Object.assign(result,{label,adapted,features,input:found.input,detectorInput,heads})
      return result
    } finally {
      floats.fill(0,work)
      rgba.fill(0)
    }
  }
  return predict
}

function softmax(logits) {
  const top=Math.max(...logits)
  const scores=Array.from(logits,v=>Math.exp(v-top))
  const total=scores.reduce((a,b)=>a+b,0)
  if(!Number.isFinite(total)) throw Error('Invalid scores')
  return scores.map(v=>v/total)
}

// CREMA-D has no Surprise class. Retain its original probability and
// redistribute only the remaining mass among the six observed expressions.
export function adaptScores(logits, surprise) {
  const six = softmax(logits.subarray(0, 6))
  return [...six.map(p => p * (1 - surprise)), surprise]
}
