import { portrait } from './portrait.js'
import { createCamera } from './camera.js'

const el = id => document.getElementById(id)
const face = el('face').getContext('2d')
const screen = el('maps').getContext('2d')
const smile = el('smile'), light = el('light'), scan = el('scan')
const note = el('note').textContent, hint = el('report').textContent
const pct = score => (100 * score).toFixed(1) + '%'
let image, layers, layer = 0, version = 0, upload = 0, frame
let chart, chartLight = 0, changes = []
const start = el('camera-start'), stop = el('camera-stop'), cameraStatus = el('camera-status')
let live = false, busy = false, smoothed, broken = false
const worker = new Worker('./worker.js', { type: 'module' })

function drawInput(pixels) {
  pixels.forEach((v, i) => {
    face.fillStyle = 'rgb(' + v + ',' + v + ',' + v + ')'
    face.fillRect(i % 48 * 6, Math.floor(i / 48) * 6, 6, 6)
  })
}

// Reuse the same small backing surface for frames from a given block.
const tileCanvas = document.createElement('canvas')
const ctx = tileCanvas.getContext('2d')
let patch
function drawMaps() {
  if (!layers) return
  const { size, channels, values, peaks, top } = layers[layer]
  const dimensions = size + ' × ' + size + ' × ' + channels
  if (el('shape').textContent !== dimensions) el('shape').textContent = dimensions
  screen.clearRect(0,0,576,576)
  if (patch?.width !== size) {
    tileCanvas.width = tileCanvas.height = size
    patch = ctx.createImageData(size,size)
  }
  screen.imageSmoothingEnabled = false
  top.forEach((channel, tile) => {
    for (let i = 0; i < size * size; i++) {
      const v = values[i * channels + channel] / (peaks[size === 1 ? top[0] : channel] || 1)
      const t = Math.sqrt(v)
      patch.data[4*i] = 19 + 205*t*t*t
      patch.data[4*i+1] = 27 + 222*t
      patch.data[4*i+2] = 51 + 175*t
      patch.data[4*i+3] = 255
    }
    ctx.putImageData(patch,0,0)
    screen.drawImage(tileCanvas,144*(tile%4)+5,144*Math.floor(tile/4)+5,134,134)
  })
  const explanation = '16 channels with the highest peaks. Brightness scales ' +
    (size === 1 ? 'across the whole grid. Each channel is now a single value.' : 'separately in each tile. Switch blocks to see the image shrink.')
  if (el('map-note').textContent !== explanation) el('map-note').textContent = explanation
}

// The home page passes only a public synthetic smile in the URL fragment.
const switchLight = el('flip')
switchLight.onclick = () => {
  const side = image || Number(smile.value) !== 35 || Number(light.value) !== 100
  synthetic(35, side ? 100 : 0)
}

function clearInput() {
  // Invalidate every scheduled still, worker reply and pending file import.
  ++version
  ++upload
  cancelAnimationFrame(frame)
  image?.fill(0)
  image = layers = smoothed = null
  busy = false
  face.clearRect(0,0,288,288)
  screen.clearRect(0,0,576,576)
  tileCanvas.width = 0
  patch = null
  el('hval').textContent = el('nval').textContent = '—'
  el('happy').value = el('neutral').value = 0
  el('shape').textContent = ''
  el('patches').hidden = true
  el('patchlist').replaceChildren()
}

function cameraMode(active) {
  live = active
  document.body.classList.toggle('using-camera',active)
  start.hidden = active
  stop.hidden = !active
  el('live-view').hidden = el('frame-tip').hidden = el('live-note').hidden = !active
  el('face').hidden = active
  el('input-kind').textContent = active ? 'Live' : 'Input'
  el('hval').setAttribute('aria-live',active ? 'off' : 'polite')
  el('nval').setAttribute('aria-live',active ? 'off' : 'polite')
  clearInput()
}

const camera = createCamera({
  video: el('selfie'),
  onReady() {
    cameraStatus.textContent = 'Camera on. Centre your face in the square. Switching tabs stops the camera.'
  },
  onFrame(pixels) {
    if (!live || busy || broken) return false
    busy = true
    worker.postMessage({id:++version, pixels, live:true}, [pixels.buffer])
    return true
  },
  onStop(reason) {
    if (!live) return
    const restoreFocus = document.activeElement === stop
    cameraMode(false)
    cameraStatus.textContent = reason || 'Camera off. No video was saved.'
    el('state').textContent = 'Camera off'
    el('note').textContent = note
    if (!broken) run()
    if (restoreFocus) start.focus({preventScroll:true})
  }
})

start.onclick = () => {
  if (live || broken || start.disabled) return
  cameraMode(true)
  cameraStatus.textContent = 'Waiting for camera permission. You can stop at any time.'
  el('state').textContent = 'Waiting for video…'
  stop.focus({preventScroll:true})
  camera.start()
}
stop.onclick = camera.stop

function run(scanning = false) {
  if (live || broken) return
  const id = ++version
  changes = []
  el('patches').hidden = true
  el('patchlist').replaceChildren()
  scan.disabled = true
  el('report').textContent = scanning ? 'Testing 36 edits…' : hint
  const s = Number(smile.value), l = Number(light.value)
  switchLight.textContent = image || s !== 35 || (l !== 0 && l !== 100) ? 'Try the light switch' :
    l === 0 ? 'Turn on side lighting' : 'Return to even light'
  el('sval').textContent = image ? 'Photo' : s
  el('lval').textContent = l
  smile.disabled = !!image
  cancelAnimationFrame(frame)
  frame = requestAnimationFrame(() => {
    const pixels = image ? image.map((v,i) => Math.max(0,Math.min(255, Math.round(v + l*(i%48-23.5)/24)))) : portrait(s,l)
    drawInput(pixels)
    worker.postMessage({id, pixels, scan:scanning})
    markBar()
  })
}

function fail() {
  broken = true
  camera.stop()
  start.disabled = scan.disabled = true
  cameraStatus.textContent = 'Camera unavailable until the model loads.'
  el('state').textContent = 'Could not verify or run the checkpoint. Reload or open the training log.'
  el('hval').textContent = el('nval').textContent = '—'
  el('happy').value = el('neutral').value = 0
  screen.clearRect(0,0,576,576)
  layers = null
}
worker.onerror = fail
worker.onmessage = ({data}) => {
  if (data.id !== version) return
  if (data.error) return fail()
  if (data.scores) {
    busy = false
    let [h,n] = data.scores
    if (live) {
      // A small moving average smooths frame noise without keeping images.
      h = smoothed = smoothed == null ? h : .5 * smoothed + .5 * h
      n = 1 - h
    }
    layers = data.maps
    drawMaps()
    el('hval').textContent = pct(h)
    el('nval').textContent = pct(n)
    el('happy').value = h
    el('neutral').value = n
    if (live) {
      if (!el('state').textContent.startsWith('Live')) el('state').textContent = 'Live · smoothed scores on this device'
    } else {
      el('state').textContent = 'Running on this device · ' + (image ? 'Local photo' : 'Pixel seal')
      start.disabled = scan.disabled = false
    }
    return
  }
  const {box,change} = data
  changes.push(change)
  const x = box % 6 * 48, y = Math.floor(box / 6) * 48
  face.fillStyle = change < 0 ? '#ff427d' : '#15d4c2'
  face.globalAlpha = Math.min(.87,.09 + 2.6*Math.abs(change))
  face.fillRect(x+1,y+1,46,46)
  face.globalAlpha = 1
  face.font = 'bold 18px monospace'
  face.fillStyle = '#0d1020'
  face.fillRect(x+15,y+14,18,20)
  face.fillStyle = '#fff'
  face.fillText(change < 0 ? '−' : change > 0 ? '+' : '·', x+19,y+30)
  const line = document.createElement('li')
  line.textContent = 'Row ' + (Math.floor(box/6)+1) + ', column ' + (box%6+1) + ' · ' + (change*100).toFixed(2) + ' points'
  el('patchlist').append(line)
  if (box === 35) {
    el('patches').hidden = false
    const best = changes.reduce((max,c,i) => Math.abs(c) > Math.abs(changes[max]) ? i : max,0)
    face.strokeStyle = '#ffe376'
    face.lineWidth = 4
    face.strokeRect(best%6*48+2,Math.floor(best/6)*48+2,44,44)
    el('report').textContent = 'Strongest change at row ' + (Math.floor(best/6)+1) + ', column ' + (best%6+1) +
      ' (' + (changes[best]*100).toFixed(1) + ' points). Pink lowers Happy, teal raises it. Each patch was filled with the image mean.'
  }
}

function synthetic(s,l) {
  if (live) return
  ++upload
  if (image) {
    image.fill(0)
    layers = null
    face.clearRect(0,0,288,288)
    screen.clearRect(0,0,576,576)
    el('state').textContent = 'Resetting…'
    el('hval').textContent = el('nval').textContent = '—'
    el('happy').value = el('neutral').value = 0
  }
  image = null
  el('note').textContent = note
  smile.value = s
  light.value = l
  run()
}
el('reset').onclick = () => synthetic(40,0)
el('choose').onclick = () => el('file').click()
el('file').onchange = async event => {
  const file = event.target.files[0]
  event.target.value = ''
  if (!file || live) return
  const ticket = ++upload
  let bitmap
  try {
    if (!['image/jpeg','image/png'].includes(file.type) || file.size > 8000000) throw new Error()
    const bytes = new Uint8Array(await file.slice(0,8).arrayBuffer())
    const valid = file.type === 'image/png' ? [137,80,78,71,13,10,26,10] : [255,216,255]
    if (!valid.every((v,i) => bytes[i] === v)) throw new Error()
    bitmap = await createImageBitmap(file)
    if (ticket !== upload) return
    const {width:w,height:h} = bitmap
    if (w*h > 24000000 || Math.min(w,h) < 48) throw new Error()
    const side = Math.min(w,h)
    const c = document.createElement('canvas')
    c.width = c.height = 48
    const ctx = c.getContext('2d')
    ctx.fillRect(0,0,48,48)
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(bitmap,(w-side)/2,(h-side)/2,side,side,0,0,48,48)
    const {data} = ctx.getImageData(0,0,48,48)
    image = Float32Array.from({length:2304}, (_,i) => Math.round(.299*data[4*i]+.587*data[4*i+1]+.114*data[4*i+2]))
    light.value = 0
    el('note').textContent = 'Showing the centre crop. Reset discards this input and returns to the drawing.'
    run()
  } catch {
    if (ticket === upload) el('note').textContent = 'Image unavailable. Choose a JPEG or PNG between 48 × 48 and 24 MP, up to 8 MB.'
  } finally { bitmap?.close() }
}
smile.oninput = light.oninput = () => run()
scan.onclick = () => run(true)
function group(key, action) {
  const buttons = [...document.querySelectorAll('[data-' + key + ']')]
  for (const b of buttons) b.onclick = () => {
    buttons.forEach(other => other.setAttribute('aria-pressed', String(b === other)))
    action(Number(b.dataset[key]))
  }
}
group('layer', n => { layer = n; drawMaps() })
group('light', n => { chartLight = n; drawChart() })

function markBar() {
  const items = [...el('bars').children]
  const index = !image && Number(light.value) === chartLight ? Math.round((Number(smile.value)+100)/5) : -1
  items.forEach((b,i) => {
    b.setAttribute('aria-pressed',String(i === index))
    b.tabIndex = i === (index < 0 ? 20 : index) ? 0 : -1
  })
}
function drawChart() {
  if (!chart) return
  const scores = chart[chartLight / 100]
  el('bars').replaceChildren()
  scores.forEach((v,i) => {
    const s = i*5-100
    const b = document.createElement('button')
    b.type = 'button'
    b.title = 'Smile ' + s + ' · Happy ' + pct(v)
    b.setAttribute('aria-label',b.title)
    b.style.setProperty('--score', Math.max(3,100*v)+'%')
    b.onclick = () => {
      synthetic(s,chartLight)
      el('finding').textContent = b.title + '. Use arrow keys to compare. Scroll up to inspect the filters.'
    }
    b.onkeydown = e => {
      const next = {ArrowRight:b.nextElementSibling,ArrowLeft:b.previousElementSibling,Home:b.parentElement.firstChild,End:b.parentElement.lastChild}[e.key]
      if (next instanceof HTMLButtonElement) { e.preventDefault(); next.focus(); next.click() }
    }
    el('bars').append(b)
  })
  const first = scores.findIndex(v => v >= .5)
  el('finding').textContent = first < 0 ? 'No sample reached 50%.' : 'First sample to reach 50% at smile ' + (first*5-100) + ' (' + pct(scores[first]) + ').'
  markBar()
}
const preset = /^#smile=(-?\d{1,3})$/.exec(location.hash)
if (preset && Math.abs(Number(preset[1])) <= 100 && Number(preset[1]) % 5 === 0) smile.value = preset[1]
run()
fetch('./curve.json',{mode:'same-origin',credentials:'omit',redirect:'error'})
  .then(r => r.json()).then(data => {
    if (!Array.isArray(data) || data.length !== 2 || data.some(a => !Array.isArray(a) || a.length !== 41 ||
      a.some(v => !Number.isFinite(v) || v < 0 || v > 1))) throw new Error()
    chart = data
    drawChart()
  }).catch(() => { el('finding').textContent = 'Comparison data unavailable. You can still explore with the sliders.' })
