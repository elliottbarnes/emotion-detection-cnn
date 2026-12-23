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

const labels = ['Angry','Disgust','Fearful','Happy','Neutral','Sad','Surprised']
const cues = [
  'The wind just turned your umbrella inside out. Give it a scowl.',
  'Cold cod liver oil. Wrinkle your nose.',
  'Something knocked on the foggy side of the window. Widen your eyes.',
  'The sun finally came out in June. Give us a grin.',
  'You’ve seen this iceberg before. Keep a straight face.',
  'Last ferry of the day. You missed it. Pout for the camera.',
  'A humpback just breached beside the boat. Drop your jaw.'
]
const message=el('studio-message'), tracker=el('tracker')
const matches=new Set(), channels=[]
let selected=3, since, studioReady=false, classicReady=false, baseScores, tunedScores
const compare=el('compare-head')
let comparing=false
compare.onclick=()=>{
  comparing=!comparing
  compare.setAttribute('aria-pressed',String(comparing))
  compare.textContent=comparing?'Hide original':'Compare original'
  el('model-key').textContent=comparing?'Base → Tuned':'Tuned model'
  el('channels').classList.toggle('compare',comparing)
  since=undefined
}
// Pixel theatre. One cell is one hand-placed pixel. The camera never enters
// this canvas. Cue changes play a short take and return to an idle drawing.
const theatre = el('theatre').getContext('2d')
const still = matchMedia('(prefers-reduced-motion: reduce)')
const palette = {
  k:'#171633',v:'#39305e',b:'#675088',p:'#e1647c',r:'#ac3e5c',o:'#ff864d',
  y:'#ffd16d',w:'#fff3cd',s:'#e4ae99',g:'#94d6ad',a:'#69bbbf'
}
const bird = [
  '.......kkkkkkkkk',
  '.....kkbbbbvvvvvkk',
  '....kbvvvvvvvvvvvvk',
  '...kbvvvvkkkkkkkkvvk',
  '..kbvvvkkwwwwwwwwkvvk',
  '..kvvvkwwwwwwwwwwwkvk',
  '.kbvvkwwwwwwwwwwwwkwk',
  '.kvvvkwwwwwwwwwwwwkkokkk',
  '.kvvvkwwwwwwwwwwskgyooyykk',
  '.kvvvkwwwwwwwwwskgbyooooyyk',
  '.kvvvvkswwwwwwskgbbyooooooyk',
  '.kvvvvvkswwwwwskbbbyoorrrrork',
  '..kvvvvvkksswwwkbyyrrrkkkkkkk',
  '..kvvvvvvvkkkkkkrrrkkkk',
  '..kvvvvvvvvvvvvvkkk',
  '..kvvvvkkkkkkkkvvvk',
  '..kvvkkvvvvvvkvkkwwk',
  '..kvkbbvvvvvvvkkwwwk',
  '.kvkbbvvvvvvvvvkswwwk',
  '.kvkvvvvvvvvvvvkswwwk',
  '.kkvvvvvvvvvvvvkswwwk',
  'kkvvvvvvvvvvvvksswwwk',
  'kvvvvvvvvkvvvksswwwk',
  'kvvvvvvvkvvkksswwwwk',
  'kvvvvkkkvkksswwwwwk',
  'kvvkkvvkkssswwwwwk',
  'kkkvvkkvssssssssk',
  '..kkk..kkkkkkkkk',
  '.......koook.koook',
  '......kooyookkooyook',
  '......kkkkkkkkkkkkkk'
]
const eyes=[
  ['kk...','..kk.','..kk.','..kk.'],
  ['.....','kkkk.','...k.','.....'],
  ['.kkk.','kwwwk','kwkkk','.kkk.'],
  ['.....','.kkk.','k...k','.....'],
  ['.....','.kkk.','..kk.','..kk.'],
  ['...kk','.kk..','..kk.','..kk.'],
  ['.kkk.','kwkkk','kkkkk','.kkk.']
]
const signs=[
  ['k.k.k','k.k.k','.....','kk.kk','..k..','kk.kk'],
  ['k.....k','.k...k.','..k.k..','...k...','..k.k..','.k...k.','k.....k'],
  ['.k...k.','.k...k.','.k...k.','.k...k.','.......','.k...k.'],
  ['.pp.pp.','ppppppp','ppppppp','.ppppp.','..ppp..','...p...'],
  ['.......','.......','k..k..k','.......'],
  ['..a..','..a..','.aaa.','aaaaa','awa.a','aaaaa','.aaa.'],
  ['.kkk.','k...k','....k','..kk.','..k..','.....','..k..']
]
const boat=['......k','......k','.....wk','....wwk','...wwwk','..wwwwko','......k','kkkkkkkkkk','.roooooor.','..rrrrrr..']
const wings=[['k.....k','.k...k.','..kkk..'],['.......','kk...kk','..kkk..'],['.......','..kkk..','kk...kk']]
const flower=['.p.','pyp','.p.','.g.','gg.','.gg','.g.']
function sprite(rows,x,y,scale=1){
  rows.forEach((row,j)=>{
    for(let i=0;i<row.length;i++){
      if(row[i]==='.') continue
      theatre.fillStyle=palette[row[i]]
      theatre.fillRect(x+i*scale,y+j*scale,scale,scale)
    }
  })
}
const bob=[0,0,1,1,1,2,2,1,0,-1,-2,-2,-1,-1,0,0]
function drawTake(t){
  theatre.clearRect(0,0,168,120)
  const step=t%16
  sprite(boat,120+Math.floor(t/4),78+bob[step])
  for(let i=0;i<6;i++){
    const x=[78,119,94,129,82,108][i],y=[75,87,94,104,84,110][i]
    sprite(['wwww..a'],x+bob[(step+i*3)%16],y)
  }
  for(let i=0;i<3;i++) sprite(wings[[0,1,2,1][(t+i)%4]],94+i*13+Math.floor(t/2),27-(i%2)*6+bob[(t+i)%16])
  sprite(flower,12,78);sprite(flower,18,81);sprite(flower,63,85);sprite(flower,68,88)
  const nod=[0,0,1,1,0,-1,-2,-2,-1,0,0,0][t%12]
  sprite(bird.slice(14),18,60,2)
  sprite(bird.slice(0,16),18,32+nod,2)
  sprite(t===3||t===22?['.....','kkkkk']:eyes[selected],40,46+nod,2)
  // The puffin's call sign changes with each expression.
  const balloon=t===1||t===2 ? 2:0
  const x=69,y=27+balloon
  for(const [ink,d] of [['k',0],['w',1]]){
    theatre.fillStyle=palette[ink]
    theatre.fillRect(x+d,y+3,24-2*d,13)
    theatre.fillRect(x+2,y+1+d,20,17-2*d)
    theatre.fillRect(x+4,y+d,16,19-2*d)
    theatre.fillRect(x+4+d,y+17,5-2*d,4-d)
    theatre.fillRect(x+3+d,y+20,4-2*d,2-d)
  }
  const sign=signs[selected]
  sprite(sign,x+12-sign[0].length,y+10-sign.length,2)
}
let beat
function playTake(){
  clearTimeout(beat)
  if(live||document.hidden) return
  let t=0
  drawTake(0)
  if(still.matches) return
  function advance(){
    if(live||document.hidden||still.matches) return
    drawTake(++t)
    if(t<32) beat=setTimeout(advance,118)
  }
  beat=setTimeout(advance,118)
}
still.addEventListener('change',playTake)
document.addEventListener('visibilitychange',()=>{if(document.hidden) clearTimeout(beat)})

function pick(id) {
  selected=id
  if(!live) playTake()
  since=undefined
  for (const [index,row] of channels.entries()) {
    row.button.setAttribute('aria-pressed', String(index===id))
    if (!live) row.value.textContent = index===id?'◀':'·'
  }
  el('cue').textContent = (live ? 'Try '+labels[id]+' · ' : '')+cues[id]
  if (!live) message.textContent=labels[id]
}
for(const id of [3,4,6,5,2,0,1]) {
  const row=document.createElement('div')
  row.className='channel'
  const button=document.createElement('button'), number=document.createElement('span')
  number.textContent='0'+(el('channels').childElementCount+1)
  number.setAttribute('aria-hidden','true')
  button.type='button'
  button.append(number,labels[id])
  button.onclick=()=>pick(id)
  const meter=document.createElement('meter'), value=document.createElement('strong')
  meter.max=1
  meter.setAttribute('aria-label',labels[id]+' score')
  value.setAttribute('aria-hidden','true')
  row.append(button,meter,value)
  el('channels').append(row)
  channels[id]={button,number,meter,value,original:number.textContent}
}
pick(selected)

function clearScores() {
  baseScores=tunedScores=smoothed=null
  since=undefined
  tracker.hidden=true
  for (const row of channels) {
    row.meter.value=0
    row.value.textContent='—'
  }
}
function showStudio(result) {
  if(result.status==='failed'){
    camera.stop()
    cameraStatus.textContent='Could not read the live frame. Please try again.'
    return
  }
  if(!el('state').textContent.startsWith('Live')) el('state').textContent='Live camera'
  if(result.status!=='ok') {
    clearScores()
    message.textContent=result.status==='multiple'?'One face only':'No face yet'
    return
  }
  const [x,y,w,h] = result.box
  tracker.hidden=false
  Object.assign(tracker.style,{left:pct(x),top:pct(y),width:pct(w),height:pct(h)})
  baseScores=result.scores.map((v,i)=>baseScores ? .5*baseScores[i]+.5*v : v)
  tunedScores=result.tuned.map((v,i)=>tunedScores ? .5*tunedScores[i]+.5*v : v)
  smoothed=tunedScores
  const top=smoothed.indexOf(Math.max(...smoothed))
  if (message.textContent!==labels[top]) message.textContent=labels[top]
  for(const [i,row] of channels.entries()) {
    row.meter.value=smoothed[i]
    row.value.textContent=(comparing?Math.round(100*baseScores[i])+' → ':'')+Math.round(100*smoothed[i])+'%'
  }
  // Reward a sustained match, never a single lucky frame. No session history.
  if(top!==selected || smoothed[top]<.45) since=undefined
  else if(!matches.has(top)){
    const now=performance.now()
    since??=now
    if(now-since>550){
      matches.add(top)
      channels[top].number.textContent='✓'
      el('tally').textContent=matches.size+' / 7 matched'
      el('cue').textContent=matches.size===7?'All seven! The puffin gives you a standing ovation.':
        labels[top]+' matched! Pick another cue below.'
    }
  }
}
function cameraMode(active) {
  live=active
  deviceSpeed.pause()
  if(active) clearTimeout(beat)
  document.body.classList.toggle('using-camera',active)
  start.hidden=el('standby').hidden=active
  stop.hidden=el('live-view').hidden=!active
  el('take-label').textContent=active?'Closest match':'Pick a cue'
  el('air').textContent=active?'Preview':'Standby'
  clearInput()
  clearScores()
  if(active) {
    message.textContent='Camera check'
    pick(selected)
  }
  else {
    if(comparing) compare.click()
    matches.clear()
    for (const row of channels) row.number.textContent=row.original
    el('tally').textContent='0 / 7 matched'
    pick(selected)
  }
}

const camera = createCamera({
  video: el('selfie'),
  onReady() {
    cameraStatus.textContent = 'Centre one face. Hold the cue for a moment. Switching tabs stops video.'
  },
  canSample: () => live && !busy && !broken,
  onFrame(pixels) {
    busy = true
    worker.postMessage({id:++version, pixels, live:true}, [pixels.buffer])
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
document.addEventListener('keydown',e=>{
  if(live && e.key==='Escape') camera.stop()
})

function run(scanning = false) {
  if (live || broken) return
  deviceSpeed.pause(scanning)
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
  deviceSpeed.pause()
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
  if ('studioReady' in data) {
    studioReady=data.studioReady
    start.disabled=!studioReady || !classicReady || broken
    if(!studioReady) cameraStatus.textContent='Live mode unavailable. Try the 2021 CNN below.'
    return
  }
  if (data.id !== version) return
  if (live && data.live) {
    busy=false
    showStudio(data.live)
    return
  }
  if (data.error) return fail()
  if (data.scores) {
    busy = false
    const [h,n] = data.scores
    layers = data.maps
    drawMaps()
    el('hval').textContent = pct(h)
    el('nval').textContent = pct(n)
    el('happy').value = h
    el('neutral').value = n
    el('state').textContent = 'Running on this device · ' + (image ? 'Local photo' : 'Pixel seal')
    classicReady=true
    start.disabled=!studioReady
    scan.disabled=false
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
// No second model or camera stream. Negative IDs keep the test separate
// from every still, scan and camera reply handled by the main UI.
const deviceSpeed = (() => {
  const button = el('device-test'), output = el('device-result')
  const notes = button.closest('details')
  let active, serial = 0, waiting = true, scanning = false, unavailable = false
  const warmups = 3, count = 20, budget = 125
  const stopped = 'Test stopped. Run it again when ready.'
  const failed = 'Test unavailable. Reload this page and try again.'

  function finish(message = 'Ready for a local speed check.') {
    if (active) {
      clearTimeout(active.timer)
      active.pixels?.fill(0)
      active = null
    }
    button.textContent = 'Test this device'
    button.disabled = broken || unavailable || live || waiting || !studioReady || !classicReady
    output.textContent = broken || unavailable ? failed :
      live ? 'Stop the camera to test speed.' :
      !studioReady || !classicReady ? 'Loading the models…' :
      waiting ? 'Waiting for the other experiment…' : message
  }

  function pause(scan = false) {
    waiting = true
    scanning = scan
    finish()
  }

  function cancel() {
    if (active) finish(stopped)
  }
  document.addEventListener('visibilitychange', () => { if (document.hidden) cancel() })
  window.addEventListener('pagehide', cancel)
  notes.addEventListener('toggle', () => { if (!notes.open) cancel() })
  worker.addEventListener('messageerror', () => { if (active) finish(failed) })

  function send(job) {
    if (job !== active) return
    if (document.hidden || !notes.open || live || broken) return cancel()
    clearTimeout(job.timer)
    job.timer = setTimeout(() => { if (active === job) finish('Test timed out. Try again.') }, 5000)
    const pixels = job.pixels.slice()
    job.id = --serial
    job.start = performance.now()
    try {
      worker.postMessage({id:job.id, pixels, live:true}, [pixels.buffer])
    } catch { finish(failed) }
  }

  function report(times) {
    const n = times.length, hits = n + '/' + count + ' full predictions. '
    if (!n) return hits + 'No timing available.'
    times.sort((a,b) => a-b)
    const median = (times[Math.floor((n-1)/2)] + times[Math.floor(n/2)]) / 2
    const p95 = times[Math.ceil(.95*n)-1]
    const outcome = n < count ? 'Incomplete test.' :
      p95 <= budget ? 'Within 125 ms at p95.' : 'Over 125 ms at p95.'
    return hits + 'Median ' + median.toFixed(1) + ' ms · p95 ' + p95.toFixed(1) + ' ms. ' + outcome
  }

  worker.addEventListener('message', ({data}) => {
    if ('studioReady' in data) {
      unavailable = !data.studioReady
      finish()
      return
    }
    if (waiting && !live && data.id === version && (scanning ? data.box === 35 : data.scores)) {
      waiting = false
      finish()
      return
    }
    const job = active
    if (!job || !job.id || job.id !== data.id) return
    const elapsed = performance.now() - job.start
    if (document.hidden || !notes.open || live || broken) return cancel()
    const result = data.live
    if (result?.status === 'ok') {
      if (![result.scores,result.tuned].every(p => p?.length === 7 && p.every(Number.isFinite))) return finish(failed)
      if (job.runs >= warmups) job.times.push(elapsed)
    } else if (!['empty','multiple'].includes(result?.status)) return finish(failed)
    job.runs++
    if (job.runs === warmups) output.textContent = 'Timing 20 predictions…'
    if (job.runs === warmups + count) return finish(report(job.times))
    send(job)
  })

  button.onclick = async () => {
    if (active) return cancel()
    if (button.disabled || document.hidden || !notes.open || live || broken) return
    const job = active = {runs:0,times:[]}
    button.textContent = 'Cancel test'
    output.textContent = 'Warming up…'
    job.timer = setTimeout(() => { if (active === job) finish(failed) }, 5000)
    let bitmap
    try {
      // UIBVFEDPlus-Light, AboveLight, Char001_Unity_SmilingOpenMouthed.
      // Padded, resized and JPEG encoded. Full CC BY 4.0 credit in the disclosure.
      const bytes = Uint8Array.from(atob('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'), c => c.charCodeAt(0))
      bitmap = await createImageBitmap(new Blob([bytes], {type:'image/jpeg'}))
      if (active !== job) return
      const canvas = document.createElement('canvas')
      canvas.width = canvas.height = 256
      const ctx = canvas.getContext('2d')
      ctx.drawImage(bitmap,0,0,256,256)
      job.pixels = ctx.getImageData(0,0,256,256).data
      canvas.width = 0
      send(job)
    } catch {
      if (active === job) finish(failed)
    } finally { bitmap?.close() }
  }
  return {pause}
})()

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
