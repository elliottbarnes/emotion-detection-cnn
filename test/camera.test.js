import assert from 'node:assert/strict'
import test from 'node:test'
import { createCamera } from '../demo/camera.js'

function feed() {
  const track = Object.assign(new EventTarget(), {
    readyState: 'live', stop() { this.readyState = 'ended' }
  })
  return Object.assign(new EventTarget(), {
    track, getVideoTracks: () => [track], getTracks: () => [track]
  })
}

// No device access. Simulate frame callbacks, play, pixel reads and browser lifecycle.
function fixture(t, { fallback = false, request, accept = () => true } = {}) {
  const stream = feed(), requests = [], calls = [], frames = [], stopped = []
  let pending, transform, crop
  const schedule = fn => { pending = fn; return 0 }
  const cancel = () => { pending = null }
  const video = Object.assign(new EventTarget(), {
    currentTime: 0, videoWidth: 640, videoHeight: 480, readyState: 2,
    async play() {}, pause() {},
    ...(!fallback && { requestVideoFrameCallback: schedule, cancelVideoFrameCallback: cancel })
  })
  const canvas = {
    getContext: () => ({
      setTransform(...args) { transform = args },
      drawImage(_, ...args) { crop = args },
      getImageData() {
        const data = new Uint8ClampedArray(256 * 256 * 4)
        data.set([255,0,0,255, 0,255,0,255, 0,0,255,255])
        return { data }
      }
    })
  }
  const mediaDevices = {
    async getUserMedia(options) {
      requests.push(options)
      return request ? request() : stream
    }
  }
  const fake = {
    navigator: { mediaDevices, userActivation: { isActive: true } },
    document: Object.assign(new EventTarget(), { hidden: false, createElement: () => canvas }),
    window: Object.assign(new EventTarget(), { isSecureContext: true }),
    requestAnimationFrame: schedule, cancelAnimationFrame: cancel
  }
  for (const [name, value] of Object.entries(fake)) {
    const previous = Object.getOwnPropertyDescriptor(globalThis, name)
    Object.defineProperty(globalThis, name, { configurable: true, value })
    t.after(() => {
      if (previous) Object.defineProperty(globalThis, name, previous)
      else delete globalThis[name]
    })
  }
  const camera = createCamera({
    video, canSample: accept, onReady: () => calls.push('ready'),
    onFrame(pixels) { calls.push('frame'); frames.push(pixels) },
    onStop: reason => stopped.push(reason)
  })
  t.after(camera.stop)
  return {
    ...camera, stream, requests, video, canvas, frames, calls, stopped,
    get transform() { return transform }, get crop() { return crop },
    get pending() { return pending }, tick(now) { pending(now) }
  }
}

test('request only on tap, mirror the largest square, throttle frames and discard busy frames', async t => {
  let busy = false
  const f = fixture(t, { accept: () => !busy })
  assert.equal(f.requests.length, 0)
  await f.start()
  await f.start()
  assert.deepEqual(f.requests, [{ audio: false, video: {
    facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24 }
  } }])
  assert.equal(f.video.muted && f.video.playsInline, true)
  f.video.readyState = 1
  f.tick(0)
  assert.deepEqual(f.calls, [])
  f.video.readyState = 2
  f.tick(50)
  assert.deepEqual(f.calls, ['ready','frame'])
  assert.deepEqual(f.transform, [-1,0,0,1,256,0])
  assert.deepEqual(f.crop.map(v => Math.round(v*10)), [800,0,4800,4800,0,0,2560,2560])
  assert.ok(f.frames[0] instanceof Uint8ClampedArray)
  assert.equal(f.frames[0].length, 256 * 256 * 4)
  assert.deepEqual(Array.from(f.frames[0].slice(0,3)), [255,0,0])
  const firstCrop = f.crop
  f.tick(174)
  busy = true
  f.tick(175)
  assert.equal(f.crop, firstCrop)
  assert.equal(f.frames.length, 1)
  busy = false
  f.tick(180)
  assert.equal(f.frames.length, 2)
  f.video.videoWidth = 480
  f.video.videoHeight = 640
  f.tick(305)
  assert.deepEqual(f.crop.map(v => Math.round(v*10)), [0,800,4800,4800,0,0,2560,2560])
  assert.equal(f.frames.length, 3)
  const late = f.pending
  f.stop()
  late(500)
  f.stop()
  assert.equal(f.frames.length, 3)
  assert.deepEqual(f.stopped, [''])
  assert.equal(f.stream.track.readyState, 'ended')
  assert.equal(f.video.srcObject, null)
  assert.equal(f.canvas.width, 0)
  assert.equal(f.pending, null)
})

test('a late permission grant cannot reopen the preview or close a newer session', async t => {
  const first = Promise.withResolvers(), late = feed(), live = feed()
  let count = 0
  const f = fixture(t, { request: () => count++ ? live : first.promise })
  const start = f.start()
  f.stop()
  await f.start()
  first.resolve(late)
  await start
  assert.equal(late.track.readyState, 'ended')
  assert.equal(f.video.srcObject, live)
  assert.deepEqual(f.stopped, [''])
  f.stop()
  assert.equal(live.track.readyState, 'ended')
})

test('animation fallback skips duplicate frames and stops a stalled feed', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const f = fixture(t, { fallback: true })
  await f.start()
  f.tick(0)
  f.tick(150)
  f.video.currentTime = .25
  f.tick(250)
  assert.equal(f.frames.length, 2)
  t.mock.timers.tick(10001)
  assert.equal(f.stream.track.readyState, 'ended')
  assert.match(f.stopped[0], /timed out/)
  assert.equal(f.pending, null)
})

for (const event of ['visibilitychange', 'pagehide', 'ended', 'inactive', 'error']) {
  test('stop on ' + event + ' and never auto-resume', async t => {
    const f = fixture(t)
    await f.start()
    const target = { visibilitychange: document, pagehide: window, ended: f.stream.track, inactive: f.stream, error: f.video }
    if (event === 'visibilitychange') document.hidden = true
    target[event].dispatchEvent(new Event(event))
    document.hidden = false
    document.dispatchEvent(new Event('visibilitychange'))
    assert.equal(f.requests.length, 1)
    assert.equal(f.stream.track.readyState, 'ended')
    assert.equal(f.pending, null)
    assert.equal(f.video.srcObject, null)
    assert.equal(f.stopped.length, 1)
    assert.ok(f.stopped[0])
  })
}

test('require user activation and hide device error details', async t => {
  const f = fixture(t, { request: () => { throw new DOMException('Private detail', 'NotAllowedError') } })
  navigator.userActivation.isActive = false
  await f.start()
  assert.equal(f.requests.length, 0)
  navigator.userActivation.isActive = true
  await f.start()
  assert.match(f.stopped[1], /blocked/)
  assert.doesNotMatch(f.stopped[1], /Private detail/)
  assert.equal(f.video.srcObject, null)
})

test('a reported rear-camera fallback is stopped before playback', async t => {
  const f = fixture(t)
  f.stream.track.getSettings = () => ({facingMode:'environment'})
  await f.start()
  assert.equal(f.stream.track.readyState, 'ended')
  assert.equal(f.video.srcObject, null)
  assert.equal(f.frames.length, 0)
  assert.match(f.stopped[0], /front camera/)
})

test('recover from a driver that delivers just one video callback without scoring stale or muted frames', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const f = fixture(t)
  await f.start()
  f.tick(0)
  t.mock.timers.tick(700)
  f.tick(700)
  assert.equal(f.frames.length,1)
  f.video.currentTime=.8
  f.stream.track.muted=true
  f.tick(800)
  assert.equal(f.frames.length,1)
  f.stream.track.muted=false
  f.tick(850)
  assert.equal(f.frames.length,2)
  f.stop()
  t.mock.timers.tick(11000)
  assert.equal(f.pending,null)
  assert.deepEqual(f.stopped,[''])
})
