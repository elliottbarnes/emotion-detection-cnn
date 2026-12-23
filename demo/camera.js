// Call start directly from a button. The owner of the worker accepts a frame
// synchronously or returns false when busy. Never queue a replacement frame.
export function createCamera({ video, onFrame, onReady, onStop }) {
  let current
  const hasVideoFrames = typeof video.requestVideoFrameCallback === 'function' &&
    typeof video.cancelVideoFrameCallback === 'function'

  function close(session, reason) {
    if (session !== current) return
    current = null
    session.events.abort()
    clearTimeout(session.timer)
    session.stream?.getTracks().forEach(track => track.stop())
    if (session.frame != null) {
      if (hasVideoFrames) video.cancelVideoFrameCallback(session.frame)
      else cancelAnimationFrame(session.frame)
    }
    video.pause()
    video.srcObject = null
    if (session.canvas) session.canvas.width = 0
    onStop(reason)
  }

  function stop() {
    if (current) close(current, '')
  }

  async function start() {
    if (current) return
    if (document.hidden || navigator.userActivation?.isActive === false) {
      return onStop('Open this tab and tap the camera button to start.')
    }
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      return onStop('Camera unavailable. Open this page over HTTPS or try a photo.')
    }

    const session = { events: new AbortController() }
    current = session
    const options = { signal: session.events.signal }
    const interrupted = () => close(session, 'Camera stopped. Tap the camera button to restart.')
    const timeout = ms => {
      clearTimeout(session.timer)
      session.timer = setTimeout(() => close(session, 'Camera timed out. Try again or choose a photo.'), ms)
    }
    window.addEventListener('pagehide', interrupted, options)
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) interrupted()
    }, options)

    try {
      timeout(30000)
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 },
          frameRate: { ideal: 24, max: 24 }
        }
      })
      // A browser permission prompt can resolve after Stop or after a new start.
      if (session !== current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      session.stream = stream
      const track = stream.getVideoTracks()[0]
      if (document.hidden || !track || track.readyState === 'ended') return interrupted()
      // Some devices silently substitute a rear camera for an ideal constraint.
      if (track.getSettings?.().facingMode === 'environment') {
        return close(session, 'No front camera available. Try a photo instead.')
      }
      track.addEventListener('ended', interrupted, options)
      stream.addEventListener('inactive', interrupted, options)
      video.addEventListener('error', interrupted, options)
      video.addEventListener('ended', interrupted, options)
      timeout(10000)
      video.muted = true
      video.playsInline = true
      video.srcObject = stream
      await video.play()
      if (session !== current) return

      const canvas = session.canvas = document.createElement('canvas')
      canvas.width = canvas.height = 48
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      ctx.imageSmoothingQuality = 'high'
      ctx.setTransform(-1, 0, 0, 1, 48, 0) // Mirror the same square as the preview.
      let last = -Infinity, previousTime, ready = false
      function schedule() {
        session.frame = hasVideoFrames ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick)
      }
      function tick(now) {
        if (session !== current) return
        session.frame = null
        if (document.hidden || track.readyState === 'ended') return interrupted()
        try {
          const w = video.videoWidth, h = video.videoHeight
          if (video.readyState >= 2 && w && h && now - last >= 125 &&
              (hasVideoFrames || video.currentTime !== previousTime)) {
            last = now
            previousTime = video.currentTime
            const side = Math.min(w, h) * .72
            ctx.drawImage(video, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 48, 48)
            const { data } = ctx.getImageData(0, 0, 48, 48)
            const pixels = new Float32Array(48 * 48)
            for (let i = 0, p = 0; i < pixels.length; i++, p += 4) {
              pixels[i] = Math.round(.299 * data[p] + .587 * data[p + 1] + .114 * data[p + 2])
            }
            if (!ready) {
              ready = true
              onReady()
            }
            if (session !== current) return
            if (onFrame(pixels) && session === current) timeout(10000)
          }
          if (session === current) schedule()
        } catch {
          interrupted()
        }
      }
      schedule()
    } catch (error) {
      if (error?.name === 'NotAllowedError') {
        close(session, 'Camera access was blocked. Check site permissions or choose a photo.')
      } else if (error?.name === 'NotFoundError') {
        close(session, 'No camera found. Try a photo instead.')
      } else {
        close(session, 'Could not start the camera. Close other camera apps or try a photo.')
      }
    }
  }

  return { start, stop }
}
