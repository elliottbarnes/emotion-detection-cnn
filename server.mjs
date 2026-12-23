import { createHash } from 'node:crypto'
import { lstatSync, readFileSync } from 'node:fs'
import { createServer } from 'node:http'
import { createModel } from './demo/inference.js'
import { portrait } from './demo/portrait.js'

const types = {
  html: 'text/html; charset=utf-8',
  js: 'text/javascript; charset=utf-8',
  css: 'text/css; charset=utf-8',
  svg: 'image/svg+xml',
  bin: 'application/octet-stream',
  wasm: 'application/wasm',
  txt: 'text/plain; charset=utf-8',
  json: 'application/json; charset=utf-8'
}
const files = [
  'index.html', 'lesson.html', 'icon.svg', 'style.css', 'lab.css',
  'app.js', 'core.js', 'lab.js', 'camera.js', 'worker.js', 'portrait.js', 'inference.js',
  'history.json', 'curve.json', 'weights.bin',
  'tiny.js', 'tiny.bin', 'tiny.wasm', 'studio.js', 'studio.bin', 'engine.wasm', 'credits.txt', 'puffin.svg'
]

// Load a fixed set of public resources once. Request URLs never enter filesystem calls.
function loadAssets() {
  const assets = new Map()
  const base = new URL('./demo/', import.meta.url)
  if (!lstatSync(new URL('./demo', import.meta.url)).isDirectory()) throw Error('Invalid demo directory')
  for (const name of files) {
    const url = new URL(name, base)
    if (!lstatSync(url).isFile()) throw Error('Invalid demo file')
    const body = readFileSync(url)
    assets.set('/' + name, { body, type: types[name.split('.').at(-1)] })
  }
  assets.set('/', assets.get('/index.html'))
  return assets
}

function makeProbe(weights) {
  const hash = createHash('sha256').update(weights).digest('hex')
  if (hash !== '399b94323cd75afe6b50ce4424203d7144222328bb01b4e5052baf1b3f752323') {
    throw Error('Unexpected checkpoint')
  }
  const predict = createModel(weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength))
  const cache = new Map()
  return (smile, light) => {
    const key = smile + '/' + light
    if (!cache.has(key)) {
      const { scores } = predict(portrait(smile, light))
      if (cache.size >= 128) cache.delete(cache.keys().next().value)
      cache.set(key, JSON.stringify({ smile, light, scores }))
    }
    return cache.get(key)
  }
}

const deniedFeatures = 'microphone=(), geolocation=(), payment=(), usb=(), display-capture=()'
const headers = {
  'Content-Security-Policy': [
    "default-src 'none'", "script-src 'self'", "style-src 'self'", "img-src 'self' blob:",
    "worker-src 'self'", "connect-src 'self'", "object-src 'none'", "base-uri 'none'",
    "form-action 'none'", "frame-src 'none'", "frame-ancestors 'none'", "media-src 'none'"
  ].join('; '),
  'Permissions-Policy': 'camera=(), ' + deniedFeatures,
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Resource-Policy': 'same-origin',
  'Referrer-Policy': 'no-referrer',
  'X-Content-Type-Options': 'nosniff',
  'X-Frame-Options': 'DENY',
  'Cache-Control': 'no-store'
}

// Only a successful lab document can request permission. Its stream uses srcObject.
const labHeaders = { ...headers, 'Permissions-Policy': 'camera=(self), ' + deniedFeatures }
// Only the dedicated inference worker needs to compile WebAssembly.
const workerHeaders = {
  ...headers,
  'Content-Security-Policy': headers['Content-Security-Policy'].replace("script-src 'self'", "script-src 'self' 'wasm-unsafe-eval'")
}

function send(res, status, body, type = types.json, policy = headers) {
  res.writeHead(status, { ...policy, 'Content-Type': type, 'Content-Length': Buffer.byteLength(body) })
  res.end(body)
}

function rejectBody(req, res) {
  res.setHeader('Connection', 'close')
  send(res, 400, '{"error":"Request bodies are not supported"}')
}

// Accept only two canonical decimal integers, in either order. No free-form parameters.
const pair = /^(smile|light)=(0|-?(?:[1-9][0-9]?|100))&(smile|light)=(0|-?(?:[1-9][0-9]?|100))$/

export function start(port = 4177, container = false) {
  const assets = loadAssets()
  const probe = makeProbe(assets.get('/weights.bin').body)
  const server = createServer({
    maxHeaderSize: 8192, headersTimeout: 5000, requestTimeout: 10000, keepAliveTimeout: 5000
  }, (req, res) => {
    if (!container && !/^(127\.0\.0\.1|localhost)(?::\d{1,5})?$/.test(req.headers.host ?? '')) {
      return send(res, 403, '{"error":"Invalid host"}')
    }
    const api = req.url === '/api/probe' || req.url.startsWith('/api/probe?')
    const body = req.headers['transfer-encoding'] || (req.headers['content-length'] ?? '0') !== '0'
    if (req.method !== 'GET' && (api || req.method !== 'HEAD')) {
      if (body) res.setHeader('Connection', 'close')
      res.setHeader('Allow', api ? 'GET' : 'GET, HEAD')
      return send(res, 405, '{"error":"Method not allowed"}')
    }
    if (body) return rejectBody(req, res)
    if (api) {
      const match = pair.exec(req.url.slice('/api/probe?'.length))
      if (!match || match[1] === match[3]) return send(res, 400, '{"error":"Expected smile and light integers from -100 to 100"}')
      const [, key, first, , second] = match
      return send(res, 200, key === 'smile' ? probe(+first, +second) : probe(+second, +first))
    }
    const asset = assets.get(req.url)
    if (!asset) return send(res, 404, '{"error":"Not found"}')
    const lab = req.url === '/' || req.url === '/index.html'
    const policy = lab ? labHeaders : req.url === '/worker.js' ? workerHeaders : headers
    send(res, 200, asset.body, asset.type, policy)
  })
  server.on('checkContinue', rejectBody)
  return server.listen(port, container ? '0.0.0.0' : '127.0.0.1')
}

if (import.meta.main) {
  const container = process.env.CONTAINER_MODE === '1'
  const server = start(Number(process.env.PORT ?? (container ? 8080 : 4177)), container)
  process.once('SIGTERM', () => server.close())
}
