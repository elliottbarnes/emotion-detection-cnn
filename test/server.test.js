import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readFileSync } from 'node:fs'
import { request } from 'node:http'
import test, { before, after } from 'node:test'
import { start } from '../server.mjs'

let server
before(async () => {
  server = start(0)
  await once(server, 'listening')
})
after(() => server?.close())

// Use raw HTTP paths here. URL constructors normalize some dot segments before sending.
function call(path, { method = 'GET', headers, body } = {}) {
  return new Promise((resolve, reject) => {
    const req = request({
      hostname: '127.0.0.1', port: server.address().port, path, method, headers, agent: false
    }, response => {
      const chunks = []
      response.on('data', chunk => chunks.push(chunk))
      response.on('error', reject)
      response.on('end', () => resolve({
        status: response.statusCode, headers: response.headers, body: Buffer.concat(chunks)
      }))
    })
    req.on('error', reject)
    req.end(body)
  })
}

const probe = '/api/probe?smile=25&light=0'

function checkDevicePolicy(headers, camera = false, worker = false) {
  assert.deepEqual(headers['permissions-policy'].split(', '), [
    camera ? 'camera=(self)' : 'camera=()',
    'microphone=()', 'geolocation=()', 'payment=()', 'usb=()', 'display-capture=()'
  ])
  const rules = headers['content-security-policy'].split('; ')
  assert.ok(rules.includes("media-src 'none'"))
  assert.deepEqual(rules.filter(rule => rule.startsWith('script-src') || rule.includes('eval')),
    [worker ? "script-src 'self' 'wasm-unsafe-eval'" : "script-src 'self'"])
}

test('default listener is loopback only and rejects foreign hostnames', async () => {
  assert.equal(server.address().address, '127.0.0.1')
  const rejected = await call('/', { headers: { Host: 'example.org' } })
  assert.equal(rejected.status, 403)
  checkDevicePolicy(rejected.headers)
})

test('every public file arrives byte-for-byte and HEAD does not send weights', async () => {
  const assets = [
    'index.html', 'lesson.html', 'icon.svg', 'style.css', 'lab.css',
    'app.js', 'core.js', 'lab.js', 'camera.js', 'worker.js', 'portrait.js', 'inference.js',
    'history.json', 'curve.json', 'weights.bin',
    'tiny.js', 'tiny.bin', 'tiny.wasm', 'studio.js', 'studio.bin', 'engine.wasm', 'credits.txt', 'puffin.svg'
  ]
  const studioTypes = {
    'tiny.js': 'text/javascript; charset=utf-8', 'tiny.bin': 'application/octet-stream',
    'tiny.wasm': 'application/wasm', 'studio.js': 'text/javascript; charset=utf-8', 'studio.bin': 'application/octet-stream',
    'engine.wasm': 'application/wasm', 'credits.txt': 'text/plain; charset=utf-8', 'puffin.svg': 'image/svg+xml'
  }
  for (const file of assets) {
    const response = await call('/' + file)
    assert.equal(response.status, 200)
    checkDevicePolicy(response.headers, file === 'index.html', file === 'worker.js')
    if (studioTypes[file]) assert.equal(response.headers['content-type'], studioTypes[file])
    assert.deepEqual(response.body, readFileSync(new URL('../demo/' + file, import.meta.url)))
  }
  const head = await call('/weights.bin', { method: 'HEAD' })
  assert.equal(head.status, 200)
  assert.equal(head.headers['content-type'], 'application/octet-stream')
  assert.equal(head.headers['content-length'], '627592')
  assert.equal(head.body.length, 0)
  assert.deepEqual((await call('/')).body, (await call('/index.html')).body)
})

test('only successful lab documents may request the camera and no camera uploads are accepted', async () => {
  for (const path of ['/', '/index.html']) {
    const head = await call(path, { method: 'HEAD' })
    assert.equal(head.status, 200)
    checkDevicePolicy(head.headers, true)
    const query = await call(path + '?camera=1')
    assert.equal(query.status, 404)
    checkDevicePolicy(query.headers)
    for (const [method, status] of [['POST', 405], ['GET', 400]]) {
      const response = await call(path, { method, headers: { 'Content-Length': '1' }, body: 'x' })
      assert.equal(response.status, status)
      assert.equal(response.headers.connection, 'close')
      checkDevicePolicy(response.headers)
    }
  }
})

test('only public routes are exposed', async () => {
  for (const path of [
    '/.git/config', '/package.json', '/server.mjs', '/.env', '/Dockerfile',
    '/demo/', '/../package.json', '/%2e%2e%2fpackage.json', '//index.html',
    '/weights.bin/..', '/index.html?debug=true', '/api/probe/', '/constructor'
  ]) {
    assert.equal((await call(path)).status, 404, path)
  }
})

test('same-origin restrictions apply to HTML, workers, API responses and errors', async () => {
  for (const path of ['/', '/index.html', '/lesson.html', '/camera.js', '/worker.js', '/worker.js?x', probe, '/api/probe', '/hidden']) {
    const { headers } = await call(path)
    assert.equal(headers['x-content-type-options'], 'nosniff')
    assert.equal(headers['referrer-policy'], 'no-referrer')
    assert.equal(headers['cross-origin-resource-policy'], 'same-origin')
    assert.equal(headers['access-control-allow-origin'], undefined)
    assert.equal(headers['set-cookie'], undefined)
    checkDevicePolicy(headers, path === '/' || path === '/index.html', path === '/worker.js')
    const directives = headers['content-security-policy'].split('; ')
    for (const blocked of ['default-src', 'frame-src', 'media-src', 'frame-ancestors', 'object-src', 'form-action']) {
      assert.ok(directives.includes(blocked + " 'none'"))
    }
    for (const self of ['style-src', 'worker-src', 'connect-src']) {
      assert.ok(directives.includes(self + " 'self'"))
    }
    assert.ok(directives.includes("img-src 'self' blob:"))
  }
})

test('synthetic probe returns the checkpoint probabilities at the specified controls', async () => {
  for (const [smile, light, happy] of [[25, 0, .36931729], [-100, 100, .17831191], [100, -100, .73697604]]) {
    const normal = await call('/api/probe?smile=' + smile + '&light=' + light)
    const reversed = await call('/api/probe?light=' + light + '&smile=' + smile)
    assert.equal(normal.status, 200)
    assert.match(normal.headers['content-type'], /^application\/json/)
    assert.deepEqual(normal.body, reversed.body)
    const result = JSON.parse(normal.body)
    assert.deepEqual(result, { smile, light, scores: result.scores })
    assert.equal(result.scores.length, 2)
    assert.ok(Math.abs(result.scores[0] - happy) < 1e-6)
    assert.ok(Math.abs(result.scores[1] - (1 - happy)) < 1e-6)
  }
})

test('probe rejects missing, duplicate, unknown or noncanonical fields', async () => {
  for (const query of [
    '', '?', '?smile=1', '?smile=1&smile=2', '?light=3&light=4',
    '?smile=1&light=2&photo=none', '?smile=1&light=2&light=3', '?extra=0&smile=0',
    '?light=&smile=0', '?smile=101&light=0', '?smile=0&light=-101', '?smile=-0&light=0',
    '?smile=1.5&light=0', '?smile=012&light=0', '?light=0&smile=2e1', '?smile=%31&light=0'
  ]) {
    assert.equal((await call('/api/probe' + query)).status, 400, query)
  }
})

test('API is GET-only and accepts no request body', async () => {
  for (const method of ['HEAD', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS']) {
    const res = await call(probe, { method })
    assert.equal(res.status, 405)
    assert.equal(res.headers.allow, 'GET')
  }
  for (const headers of [
    { 'Content-Length': '1' }, { 'Transfer-Encoding': 'chunked' },
    { 'Content-Length': '1', Expect: '100-continue' }
  ]) {
    const res = await call(probe, { headers, body: 'x' })
    assert.equal(res.status, 400)
    assert.equal(res.headers.connection, 'close')
  }
})
