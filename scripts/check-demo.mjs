import { createHash } from 'node:crypto';
import { readdir, readFile, lstat } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

const root = new URL('../demo/', import.meta.url);
const allowed = [
  'app.js', 'camera.js', 'core.js', 'credits.txt', 'curve.json', 'engine.wasm', 'history.json', 'icon.svg',
  'index.html', 'inference.js', 'lab.css', 'lab.js', 'lesson.html',
  'portrait.js', 'puffin.svg', 'studio.bin', 'studio.js', 'style.css', 'tiny.bin', 'tiny.js', 'tiny.wasm', 'weights.bin', 'worker.js',
];
if (!(await lstat(new URL('../demo', import.meta.url))).isDirectory()) throw new Error('Invalid demo directory.');
const entries = (await readdir(root)).sort();
if (entries.length !== allowed.length || entries.some((name, i) => name !== allowed[i])) {
  throw new Error('The release must contain exactly the reviewed demo files.');
}

const dockerFiles = (await readFile(new URL('../.dockerignore', import.meta.url), 'utf8'))
  .split(/\r?\n/).filter(line => line.startsWith('!demo/') && line !== '!demo/')
  .map(line => line.slice(6)).sort()
if (JSON.stringify(dockerFiles) !== JSON.stringify(entries)) {
  throw new Error('Docker context must include exactly the reviewed demo files.');
}

function checkMarkup(name, html) {
  // Only the two static HTML documents can load a script. Keep their module tags exact.
  const moduleTag = {
    'index.html': '<script type="module" src="./lab.js"></script>',
    'lesson.html': '<script type="module" src="./app.js"></script>',
  }[name];
  if (moduleTag && (!html.includes(moduleTag) || !html.includes("script-src 'self'") ||
      !html.includes('http-equiv="Content-Security-Policy"'))) {
    throw new Error('Missing expected module or content policy in ' + name);
  }
  const remaining = moduleTag ? html.replace(moduleTag, '') : html;
  if (/<script\b|[\s/]on[a-z]+\s*=|javascript\s*:|unsafe-inline|unsafe-eval/i.test(remaining)) {
    throw new Error('Unexpected script or unsafe markup in ' + name);
  }
}

for (const name of allowed) {
  const path = new URL(name, root);
  const stat = await lstat(path);
  const limit = name === 'studio.bin' ? 1_650_000 : name === 'tiny.bin' ? 330_060 : 100_000;
  const validSize = name === 'weights.bin' ? stat.size === 627592 : stat.size > 0 && stat.size <= limit;
  if (!stat.isFile() || !validSize) throw new Error('Invalid file or size for ' + name);
  if (name === 'weights.bin') {
    const digest = createHash('sha256').update(await readFile(path)).digest('hex');
    if (digest !== '399b94323cd75afe6b50ce4424203d7144222328bb01b4e5052baf1b3f752323') {
      throw new Error('Unexpected weights. Check the export against the original checkpoint.');
    }
  } else if (name.endsWith('.wasm')) {
    if (!WebAssembly.validate(await readFile(path))) throw new Error('Invalid inference module.');
  } else if (name.endsWith('.js')) {
    if (spawnSync(process.execPath, ['--check', fileURLToPath(path)]).status !== 0) {
      throw new Error('Invalid JavaScript in ' + name);
    }
  } else if (name.endsWith('.json')) {
    JSON.parse(await readFile(path, 'utf8'));
  } else if (/\.(html|svg)$/.test(name)) {
    checkMarkup(name, await readFile(path, 'utf8'));
  }
}
console.log('Verified demo files:', entries.join(', '));
