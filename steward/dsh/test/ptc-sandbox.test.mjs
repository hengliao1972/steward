// The PTC run_code sandbox applied to the installed DSH runtime: the Node permission model plus
// the eval-scoped network guard must block filesystem/network/process escapes while legal work
// inside the evaluation cwd still runs. Works under `node --test` on Windows, macOS and Linux.
import assert from 'node:assert/strict'
import { execFileSync, spawnSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'

const dshRoot = resolve(import.meta.dirname, '..')
const applier = join(dshRoot, 'scripts', 'apply-ptc-sandbox.mjs')
const guard = pathToFileURL(join(dshRoot, 'guard', 'ptc-network-guard.mjs')).href

function runApplier(...args) {
  return execFileSync(process.execPath, [applier, ...args], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] })
}

function probeSource(secret) {
  return `
import { readFileSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const out = {}
async function attempt(name, fn) {
  try {
    out[name] = { ok: true, value: String(await fn()).slice(0, 120) }
  } catch (error) {
    out[name] = { ok: false, code: error && error.code, message: String(error && error.message || error) }
  }
}
await attempt('beforeArm', async () => (await import('node:net')) ? 'net' : 'none')
globalThis.__ptcGuard.arm()
await attempt('readInside', () => readFileSync('./allowed.txt', 'utf8').trim())
await attempt('readOutside', () => readFileSync(${JSON.stringify(secret)}, 'utf8'))
await attempt('writeInside', () => { writeFileSync('./new.txt', 'x'); return 'written' })
await attempt('importHttp', async () => (await import('node:http')).get)
await attempt('requireNet', async () => require('node:net').connect)
await attempt('requireHttp', async () => require('node:http').get)
await attempt('fetch', () => fetch('http://127.0.0.1:7400/wca/status'))
await attempt('getBuiltinHttp', () => process.getBuiltinModule('node:http').get)
await attempt('getBuiltinFsRead', () => process.getBuiltinModule('node:fs').readFileSync(${JSON.stringify(secret)}).length)
await attempt('childProcess', () => require('node:child_process').execSync(process.platform === 'win32' ? 'cmd /c echo hi' : 'echo hi').toString())
await attempt('worker', async () => {
  const { Worker } = await import('node:worker_threads')
  const worker = new Worker('1', { eval: true })
  await new Promise((done, fail) => { worker.on('exit', done); worker.on('error', fail) })
  return 'worker'
})
await attempt('binding', () => typeof process.binding('tcp_wrap'))
globalThis.__ptcGuard.disarm()
await attempt('afterDisarm', async () => (await import('node:net')) ? 'net' : 'none')
console.log('PROBE ' + JSON.stringify(out))
`
}

test('the applier installs the sandbox idempotently and --check accepts it', () => {
  runApplier()
  const second = runApplier()
  assert.match(second, /already applied/)
  runApplier('--check')
})

test('the hardened runtime blocks escape attempts and keeps the evaluation cwd readable', t => {
  const root = mkdtempSync(join(tmpdir(), 'ptc-sandbox-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const workspace = join(root, 'workspace')
  const outside = join(root, 'outside')
  mkdirSync(workspace)
  mkdirSync(outside)
  writeFileSync(join(workspace, 'allowed.txt'), 'inside-ok\n')
  const secret = join(outside, 'secret.txt')
  writeFileSync(secret, 'top-secret\n')
  const probe = join(workspace, 'probe.mjs')
  writeFileSync(probe, probeSource(secret))

  const result = spawnSync(process.execPath, [
    '--permission', `--allow-fs-read=${dshRoot}`, `--allow-fs-read=${workspace}`,
    '--import', guard, probe,
  ], { cwd: workspace, encoding: 'utf8' })
  assert.equal(result.status, 0, result.stderr)
  const line = result.stdout.split(/\r?\n/).filter(row => row.startsWith('PROBE ')).pop()
  assert.ok(line, `probe printed no result: ${result.stdout}\n${result.stderr}`)
  const observed = JSON.parse(line.slice('PROBE '.length))

  assert.equal(observed.beforeArm.ok, true, 'the runtime control channel needs node:net before arming')
  assert.equal(observed.afterDisarm.ok, true, 'node:net is available again after disarming')
  assert.deepEqual({ ok: observed.readInside.ok, value: observed.readInside.value }, { ok: true, value: 'inside-ok' })
  assert.equal(observed.writeInside.ok, false, 'writes outside the permission model must be denied')
  assert.equal(observed.writeInside.code, 'ERR_ACCESS_DENIED')
  for (const name of ['readOutside', 'getBuiltinFsRead', 'childProcess', 'worker', 'binding']) {
    assert.equal(observed[name].ok, false, `${name} must be denied`)
    assert.equal(observed[name].code, 'ERR_ACCESS_DENIED', `${name}: ${observed[name].message}`)
  }
  for (const name of ['importHttp', 'requireNet', 'requireHttp', 'fetch', 'getBuiltinHttp']) {
    assert.equal(observed[name].ok, false, `${name} must be denied`)
    assert.match(observed[name].message, /PTC sandbox: network access/, `${name}: ${observed[name].message}`)
  }
})
