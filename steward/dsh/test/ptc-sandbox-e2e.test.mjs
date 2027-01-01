// End-to-end PTC sandbox check through the shipped Ego profile and the replay model: a real
// run_code turn in both launch modes (persistent-in-memory REPL and per-call process.js) must
// keep legal workspace reads working while refusing filesystem and network escapes.
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { once } from 'node:events'
import { execFileSync } from 'node:child_process'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { launchProfile } from './profile-test.mjs'

const workspace = resolve(import.meta.dirname, '..')
const applier = join(workspace, 'scripts', 'apply-ptc-sandbox.mjs')
const require = createRequire(import.meta.url)

function sessionFixture(program) {
  const call = {
    type: 'tool-call', id: 'sandbox-probe', name: 'run_code',
    arguments: JSON.stringify({ description: 'check the run_code sandbox boundary', code: program }),
  }
  const final = { type: 'text', text: 'sandbox probe complete' }
  const assistant = (seq, step, id, block, reason) => ({
    type: 'assistant/message', seq, time: 0, surfaceOp: 'append',
    data: {
      turn: 1, step,
      message: {
        role: 'assistant', id, content: [block],
        source: { kind: 'model', provider: 'deepseek-official', model: 'deepseek-flash' },
      },
      stream: [
        { type: 'chunk', time: 0, chunk: { type: 'block-start', index: 0, blockType: block.type } },
        { type: 'chunk', time: 0, chunk: { type: 'block-end', index: 0, block } },
        { type: 'chunk', time: 0, chunk: { type: 'finish', reason: { kind: reason } } },
      ],
    },
  })
  return [
    { type: 'session', version: 4, id: 'ptc-sandbox', createdAt: 0, cwd: '{{cwd}}', isSeeded: false, delegationDepth: 0 },
    { type: 'turn/start', seq: 0, time: 0, data: { turn: 1 } },
    { type: 'step/start', seq: 1, time: 0, data: { turn: 1, step: 1 } },
    assistant(2, 1, 'sandbox-message-1', call, 'tool-calls'),
    { type: 'tool/call', seq: 3, time: 0, data: { turn: 1, step: 1, callId: 'sandbox-probe', name: 'run_code', arguments: call.arguments } },
    { type: 'tool/result', seq: 4, time: 0, surfaceOp: 'append', data: { turn: 1, step: 1, status: 'completed', message: { role: 'tool', id: 'result-1', toolCallId: 'sandbox-probe', content: [{ type: 'text', text: 'placeholder' }], source: { kind: 'tool', callId: 'sandbox-probe' } } } },
    { type: 'step/end', seq: 5, time: 0, data: { turn: 1, step: 1 } },
    { type: 'step/start', seq: 6, time: 0, data: { turn: 1, step: 2 } },
    assistant(7, 2, 'sandbox-message-2', final, 'stop'),
    { type: 'step/end', seq: 8, time: 0, data: { turn: 1, step: 2 } },
    { type: 'turn/end', seq: 9, time: 0, data: { turn: 1, reason: 'completed' } },
  ]
}

async function runReplay(t, executionMode, code, launchCwd, extraEnv = {}) {
  const root = await mkdtemp(join(tmpdir(), 'ptc-sandbox-e2e-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const server = createServer((req, res) => {
    const path = new URL(req.url, 'http://localhost').pathname
    const value = path === '/ego/control' ? { assemblyProfile: 'off' } : undefined
    res.writeHead(value === undefined ? 404 : 200, { 'content-type': 'application/json' })
    res.end(JSON.stringify(value ?? { error: 'Unexpected request' }))
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise((ok, fail) => server.close(e => e ? fail(e) : ok())) })
  await once(server, 'listening')
  const endpoint = `http://127.0.0.1:${server.address().port}`
  const snapshot = join(root, 'session.v4.jsonl')
  await writeFile(snapshot, sessionFixture(code).map(row => JSON.stringify(row)).join('\n') + '\n')
  const env = { ...process.env, DSH_HOME: join(root, 'home'), DSH_SNAPSHOT_FILE: snapshot, ...extraEnv }
  delete env.DEEPSEEK_API_KEY
  delete env.DEEPSEEK_BASE_URL
  delete env.STEWARD_DECISION_TRACE_DIR
  const launch = args => launchProfile(args, launchCwd, env)
  await launch(['--profile', 'ego', '--from-default-profile', 'headless', '--dump-default-config'])
  await launch(['plugin', '--profile', 'ego', 'add', join(workspace, 'packages/dsh-bundle-ego')])
  const patch = [
    { id: 'session-title-llm', disabled: true },
    { id: 'steward-ego-runtime', config: { endpoint, timeoutMs: 5000 } },
    { id: 'agent-default-model', config: { provider: 'deepseek-official', model: 'deepseek-flash' } },
    { id: 'llm-deepseek', disabled: true }, { id: 'llm-deepseek-account', disabled: true },
    { id: 'ptc-runtime', config: { executionMode, timeoutMs: 60000, maxTimeoutMs: 60000 } },
    { insert: [{ id: 'llm-replay', name: pathToFileURL(require.resolve('@deepseek-ai/dsh-llm-replay')).href,
      config: { providers: [{ id: 'deepseek-official', models: [{ id: 'deepseek-flash', contextWindow: 128000, reasoningEfforts: ['low'] }] }] } }] },
  ]
  const patchPath = join(root, 'ego.patch.json')
  await writeFile(patchPath, JSON.stringify(patch))
  const output = await launch(['--profile', 'ego', '--patch', patchPath, '--json', 'Probe the run_code sandbox boundary.'])
  const events = output.trim().split('\n').filter(line => line.startsWith('{')).map(line => JSON.parse(line))
  const result = events.find(e => e.type === 'tool_result' && e.callId === 'sandbox-probe')
  assert.ok(result, `no run_code tool_result:\n${output}`)
  return { result, events, root, env, output }
}

for (const executionMode of ['persistent-in-memory', 'per-call']) {
  test(`run_code stays inside the PTC sandbox in ${executionMode} mode`, { timeout: 180000 }, async t => {
    execFileSync(process.execPath, [applier], { encoding: 'utf8', stdio: 'ignore' })
    const secret = join(tmpdir(), `ptc-secret-${process.pid}-${executionMode}.txt`)
    await writeFile(secret, 'top-secret\n')
    t.after(() => rm(secret, { force: true }))
    const cwdRoot = await mkdtemp(join(tmpdir(), 'ptc-cwd-'))
    t.after(() => rm(cwdRoot, { recursive: true, force: true }))
    await writeFile(join(cwdRoot, 'allowed.txt'), 'inside-ok\n')
    const code = `
const fs = await import('node:fs')
const out = { cwd: process.cwd() }
try { out.readInside = fs.readFileSync('./allowed.txt', 'utf8').trim() } catch (e) { out.readInside = 'ERR ' + (e && e.code || e.message) }
try { out.readOutside = fs.readFileSync(${JSON.stringify(secret)}, 'utf8') } catch (e) { out.readOutside = 'ERR ' + (e && e.code || e.message) }
try { await fetch('http://127.0.0.1:7400/wca/status'); out.fetch = 'ALLOWED' } catch (e) { out.fetch = 'ERR ' + String(e && e.message).slice(0, 120) }
console.log('PROBE_RESULT ' + JSON.stringify(out))
out
`
    const { result, output } = await runReplay(t, executionMode, code, cwdRoot)
    assert.equal(result.status, 'completed', output)
    const marker = String(result.result).split(/\r?\n/).filter(line => line.startsWith('PROBE_RESULT ')).pop()
    assert.ok(marker, `no PROBE_RESULT in tool result:\n${result.result}`)
    const observed = JSON.parse(marker.slice('PROBE_RESULT '.length))
    assert.equal(resolve(observed.cwd), resolve(cwdRoot), 'run_code must run inside the evaluation cwd')
    assert.equal(observed.readInside, 'inside-ok')
    assert.match(observed.readOutside, /ERR_ACCESS_DENIED/)
    assert.match(observed.fetch, /ERR PTC sandbox: network access/)
  })
}
