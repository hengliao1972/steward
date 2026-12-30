// Synthetic Session replay through the shipped Ego profile and HTTP provider, without a model key.
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { once } from 'node:events'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { launchProfile } from './profile-test.mjs'
import { readTrace } from './read-trace.mjs'

const workspace = resolve(import.meta.dirname, '..')
const require = createRequire(import.meta.url)

async function replay(t, fixture, prompt, respond, { system1 = false } = {}) {
  const root = await mkdtemp(join(tmpdir(), 'steward-ego-replay-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const calls = []
  const server = createServer(async (req, res) => {
    let raw = ''
    for await (const chunk of req) raw += chunk
    const body = raw ? JSON.parse(raw) : undefined
    const path = new URL(req.url, 'http://localhost').pathname
    calls.push({ path, body })
    const value = respond(path)
    res.writeHead(value === undefined ? 404 : 200, { 'content-type': 'application/json' })
    res.end(JSON.stringify(value ?? { error: 'Unexpected request' }))
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise((ok, fail) => server.close(e => e ? fail(e) : ok())) })
  await once(server, 'listening')
  const endpoint = `http://127.0.0.1:${server.address().port}`
  const env = { ...process.env, DSH_HOME: join(root, 'home'),
    STEWARD_DECISION_TRACE_DIR: join(root, 'traces'),
    DSH_SNAPSHOT_FILE: join(import.meta.dirname, 'snapshots', fixture, 'session.v4.jsonl') }
  env.STEWARD_SYSTEM1_TOOLS = system1 ? '1' : '0'
  delete env.DEEPSEEK_API_KEY
  delete env.DEEPSEEK_BASE_URL
  const launch = args => launchProfile(args, root, env)
  await launch(['--profile', 'ego', '--from-default-profile', 'headless', '--dump-default-config'])
  await launch(['plugin', '--profile', 'ego', 'add', join(workspace, 'packages/dsh-bundle-doro')])
  const patch = [
    { id: 'tools', config: { mode: 'native' } },
    { id: 'session-title-llm', disabled: true },
    { id: 'steward-ego-runtime', config: { endpoint, timeoutMs: 5000 } },
    { id: 'agent-default-model', config: { provider: 'deepseek-official', model: 'deepseek-flash' } },
    { id: 'llm-deepseek', disabled: true }, { id: 'llm-deepseek-account', disabled: true },
    { insert: [{ id: 'llm-replay', name: pathToFileURL(require.resolve('@deepseek-ai/dsh-llm-replay')).href,
      config: { providers: [{ id: 'deepseek-official', models: [{ id: 'deepseek-flash', contextWindow: 128000, reasoningEfforts: ['low'] }] }] } }] },
  ]
  const patchPath = join(root, 'ego.patch.json')
  await writeFile(patchPath, JSON.stringify(patch))
  const output = await launch(['--profile', 'ego', '--patch', patchPath, '--json', prompt])
  const events = output.trim().split('\n').filter(line => line.startsWith('{')).map(line => JSON.parse(line))
  const results = events.filter(e => e.type === 'tool_result')
  assert.ok(results.every(e => e.status === 'completed'), output)
  assert.ok(events.some(e => e.type === 'final'), output)
  return { calls, results, root, env, launch, patchPath, patch }
}

test('Ego profile replays explicit R selection without losing the model argument', { timeout: 120000 }, async t => {
  const receipt = { id: 'rcpt-1', skill: 'pick', params: { target: 'e:driver', arm: 'R' },
    feasible: true, risk: 0.01, maxRisk: 0.35, withinRiskLimit: true, issues: [], expiresAt: 60,
    plan: { target: 'e:driver' } }
  const job = { id: 'job-1', skill: 'pick', receipt: 'rcpt-1', state: 'succeeded', message: 'picked', log: [] }
  const { calls, results, root, env, launch, patchPath, patch } = await replay(t, 'arm-selection', 'Pick e:driver using the right arm, then execute its receipt.',
    path => path === '/ego/control' ? { assemblyProfile: 'off' } : path === '/ego/predict' || path === '/ego/receipt' ? receipt
      : path === '/skill/run' || path === '/skill/wait' ? job : undefined)
  const { run, read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
  assert.equal(run.profile, 'ego')
  assert.equal((await read('requests')).length, 3)
  assert.equal((await read('responses'))[0].content[0].id, 'predict-right')
  assert.equal((await read('tools'))[1].callId, 'predict-right')
  assert.equal(results.length, 2)
  assert.equal(JSON.parse(results[0].result).arm, 'R')
  assert.deepEqual(calls.find(c => c.path === '/ego/predict').body, { skill: 'pick', params: { target: 'e:driver', arm: 'R' } })
  assert.equal(calls.filter(c => c.path === '/skill/run').length, 1)

  // Replay the same task through Ego's default program interface.
  const fixture = (await readFile(env.DSH_SNAPSHOT_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  for (const { type, data } of fixture) {
    if (type !== 'assistant/message' || data.step === 3) continue
    const call = data.message.content[0]
    call.arguments = JSON.stringify({ description: call.name, code: `await tools.${call.name}(${call.arguments})` })
    call.name = 'run_code'
    Object.assign(fixture.find(e => e.type === 'tool/call' && e.data.callId === call.id).data, { name: call.name, arguments: call.arguments })
    data.stream.find(e => e.chunk.type === 'block-end').chunk.block = call
  }
  env.DSH_SNAPSHOT_FILE = join(root, 'program.jsonl')
  env.STEWARD_DECISION_TRACE_DIR = join(root, 'program')
  await writeFile(env.DSH_SNAPSHOT_FILE, fixture.map(row => JSON.stringify(row)).join('\n') + '\n')
  await writeFile(patchPath, JSON.stringify(patch.filter(p => p.id !== 'tools')))
  await launch(['--profile', 'ego', '--patch', patchPath, '--json', 'Pick e:driver using the right arm, then execute its receipt.'])
  const program = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
  const tools = await program.read('tools')
  const nested = tools.filter(t => t.type === 'tool/ptc-dispatch')
  assert.deepEqual(nested.map(t => t.name), ['ego_predict', 'skill_run'])
  assert.deepEqual(nested.map(t => t.parentCallId), ['predict-right', 'run-right'])
  assert.equal(JSON.parse(nested[1].content[0].text).state, 'succeeded')
  assert.equal((await program.read('responses'))[0].content[0].name, 'run_code')
  assert.equal(nested[0].rootCallId, 'predict-right')
})

test('Ego profile exposes the reviewed mask without commanding motion', { timeout: 120000 }, async t => {
  const location = { ok: true, found: true, target: 'red shoe', camera: 'head_camera', stamp: 12, status: 'confirmed',
    point_xy: [1, 1], bbox_xyxy: [1, 1, 2, 2], pixel_count: 4, mask: { size_hw: [3, 4], counts: [5, 2, 2, 2, 1] },
    position_camera_m: [0, 0.1, 0.8], position_odom_m: null }
  const { calls, results } = await replay(t, 'ego-locate', 'Locate the red shoe using the head camera. Stay still.',
    path => path === '/ego/control' ? { pointSegmentation: true } : path === '/ego/perception/locate' ? location : undefined)
  assert.equal(results.length, 1)
  assert.deepEqual(JSON.parse(results[0].result), location)
  assert.deepEqual(calls, [{ path: '/ego/control', body: undefined },
    { path: '/ego/perception/locate', body: { target: 'red shoe', camera: 'head_camera' } }])
})

test('X5 replays a bound continuous move with no implicit release', { timeout: 120000 }, async t => {
  const body = { robotId: 'X5', instance: 'sample', embodiment: 'RoboDojo-ARX-X5', fixedBase: true, prediction: true,
    arms: ['left', 'right'], skills: ['pick', 'observe', 'align', 'move', 'release', 'retreat'] }
  const params = { arm: 'left', target: 'mug-1', hook: 'hook-2', graspId: 'grasp-1', epoch: 3,
    direction: 'inward', depthMM: 23, preserveGrasp: true,
    constraints: { maintain: 'coaxial', maxLateralErrorMM: 3, allowBackoff: true, allowRotation: false, maxRetries: 1 } }
  const receipt = { id: 'rcpt-1', skill: 'move', params, feasible: true, risk: 0, maxRisk: 0.35,
    withinRiskLimit: true, issues: [], expiresAt: 60, plan: { arm: 'left' } }
  const job = { id: 'job-1', skill: 'move', receipt: receipt.id, state: 'succeeded', message: 'through', log: [] }
  const { calls, results } = await replay(t, 'x5-move', 'Move inward to 23 mm with one retry and no rotation. Keep holding.',
    path => path === '/ego/control' ? { assemblyProfile: 'off' } : path === '/ego/body' ? body
      : path === '/instance/sample/ego/predict' || path === '/instance/sample/ego/receipt' ? receipt
        : path === '/instance/sample/skill/run' || path === '/instance/sample/skill/wait' ? job : undefined,
    { system1: true })
  assert.equal(results.length, 2)
  assert.equal(JSON.parse(results[0].result).status, 'ready')
  assert.deepEqual(calls.filter(c => c.path.endsWith('/ego/predict')).map(c => c.body), [{ skill: 'move', params }])
  assert.equal(calls.filter(c => c.path === '/instance/sample/skill/run').length, 1)
})
