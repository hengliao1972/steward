import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { renderToolsSdk } from '@deepseek-ai/dsh-tools'
import { EgoRuntimeClient } from '@steward/dsh-ego-runtime-client'
import { apply } from '@steward/dsh-tool-ego'

const universal = {
  engine: 'universal', assemblyProfile: 'off', perceptionPython: true, runtimePlugins: true, explicitWaypoints: true,
}

function setting(t, key, value) {
  const saved = process.env[key]
  t.after(() => {
    if (saved === undefined) delete process.env[key]
    else process.env[key] = saved
  })
  if (value === undefined) delete process.env[key]
  else process.env[key] = value
}

function connect(t, control, options = {}) {
  setting(t, 'STEWARD_EGO_ENGINE', options.engine)
  setting(t, 'STEWARD_RESEARCH_TOOLS_JSON', options.research)
  const ctx = new Context()
  t.after(() => ctx.fiber.dispose())
  const ego = new EgoRuntimeClient(ctx, EgoRuntimeClient.Config({ endpoint: 'http://ego.invalid', owner: 'pilot' }))
  const calls = [], tools = new Map()
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const path = new URL(url).pathname
    const body = init.body && JSON.parse(init.body)
    calls.push([path, body])
    if (path === '/ego/control') return Response.json(control)
    if (path === '/ego/predict') return Response.json({ id: 'p1', ...body, feasible: true, plan: {} })
    if (path === '/ego/perception/python' || path === '/ego/estimator/plugin') return Response.json(body)
    const job = { id: 'job', state: path === '/skill/wait' ? 'succeeded' : 'running', log: [] }
    return Response.json(job)
  })
  return {
    calls, tools, ego,
    register: () => apply({ ego, tools: { register(tool) {
      assert(!tools.has(tool.name), tool.name)
      tools.set(tool.name, tool)
    } } }),
    invoke: (name, args) => tools.get(name).execute(args, { signal: new AbortController().signal }),
  }
}

for (const explicitWaypoints of [true, false]) {
  test('Universal registers native skills and gates explicit control on body support ' + explicitWaypoints, async t => {
    const { calls, tools, register, invoke, ego } = connect(t, { ...universal, explicitWaypoints })
    await register()
    assert.deepEqual(calls, [['/ego/control', undefined]])
    assert.match(renderToolsSdk([...tools.values()].map(tool => ({ ...tool, output: tool.output.schema }))), /ego_run_python/)
    for (const name of ['ego_observe', 'ego_plugin_install', 'ego_run_python', 'ego_explore']) assert(tools.has(name))
    assert(!tools.has('ego_plugin_select'))
    assert.match(tools.get('skill_run').description, /sam=true.*on_estimate.*on_plan.*on_motion/)
    const params = tools.get('ego_predict').parameters.properties
    assert.equal(params.skill.enum.includes('move_arms'), explicitWaypoints)
    for (const name of ['push', 'push_to', 'shake']) assert(!params.skill.enum.includes(name))
    assert(!('direction_xy' in params))
    assert.equal('waypoints' in params, explicitWaypoints)
    for (const name of ['ego_gripper', 'ego_move_tcp_delta', 'ego_base_delta']) assert.equal(tools.has(name), explicitWaypoints)
    await assert.rejects(invoke('ego_predict', { skill: 'pick', waypoints: [] }))
    await assert.rejects(invoke('ego_run_python', { source: 'result={}', owner: 'other' }))
    await assert.rejects(invoke('ego_plugin_install', { name: 'test', source: 'test', action: 'remove' }))
    if (!explicitWaypoints) {
      await assert.rejects(invoke('ego_predict', { skill: 'move_arms', program_id: 'test' }))
      assert.throws(() => ego.atomicMotion('gripper', { action: 'open' }), /does not support/)
    } else {
      await assert.rejects(invoke('ego_gripper', { action: 'open', owner: 'other' }))
    }
    assert.equal(calls.length, 1)
    const plan = await invoke('ego_predict', { skill: 'pick', target: 'a' })
    assert.equal(plan.receipt, 'p1')
    assert.equal('motion' in plan, explicitWaypoints)
    await invoke('skill_run', { receipt: plan.receipt })
    await invoke('ego_explore', {})
    if (explicitWaypoints) {
      const timeout = t.mock.method(AbortSignal, 'timeout')
      assert.equal((await invoke('ego_gripper', { action: 'close' })).state, 'succeeded')
      assert.equal(timeout.mock.calls[0].arguments[0], 240_000 + ego.config.timeoutMs)
    }
    const actions = calls.filter(([path]) => ['/skill/run', '/ego/explore', '/ego/gripper'].includes(path))
    assert.equal(actions.length, explicitWaypoints ? 3 : 2)
    for (const [, body] of actions) assert.equal(body.owner, 'pilot')
  })
}

for (const override of [
  { explicitWaypoints: 'true' }, { assemblyProfile: 'toy' }, { perceptionPython: false }, { runtimePlugins: false },
]) {
  test('Incomplete Universal capabilities prevent registration ' + JSON.stringify(override), async t => {
    const { register, tools } = connect(t, { ...universal, ...override })
    await assert.rejects(register(), /Universal requires/)
    assert.equal(tools.size, 0)
  })
}

test('An explicitly selected Universal client rejects a stock endpoint', async t => {
  const { register, tools } = connect(t, { assemblyProfile: 'off' }, { engine: 'universal' })
  await assert.rejects(register(), /engine mismatch/)
  assert.equal(tools.size, 0)
})

test('A native PandaOmron keeps navigation under a Universal host', async t => {
  const { register, tools, calls, invoke, ego } = connect(t, { owner: 'pilot', nativePandaOmron: true }, { engine: 'universal' })
  await register()
  assert.equal(ego.universalCapabilities(), undefined)
  for (const name of ['ego_gripper', 'ego_run_python', 'ego_plugin_install']) assert(!tools.has(name))
  await assert.rejects(invoke('ego_predict', { skill: 'pick', target: 'a' }), /only supports navigate/)
  await assert.rejects(invoke('ego_explore', {}), /only supports navigate/)
  assert.equal(calls.length, 1)
  const request = { skill: 'navigate', x: 0.1, y: 0.2 }
  const plan = await invoke('ego_predict', request)
  assert.equal(plan.receipt, 'p1')
  assert.deepEqual(calls.at(-1), ['/ego/predict', { skill: 'navigate', params: { x: 0.1, y: 0.2 } }])
  await invoke('skill_run', { receipt: plan.receipt })
  assert.deepEqual(calls.at(-2), ['/skill/run', { receipt: 'p1', owner: 'pilot' }])
})

for (const control of [
  { nativePandaOmron: 'true' }, { nativePandaOmron: true, assemblyProfile: 'toy' },
  { nativePandaOmron: true, engine: 'stock' }, { ...universal, nativePandaOmron: true },
]) {
  test('A conflicting PandaOmron declaration prevents registration ' + JSON.stringify(control), async t => {
    const { register, tools } = connect(t, control, { engine: 'universal' })
    await assert.rejects(register(), /engine mismatch|Conflicting native PandaOmron/)
    assert.equal(tools.size, 0)
  })
}

test('Stock provides native skills alone even if the endpoint has Python and hooks', async t => {
  const { register, tools } = connect(t, { ...universal, engine: 'stock' }, { research: 'invalid' })
  await register()
  assert(tools.has('ego_predict'))
  for (const name of ['ego_gripper', 'ego_plugin_install', 'ego_run_python']) assert(!tools.has(name))
})

test('Research parameters retain native Python validation and reject out-of-bounds arguments before dispatch', async t => {
  const research = JSON.stringify({ ego_run_python: { parameters: {
    sam_prompt: { type: 'string', maxLength: 8, description: 'Object category' },
  } } })
  const { register, tools, calls, invoke } = connect(t, universal, { research })
  await register()
  const python = tools.get('ego_run_python')
  assert.match(python.parameters.properties.sam_prompt.description, /Maximum 8 characters/)
  const sdk = renderToolsSdk([{ ...python, output: python.output.schema }])
  assert.match(sdk, /sam_prompt\?: string/)
  assert.match(sdk, /source\?: string/)
  await assert.rejects(invoke('ego_run_python', { sam_prompt: 'cup' }))
  await assert.rejects(invoke('ego_run_python', { sam_prompt: 'large mug', source: 'result={}' }))
  await assert.rejects(invoke('ego_run_python', { sam_prompt: 'cup', source: 'result={}', owner: 'other' }))
  assert.equal(calls.length, 1)
  const args = { sam_prompt: 'cup', source: 'result={}', sam: true }
  assert.deepEqual(await invoke('ego_run_python', args), args)
})

for (const explicitWaypoints of [true, false]) {
  test('Contact predictions follow the runtime capability, explicit=' + explicitWaypoints, async t => {
    const { tools, calls, register, invoke } = connect(t, { ...universal, explicitWaypoints, contactSkills: true })
    await register()
    const fields = tools.get('ego_predict').parameters.properties
    for (const [skill, params] of [
      ['push', { target: 'a', direction_xy: [0, 1], distance_m: 0.12 }],
      ['push_to', { target: 'a', dest: 'b', arm: 'R' }],
      ['shake', { axis: 'vertical', cycles: 2, amplitude_m: 0.06 }],
    ]) {
      assert(fields.skill.enum.includes(skill))
      for (const name of Object.keys(params)) assert(name in fields)
      await invoke('ego_predict', { skill, ...params })
      assert.deepEqual(calls.at(-1), ['/ego/predict', { skill, params }])
    }
  })
}
