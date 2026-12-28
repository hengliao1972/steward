import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { SystemPrompt } from '@deepseek-ai/dsh-system-prompt'
import { ToolRuntime, renderToolsSdk } from '@deepseek-ai/dsh-tools'
import { apply } from '@steward/dsh-tool-ego'

const verbs = ['pick', 'place', 'open', 'close', 'pour', 'wipe', 'navigate']
async function setup({ body = {}, result = {}, profile = 'off', flag = '1', state = {} } = {}) {
  const ctx = new Context()
  new SystemPrompt(ctx, SystemPrompt.Config({}))
  const registry = new ToolRuntime(ctx)
  const calls = [], definitions = []
  const ego = {
    assemblyProfile: async () => profile,
    bindBody: async () => ({ robotId: 'robot-1', instance: 'demo', embodiment: 'test',
      arms: ['L', 'R'], skills: [...verbs, 'complete_assembly'], prediction: true, ...body }),
    summary: async () => state,
    predict: async (skill, params) => {
      calls.push({ skill, params })
      return { id: 'r1', skill, params, feasible: true, risk: 0.1, maxRisk: 0.35, withinRiskLimit: true,
        plan: { path: [1, 2, 3] }, expiresAt: 42, issues: [], ...result }
    },
  }
  const previous = process.env.STEWARD_SYSTEM1_TOOLS
  try {
    process.env.STEWARD_SYSTEM1_TOOLS = flag
    await apply({ ego, tools: { register(tool) { definitions.push(tool); return registry.register(tool) } } })
  } finally {
    if (previous === undefined) delete process.env.STEWARD_SYSTEM1_TOOLS
    else process.env.STEWARD_SYSTEM1_TOOLS = previous
  }
  return {
    calls, registry, definitions,
    run: (name, args = {}) => registry.get(name).execute(args, { name, arguments: args, signal: AbortSignal.timeout(1000) }),
  }
}

test('the opt-in vocabulary reaches the model SDK and forwards only explicit operands', async () => {
  const { run, definitions, calls } = await setup()
  const sdk = renderToolsSdk(definitions.map(d => ({ ...d, output: d.output.schema })))
  assert.match(sdk, /s1_pick/)
  const catalogue = await run('s1_catalog')
  assert.deepEqual(catalogue.instructions.map(i => i.skill), verbs)
  const args = [{ target: 'e:1', arm: 'R' }, { on: 'e:2' }, { target: 'e:3' }, { target: 'e:3' },
    { on: 'e:2' }, { on: 'e:2', offset: [0, 0], endOffset: [0, 0.12] }, { x: 1, y: -1, yaw: 0 }]
  for (const [i, skill] of verbs.entries()) {
    const response = await run('s1_' + skill, args[i])
    assert.equal(response.status, 'ready')
    assert.equal(response.next, 'skill_run')
    assert.equal(response.receipt, 'r1')
    assert.ok(!('path' in response.plan))
    assert.deepEqual(calls[i], { skill, params: args[i] })
  }
  assert.equal(calls.length, verbs.length)
})

test('registration honors the bound body, profile and opt-in switch', async () => {
  const { registry, run } = await setup({ body: { skills: ['pick', 'navigate'], fixedBase: true, arms: [] } })
  assert.deepEqual((await run('s1_catalog')).instructions.map(i => i.name), ['s1_pick'])
  assert.equal(registry.get('s1_pick').parameters.properties.arm, undefined)
  assert.equal(registry.get('s1_navigate'), undefined)
  assert.equal(registry.get('s1_hang'), undefined)
  assert.equal((await setup({ flag: '0' })).registry.get('s1_pick'), undefined)
  assert.equal((await setup({ body: { prediction: false } })).registry.get('s1_pick'), undefined)
  await assert.rejects(setup({ body: { skills: null } }), /Missing Ego/)
})

test('invalid targets, extra coordinates and bad arm or offset never reach prediction', async () => {
  const { run, calls } = await setup()
  for (const args of [{}, { target: ' ' }, { target: 'e:1', at: [1, 2, 3] }, { target: 'e:1', arm: 'Z' }]) {
    await assert.rejects(run('s1_pick', args))
  }
  await assert.rejects(run('s1_place', { target: 'e:1' }))
  await assert.rejects(run('s1_wipe', { on: 'e:1', offset: [1], endOffset: [0, 0] }))
  await assert.rejects(run('s1_check', { target: 'e:1', on: 'e:1' }))
  assert.equal(calls.length, 0)
})

test('blocked predictions give no usable receipt and changed targets fail closed', async () => {
  for (const result of [{ feasible: false }, { used: true }, { expired: true }, { now: 43 },
    { risk: 0.9 }, { risk: NaN }, { withinRiskLimit: false }]) {
    const { run } = await setup({ result })
    const answer = await run('s1_pick', { target: 'e:1' })
    assert.equal(answer.status, 'blocked')
    assert.equal(answer.receipt, null)
  }
  const { run } = await setup({ result: { params: { target: 'e:2' } } })
  await assert.rejects(run('s1_pick', { target: 'e:1' }), /changed/)
})

test('checks distinguish observed support and grasp, contradictions and missing evidence', async () => {
  const target = 'e:1', on = 'e:2'
  const state = { self: { holding: null, holdingByGripper: { R: target } }, objects: [{ id: target }, { id: on }] }
  const { run } = await setup({ state })
  const status = async args => (await run('s1_check', args)).status
  assert.equal(await status({ target }), 'satisfied')
  assert.equal(await status({ target: on }), 'contradicted')
  assert.equal(await status({ target, on }), 'unknown')
  state.self.holdingByGripper = {}
  state.objects[0].on = on
  assert.equal(await status({ target, on }), 'satisfied')
  state.objects[0].placementEvidence = { ok: false }
  assert.equal(await status({ target, on }), 'unknown')
  delete state.objects[0].placementEvidence
  state.objects[0].on = 'e:4'
  assert.equal(await status({ target, on }), 'contradicted')
  assert.equal(await status({ target: 'e:5' }), 'unknown')
  state.runtimeError = 'no observation'
  assert.equal(await status({ target }), 'unknown')
})

test('hang binds a held object to a specific hook and checks fresh suspension evidence', async () => {
  const target = 'mug', hook = 'peg'
  const proof = { hook, target, released: true, threaded: true, stable: true, step: 16 }
  const state = { version: 16, self: { holdingByGripper: { L: null } },
    objects: [{ id: target, on: hook }, { id: hook }] }
  const { run, calls } = await setup({ body: { skills: ['pick', 'hang'] }, state })
  assert.deepEqual((await run('s1_catalog')).instructions.map(i => i.name), ['s1_pick', 's1_hang'])
  await assert.rejects(run('s1_hang', { target, hook: target }))
  await assert.rejects(run('s1_hang', { target, hook, xyz: [] }))
  assert.equal((await run('s1_hang', { target, hook })).status, 'ready')
  assert.deepEqual(calls, [{ skill: 'hang', params: { target, hook } }])
  const check = async () => (await run('s1_check', { target, hook })).status
  assert.equal(await check(), 'unknown')
  state.objects[0].hangingEvidence = proof
  assert.equal(await check(), 'satisfied')
  for (const edit of [{ hook: 'other' }, { step: 15 }, { released: false }, { stable: false }, { threaded: false }]) {
    state.objects[0].hangingEvidence = { ...proof, ...edit }
    assert.equal(await check(), 'unknown')
  }
  state.objects[0].hangingEvidence = { ...proof, stable: false, fallen: true }
  assert.equal(await check(), 'contradicted')
  await assert.rejects(run('s1_check', { target, on: hook, hook }))
})
