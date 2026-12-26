import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { validateArgs } from '@deepseek-ai/dsh-tools'
import { apply } from '../packages/dsh-bundle-rsi/tools.js'
import { measure, movementResult, unchangedEvidence, validateCheck } from '../packages/dsh-bundle-rsi/evidence.js'
import { actionFields, buildDecisions } from '../packages/dsh-bundle-rsi/decisions.js'
import { pressReview, previewFit, raisedCap, shaftInHand } from '../packages/dsh-bundle-rsi/fit.js'
import { compareSideRoll } from '../packages/dsh-bundle-rsi/assembly-plan.js'
import { defaultMaxModelCalls, defaultSelection, responsesModels } from '../packages/dsh-bundle-rsi/models.js'

test('RSI resolves the default robot model and maps OpenAI effort values', () => {
  assert.equal(defaultMaxModelCalls, 100)
  assert.deepEqual(defaultSelection(), { provider: 'rsi-openai-responses', model: 'gpt-6.2-sol' })
  assert.deepEqual(defaultSelection('gpt-4.1-mini'), { provider: 'openai', model: 'gpt-4.1-mini' })
  const models = new Map(responsesModels.map(model => [model.id, model.reasoningEfforts]))
  assert.equal(models.get('gpt-6.2-astra').max, 'max')
  assert.equal(models.get('gpt-6.2-astra').off, undefined)
  assert.equal(models.get('gpt-6-luna').off, 'none')
  assert.equal(defaultSelection('gpt-6-luna').reasoningEffort, 'medium')
})

// Older recorded assembly views retain the original face measurements.
function cameraObjects({ surfaceLandmarks, ...sample }) {
  const objects = surfaceLandmarks.regions.map(({ centreM, spanM, topM, ...row }, i) => ({
    ...row, id: 'camera:' + (i + 1), centerM: centreM, sizeM: spanM, faceTopM: topM, topM: topM?.[2],
  }))
  return { ...sample, objects }
}

const controls = {
  gripper: { arm: { type: 'string', enum: ['L', 'R'] }, mode: { type: 'string', enum: ['open', 'close'] } },
  move_tcp: { arm: { type: 'string', enum: ['L', 'R'] }, frame: { type: 'string', enum: ['base'] },
    position: { type: 'array', length: 3 }, orientation: { type: 'array', length: 4 } },
}

test('Exit reserves the budget reason for the last call and recovers a missing summary', async () => {
  const body = { embodiment: 'robotwin-aloha-agilex', guide: 'Dual arm', sensors: [], joints: [], arms: ['L', 'R'], controls }
  const task = { calls: 1, step: 1, observations: new Map() }
  const tools = buildDecisions({}, actionFields(body), task, { maxModelCalls: 2 }, body)
  const exit = tools.find(tool => tool.name === 'Exit')
  let ended = 0
  const exec = { concludeTurn() { ended++ } }
  const args = { reason: 'model_call_limit', summary: '模型调用预算已达上限。' }
  await assert.rejects(exit.execute(args, exec), /budget has not been reached/)
  await assert.rejects(exit.execute({ reason: 'completed', summary: ' ' }, exec), /requires an explanation/)
  assert.equal(ended, 0)
  task.calls = task.step = 2
  task.lastFeedback = { name: 'Observe', step: 1, error: true }
  const result = await exit.execute({ ...args, summary: ' ' }, exec)
  assert.equal(result.reason, 'model_call_limit')
  assert.match(result.summary, /模型调用预算已达上限。.*第 1 步 Observe，返回错误。.*未确认/)
  assert.equal(result.remainingModelCalls, 0)
  assert.equal(ended, 1)
})

test('v11 rejects missing controls and mismatched benchmark bodies before admitting an agent', async () => {
  for (const [embodiment, controls] of [
    ['robotwin-aloha-agilex', { gripper: {} }],
    ['robotwin-aloha-agilex', { move_tcp: {} }],
    ['robocasa-panda-omron', { gripper: {}, move_tcp: {} }],
    ['other', { contact: {}, gripper: {}, move_tcp: {} }],
  ]) {
    const hooks = new Map()
    const ego = { bindBody: async () => ({ embodiment, controls }) }
    apply({ ego, on: (event, handler) => hooks.set(event, handler) },
      { version: 'v11', maxModelCalls: 100, waitSeconds: 2 })
    await assert.rejects(hooks.get('agent/created')({ agent: {} }), /RSI v11 requires/)
  }
})

test('only a successful v11 task verdict takes priority over the last-call limit', async () => {
  const contact = { motion: { type: 'string', enum: ['upper_button'] } }
  const body = { embodiment: 'robocasa-panda-omron', guide: 'Panda', sensors: [], joints: [], arms: [], controls: { contact } }
  const args = { actions: [{ action: 'contact', motion: 'upper_button' }] }
  for (const [version, state, taskCompleted, reason] of [
    ['v11', 'succeeded', true, 'completed'],
    ['v11', 'succeeded', undefined, 'model_call_limit'],
    ['v11', 'succeeded', 'false', 'model_call_limit'],
    ['v11', 'failed', true, 'model_call_limit'],
    ['v11', 'stopped', true, 'model_call_limit'],
    ['v8', 'succeeded', true, 'model_call_limit'],
  ]) {
    const task = { calls: 99, step: 99, observations: new Map() }
    const ego = { executeBlock: async () => ({ state, postcondition: { taskCompleted } }) }
    const tools = buildDecisions(ego, actionFields(body), task, { version, maxModelCalls: 100 }, body)
    const execute = tools.find(tool => tool.name === 'Execute')
    const exit = tools.find(tool => tool.name === 'Exit')
    let ended = 0
    const exec = { concludeTurn() { ended++ } }
    const result = await execute.execute(args, exec)
    assert.equal(result.nextDecision, 'Exit')
    assert.equal(result.exitReason, reason)
    task.calls = task.step = 100
    if (reason === 'completed') {
      for (const wrong of ['gave_up', 'model_call_limit']) {
        await assert.rejects(exit.execute({ reason: wrong, summary: '停止。' }, exec), /completed/)
      }
      await assert.rejects(exit.execute({ reason, summary: ' ' }, exec), /requires an explanation/)
      assert.equal(ended, 0)
    }
    const summary = '我已成功打开咖啡机。'
    const final = await exit.execute({ reason: 'completed', summary }, exec)
    assert.equal(final.reason, reason)
    if (reason === 'completed') assert.equal(final.summary, summary)
    assert.equal(ended, 1)
  }
})

test('v11 keeps motion blocked after success through retries and clears the restriction on a new turn', async t => {
  const root = mkdtempSync(join(tmpdir(), 'doro-completed-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const hooks = new Map(), tools = new Map(), reminders = []
  let guard
  const agent = { session: { id: 'robot' }, steer: message => reminders.push(message), ctx: {
    effect: fn => fn(), on: (name, handler) => hooks.set(name, handler), systemPrompt: { section() {} },
    tools: { register: tool => tools.set(tool.name, tool), restrict() {}, guard(fn) { guard = fn } },
  } }
  const body = { instance: 'sim', embodiment: 'robocasa-panda-omron', guide: 'Panda', sensors: [], joints: [], arms: [],
    controls: { contact: { motion: { type: 'string', enum: ['lever_down'] } } } }
  const ego = { bindBody: async () => body,
    executeBlock: async () => ({ state: 'succeeded', postcondition: { taskCompleted: true } }) }
  apply({ ego, on: (event, handler) => hooks.set(event, handler) }, {
    version: 'v11', maxModelCalls: 4, waitSeconds: 2, memoryDirectory: root,
  })
  await hooks.get('agent/created')({ agent })
  const emit = (type, data) => hooks.get('session/event')(agent.session, { type, data })
  const request = () => hooks.get('agent/request')({}, () => {})
  const choose = (step, name) => {
    const callId = 'call-' + step
    emit('assistant/message', { step, message: { content: [{ type: 'tool-call', id: callId, name }] } })
    return guard({ name, callId })
  }
  emit('turn/start', { turn: 1 })
  await request()
  assert.equal(choose(1, 'Execute'), undefined)
  const result = await tools.get('Execute').execute({ actions: [{ action: 'contact', motion: 'lever_down' }] }, { agent })
  emit('tool/result', { step: 1, message: { toolCallId: 'call-1', content: [{ type: 'text', text: JSON.stringify(result) }] } })
  await request()
  const denied = choose(2, 'Execute')
  assert.match(denied, /Exit.*completed/)
  emit('tool/result', { step: 2, message: { toolCallId: 'call-2', isError: true, content: [{ type: 'text', text: denied }] } })
  await request()
  emit('assistant/message', { step: 3, message: { content: [{ type: 'text', text: '完成。' }] } })
  const signal = new AbortController().signal
  hooks.get('agent/turn-stopping')({ signal })
  assert.match(reminders[0].content[0].text, /成功完成.*completed/)
  await request()
  await hooks.get('agent/request-error')({ failure: { code: 'TIMEOUT' }, signal }, () => assert.fail('over budget'))
  const path = join(root, 'conversation-robot', 'turn-1.jsonl')
  const rows = readFileSync(path, 'utf8').trim().split('\n').map(JSON.parse)
  assert.equal(rows.at(-1).reason, 'model_call_limit')
  assert.equal(rows.at(-1).modelCalls, 4)
  assert.match(rows.at(-1).summary, /TIMEOUT.*执行已成功.*未收到.*Exit/)
  assert.ok(!rows.some(row => row.type === 'decision' && row.content.some(part => part.name === 'Exit')))
  emit('turn/start', { turn: 2 })
  await request()
  assert.equal(choose(1, 'Observe'), undefined)
})

test('the tool schema uses the connected adapter’s exact commands and hand choices', () => {
  const fields = actionFields({ embodiment: 'cobot-magic', guide: 'Piper', sensors: [], joints: [],
    controls, arms: ['L', 'R'] })
  const [hand, pose] = fields.actions.items.oneOf
  assert.deepEqual(hand.properties.action.enum, ['gripper'])
  assert.deepEqual(pose.properties.arm.enum, ['L', 'R'])
  assert.equal(pose.additionalProperties, false)
  assert.throws(() => actionFields({ embodiment: 'unknown' }), /identified Ego instance/)
})

test('navigation requires both coordinates and accepts an optional numeric heading', () => {
  const fields = actionFields({ embodiment: 'steward-bot', guide: 'Mobile base', sensors: [], joints: [], arms: [],
    controls: { navigate: { x: { type: 'number' }, y: { type: 'number' }, yaw: { type: 'number', required: false } } } })
  const validate = step => validateArgs(fields, { actions: [{ action: 'navigate', ...step }] })
  assert.deepEqual(validate({ x: 1, y: 2 }), [])
  assert.deepEqual(validate({ x: 1, y: 2, yaw: 0 }), [])
  assert.ok(validate({ y: 2 }).length)
  assert.ok(validate({ x: 1 }).length)
  assert.ok(validate({ x: 1, y: 2, yaw: 'north' }).length)
})

test('RSI binds the six decisions and read-only experience to the identified body', async t => {
  const root = mkdtempSync(join(tmpdir(), 'rsi-tools-'))
  t.after(() => rmSync(root, { recursive: true, force: true }))
  const experienceFile = join(root, 'experience.txt')
  writeFileSync(experienceFile, 'Change viewpoint when the handle is occluded.')
  const tools = new Map(), hooks = new Map(), sections = []
  const agent = { session: { id: 'test' }, ctx: {
    effect: fn => fn(), on: (name, handler) => hooks.set(name, handler),
    tools: { register: tool => tools.set(tool.name, tool), guard() {},
      restrict: filter => assert.deepEqual(filter.allow, []) },
    systemPrompt: { section: section => sections.push(section.text) },
  } }
  const body = { instance: 'one', embodiment: 'cobot-magic', guide: 'Two arms', sensors: ['head_camera'],
    joints: [], fixedBase: false, arms: ['L', 'R'], controls: {
      ...controls, navigate: { x: { type: 'number' }, y: { type: 'number' } },
    } }
  const events = []
  const pending = { id: 'job1', state: 'running' }
  const ego = { bindBody: async () => body,
    bodyFeedback: async () => ({ stamp: 1, grippers: { R_link6: { holding: false } } }),
    summary: async () => ({ cameraSnapshot: { t: 1 }, objects: [
      { id: 'object', observedAt: 1, position: [1.2, 1, 1], on: 'plate' },
      { id: 'plate', observedAt: 1, position: [1, 1, 1] },
    ] }),
    previewBlock: async actions => ({ checked: actions.map(a => a.action), feasible: true }),
    executeBlock: async (actions, key) => { events.push(['run', key, actions]); return pending },
    wait: async () => events.at(-1)[0] === 'cancel' ? { ...pending, state: 'stopped' } : pending,
    cancelBlock: async key => { events.push(['cancel', key]) },
  }
  apply({ ego, on: (event, handler) => hooks.set(event, handler) }, {
    maxModelCalls: 8, waitSeconds: 3, maxRisk: 0.35, experienceFile, memoryDirectory: root,
  })
  await hooks.get('agent/created')({ agent })
  const expected = JSON.parse(readFileSync(new URL('../../tests/expected/doro-native-tools.json', import.meta.url)))
  assert.deepEqual([...tools.keys()].sort(), expected.tools)
  const plan = tools.get('Plan')
  assert.deepEqual(Object.keys(plan.parameters.properties).sort(), expected.planParameters)
  assert.match(sections.join(''), /occluded/)
  assert.match(sections.join(''), /head_camera/)
  assert.match(sections.join(''), /成功后主动 Reflect/)
  const emit = (type, data) => hooks.get('session/event')(agent.session, { type, data })
  emit('turn/start', { turn: 1 })
  const exec = { agent, concludeTurn() {} }
  const crossing = [{ action: 'gripper', arm: 'R', mode: 'open' }, { action: 'navigate', x: 1, y: 1 },
    { action: 'gripper', arm: 'R', mode: 'close' }]
  const placed = { kind: 'placed', target: 'object', support: 'plate', arm: 'R' }
  emit('assistant/message', { step: 1, message: { content: [{ type: 'tool-call', id: 'route', name: 'Plan' }] } })
  const rejected = await plan.execute({ actions: crossing, expected: 'Deliver then pick.', verify: placed }, exec)
  assert.equal(rejected.feasible, false)
  emit('tool/result', { step: 1, message: { toolCallId: 'route', content: [{ type: 'text', text: JSON.stringify(rejected) }] } })
  const recalled = await tools.get('Explore').execute({ memoryStep: 1, strategy: 'Split the delivery.', check: 'Verify support.' }, exec)
  assert.equal(recalled.fromMemory.tool, 'Plan')
  assert.equal(JSON.parse(recalled.fromMemory.content[0].text).reason, rejected.reason)
  assert.equal((await tools.get('Execute').execute({ actions: crossing, verify: placed }, exec)).state, 'rejected')
  assert.equal(events.length, 0)
  assert.equal((await plan.execute({ actions: crossing, expected: 'Travel with empty hand.' }, exec)).feasible, true)
  const repeatOpen = [crossing[0], crossing[2], ...crossing]
  assert.equal((await plan.execute({ actions: repeatOpen, expected: 'Release then travel.' }, exec)).feasible, false)
  const observed = await tools.get('Observe').execute({ source: 'state', verify: placed }, exec)
  assert.equal(observed.evidence.status, 'met')
  const actions = [{ action: 'gripper', arm: 'R', mode: 'open' },
    { action: 'move_tcp', arm: 'R', frame: 'base', position: [0.4, -0.2, 0.8], orientation: [1, 0, 0, 0] }]
  assert.equal((await tools.get('Execute').execute({ actions }, exec)).state, 'stopped')
  assert.equal(events.length, 2)
  assert.deepEqual(events[0][2], actions)
  assert.deepEqual(events[1], ['cancel', events[0][1]])
  assert.equal((await plan.execute({ actions, expected: 'hand above cup' }, exec)).feasible, true)
  const step = number => emit('assistant/message', { step: number, message: { content: [] } })
  const verify = { kind: 'surface_contact' }
  step(2)
  await plan.execute({ actions, expected: 'Measured contact.', verify }, exec)
  step(3)
  const inherited = await tools.get('Execute').execute({ actions }, exec)
  assert.equal(inherited.planStep, 2)
  assert.deepEqual(inherited.verify, verify)
  assert.equal(inherited.evidence.status, 'unknown')
  step(4)
  const repeated = await tools.get('Execute').execute({ actions, verify }, exec)
  assert.equal(repeated.noNewEvidence, true)
  assert.equal(repeated.planStep, undefined)
  step(5)
  await plan.execute({ actions, expected: 'Measured contact.', verify }, exec)
  step(6)
  const different = await tools.get('Execute').execute({ actions: [...actions].reverse() }, exec)
  assert.equal(different.verify, undefined)
  assert.equal(different.planStep, undefined)
  assert.equal(different.noNewEvidence, undefined)
  await assert.rejects(tools.get('Reflect').execute({ evidence: 'empty', conclusion: 'adjust' }, exec), /Execute result/)
  const exit = await tools.get('Exit').execute({ reason: 'gave_up', summary: 'Handle inaccessible.' }, exec)
  assert.equal(exit.reason, 'gave_up')
  assert.equal(readFileSync(experienceFile, 'utf8'), 'Change viewpoint when the handle is occluded.')
})

test('Ego checks preserve occlusion, pose uncertainty and hand identity', () => {
  const body = { stamp: 12, grippers: { gripper: { holding: true } }, tcpInBase: { p: [1, 0, 1] } }
  const target = { id: 'bowl', position: [2, 4, 1], observedAt: 12, uncertaintyM: 0.01, on: 'tray' }
  const support = { ...target, id: 'tray' }
  const state = { self: { x: 2, y: 3, yawDeg: 90 }, cameraSnapshot: { t: 12 }, objects: [target, support] }
  const aligned = { kind: 'aligned', target: 'bowl', toleranceM: 0.05 }
  assert.equal(measure(aligned, state, body, 12, 5).status, 'met')
  assert.equal(measure({ ...aligned, offset: [.12, 0, 0] }, state, body).status, 'not_met')
  assert.equal(measure({ ...aligned, offset: [.05, 0, 0] }, state, body).status, 'unknown')
  assert.equal(measure(aligned, { ...state, cameraSnapshot: { t: 14 } }, body).status, 'unknown')
  assert.equal(measure(aligned, state, { ...body, stamp: 18 }, 0, 5).status, 'unknown')
  assert.equal(measure({ kind: 'holding', target: 'bowl' }, state, body).status, 'unknown')
  assert.equal(measure({ kind: 'holding', arm: 'L' }, state, body).status, 'unknown')
  assert.equal(measure({ kind: 'holding', target: 'cup' }, { ...state, self: { holding: 'bowl' } }, body).status, 'not_met')
  const placed = { ...aligned, kind: 'placed', support: 'tray' }
  assert.equal(measure(placed, state, body).status, 'not_met')
  assert.equal(measure(placed, state, { ...body, grippers: { gripper: { holding: false } } }).status, 'met')
  const handOpen = { ...body, grippers: { gripper: { holding: false } } }
  const atEdge = { ...state, objects: [{ ...target, position: [2.3, 4, 1] }, support] }
  assert.equal(measure(placed, atEdge, handOpen).status, 'not_met')
  assert.equal(measure({ kind: 'placed', target: target.id, support: support.id }, atEdge, handOpen).status, 'met')
  assert.equal(measure({ kind: 'surface_contact' }).status, 'unknown')
  assert.throws(() => validateCheck({ ...aligned, offset: [0, 0] }), /three/)
})

test('Reflect selects confirmed blocks and Plan binds each stage to current measurements only in this turn', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'doro-skill-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const tools = new Map(), hooks = new Map(), executed = [], previews = []
  const agent = { session: { id: 'two-turns' }, ctx: {
    effect: fn => fn(), on: (name, callback) => hooks.set(name, callback),
    tools: { register: tool => tools.set(tool.name, tool), guard() {}, restrict() {} }, systemPrompt: { section() {} },
  } }
  const feedback = { stamp: 1, grippers: { R_link6: { holding: true } } }
  const ego = {
    bindBody: async () => ({ embodiment: 'cobot-magic', guide: 'Two arms', arms: ['R'], sensors: [], joints: [], controls }),
    previewBlock: async actions => { previews.push(actions); return { feasible: true } },
    executeBlock: async actions => { executed.push(actions); return { state: 'succeeded', postcondition: { completed: actions.length, bodyFeedback: feedback } } },
  }
  apply({ ego, on: (event, callback) => hooks.set(event, callback) }, { maxModelCalls: 60, waitSeconds: 3, memoryDirectory: directory })
  await hooks.get('agent/created')({ agent })
  const emit = (type, data) => hooks.get('session/event')(agent.session, { type, data })
  let step = 0
  async function call(name, args) {
    const id = 'call-' + ++step
    emit('assistant/message', { step, message: { content: [{ type: 'tool-call', name, id, arguments: JSON.stringify(args) }] } })
    const result = await tools.get(name).execute(args, { agent, concludeTurn() {} })
    emit('tool/result', { step, message: { toolCallId: id, content: [{ type: 'text', text: JSON.stringify(result) }] } })
    return result
  }
  emit('turn/start', { turn: 1 })
  const verify = { kind: 'holding', arm: 'R' }
  const pose = { action: 'move_tcp', arm: 'R', frame: 'base', position: [.2, .3, .4], orientation: [1, 0, 0, 0] }
  const close = { action: 'gripper', arm: 'R', mode: 'close' }
  const first = await call('Execute', { actions: [pose, close], verify })
  const second = await call('Execute', { actions: [pose], verify })
  const distill = { name: 'grasp-and-carry', when: 'Right hand can reach a visible part.', steps: [first.step, second.step] }
  const review = { evidence: 'Measured load after both blocks.', conclusion: 'Check holding before carrying.', distill }
  const saved = await call('Reflect', review)
  assert.deepEqual(saved.taskSkill.stages.map(s => s.parameters), Array(2).fill(['1.move_tcp.position', '1.move_tcp.orientation']))
  assert.equal((await call('Reflect', review)).taskSkill, undefined)
  const expected = 'Hand moves above the second part.'
  const skill = { name: distill.name, stage: 1 }
  await assert.rejects(call('Plan', { skill, expected }), /one current value/)
  await assert.rejects(call('Plan', { skill: { ...skill, values: [[1, 2], pose.orientation] }, expected }), /3 finite components/)
  await assert.rejects(call('Plan', { skill, actions: [close], expected }), /exactly one/)
  const target = [.4, .1, .5], values = [target, pose.orientation]
  const rebound = await call('Plan', { skill: { ...skill, values }, expected, verify })
  assert.deepEqual(previews.at(-1), [{ ...pose, position: target }, close])
  assert.equal(executed.length, 2)
  await call('Execute', { planStep: rebound.step })
  assert.deepEqual(executed[2], previews.at(-1))
  await assert.rejects(call('Execute', { planStep: rebound.step }), /latest feasible/)
  await call('Plan', { skill: { ...skill, stage: 2, values }, expected, verify })
  assert.deepEqual(previews.at(-1), [{ ...pose, position: target }])
  emit('turn/start', { turn: 2 })
  await assert.rejects(call('Plan', { skill: { ...skill, values }, expected }), /in this task/)
  await assert.rejects(call('Reflect', { ...review, memoryStep: first.step }), /Execute result from this task/)
})

test('distance improvement must exceed uncertainty and repeat hints require comparable evidence', () => {
  const point = distanceM => ({ status: 'not_met', distanceM, errorM: .02 })
  assert.equal(movementResult(point(.4), point(.1)).status, 'met')
  assert.equal(movementResult(point(.1), point(.4)).status, 'not_met')
  assert.equal(movementResult(point(.13), point(.1)).status, 'unknown')
  assert.equal(unchangedEvidence(point(.4), point(.39)), true)
  assert.equal(unchangedEvidence(point(.4), point(.2)), false)
  assert.equal(unchangedEvidence({ status: 'unknown', reason: 'occluded' }, { status: 'unknown', reason: 'stale' }), false)
})

test('a printed transfer replays observed RGB-D decisions and sends its checked primitives exactly once', async () => {
  const { buildDecisions } = await import('../packages/dsh-bundle-rsi/decisions.js')
  const fixture = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/print-transfer.json', import.meta.url)))
  const body = { embodiment: 'steward-bot', printGrid: true, guide: 'Sliding arm', arms: [], sensors: [],
    controls: { navigate: { alignment: { type: 'string' } }, gripper: { expect: { type: 'string' } }, turn_wrist: {} },
    joints: Object.entries({ reach: [.05, .70], lift: [0, 1.4], wrist_yaw: [-3.14, 3.14], wrist_roll: [-3.14, 3.14] })
      .map(([id, [lo, hi]]) => ({ id, limits: { lo, hi } })) }
  let reads = 0
  let currentView = fixture.openView
  let holding = false
  const blocks = []
  const ego = { printGrid: async () => reads++ ? currentView : fixture.firstView,
    summary: async () => ({ self: fixture.self }),
    bodyFeedback: async () => ({ tcpInBase: { p: [.36, 0, .8] }, joints: { reach: .1, lift: .8 }, grippers: { gripper: { holding } } }),
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async actions => { blocks.push(actions); return { state: 'succeeded', postcondition: {} } } }
  const task = { step: 1, calls: 1, observations: new Map(), rejectedPlans: 0, feedbackStep: null }
  const tools = new Map(buildDecisions(ego, actionFields(body), task, { maxModelCalls: 100 }, body).map(tool => [tool.name, tool]))
  const [inspect, plan, execute, reflect] = fixture.trace.map(name => tools.get(name))
  const exec = { concludeTurn() {} }
  const seen = await inspect.execute({ strategy: 'Read the lid', check: 'Print and table',
    printGrid: { side: fixture.side, widthM: fixture.widthM } }, exec)
  assert.equal(seen.grid.status, fixture.expected.initial)
  assert.deepEqual(seen, JSON.parse(JSON.stringify(seen)))
  task.step++
  const proposed = await plan.execute({ transfer: { operation: 'uncover' }, expected: 'Lid parked' }, exec)
  assert.deepEqual(proposed, JSON.parse(JSON.stringify(proposed)))
  assert.deepEqual(proposed.actions.filter(a => a.expect).map(a => a.expect), fixture.expected.handChecks)
  assert.equal(blocks.length, 0)
  task.step++
  const moved = await execute.execute({ planStep: proposed.step, verify: { kind: 'placed', target: 'lid', support: 'table' } }, exec)
  assert.equal(moved.nextDecision, 'Reflect')
  assert.deepEqual(blocks, [proposed.actions])
  await assert.rejects(execute.execute({ planStep: proposed.step }, exec), /latest feasible/)
  task.lastExecuteStep = task.step
  task.observations.set(task.step, { tool: 'Execute', status: 'completed', content: [] })
  task.step++
  const checked = await reflect.execute({ evidence: 'Hand opened', conclusion: 'Inspect exposed print' }, exec)
  assert.equal(checked.grid.status, fixture.expected.after)
  assert.equal(reads, 2)
  assert.equal(blocks.length, fixture.expected.executeCount)

  task.step++
  const tilePlan = await plan.execute({ transfer: { operation: 'next' }, expected: 'Place the next tile' }, exec)
  assert.ok(tilePlan.feasible)
  task.step++
  await execute.execute({ planStep: tilePlan.step }, exec)
  task.observations.set(task.step, { tool: 'Execute', status: 'completed', content: [] })
  currentView = { ...currentView, tiles: currentView.tiles.map(tile =>
    tile.row === tilePlan.transfer.cell[0] && tile.col === tilePlan.transfer.cell[1]
      ? { ...tile, source: tilePlan.transfer.target, turnDeg: 0 } : tile) }
  task.step++
  const spec = { name: 'place-face-up', when: 'Reliable exposed print and an empty target', steps: [task.step - 1] }
  const next = await reflect.execute({ prepareNext: true, evidence: 'Confirm the released image', conclusion: 'Prepare another transfer', distill: spec }, exec)
  assert.equal(next.placement, 'aligned')
  assert.equal(next.nextDecision, 'Execute')
  assert.equal(next.readyPlan.step, task.step)
  assert.notDeepEqual(next.readyPlan.transfer.cell, tilePlan.transfer.cell)
  assert.equal(blocks.length, 2)
  assert.deepEqual(next.taskSkill.stages, [{ stage: 1, executeStep: spec.steps[0], parameters: [], transfer: { operation: 'next' }, variant: 'place' }])
  task.step++
  await execute.execute({ planStep: next.readyPlan.step }, exec)
  assert.deepEqual(blocks[2], next.readyPlan.actions)

  task.step++
  await inspect.execute({ strategy: 'Recheck', check: 'Positions', printGrid: { side: fixture.side, widthM: fixture.widthM } }, exec)
  task.step++
  const stale = await plan.execute({ transfer: { operation: 'next' }, expected: 'Place a tile' }, exec)
  holding = true
  task.step++
  const refused = await execute.execute({ planStep: stale.step }, exec)
  assert.equal(refused.state, 'rejected')
  assert.equal(refused.nextDecision, 'Reflect')
  assert.equal(refused.postcondition.completed, 0)
  assert.equal(blocks.length, 3)
  task.observations.set(task.step, { tool: 'Execute', status: 'completed', content: [] })
  holding = false
  const rejectedStep = task.step++
  const rejected = await reflect.execute({ evidence: 'Hand changed', conclusion: 'Look again',
    distill: { ...spec, name: 'invalid', steps: [spec.steps[0], rejectedStep] } }, exec)
  assert.match(rejected.skillIssue, /no confirmed outcome/)
  assert.equal(task.skills.has('invalid'), false)
  task.step++
  await inspect.execute({ strategy: 'Measure', check: 'Inspect candidates', printGrid: { side: fixture.side, widthM: fixture.widthM } }, exec)
  task.step++
  const reuse = await plan.execute({ skill: { name: spec.name }, expected: 'Place another face-up tile' }, exec)
  assert.equal(reuse.feasible, true)
  assert.notDeepEqual(reuse.transfer.cell, tilePlan.transfer.cell)
  assert.deepEqual(reuse.actions, next.readyPlan.actions)
  currentView = { ...currentView, tiles: [], plainFaces: [{ source: [.15, -.1, .756] }] }
  task.step++
  await inspect.execute({ strategy: 'Measure again', check: 'Check face', printGrid: { side: fixture.side, widthM: fixture.widthM } }, exec)
  task.step++
  const mismatch = await plan.execute({ skill: { name: spec.name }, expected: 'Place a face-up tile' }, exec)
  assert.equal(mismatch.feasible, false)
  assert.match(mismatch.reason, /different transfer/)
  await assert.rejects(execute.execute({ planStep: reuse.step }, exec), /latest feasible/)
  assert.equal(blocks.length, 3)

  task.step++
  const turnOver = await plan.execute({ transfer: { operation: 'next' }, expected: 'Expose the plain tile' }, exec)
  task.step++
  const flipped = await execute.execute({ planStep: turnOver.step }, exec)
  task.observations.set(flipped.step, { tool: 'Execute', status: 'completed', content: [] })
  const exposed = { source: currentView.plainFaces[0].source, row: 1, col: 1, score: .9, margin: .3, turnDeg: 90 }
  currentView = { ...currentView, plainFaces: [], tiles: [exposed] }
  task.step++
  const learned = await reflect.execute({ evidence: 'Print found at the flipped position', conclusion: 'Match before moving it',
    distill: { name: 'flip-then-place', when: 'A plain face is visible', steps: [flipped.step, spec.steps[0]] } }, exec)
  assert.deepEqual(learned.taskSkill.stages.map(s => s.variant), ['flip', 'place'])
  task.step++
  const placeExposed = await plan.execute({ skill: { name: 'flip-then-place', stage: 2 }, expected: 'Fill the newly matched cell' }, exec)
  assert.equal(placeExposed.feasible, true)
  assert.deepEqual(placeExposed.transfer.cell, [exposed.row, exposed.col])
  assert.equal(blocks.length, 4)
})

test('Plan uses a plain visible face for a flip and omits cells with ambiguous print matches', async () => {
  const { previewTransfer } = await import('../packages/dsh-bundle-rsi/transfer.js')
  const grid = { side: 2, pitchM: .05, referenceSampleAt: [0, 0, .81], tiles: [
    { row: 0, col: 1, source: [.15, .25, .76], turnDeg: 90, score: .9, margin: -.03 },
  ], plainFaces: [{ source: [.15, -.1, .756], interiorColors: 2 }] }
  const room = { board: [.3, 0, .756], tableZ: .75, headingDeg: 90 }
  const body = { controls: { turn_wrist: { durationS: { type: 'number' } } },
    joints: Object.entries({ reach: [.05,.7], wrist_roll: [-Math.PI,Math.PI], wrist_yaw: [-3.1,3.1] })
      .map(([id,[lo,hi]]) => ({ id, limits: { lo, hi } })) }
  const feedback = { tcpInBase: { p: [.36, 0, .8] }, joints: { reach: .1, lift: .8 }, grippers: {} }
  const checked = []
  const result = await previewTransfer({ operation: 'next' }, grid, room, body, feedback, async actions => {
    checked.push(actions)
    return { feasible: checked.length === 2 }
  })
  assert.equal(checked.length, 2)
  assert.deepEqual(result.actions, checked[1])
  assert.deepEqual(result.transfer.source, grid.plainFaces[0].source)
  assert.deepEqual(result.transfer.target, result.transfer.source)
  assert.equal(result.transfer.flip, true)
  assert.equal(result.actions.find(a => a.axis === 'wrist_roll' && a.radians > 0).radians, Math.PI)
  await assert.rejects(previewTransfer({ operation: 'next' }, { ...grid, plainFaces: [] }, room, body, feedback,
    () => assert.fail('ambiguous tile must not move')), /No unobstructed/)
})

test('a stationary rim sends a mistaken grasp to a staging point before another pour attempt', async () => {
  const { buildDecisions } = await import('../packages/dsh-bundle-rsi/decisions.js')
  const fixture = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/print-transfer.json', import.meta.url)))
  const lid = fixture.firstView.referenceSampleAt
  const rim = [lid[0], lid[1], lid[2] - .009]
  const view = { ...fixture.firstView, observedRims: [rim], tiles: [
    { row: 0, col: 0, source: [rim[0],rim[1],rim[2]-.04], score: .9, margin: .4, turnDeg: 0 },
  ] }
  const body = { embodiment: 'steward-bot', guide: 'Sliding arm', printGrid: true, arms: [], sensors: [],
    controls: { navigate: { alignment: { type: 'string' } }, gripper: { expect: { type: 'string' } }, set_lift: { durationS: { type: 'number' } }, turn_wrist: { durationS: { type: 'number' } } },
    joints: Object.entries({ reach: [.05,.70], lift: [0,1.3], wrist_roll: [-Math.PI,Math.PI], wrist_yaw: [-3.1,3.1] })
      .map(([id,[lo,hi]]) => ({ id, limits: { lo, hi } })) }
  let holding = false
  const robot = { printGrid: async () => view, summary: async () => ({ self: fixture.self }),
    bodyFeedback: async () => ({ tcpInBase: { p: [.36,0,.8] }, joints: { reach: .1, lift: .8 }, grippers: { gripper: { holding } } }),
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async actions => {
      holding = actions.findLast(a => a.action === 'gripper')?.mode === 'close'
      return { state: 'succeeded', postcondition: {} }
    } }
  const task = { step: 1, calls: 1, observations: new Map(), rejectedPlans: 0, feedbackStep: null }
  const tools = new Map(buildDecisions(robot, actionFields(body), task, { maxModelCalls: 100 }, body).map(t => [t.name,t]))
  const exec = { concludeTurn() {} }
  const explore = await tools.get('Explore').execute({ strategy: 'Measure the rim', check: 'Rim height', printGrid: { side: 3, widthM: .172 } }, exec)
  assert.ok(explore.workspace)
  const decant = { transfer: { operation: 'decant' }, expected: 'Observe a lifted rim' }
  task.step++
  const probe = await tools.get('Plan').execute(decant, exec)
  assert.equal(probe.transfer.phase, 'test_lift')
  assert.equal(Object.hasOwn(probe, 'pendingPour'), false)
  assert.equal(probe.actions.filter(a => a.axis === 'wrist_roll').every(a => a.radians === 0), true)
  task.step++
  await tools.get('Execute').execute({ planStep: probe.step }, exec)
  task.observations.set(task.step, { tool: 'Execute', status: 'completed', content: [] })
  task.step++
  const review = await tools.get('Reflect').execute({ evidence: 'Compare rim', conclusion: 'Watch for lift' }, exec)
  assert.equal(review.rimRiseM, 0)
  assert.equal(review.continuation, 'clear_tile')
  task.step++
  const stage = await tools.get('Plan').execute(decant, exec)
  assert.equal(stage.transfer.phase, 'clear_tile')
  assert.equal(stage.actions.some(a => a.axis === 'wrist_roll'), false)
  assert.equal(stage.actions.find(a => a.action === 'gripper').expect, 'empty')
})

test('toy alignment replays both measured offsets and invalidates a changed exposure or grasp', async () => {
  const views = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/toy-alignment.json', import.meta.url)))
  const body = { embodiment: 'steward-bot', guide: 'Sliding arm', arms: [], sensors: ['head_camera'],
    objectLandmarks: true, feedbackSignals: { cameraFrames: ['head_camera'] },
    controls: { navigate: { alignment: { type: 'string' } }, gripper: { expect: { type: 'string' } },
      turn_wrist: { axis: { type: 'string', enum: ['wrist_yaw', 'wrist_roll'] } } },
    joints: Object.entries({ reach: [0, .7], lift: [0, 1.4], wrist_yaw: [-Math.PI, Math.PI], wrist_roll: [-Math.PI, Math.PI] })
      .map(([id, [lo, hi]]) => ({ id, limits: { lo, hi } })) }
  const task = { calls: 0, step: 0, observations: new Map(), rejectedPlans: 0 }
  let snapshotId = 12, stamp, holding = true, motions = 0
  const state = () => ({ cameraSnapshot: { id: snapshotId, t: stamp }, self: { x: 0, y: 0, yawDeg: 0 } })
  const ego = { summary: async () => state(),
    bodyFeedback: async () => ({ grippers: { hand: { holding } }, joints: { lift: .7, reach: .45 } }),
    observe: async () => ({ camera: 'head_camera', t: stamp, snapshotId, objects: [] }),
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async () => { motions++; return { state: 'succeeded', postcondition: {} } } }
  const tools = new Map(buildDecisions(ego, actionFields(body), task, { maxModelCalls: 500 }, body).map(t => [t.name, t]))
  const exec = { agent: { ctx: { get() {}, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } },
    session: { requestHeader: () => ({ config: {} }) } } }
  const call = (tool, args) => tools.get(tool).execute(args, exec)
  const observe = () => call('Observe', { source: 'sensors', camera: 'head_camera' })
  for (const [i, { step, t, observedPoint, targetPoint, clearanceZ, expectedDeltaMm }] of views.entries()) {
    task.step = step
    stamp = t
    holding = true
    const view = await observe()
    const alignLandmark = { observationStep: view.observationStep, observedPoint, targetPoint, clearanceZ }
    assert.equal(view.observationStep, step)
    const schema = tools.get('Plan').parameters.properties.alignLandmark
    assert.equal(schema.properties.observationStep.type, 'integer')
    assert.ok(schema.required.includes('observationStep'))
    const plan = () => call('Plan', { alignLandmark, expected: 'Wheel over hole.' })
    task.step++
    const ready = await plan()
    assert.equal(ready.feasible, true)
    assert.deepEqual(ready.landmarkTranslationM.map(d => Math.round(d * 10000) / 10), expectedDeltaMm)
    assert.ok(ready.actions.every(a => !['turn_wrist', 'gripper'].includes(a.action)))
    if (i === 0) snapshotId++ // A new capture can have the same simulation time.
    else holding = false
    task.step++
    assert.equal((await call('Execute', { planStep: ready.step })).state, 'rejected')
    assert.equal((await plan()).feasible, false)
  }
  assert.equal(motions, 0)
  holding = true
  const reference = (await observe()).observationStep
  const explore = spec => call('Explore', { strategy: 'Inspect the endpoints.', check: 'Read the directed geometry.', ...spec })
  const screwEntry = { observationStep: reference, head: [.01, 0, 1], tip: [.01, 0, 1.02], entry: [0, 0, 1] }
  const seat = (await explore({ screwEntry })).screwEntry
  assert.equal(seat.tipOffsetXYMm, 10)
  assert.ok(Math.abs(seat.tipAboveRimMm - 20) < 1e-9)
  assert.equal(seat.tiltFromDownDeg, 180)
  assert.equal(seat.fastening, 'unverified')
  const shaft = { observationStep: reference, tail: [0, 0, 0], tip: [.1, 0, 0], baseHeadingDeg: 0 }
  const held = (await explore({ rollSetup: shaft })).rollSetup
  assert.equal(held.tiltFromDownDeg, 90)
  assert.equal(held.setup, undefined)
  holding = false
  const { setup } = (await explore({ rollSetup: shaft })).rollSetup
  assert.equal(setup.beforeClose.wrist_roll, 0)
  assert.equal(Math.abs(setup.beforeClose.wrist_yaw), Math.PI / 2)
  assert.deepEqual(Object.keys(setup.afterLift), ['wrist_roll'])
  for (const baseHeadingDeg of [-135, 0, 70, 180]) {
    for (const tip of [[.1, .04, 0], [-.1, -.04, 0], [.08, -.03, .06], [.04, .07, -.05]]) {
      const { setup } = (await explore({ rollSetup: { ...shaft, baseHeadingDeg, tip } })).rollSetup
      const axisYaw = baseHeadingDeg * Math.PI / 180 + setup.beforeClose.wrist_yaw
      const roll = setup.afterLift.wrist_roll
      // Vertical component of the measured shaft after rotation about the horizontal wrist axis.
      const rotatedZ = tip[2] * Math.cos(roll) + Math.sin(roll) * (Math.cos(axisYaw) * tip[1] - Math.sin(axisYaw) * tip[0])
      assert.ok(Math.abs(rotatedZ + Math.hypot(...tip)) < 1e-9)
    }
  }
  holding = true
  const { observedPoint, targetPoint, clearanceZ } = views[1]
  task.step++
  const plan = await call('Plan', { expected: 'Hover.', alignLandmark: { observationStep: reference, observedPoint, targetPoint, clearanceZ } })
  task.step++
  assert.equal((await call('Execute', { planStep: plan.step })).state, 'succeeded')
  assert.equal(motions, 1)
  assert.equal((await explore({ screwEntry })).screwEntry.status, 'unknown')
  assert.equal((await explore({ rollSetup: shaft })).rollSetup.status, 'unknown')
})

test('release requests a later exposure and alternative grasp and docking choices remain read-only', async () => {
  const trace = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/toy-release.json', import.meta.url)))
  const body = { embodiment: 'steward-bot', guide: 'Slide', arms: [], sensors: ['head_camera'],
    objectLandmarks: true, refreshCamera: true, feedbackSignals: { cameraFrames: ['head_camera'] },
    controls: { navigate: { alignment: { type: 'string' } }, set_lift: { metres: { type: 'number' } },
      gripper: { mode: { type: 'string', enum: ['open', 'close'] }, expect: { type: 'string', required: false } },
      turn_wrist: { axis: { type: 'string', enum: ['wrist_yaw', 'wrist_roll'] } } },
    joints: ['wrist_yaw', 'wrist_roll'].map(id => ({ id, limits: { lo: -Math.PI, hi: Math.PI } })) }
  const task = { calls: 0, step: trace.releaseStep, observations: new Map(), rejectedPlans: 0 }
  let holding = true, executions = 0, elapsed = 0
  let { t: stamp, snapshotId } = trace.exposures[0]
  assert.deepEqual(trace.exposures[0], trace.exposures[1])
  const captureRequests = [], navigation = []
  const hand = () => ({ stamp, joints: { wrist_yaw: 0, wrist_roll: 0 }, grippers: { gripper: { holding, holdingHandle: false } } })
  const horizontalRegion = { ends: [{ mapM: [0, 0, 1] }, { mapM: [.18, 0, 1] }], clipped: false }
  const ego = { summary: async () => ({ cameraSnapshot: { id: snapshotId, t: stamp }, self: { yawDeg: 0 }, objects: [] }),
    bodyFeedback: async () => hand(), executeBlock: async () => {
      executions++; holding = false
      return { state: 'succeeded', finished: stamp, postcondition: { handSamples: [trace.handSample], bodyFeedback: hand() } }
    },
    previewBlock: async ([action]) => { navigation.push(action); return action.x < 0 ? { feasible: false, reason: 'collision' } : { feasible: true } },
    observe: async (_signal, camera, refresh) => {
      captureRequests.push(refresh)
      if (refresh) { snapshotId++; stamp += elapsed }
      return cameraObjects({ camera, t: stamp, snapshotId, ...(refresh && { elapsedSinceSnapshotS: elapsed }),
        surfaceLandmarks: { regions: [trace.bodyRegion, horizontalRegion, { ...horizontalRegion, clipped: true }] } })
    } }
  const tools = new Map(buildDecisions(ego, actionFields(body), task, { maxModelCalls: 200 }, body).map(t => [t.name, t]))
  const exec = { agent: { ctx: { get() {}, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } },
    session: { requestHeader: () => ({ config: {} }) } } }
  const call = (tool, args) => tools.get(tool).execute(args, exec)
  const release = await call('Execute', { actions: [{ action: 'set_lift', metres: .8 }, { action: 'gripper', mode: 'open' }], verify: trace.placed })
  assert.equal(release.evidence.status, 'unknown')
  assert.equal(release.nextDecision, 'Observe')
  assert.equal(task.executions.get(trace.releaseStep).confirmed, false)
  const observe = () => { task.step++; return call('Observe', { source: 'sensors', camera: 'head_camera' }) }
  assert.equal((await observe()).elapsedSinceSnapshotS, 0)
  elapsed = 1.5
  assert.equal((await observe()).releaseStep, trace.releaseStep)
  const view = await observe()
  assert.deepEqual(captureRequests, [true, true, false])
  assert.equal(view.objects[0].regionIndex, 0)
  assert.equal(view.objects[0].id, 'camera:1')
  assert.ok(!('surfaceLandmarks' in view))
  const explore = spec => call('Explore', { strategy: 'Compare grips or stations.', check: 'Check axis tilt or collision.', ...spec })
  const sideRoll = { observationStep: view.observationStep, regionIndex: 0, rollDeg: 90, baseHeadingDeg: 0 }
  const bodyAxis = (await explore({ sideRoll })).sideRoll
  assert.ok(bodyAxis.visibleTiltFromHorizontalDeg > 65 && bodyAxis.visibleTiltFromHorizontalDeg < 67)
  const flat = (await explore({ sideRoll: { ...sideRoll, regionIndex: 1 } })).sideRoll
  assert.ok(flat.alternatives[0].projectedTiltFromHorizontalDeg < .001)
  assert.ok(flat.alternatives[1].projectedTiltFromHorizontalDeg > 89.999)
  assert.equal((await explore({ sideRoll: { ...sideRoll, regionIndex: 2 } })).sideRoll.status, 'unknown')
  holding = true
  const held = (await explore({ sideRoll: { ...sideRoll, regionIndex: 1 } })).sideRoll
  assert.equal(held.stage, 'held')
  assert.equal(held.projectedTiltFromHorizontalDeg, 0)
  assert.equal(held.alternatives, undefined)
  snapshotId++
  assert.equal((await explore({ sideRoll })).sideRoll.status, 'unknown')
  const first = { x: -.1, y: .5, yaw: 1 }, second = { x: .4, y: .4, yaw: 0 }
  const comparison = (await explore({ approachPair: { first, second } })).approachPair
  assert.deepEqual(comparison.alternatives.map(a => a.feasible), [false, true])
  assert.equal(comparison.alternatives[0].reason, 'collision')
  assert.ok((await explore({ approachPair: { first, second: first } })).approachPair.issue)
  assert.equal(navigation.length, 2)
  assert.equal(executions, 1)
})

const fitTrace = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/toy-fit.json', import.meta.url)))
const fitSettings = { clearanceM: .24, toleranceM: .0006, releaseGapM: .002, dwellS: .4 }
const slide = { metres: { type: 'number' }, toleranceM: { type: 'number', maximum: .01, required: false },
  holdS: { type: 'number', maximum: 5, required: false } }
const fitBody = { embodiment: 'steward-bot', guide: 'Slide', arms: [], sensors: ['head_camera', 'hand_camera'],
  objectLandmarks: true, assemblyMeasurements: true, refreshCamera: true,
  feedbackSignals: { cameraFrames: ['head_camera', 'hand_camera'] },
  controls: { navigate: { alignment: { type: 'string' } }, set_lift: slide, extend: slide,
    gripper: { mode: { type: 'string', enum: ['open', 'close'] }, expect: { type: 'string', required: false } },
    turn_wrist: { axis: { type: 'string', enum: ['wrist_yaw', 'wrist_roll'] } } },
  joints: [['lift', 0, 1.3], ['reach', .05, .7], ['wrist_yaw', -Math.PI, Math.PI], ['wrist_roll', -3.2, 3.2]]
    .map(([id, lo, hi]) => ({ id, limits: { lo, hi } })) }

test('a later placement can confirm the recorded release after withdrawal, until the next grasp', async () => {
  const task = { calls: 0, step: 0, observations: new Map() }
  const verify = { kind: 'placed', target: 'part', support: 'tray' }
  let stamp = 0, holding = true
  const feedback = () => ({ stamp, grippers: { gripper: { holding, holdingHandle: false } } })
  const ego = {
    summary: async () => ({ self: { holding: holding ? 'part' : null }, cameraSnapshot: { id: 1, t: stamp },
      objects: ['part', 'other', 'tray'].map(id => ({ id, observedAt: stamp, position: [0, 0, 1], on: 'tray' })) }),
    bodyFeedback: async () => feedback(),
    executeBlock: async ([action]) => {
      stamp++
      if (action.action === 'gripper') holding = action.mode === 'close'
      const handSamples = action.action === 'gripper' ? [{ actionIndex: 1, ...feedback() }] : []
      return { state: 'succeeded', finished: stamp, postcondition: { completed: 1, bodyFeedback: feedback(), handSamples } }
    },
  }
  const config = { maxModelCalls: 100, fit: fitSettings }
  const tools = new Map(buildDecisions(ego, actionFields(fitBody), task, config, fitBody).map(t => [t.name, t]))
  const call = (tool, args) => { task.step++; return tools.get(tool).execute(args, {}) }
  const released = await call('Execute', { actions: [{ action: 'gripper', mode: 'open' }], verify: { kind: 'holding' } })
  assert.equal(released.nextDecision, 'Observe')
  assert.equal(released.evidence.status, 'unknown')
  const review = { source: 'state', releaseStep: released.step, verify }
  assert.equal((await call('Observe', review)).evidence.status, 'unknown')
  await call('Execute', { actions: [{ action: 'extend', metres: .08 }] })
  assert.equal((await call('Observe', review)).releaseReview.status, 'confirmed')
  assert.equal(task.executions.get(released.step).confirmed, true)
  const other = await call('Observe', { ...review, verify: { ...verify, target: 'other' } })
  assert.equal(other.releaseReview.status, 'unverified')
  await call('Execute', { actions: [{ action: 'gripper', mode: 'close' }] })
  await assert.rejects(call('Observe', review), /latest releaseStep/)
})

test('a paired face remains upward and the measured wheel move rejects a stale exposure or missing rim', async () => {
  const { wheel, receiver, handBefore, baseBefore, stand } = fitTrace
  const frame = { step: 1, id: wheel.snapshotId, regions: wheel.regions }
  const state = { self: baseBefore, cameraSnapshot: { id: frame.id } }
  const preview = async () => ({ feasible: true })
  const context = { frame, state, body: fitBody, feedback: handBefore, settings: fitSettings }
  const roll = { operation: 'roll', observationStep: 1, regionIndex: 1, rollDeg: 90 }
  assert.equal(compareSideRoll(roll, frame, state, handBefore, fitBody.joints).status, 'upward_pair')
  assert.equal((await previewFit(roll, context, preview)).feasible, false)
  const pick = await previewFit({ operation: 'lift', observationStep: 1, regionIndex: 0 }, context, preview)
  assert.equal(pick.actions.find(a => a.mode === 'close').expect, 'holding')
  const seat = { operation: 'seat', observationStep: 4, regionIndex: 0, rimIndex: 1 }
  const next = { ...context, load: { ...pick.fit.load, frame }, feedback: stand.postcondition.bodyFeedback,
    frame: { step: 4, id: receiver.snapshotId, regions: receiver.regions } }
  assert.equal((await previewFit(seat, next, preview)).feasible, false)
  state.cameraSnapshot.id = receiver.snapshotId
  const placed = await previewFit(seat, next, preview)
  assert.deepEqual(placed.fit.targetM, wheel.regions[1].upRims[1].mapM)
  assert.deepEqual(placed.fit.reobservedM, receiver.regions[0].upRims[1].mapM)
  assert.equal(placed.actions.find(a => a.mode === 'open').expect, 'empty')
  const shiftedPair = structuredClone(wheel.regions[1])
  for (const rim of shiftedPair.upRims) rim.mapM[0] += .009
  next.frame.regions = [shiftedPair]
  assert.equal((await previewFit(seat, next, preview)).fit.pairedWithStep, 1)
  shiftedPair.upRims[0].mapM[0] -= .008
  const moved = await previewFit(seat, next, preview)
  assert.equal(moved.fit.pairedWithStep, undefined)
  assert.deepEqual(moved.fit.targetM, shiftedPair.upRims[1].mapM)
  assert.equal((await previewFit({ ...seat, rimIndex: 3 }, next, preview)).feasible, false)
  next.frame.regions = [wheel.regions[0]]
  assert.equal((await previewFit({ ...seat, rimIndex: undefined }, next, preview)).feasible, false)
})

test('shaft placement uses measured ends and refuses to invert a wide tip or park at a clipped edge', async () => {
  const { screw, handBefore, baseBefore, stand, support, wheel } = fitTrace
  const gripped = cameraObjects(fitTrace.gripped)
  const frame = { step: 1, id: 1, regions: [screw] }
  const state = { self: baseBefore, cameraSnapshot: { id: 1 } }
  const context = { frame, state, body: fitBody, feedback: handBefore, settings: fitSettings }
  const preview = async () => ({ feasible: true })
  const pick = { operation: 'stand', observationStep: 1, regionIndex: 0 }
  assert.equal((await previewFit(pick, context, preview)).feasible, false)
  const selected = { ...pick, tipEnd: screw.restingAxis.thinEnd }
  const { fit, actions } = await previewFit(selected, context, preview)
  assert.equal(actions.some(a => a.alignShaft), false)
  const body = { ...fitBody, controls: { ...fitBody.controls, turn_wrist: { alignShaft: { type: 'string' } } } }
  const servo = await previewFit(selected, { ...context, body }, preview)
  const align = servo.actions[servo.actions.findIndex(a => a.mode === 'close') - 1]
  assert.deepEqual(align, { action: 'turn_wrist', axis: 'wrist_yaw', radians: fit.load.wristYaw,
    alignShaft: fit.load.wristRoll > 0 ? 'wideLeft' : 'wideRight' })
  const shaft = shaftInHand(gripped, fit.load)
  assert.equal(shaft.status, 'measured')
  const [part] = gripped.objects
  const partial = structuredClone(gripped)
  for (const end of partial.objects[0].ends) delete end.widthM
  const measured = shaftInHand(partial, fit.load)
  assert.equal(measured.status, 'measured')
  assert.deepEqual(JSON.parse(JSON.stringify(measured)), measured)
  const offCentre = structuredClone(gripped)
  offCentre.pinch.mapM[0] += .025
  assert.equal(shaftInHand(offCentre, fit.load).status, 'unknown')
  offCentre.pinch.jawOpeningM = .078
  assert.equal(shaftInHand(offCentre, fit.load).status, 'measured')
  assert.equal(shaftInHand({ ...gripped, objects: [part, part] }, fit.load).status, 'unknown')
  const placement = { ...context, load: { ...fit.load, frame }, feedback: stand.postcondition.bodyFeedback,
    frame: { step: 4, id: 2, regions: [wheel.regions[0], { supportPatch: support }], shaft } }
  state.cameraSnapshot.id = 2
  const seat = { operation: 'seat', observationStep: 4, regionIndex: 0 }
  const placed = await previewFit(seat, placement, preview)
  assert.equal(placed.actions.find(a => a.axis === 'wrist_roll').radians, placed.fit.measuredTipCorrection.roll)
  placement.frame.shaft = { status: 'unknown' }
  assert.match((await previewFit(seat, placement, preview)).reason, /tip measurement/)
  const angle = shaft.pinch.baseYaw + placement.feedback.joints.wrist_yaw
  placement.frame.shaft = { ...shaft, high: [shaft.low[0] + .015 * Math.cos(angle),
    shaft.low[1] + .015 * Math.sin(angle), shaft.high[2]] }
  assert.match((await previewFit(seat, placement, preview)).reason, /roll axis/)
  placement.frame.shaft = { ...shaft, lowerWidthM: shaft.upperWidthM, upperWidthM: shaft.lowerWidthM }
  assert.equal((await previewFit(seat, placement, preview)).feasible, false)
  const park = { operation: 'park', observationStep: 4, pointM: [...support.outlineXYM[0], support.zM] }
  assert.equal((await previewFit(park, placement, preview)).feasible, false)
  const pointM = [...fitTrace.tool.regions[0].centreM.slice(0, 2), support.zM]
  assert.equal((await previewFit({ ...park, pointM }, placement, preview)).feasible, true)
})

test('head motion is relative to the visible wheel and needs one unambiguous match', () => {
  const { before, after } = fitTrace.offCentrePress
  const press = { head: before[0], frame: { regions: before }, step: 6 }
  assert.deepEqual(pressReview(press, after), { pressStep: 6, fastening: 'unverified', status: 'measured',
    headRegionIndex: 17, supportRegionIndex: 2, headDropMm: 17.4, headAboveSupportMm: 4.6,
    check: 'Recheck the part and head for retention. Height change alone cannot certify a connection.' })
  assert.equal(pressReview(press, [after[1]]).status, 'unknown')
  assert.equal(pressReview(press, [...after, after[1]]).status, 'unknown')
  const still = structuredClone(before)
  still[0].topM[2] += .00001
  assert.equal(pressReview(press, still).headDropMm, 0)
})

test('a withdrawn tool yields measured head drop and keeps fastening unverified', async () => {
  const { tool, inHand, target, after, withdrawn, baseBefore, baseAfter, baseReleased,
    handBefore, beforePress, stand, press, pressActions } = fitTrace
  let phase = 0
  const task = { calls: 0, step: 0, observations: new Map(), rejectedPlans: 0 }
  const captured = []
  const ego = {
    summary: async () => ({ self: [baseBefore, baseAfter, baseReleased][phase],
      cameraSnapshot: { id: [tool, target, after][phase].snapshotId } }),
    bodyFeedback: async () => [handBefore, beforePress, press.postcondition.bodyFeedback][phase],
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async actions => {
      if (phase === 1) assert.deepEqual(actions, pressActions)
      return [stand, press][phase++]
    },
    observe: async (_signal, camera, refresh) => {
      captured.push([camera, refresh])
      if (camera === 'hand_camera') return cameraObjects(phase === 1 ? inHand : withdrawn)
      const { snapshotId, regions } = [tool, target, after][phase]
      return cameraObjects({ snapshotId, surfaceLandmarks: { regions } })
    },
  }
  const fields = actionFields(fitBody)
  const config = { maxModelCalls: 200, fit: fitSettings }
  assert.throws(() => buildDecisions(ego, fields, task, { ...config, fit: { ...fitSettings, toleranceM: .1 } }, fitBody), /fit/)
  const tools = new Map(buildDecisions(ego, fields, task, config, fitBody).map(t => [t.name, t]))
  const exec = { agent: { ctx: { get() {}, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } },
    session: { requestHeader: () => ({ config: {} }) } } }
  const call = (name, input) => {
    task.step++
    return tools.get(name).execute(input, exec)
  }
  const inspect = refresh => call('Observe', { source: 'sensors', camera: 'head_camera', refresh })
  const start = await inspect(false)
  const pick = await call('Plan', { expected: 'Tool lifted', fit: { operation: 'stand',
    observationStep: start.observationStep, regionIndex: 0, tipEnd: 1 } })
  assert.equal((await call('Execute', { planStep: pick.step })).evidence.held, true)
  const view = await inspect(false)
  assert.equal(view.heldShaft.status, 'measured')
  assert.deepEqual(JSON.parse(JSON.stringify(view)), view)
  const pressOn = regionIndex => call('Plan', { expected: 'Withdraw after contact',
    fit: { operation: 'press', observationStep: view.observationStep, regionIndex } })
  assert.equal((await pressOn(1)).feasible, false)
  const plan = await pressOn(0)
  const done = await call('Execute', { planStep: plan.step })
  assert.equal(done.evidence.status, 'unknown')
  const post = await inspect(true)
  assert.deepEqual(JSON.parse(JSON.stringify(post)), post)
  const check = post.pressReview
  assert.equal(check.pressStep, done.step)
  assert.equal(check.headDropMm, 16.9)
  assert.equal(check.fastening, 'unverified')
  assert.deepEqual(captured, [['head_camera', false], ['hand_camera', false], ['head_camera', false],
    ['hand_camera', true], ['head_camera', false]])
})

const workTrace = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/toy-work.json', import.meta.url)))
const cameras = ['wide_camera', 'head_camera', 'hand_camera']
const workBody = { ...fitBody, sensors: cameras, feedbackSignals: { cameraFrames: cameras } }
const workSettings = { aisleM: .5, partRiseM: .032, turnOffsetDeg: 10 }
const workConfig = { maxModelCalls: 300, fit: fitSettings, work: workSettings }

function bench(views, preview, config = workConfig) {
  const task = { calls: 0, step: 0, observations: new Map(), rejectedPlans: 0 }
  let i = 0
  const events = []
  const frame = () => views[i]
  const feedback = () => ({ stamp: i, tcpInBase: { p: frame().tcp }, joints: frame().joints,
    grippers: { gripper: { holding: frame().holding, holdingHandle: false } } })
  const ego = {
    summary: async () => ({ self: frame().self, cameraSnapshot: { id: frame().sample.snapshotId, t: i } }),
    observe: async (_signal, camera, refresh) => {
      events.push([camera, refresh])
      const sample = camera === 'hand_camera' ? frame().hand : frame().sample
      assert.equal(camera, sample.camera)
      return cameraObjects(sample)
    },
    bodyFeedback: async () => feedback(),
    previewBlock: async actions => {
      events.push(['preview', actions.length])
      return preview?.(actions) ?? { feasible: true }
    },
    executeBlock: async actions => {
      events.push(['execute', actions.length])
      const handSamples = []
      actions.forEach(({ action, mode }, j) => {
        if (action === 'gripper') handSamples.push({ actionIndex: j + 1, grippers: { gripper: { holding: mode === 'close' } } })
      })
      i++
      return { state: 'succeeded', finished: i, postcondition: { completed: actions.length, bodyFeedback: feedback(), handSamples } }
    },
  }
  const decisions = buildDecisions(ego, actionFields(workBody), task, config, workBody)
  const exec = { agent: { ctx: { get() {}, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } },
    session: { requestHeader: () => ({ config: {} }) } } }
  const call = (name, args) => {
    task.step++
    task.calls++
    return decisions.find(tool => tool.name === name).execute(args, exec)
  }
  return {
    events, task, frame,
    observe: () => call('Observe', { source: 'sensors', camera: frame().sample.camera }),
    plan: (operation, kit = 'plane', options) => call('Plan', { work: { kit, operation, ...options }, expected: operation }),
    execute: plan => call('Execute', { planStep: plan.step }),
  }
}

test('a workbench visit requires the full camera set and a current view at dispatch', async () => {
  const plan = buildDecisions({}, actionFields(fitBody), {}, workConfig, fitBody).find(t => t.name === 'Plan')
  assert.equal(plan.parameters.properties.work, undefined)
  assert.throws(() => buildDecisions({}, actionFields(workBody), {}, { ...workConfig, work: {} }, workBody), /aisleM/)
  const b = bench(structuredClone(workTrace.wing))
  assert.equal((await b.plan('visit')).feasible, false)
  await b.observe()
  const visit = await b.plan('visit')
  assert.equal(visit.feasible, true)
  assert.equal(visit.pendingWork, undefined)
  assert.deepEqual(b.events.map(e => e[0]), ['wide_camera', 'preview'])
  b.frame().sample.snapshotId++
  assert.equal((await b.execute(visit)).state, 'rejected')
  assert.equal(b.events.length, 2)
})

test('a measured wing placement and press each require approval of every motion, including the return of the driver', async () => {
  const b = bench(workTrace.wing)
  await b.observe()
  const visit = await b.execute(await b.plan('visit'))
  assert.equal(visit.work.consider.operation, 'wing')
  const wing = await b.plan('wing')
  assert.equal(wing.feasible, true, wing.reason)
  const held = await b.execute(wing)
  assert.equal(held.readyPlan.step, held.step)
  assert.equal(held.readyPlan.fit.operation, 'mate')
  assert.equal(held.readyPlan.fit.registration.receiver.length, 2)
  assert.ok(Math.abs(held.readyPlan.fit.registration.turn) < Math.PI / 2)
  assert.equal(b.events.filter(e => e[0] === 'execute').length, 2)
  await assert.rejects(b.execute(wing), /latest feasible/)
  const seated = await b.execute(held.readyPlan)
  assert.equal(seated.nextDecision, 'Plan')
  assert.equal(seated.work.raisedPart, true)
  assert.equal(seated.work.consider.operation, 'fasten')
  assert.equal(seated.releaseReview.status, 'unverified')
  assert.match(seated.releaseReview.check, /included/)
  let next = await b.plan('fasten')
  const stages = []
  let result
  while (next) {
    assert.ok(stages.length < 6)
    assert.equal(next.feasible ?? true, true, next.reason)
    result = await b.execute(next)
    assert.equal(result.previewIssue, undefined)
    stages.push(result.work.completedStage)
    next = result.readyPlan
  }
  assert.deepEqual(stages, ['take', 'insert', 'tool', 'press', 'park'])
  assert.equal(result.work.standingCount, 0)
  assert.equal(result.work.driverVisible, true)
  assert.equal(result.work.pressReview.fastening, 'unverified')
  assert.ok(result.work.pressReview.headDropMm > 15)
  assert.equal(result.work.consider.operation, 'fasten')
  assert.equal(b.events.filter(e => e[0] === 'execute').length, 8)
})

test('an occluded workpiece, an ambiguous pair, or a lost load cannot dispatch a placement', async () => {
  for (const fault of ['clipped', 'spacing', 'lost', 'stale']) {
    const b = bench(structuredClone(workTrace.wing))
    await b.observe()
    await b.execute(await b.plan('visit'))
    const pickup = await b.plan('wing')
    if (fault === 'clipped' || fault === 'spacing') {
      const part = b.task.cameraObservation.regions.find(r => r.rgb?.[0] > 3 * r.rgb?.[1] && r.rimPair)
      if (fault === 'clipped') part.clipped = true
      else part.upRims[0].mapM[0] += .07
      const revised = await b.plan('wing')
      if (fault === 'clipped') assert.equal(revised.feasible, false)
      else {
        const held = await b.execute(revised)
        assert.match(held.previewIssue, /spacing/)
        assert.equal(held.readyPlan, undefined)
      }
    } else {
      const held = await b.execute(pickup)
      if (fault === 'lost') b.frame().holding = false
      else b.frame().sample.snapshotId++
      assert.equal((await b.execute(held.readyPlan)).state, 'rejected')
    }
    assert.equal(b.events.filter(e => e[0] === 'execute').length, fault === 'clipped' ? 1 : 2)
  }
})

test('the gear pair is visible from the side and a post can be higher than the screw head', async () => {
  const b = bench([workTrace.wing[0], ...workTrace.gear])
  await b.observe()
  await b.execute(await b.plan('visit'))
  const inspect = await b.plan('gear')
  assert.equal(inspect.work.destination, 'side')
  const side = await b.execute(inspect)
  assert.equal(side.work.stage, 'take')
  const held = await b.execute(side.readyPlan)
  assert.equal(held.readyPlan.fit.operation, 'mate')
  assert.equal((await b.execute(held.readyPlan)).work.raisedPanel, 'gear')
  const [before, after] = workTrace.bracket.map(regions => regions.map((r, regionIndex) => ({ ...r, regionIndex })))
  const head = before.find(r => r.spanM?.[0] < .025 && r.spanM[2] > .02 && r.centreM[2] > .82)
  const target = { step: 14, head, frame: { regions: before } }
  assert.equal(pressReview(target, after).reference, 'bracketCentre')
  assert.ok(pressReview(target, after).headDropMm > 15)
  assert.equal(pressReview(target, [...after, ...after]).status, 'unknown')
})

test('a side-facing car with an empty tool station calls for bringing the driver', async () => {
  const b = bench([workTrace.wing[0], workTrace.afterTurn])
  await b.observe()
  const preview = await b.plan('visit', 'car')
  assert.equal(preview.work.stage, 'visit')
  const report = await b.execute(preview)
  assert.equal(report.work.reached, true)
  assert.equal(report.work.consider.operation, 'driver')
})

test('the last quarter turn lowers both visible wheels relative to the selected grasp axis', async () => {
  for (const flipped of [false, true]) {
    const views = structuredClone([workTrace.wing[0], ...workTrace.carFinish])
    const car = views[1].sample.surfaceLandmarks.regions.find(r => r.horizontalAxis && r.spanM[0] > .1)
    if (flipped) car.horizontalAxis = car.horizontalAxis.map(v => -v)
    const b = bench(views)
    await b.observe()
    await b.execute(await b.plan('visit', 'car'))
    const turn = await b.plan('turn', 'car', { rollDeg: 90 })
    assert.equal(turn.feasible, true, turn.reason)
    assert.equal(turn.work.wheelsDownRollDeg, -90)
    assert.equal(turn.work.selection.rollDeg, -90)
    assert.equal(turn.actions.findLast(a => a.axis === 'wrist_roll').radians, -Math.PI / 2)
    const holding = await b.execute(turn)
    assert.equal(holding.readyPlan.fit.operation, 'park')
    const placed = await b.execute(holding.readyPlan)
    assert.equal(placed.work.visibleWheelEdgesAtTable, 2)
  }
})

test('after insertion a missing head gets one more view and cannot authorize a blind press', async () => {
  const views = structuredClone(workTrace.wing)
  const obstruction = views[5].sample.surfaceLandmarks
  obstruction.regions = obstruction.regions.filter(r => !(r.spanM?.[0] < .025 && r.centreM[2] > .8))
  const hidden = structuredClone(views[5])
  hidden.sample.snapshotId++
  views.splice(6, 0, hidden)
  const b = bench(views)
  await b.observe()
  await b.execute(await b.plan('visit'))
  const wing = await b.execute(await b.plan('wing'))
  await b.execute(wing.readyPlan)
  const held = await b.execute(await b.plan('fasten'))
  const insert = held.readyPlan
  assert.equal(insert.fit.pickupDock.alignment, 'fine')
  assert.ok(Math.hypot(...insert.fit.observedM.map((v, i) => v - insert.fit.targetM[i])) < .02)
  const inspected = await b.execute(insert)
  assert.equal(inspected.work.stage, 'inspect')
  assert.equal(inspected.readyPlan.actions.at(-1).action, 'navigate')
  assert.equal(inspected.readyPlan.actions.some(a => a.action === 'gripper'), false)
  const retry = await b.execute(inspected.readyPlan)
  assert.equal(retry.readyPlan, undefined)
  assert.match(retry.previewIssue, /No unique upright head/)
})

test('a rejected side approach can use another inspected station, without starting a move', async () => {
  for (const blocked of [1, 3]) {
    let inspecting = false
    const docks = []
    const b = bench([workTrace.wing[0], ...workTrace.gear], actions => {
      if (!inspecting) return
      docks.push(actions.at(-1))
      if (docks.length <= blocked) return { feasible: false, actionIndex: actions.length, reason: 'blocked' }
    })
    await b.observe()
    await b.execute(await b.plan('visit'))
    inspecting = true
    const result = await b.plan('gear')
    assert.equal(result.feasible, blocked < 3)
    assert.equal(docks.length, Math.min(blocked + 1, 3))
    assert.notEqual(docks[0].x, docks[1].x)
    if (result.feasible) assert.deepEqual(result.work.alternateSideStation, [docks[1].x, docks[1].y])
    assert.equal(b.events.filter(e => e[0] === 'execute').length, 1)
  }
})

test('a workbench continuation stops when motion produces no new exposure', async () => {
  const views = structuredClone(workTrace.wing)
  views[2].sample.snapshotId = views[1].sample.snapshotId
  const b = bench(views)
  await b.observe()
  const visit = await b.plan('visit')
  assert.match(visit.work.blockGoal, /empty-handed/)
  await b.execute(visit)
  const held = await b.execute(await b.plan('wing'))
  assert.equal(held.nextDecision, 'Observe')
  assert.equal(held.readyPlan, undefined)
  assert.match(held.previewIssue, /No new head exposure/)
  assert.equal(b.task.plan, undefined)
})

test('one measured repeat press is possible only while the same shaft remains upright', async () => {
  const views = structuredClone(workTrace.wing)
  views[7].sample.surfaceLandmarks = structuredClone(views[6].sample.surfaceLandmarks)
  const repeat = structuredClone(views[7])
  repeat.sample.snapshotId = repeat.hand.snapshotId = 14
  views.splice(8, 0, repeat)
  const b = bench(views)
  await b.observe()
  await b.execute(await b.plan('visit'))
  const picked = await b.execute(await b.plan('wing'))
  await b.execute(picked.readyPlan)
  let plan = await b.plan('fasten')
  for (const stage of ['take', 'insert', 'tool', 'press', 'press']) {
    const result = await b.execute(plan)
    assert.equal(result.work.completedStage, stage)
    assert.equal(result.previewIssue, undefined)
    plan = result.readyPlan
  }
  assert.equal(plan.fit.operation, 'park')
  assert.equal((await b.execute(plan)).readyPlan, undefined)
})

test('a displaced head after tool pickup permits only parking unless the body moved with it', async () => {
  for (const cause of ['hidden', 'displaced', 'shared shift']) {
    const views = structuredClone(workTrace.wing)
    const regions = views[6].sample.surfaceLandmarks.regions
    const cap = regions.find(r => r.spanM?.[0] < .025 && r.centreM[2] > .8)
    const body = regions.find(r => r.spanM?.[0] > .1 && r.rgb[0] > r.rgb[1] && r.rgb[1] > 2 * r.rgb[2])
    if (cause === 'hidden') cap.clipped = true
    else {
      cap.centreM[0] -= .015
      cap.topM[0] -= .015
      if (cause === 'shared shift') body.centreM[0] -= .015
    }
    const b = bench(views)
    await b.observe()
    await b.execute(await b.plan('visit'))
    const held = await b.execute(await b.plan('wing'))
    await b.execute(held.readyPlan)
    const got = await b.execute(await b.plan('fasten'))
    const placed = await b.execute(got.readyPlan)
    const lifted = await b.execute(placed.readyPlan)
    if (cause === 'shared shift') assert.equal(lifted.readyPlan.fit.operation, 'press')
    else {
      assert.equal(lifted.work.missingHead, true)
      assert.equal(lifted.readyPlan.fit.operation, 'park')
      assert.equal(lifted.work.fastening, 'unverified')
    }
  }
})

test('a partly obscured head still needs a round cap standing over one matching face', () => {
  const cap = { spanM: [.0172, .0151, .0094], topM: [.9699, -.635, .907] }
  const rim = { spanM: [.0493, .0301, .0164], topM: [.9659, -.6271, .8852] }
  assert.equal(raisedCap(cap, [rim]), true)
  assert.equal(raisedCap(cap, [rim, rim]), false)
  assert.equal(raisedCap({ ...cap, restingAxis: { thinEnd: 0 } }, [rim]), false)
  assert.equal(raisedCap({ ...cap, spanM: [.025, .013, .012] }, [rim]), false)
  assert.equal(raisedCap({ ...cap, topM: [.9699, -.635, .89] }, [rim]), false)
  assert.equal(raisedCap(cap, [{ ...rim, clipped: true }]), false)
})

const offerConfig = { ...workConfig, work: { ...workSettings, offerFastening: true } }

test('a screw pickup on the same part is a proposal until explicitly approved', async () => {
  const b = bench(workTrace.wing, undefined, offerConfig)
  await b.observe()
  const visited = await b.execute(await b.plan('visit'))
  assert.equal(visited.readyPlan, undefined)
  const held = await b.execute(await b.plan('wing'))
  const seated = await b.execute(held.readyPlan)
  assert.equal(seated.work.raisedPart, true)
  assert.equal(seated.work.operation, 'wing')
  assert.equal(seated.nextDecision, 'Execute')
  assert.equal(seated.readyPlan.screwPickup.observationStep, seated.step)
  assert.equal(seated.readyPlan.screwPickup.operation, 'stand')
  assert.equal(b.events.filter(e => e[0] === 'execute').length, 3)
  let next = seated.readyPlan
  for (const stage of ['take', 'insert', 'tool', 'press', 'park']) {
    const result = await b.execute(next)
    assert.equal(result.work.operation, 'fasten')
    assert.equal(result.work.completedStage, stage)
    next = result.readyPlan
  }
  assert.equal(next.screwPickup.operation, 'stand')
  assert.equal(b.events.filter(e => e[0] === 'execute').length, 8)
})

test('the measured wheel displacement uses only a nearby completed fine dock and a matching rim', async () => {
  for (const variant of ['near', 'remote', 'coarse', 'large-angle', 'none', 'later odometry', 'missing heading']) {
    const views = structuredClone(workTrace.wheel)
    if (variant === 'later odometry') views[0].self.yawDeg += 1.5
    if (variant === 'missing heading') delete views[0].sample.baseYaw
    const b = bench(views, undefined, offerConfig)
    const dock = { ...workTrace.wheelDock }
    if (variant === 'remote') dock.x += .5
    if (variant === 'coarse') delete dock.alignment
    if (variant === 'large-angle') dock.yaw += .2
    if (variant !== 'none') {
      b.task.lastExecuteStep = 0
      b.task.executions.set(0, { actions: [dock] })
    }
    await b.observe()
    const plan = await b.plan('wheel', 'car')
    assert.equal(plan.feasible, true, plan.reason)
    const take = await b.execute(plan)
    const fit = take.readyPlan.fit
    assert.equal(fit.operation, 'seat')
    assert.equal(fit.pairedWithStep, 1)
    if (variant === 'near' || variant === 'later odometry') {
      assert.ok(Math.abs(fit.dockYawDelta - Math.PI / 1800) < 1e-10)
      assert.ok(Math.abs(fit.targetM[1] - fit.measuredRimM[1] + .000916) < .00001)
      assert.equal(fit.targetM[2], fit.measuredRimM[2])
    } else assert.equal(fit.dockYawDelta, undefined)
    const seat = await b.execute(take.readyPlan)
    assert.equal(seat.readyPlan.screwPickup.operation, 'stand')
    assert.equal(seat.work.raisedWheels.length, 1)
  }
})

test('an optional screw preview cannot bypass a refusal, a new exposure or a changed grasp', async () => {
  for (const reason of ['refusal', 'exposure', 'occupied', 'no stock']) {
    const views = structuredClone(workTrace.wing)
    if (reason === 'no stock') {
      const frame = views[3].sample.surfaceLandmarks
      frame.regions = frame.regions.filter(r => !r.spanM || r.spanM[0] > .035)
    }
    const b = bench(views, () => reason === 'refusal' && b.frame() === views[3]
      ? { feasible: false, reason: 'Blocked approach' } : { feasible: true }, offerConfig)
    await b.observe()
    await b.execute(await b.plan('visit'))
    const held = await b.execute(await b.plan('wing'))
    const seated = await b.execute(held.readyPlan)
    if (reason === 'refusal' || reason === 'no stock') {
      assert.equal(seated.readyPlan, undefined)
      if (reason === 'refusal') assert.equal(seated.screwPickupIssue, 'Blocked approach')
      assert.equal(seated.nextDecision, 'Plan')
    } else {
      if (reason === 'exposure') b.frame().sample.snapshotId++
      else b.frame().holding = true
      assert.equal((await b.execute(seated.readyPlan)).state, 'rejected')
    }
    assert.equal(b.events.filter(e => e[0] === 'execute').length, 3)
  }
})

test('the next screw stays unplanned when the seated head is no longer visible', async () => {
  const views = structuredClone(workTrace.wing)
  views[8].sample.surfaceLandmarks.regions.splice(2, 1)
  const b = bench(views, undefined, offerConfig)
  await b.observe()
  await b.execute(await b.plan('visit'))
  let next = await b.plan('wing')
  let result
  for (let i = 0; i < 7; i++) {
    result = await b.execute(next)
    next = result.readyPlan
  }
  assert.equal(result.work.completedStage, 'park')
  assert.equal(result.work.pressReview.status, 'unknown')
  assert.equal(result.nextDecision, 'Plan')
  assert.equal(next, undefined)
})

test('the screw preview setting requires a boolean', () => {
  assert.throws(() => bench(workTrace.wing, undefined,
    { ...workConfig, work: { ...workSettings, offerFastening: 'yes' } }), /offerFastening/)
})

test('a common turn across static features retains the original wheel rim, unlike an isolated shift', async () => {
  for (const variant of ['turn', 'missing anchors', 'moving anchor', 'different body']) {
    const frames = structuredClone(workTrace.turningFrame)
    const view = frames[1].sample.surfaceLandmarks
    const anchors = view.regions.filter(x => x.centreM && !x.upRims)
    if (variant === 'missing anchors')
      view.regions = view.regions.filter(r => !r.centreM || r.upRims || r === anchors[0])
    if (variant === 'moving anchor') anchors[0].centreM[0] += .012
    if (variant === 'different body') view.regions.find(r => r.upRims).spanM[0] += .03
    const b = bench(frames, undefined, offerConfig)
    b.task.lastExecuteStep = 0
    b.task.executions.set(0, { actions: [workTrace.turningDock] })
    await b.observe()
    const carried = await b.execute(await b.plan('wheel', 'car'))
    if (variant === 'turn') {
      assert.equal(carried.readyPlan.fit.pairedWithStep, 1)
      assert.deepEqual(carried.readyPlan.fit.measuredRimM.slice(0, 2), [.8653, -.6561])
      assert.deepEqual(carried.readyPlan.fit.reobservedM.slice(0, 2), [.8773, -.646])
    } else {
      assert.equal(carried.readyPlan, undefined)
      assert.equal(carried.nextDecision, 'Observe')
      assert.match(carried.previewIssue, /matching wheel rim/)
    }
    assert.equal(b.events.filter(e => e[0] === 'execute').length, 1)
  }
})

test('a deep screw near the outside edge gets a side approach while the aisle is reachable for a front screw', async () => {
  for (const deep of [false, true]) {
    const views = structuredClone(workTrace.wheel)
    const screw = views[2].sample.surfaceLandmarks.regions.find(r => r.spanM?.[0] < .033)
    if (deep) {
      screw.topM[1] += .23
      screw.centreM[1] += .23
    }
    const b = bench(views, undefined, offerConfig)
    b.task.route = { front: -1.6, car: { centre: 1.3 }, side: { at: [-2, 0] }, u: [1, 0], v: [0, 1], yaw: Math.PI / 2 }
    await b.observe()
    const picked = await b.execute(await b.plan('wheel', 'car'))
    const placed = await b.execute(picked.readyPlan)
    assert.equal(placed.readyPlan.screwPickup.operation, 'stand')
    const station = placed.readyPlan.actions.find(a => a.action === 'navigate')
    if (deep) {
      assert.ok(station.x > screw.centreM[0] && station.yaw > Math.PI / 2)
    } else assert.equal(station.yaw, Math.PI / 2)
    assert.equal(b.events.filter(e => e[0] === 'execute').length, 2)
  }
})

test('a side station on the zero heading keeps the gear pickup and return dock in lossless JSON', async () => {
  const frames = structuredClone(workTrace.gear)
  frames[1].self.yawDeg = -0
  const b = bench([workTrace.wing[0], ...frames])
  await b.observe()
  await b.execute(await b.plan('visit'))
  const side = await b.execute(await b.plan('gear'))
  assert.equal(side.readyPlan.actions.at(-1).yaw, 0)
  assert.deepEqual(JSON.parse(JSON.stringify(side)), side)
})

test('a loose screw beside the landing gear is lifted and turned in separate measured blocks', async () => {
  const b = bench(structuredClone(workTrace.displaced))
  await b.observe()
  const pickup = await b.plan('fasten')
  assert.equal(pickup.feasible, true, pickup.reason)
  assert.equal(pickup.work.stage, 'take')
  assert.equal(pickup.work.recovery.regionIndex, pickup.work.selection.regionIndex)
  assert.equal(pickup.work.recovery.openRimM.length, 3)
  assert.equal(pickup.fit.operation, 'stand')
  assert.equal(b.events.some(e => e[0] === 'execute'), false)
  const held = await b.execute(pickup)
  assert.equal(held.previewIssue, undefined)
  assert.ok(held.work.heldShaft.lowerWidthM > held.work.heldShaft.upperWidthM)
  assert.equal(held.work.stage, 'orient')
  assert.deepEqual(held.readyPlan.actions, [{ action: 'turn_wrist', axis: 'wrist_roll', radians: Math.PI }])
  const upright = await b.execute(held.readyPlan)
  assert.equal(upright.previewIssue, undefined)
  assert.ok(upright.work.heldShaft.lowerWidthM < upright.work.heldShaft.upperWidthM)
  assert.equal(upright.work.stage, 'insert')
  assert.equal(upright.readyPlan.fit.operation, 'seat')
  const seated = await b.execute(upright.readyPlan)
  assert.equal(seated.work.completedStage, 'insert')
  assert.equal(seated.work.stage, 'tool')
  assert.equal(b.events.filter(e => e[0] === 'execute').length, 3)
})

test('the open rim, the other low cap and two visible ends must agree before a loose screw pickup', async () => {
  for (const fault of ['rim', 'cap', 'ends', 'selection']) {
    const frames = structuredClone(workTrace.displaced)
    const regions = frames[0].sample.surfaceLandmarks.regions
    if (fault === 'rim') regions.find(r => r.upRims?.length === 1).upRims = []
    if (fault === 'cap') regions.find(r => r.spanM?.[0] < .025 && r.spanM[2] < .01).clipped = true
    if (fault === 'ends') regions.find(r => r.spanM?.[0] < .016).ends.pop()
    const b = bench(frames)
    await b.observe()
    const other = regions.findIndex(r => r.spanM?.[0] > .1)
    const plan = await b.plan('fasten', 'plane', fault === 'selection' ? { regionIndex: other } : {})
    assert.equal(plan.feasible, false, fault)
    assert.match(plan.reason, /Do not press/)
    assert.equal(b.events.some(e => e[0] === 'execute'), false)
  }
})

test('a recovered shaft needs a matching rim and a clearly narrower tip below the pinch', async () => {
  for (const fault of ['upside down', 'ambiguous', 'no grip view', 'rim moved', 'lost', 'stale']) {
    const frames = structuredClone(workTrace.displaced)
    const b = bench(frames)
    await b.observe()
    const held = await b.execute(await b.plan('fasten'))
    if (fault === 'stale') b.frame().sample.snapshotId++
    if (fault === 'lost') b.frame().holding = false
    if (fault === 'no grip view') frames[2].hand.surfaceLandmarks.regions = []
    if (fault === 'rim moved') frames[2].sample.surfaceLandmarks.regions.find(r => r.upRims?.length === 1).upRims[0].mapM[0] += .08
    const ends = frames[2].hand.surfaceLandmarks.regions[0]?.ends
    if (fault === 'ambiguous') ends[0].widthM = ends[1].widthM
    if (fault === 'upside down') [ends[0].widthM, ends[1].widthM] = [ends[1].widthM, ends[0].widthM]
    const result = await b.execute(held.readyPlan)
    assert.equal(result.readyPlan, undefined, fault)
    if (['lost', 'stale'].includes(fault)) {
      assert.equal(result.state, 'rejected')
      assert.equal(b.events.filter(e => e[0] === 'execute').length, 1)
    } else {
      assert.match(result.previewIssue, /tip|hand|open rim/)
      assert.equal(b.events.filter(e => e[0] === 'execute').length, 2)
    }
  }
})

test('an already tip-down screw needs no half turn and a hidden receiver stops orientation', async () => {
  for (const hidden of [false, true]) {
    const frames = structuredClone(workTrace.displaced)
    const b = bench(frames)
    await b.observe()
    if (hidden) frames[1].sample.surfaceLandmarks.regions.find(r => r.upRims?.length === 1).upRims = []
    else {
      const [a, b] = frames[1].hand.surfaceLandmarks.regions[0].ends
      const width = a.widthM
      a.widthM = b.widthM
      b.widthM = width
    }
    const held = await b.execute(await b.plan('fasten'))
    if (hidden) {
      assert.equal(held.readyPlan, undefined)
      assert.match(held.previewIssue, /same open rim/)
    } else {
      assert.equal(held.previewIssue, undefined)
      assert.equal(held.work.stage, 'insert')
      assert.equal(held.readyPlan.fit.operation, 'seat')
    }
    assert.equal(b.events.filter(e => e[0] === 'execute').length, 1)
  }
})

test('v11 observes a chosen subset, tracks freshness per view and validates before sampling', async () => {
  const body = { embodiment: 'robocasa-panda-omron', guide: 'Camera rig', joints: [], arms: [],
    sensors: ['rear', 'side', 'hand'], feedbackSignals: { cameraFrames: ['rear', 'side', 'hand'] },
    controls: { contact: { motion: { type: 'string' } } }, refreshCamera: true }
  const reads = []
  const task = { calls: 1, step: 1, observations: new Map(), recovery: 'Explore' }
  const ego = {
    summary: async () => ({ t: 1 }), bodyFeedback: async () => ({ joints: { x: .25 } }),
    observe: async (signal, names, refresh) => {
      reads.push([names, refresh])
      const view = camera => ({ camera, snapshotId: 1, t: 1, objects: [], jpeg: 'YWJj', trajectoryCapture: camera })
      return Array.isArray(names) ? { views: names.map(view) } : view(names)
    },
  }
  const tool = buildDecisions(ego, actionFields(body), task, { version: 'v11', maxModelCalls: 100 }, body)
    .find(t => t.name === 'Observe')
  const ctx = { get: () => undefined, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } }
  const exec = { agent: { ctx, session: { requestHeader: () => ({ config: {} }) } } }
  const observe = args => tool.execute({ source: 'sensors', ...args }, exec)
  await assert.rejects(observe({ cameras: [] }), /nonempty/)
  await assert.rejects(observe({ cameras: ['rear', 'rear'] }), /distinct advertised/)
  await assert.rejects(observe({ cameras: ['missing'] }), /cameras.*must be one of/)
  await assert.rejects(observe({ cameras: 'rear' }), /cameras.*array/)
  await assert.rejects(observe({ camera: 'rear', cameras: ['side'] }), /Choose camera/)
  await assert.rejects(observe({ source: 'state', cameras: ['side'] }), /source sensors/)
  await assert.rejects(observe({ cameras: ['rear'], verify: { kind: 'holding' } }), /recheck/)
  assert.deepEqual(reads, [])
  const batch = await observe({ cameras: ['hand', 'rear'], refresh: true })
  assert.deepEqual(reads, [[['hand', 'rear'], true]])
  assert.equal(batch.remainingModelCalls, 99)
  assert.deepEqual(batch.views.map(view => view.camera), ['hand', 'rear'])
  assert.equal(batch.state, undefined)
  assert.match(batch.imageUnavailable, /text only/)
  assert.ok(!JSON.stringify(batch).includes('trajectoryCapture') && !JSON.stringify(batch).includes('jpeg'))
  assert.equal(batch.hasNewObservation, true)
  task.progress.requireObservation()
  assert.equal((await observe({ camera: 'rear' })).hasNewObservation, false)
  assert.equal((await observe({ cameras: ['hand', 'side'] })).hasNewObservation, true)
  const one = await observe({ camera: 'side', includeState: true })
  assert.equal(one.camera, 'side')
  assert.equal(one.state.bodyFeedback.joints.x, .25)
  ego.observe = async () => ({ views: [{ camera: 'hand', t: 1 }] })
  await assert.rejects(observe({ cameras: ['rear'] }), /do not match/)
})

test('v11 refuses an oversized batch before saving any image or recording a partial capture', async () => {
  const cameras = ['a', 'b']
  const body = { embodiment: 'robotwin-aloha-agilex', guide: 'Two arms', joints: [], arms: ['L', 'R'],
    sensors: cameras, feedbackSignals: { cameraFrames: cameras }, controls: { gripper: { mode: { type: 'string' } } } }
  const task = { step: 1, calls: 1, capture: () => assert.fail('Partial capture') }
  const ego = { observe: async () => ({ views: cameras.map(camera => ({ camera, t: 1, jpeg: 'YWJj', trajectoryCapture: camera })) }) }
  const tool = buildDecisions(ego, actionFields(body), task, { version: 'v11', maxModelCalls: 100 }, body)
    .find(t => t.name === 'Observe')
  const imageLimits = { maxImageBytes: 4, maxImagesPerMessage: 1, maxMessageImageBytes: 5 }
  const ctx = { get: () => ({ imageLimits, saveImage: () => assert.fail('Partial image write') }),
    llm: { resolveModelInfo: async () => ({ inputModalities: ['image'] }) } }
  const observe = () => tool.execute({ source: 'sensors', cameras }, { agent: { ctx, session: { requestHeader: () => ({ config: {} }) } } })
  await assert.rejects(observe(), /Too many camera images/)
  imageLimits.maxImagesPerMessage = 2
  await assert.rejects(observe(), /size limit/)
})
