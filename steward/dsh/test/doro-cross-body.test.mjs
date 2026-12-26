import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { validateArgs } from '@deepseek-ai/dsh-tools'
import { actionFields, buildDecisions } from '../packages/dsh-bundle-rsi/decisions.js'
import { apply } from '../packages/dsh-bundle-rsi/tools.js'

const snapshot = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/pose-transfer.json', import.meta.url)))
const config = { version: 'v9', maxModelCalls: 200, motion: {
  depthsM: [.81, .76, .70, .83, .91, .95], approachDeg: 40, maxPreviews: 64, viewDistanceM: 1.05, retractM: .56, tiltSeconds: 3.2, dwellSeconds: 1.5,
} }
const exec = { concludeTurn() {} }

async function replay(embodiment, preview, change = () => {}) {
  const { arms, controls, feedback } = structuredClone(snapshot)
  const body = { embodiment, printGrid: true, guide: 'Pose control', sensors: [], joints: [], arms, controls }
  change(body)
  const sent = []
  const ego = { printGrid: async () => snapshot.grid, summary: async () => ({ self: snapshot.self }),
    bodyFeedback: async () => feedback, previewBlock: preview,
    executeBlock: async actions => { sent.push(actions); return { state: 'succeeded', postcondition: {} } } }
  const task = { step: 2, calls: 2, observations: new Map(), rejectedPlans: 0 }
  const tools = Object.fromEntries(buildDecisions(ego, actionFields(body), task, config, body).map(t => [t.name, t]))
  await tools.Explore.execute(snapshot.explore, exec)
  task.step = task.calls = 3
  return { ...tools, feedback, task, sent, body }
}

test('RSI v9 passes RoboTwin head measurements to a text-only model without the JPEG', async () => {
  const frame = JSON.parse(readFileSync(new URL('../../tests/expected/doro-robotwin-head.json', import.meta.url)))
  const body = { embodiment: 'robotwin-aloha-agilex', guide: 'Dual arm', sensors: [frame.camera], joints: [],
    arms: ['L', 'R'], fixedBase: true, feedbackSignals: { cameraFrames: [frame.camera] },
    controls: { gripper: { arm: { type: 'string', enum: ['L', 'R'] }, mode: { type: 'string', enum: ['open', 'close'] } } } }
  const ego = { observe: async (_, camera) => {
    assert.equal(camera, frame.camera)
    return { ...frame, jpeg: 'image' }
  } }
  const task = { step: 1, calls: 1, observations: new Map() }
  const tools = buildDecisions(ego, actionFields(body), task, config, body)
  const observe = tools.find(tool => tool.name === 'Observe')
  const agent = { session: { requestHeader: () => ({ config: {} }) }, ctx: {
    get: () => undefined, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) },
  } }
  const result = await observe.execute({ source: 'sensors', camera: frame.camera }, { agent })
  assert.deepEqual(result, { ...frame, imageUnavailable: 'The current model accepts text only.', remainingModelCalls: config.maxModelCalls - 1, step: 1 })
})

test('a recorded planning refusal leaves measured print registration available and no executable plan', async () => {
  const { Plan, Execute, task, sent } = await replay('cobot-magic', async () => ({
    feasible: false, actionIndex: 2, reason: "Navigation refused: ['goal pose collides with e:3']",
  }))
  task.plan = { step: 1 }
  assert.deepEqual(await Plan.execute(snapshot.plan, exec), snapshot.expected)
  assert.equal(task.plan, undefined)
  await assert.rejects(Execute.execute({ planStep: 1 }, exec), /latest feasible/)
  assert.deepEqual(sent, [])
})

test('the same measured intent uses a feasible arm on either pose adapter and checks its hand again', async () => {
  const actions = []
  for (const embodiment of ['cobot-magic', 'agilex-usd']) {
    const { Plan, Execute, feedback, task, sent, body } = await replay(embodiment, async block =>
      block.some(a => a.arm === 'L') ? { feasible: false, actionIndex: 3, reason: 'IK' } : { feasible: true })
    const plan = await Plan.execute(snapshot.plan, exec)
    assert.equal(plan.transfer.arm, 'R')
    assert.equal(plan.transfer.operation, 'uncover')
    assert.deepEqual(validateArgs(actionFields(body), { actions: plan.actions }), [])
    assert.deepEqual(plan, JSON.parse(JSON.stringify(plan)))
    const [dock] = plan.actions.filter(a => a.action === 'navigate')
    const pinch = plan.actions.find(a => a.action === 'move_tcp')
    const [x, y] = pinch.position
    const [sx, sy] = plan.transfer.source
    assert.ok(Math.abs(dock.x + x*Math.cos(dock.yaw) - y*Math.sin(dock.yaw) - sx) < 1e-8)
    assert.ok(Math.abs(dock.y + x*Math.sin(dock.yaw) + y*Math.cos(dock.yaw) - sy) < 1e-8)
    actions.push(plan.actions)
    task.step++
    feedback.grippers.R_link6.holding = true
    assert.equal((await Execute.execute({ planStep: 3 }, exec)).state, 'rejected')
    assert.deepEqual(sent, [])
  }
  assert.deepEqual(actions[0], actions[1])
})

test('a missing motion capability or TCP never falls through to slide encoders', async () => {
  for (const change of [b => delete b.controls.navigate.alignment, b => delete b.controls.gripper.expect,
    b => { b.controls.move_tcp.arm.enum = ['other'] }]) {
    const { Plan, Reflect } = await replay('cobot-magic', assert.fail, change)
    assert.equal(Plan.parameters.properties.transfer, undefined)
    assert.equal(Reflect.parameters.properties.prepareNext, undefined)
    assert.equal((await Plan.execute(snapshot.plan, exec)).feasible, false)
  }
  const { Plan, feedback } = await replay('cobot-magic', assert.fail)
  delete feedback.tcpInBase
  assert.match((await Plan.execute(snapshot.plan, exec)).reason, /TCP/)
})

test('raw print work must stop between grasps and failed full-rotation checks cannot start a test lift', async () => {
  const { Plan, task, Execute, sent } = await replay('cobot-magic', async block => ({
    feasible: !block.some(a => a.holdS), actionIndex: 8, reason: 'rotation limit',
  }))
  const grasp = { action: 'gripper', mode: 'close', arm: 'L' }
  assert.equal((await Plan.execute({ expected: 'Two loads', actions: [grasp, grasp] }, exec)).feasible, false)
  assert.equal((await Execute.execute({ actions: [grasp, grasp] }, exec)).state, 'rejected')
  task.grid = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/print-transfer.json', import.meta.url))).openView
  task.grid.observedRims = [task.grid.referenceSampleAt]
  task.grid.tiles[0].source = task.grid.referenceSampleAt
  const result = await Plan.execute({ transfer: { operation: 'decant' }, expected: 'Check tilt' }, exec)
  assert.match(result.reason, /rotation limit/)
  assert.equal(task.pendingPour, undefined)
  assert.deepEqual(sent, [])
})

test('invalid version and motion settings fail before any action', async () => {
  assert.throws(() => apply({}, { version: 'experimental' }), /version/)
  const body = { embodiment: 'cobot-magic', guide: 'Mobile arm', sensors: [], joints: [], arms: snapshot.arms, controls: snapshot.controls }
  assert.throws(() => buildDecisions({}, actionFields(body), {}, { ...config, motion: { ...config.motion, depthsM: [0] } }, body), /depthsM/)
})

test('the transfer result preserves numeric values through JSON for both approach directions', async () => {
  for (const headingDeg of [0, -90, 90, 180]) {
    const { Plan, Execute, task, body, sent } = await replay('cobot-magic', async () => ({ feasible: true }))
    const spec = { ...snapshot.plan, transfer: { ...snapshot.plan.transfer, headingDeg } }
    const plan = await Plan.execute(spec, exec)
    assert.deepEqual(validateArgs(actionFields(body), { actions: plan.actions }), [])
    assert.deepEqual(plan, JSON.parse(JSON.stringify(plan)))
    task.step++
    const result = await Execute.execute({ planStep: plan.step }, exec)
    assert.equal(result.state, 'succeeded')
    assert.equal(result.nextDecision, 'Reflect')
    assert.deepEqual(sent, [plan.actions])
  }
})

test('independent pickup and release stations preserve map rotation and require a complete preview', async () => {
  let full = 0
  const { Plan, body } = await replay('agilex-usd', async actions => {
    const docks = actions.filter(a => a.action === 'navigate')
    const allowed = a => a.yaw === 0 && Math.abs(a.x - (snapshot.grid.referenceSampleAt[0] - .76)) < 1e-6
      || a.yaw === -Math.PI && a.x > 1.6
    if (actions.length === 1) return { feasible: allowed(docks[0]), actionIndex: 1, reason: 'blocked' }
    full++
    const moves = actions.filter(a => a.action === 'move_tcp')
    return moves[3].position[0] === .91 ? { feasible: true } : { feasible: false, actionIndex: 9, reason: 'IK' }
  })
  const plan = await Plan.execute(snapshot.plan, exec)
  assert.equal(plan.feasible, true)
  assert.ok(full > 1)
  const [from, to] = plan.actions.filter(a => a.action === 'navigate')
  assert.deepEqual([from.yaw, to.yaw], [0, -Math.PI])
  const moves = plan.actions.filter(a => a.action === 'move_tcp')
  assert.deepEqual([moves[0].position[0], moves[3].position[0]], [.76, .91])
  const [w,x,y,z] = moves[0].orientation
  const finish = moves[3].orientation
  // Rz(pi) times the grasp must equal the release (up to quaternion sign).
  const dot = [-z, -y, x, w].reduce((s,v,i) => s + v*finish[i], 0)
  assert.ok(Math.abs(Math.abs(dot) - 1) < 1e-10)
  assert.deepEqual(validateArgs(actionFields(body), { actions: plan.actions }), [])
  assert.deepEqual(plan, JSON.parse(JSON.stringify(plan)))
})

test('a refused rim approach tries the other corner and keeps the pour private until the rim rises', async () => {
  const fixture = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/rim-retry.json', import.meta.url)))
  const { Plan, task } = await replay('agilex-usd', async actions => {
    if (actions.length === 1) return { feasible: true }
    const p = actions[2].position
    const dock = actions[1]
    const y = dock.y + p[0]*Math.sin(dock.yaw) + p[1]*Math.cos(dock.yaw)
    return { feasible: y > fixture.open.referenceSampleAt[1] && Math.abs(actions[2].orientation[3]) > .01,
      actionIndex: 3, reason: 'Unreachable grasp' }
  })
  task.grid = fixture.open
  task.workspace = fixture.workspace
  const plan = await Plan.execute({ expected: 'Measure the rim', transfer: { operation: 'decant' } }, exec)
  assert.equal(plan.transfer.phase, 'test_lift')
  assert.ok(plan.transfer.source[1] > fixture.open.referenceSampleAt[1])
  assert.ok(task.plan.pendingPour.carry.some(a => a.holdS))
  assert.equal(plan.actions.some(a => a.holdS), false)
  assert.equal(Object.hasOwn(plan, 'pendingPour'), false)
  assert.deepEqual(plan, JSON.parse(JSON.stringify(plan)))
})

test('after clearing a misgrasp a fresh view can offer a checked second test lift, never a pour', async () => {
  for (const fresh of [true, false]) {
    const fixture = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/rim-retry.json', import.meta.url)))
    const { feedback, workspace } = fixture
    const body = { embodiment: 'steward-bot', guide: 'Sliding arm', printGrid: true, arms: [], sensors: [],
      controls: fixture.controls,
      joints: Object.entries({ reach: [.05,.70], lift: [0,1.3], wrist_roll: [-Math.PI,Math.PI], wrist_yaw: [-3.1,3.1] })
        .map(([id,[lo,hi]]) => ({ id, limits: { lo, hi } })) }
    const printGrid = { side: 3, widthM: .172 }
    const task = { step: 5, calls: 5, observations: new Map(), rejectedPlans: 0, workspace, printKey: [3, .172] }
    const views = [fixture.open, fixture.lift, fresh ? fixture.clear : fixture.lift]
    const ego = { printGrid: async () => views.shift(), summary: async () => ({ self: fixture.self }),
      bodyFeedback: async () => feedback, previewBlock: async () => ({ feasible: true }),
      executeBlock: async actions => {
        feedback.grippers.gripper.holding = actions.findLast(a => a.action === 'gripper').mode === 'close'
        return { state: 'succeeded', postcondition: {} }
      } }
    const { Explore, Plan, Execute, Reflect } = Object.fromEntries(buildDecisions(ego, actionFields(body), task, config, body)
      .map(t => [t.name,t]))
    await Explore.execute({ printGrid, strategy: 'Observe exposed box', check: 'Measure rim' }, exec)
    async function decant(phase) {
      task.step++
      const plan = await Plan.execute({ expected: 'Compare the rim', transfer: { operation: 'decant' } }, exec)
      assert.equal(plan.transfer.phase, phase)
      task.step++
      await Execute.execute({ planStep: plan.step }, exec)
      task.observations.set(task.step, { tool: 'Execute', status: 'completed', content: [] })
      task.step++
      return Reflect.execute({ evidence: 'Check box height', conclusion: 'Compare exposures' }, exec)
    }
    const first = await decant('test_lift')
    assert.equal(first.continuation, 'clear_tile')
    assert.ok(first.rimRiseM < 0)
    const second = await decant('clear_tile')
    if (!fresh) {
      assert.equal(second.readyPlan, undefined)
      continue
    }
    assert.equal(second.board.visible, 7)
    assert.equal(second.nextDecision, 'Execute')
    assert.equal(second.readyPlan.step, 11)
    assert.equal(second.readyPlan.transfer.phase, 'test_lift')
    assert.equal(second.readyPlan.actions.some(a => a.holdS), false)
    assert.equal(Object.hasOwn(second.readyPlan, 'pendingPour'), false)
    assert.ok(task.plan.pendingPour.carry.some(a => a.holdS))
  }
})

test('LIBERO v10 keeps primitive poses in the plan and requires evidence before changing strategy', async () => {
  const body = { embodiment: 'libero-mounted-panda', guide: 'Panda', arms: [], joints: [], sensors: [],
    controls: { gripper: { mode: { type: 'string', enum: ['open', 'close'] } } } }
  const task = { calls: 2, step: 2, observations: new Map(), executions: new Map(), rejectedPlans: 0 }
  const ego = { previewBlock: async () => ({ feasible: true, checked: ['gripper'], scope: 'kinematics' }) }
  const tools = buildDecisions(ego, actionFields(body), task, { version: 'v10', maxModelCalls: 100 }, body)
  const { Plan, Explore, Reflect } = Object.fromEntries(tools.map(tool => [tool.name, tool]))
  for (const key of ['skill', 'transfer', 'pickKey']) assert.ok(!(key in Plan.parameters.properties))
  assert.ok(!('distill' in Reflect.parameters.properties))
  const proposed = { actions: [{ action: 'gripper', mode: 'close' }], expected: 'grip resists closure' }
  const reply = await Plan.execute(proposed, exec)
  assert.deepEqual(reply, { feasible: true, checked: ['gripper'], nextDecision: 'Execute', step: 2, remainingModelCalls: 98 })
  assert.deepEqual(task.plan.actions, proposed.actions)
  assert.equal(task.plan.expected, proposed.expected)
  Object.assign(task, { reviewStep: 3, reviewFailed: true, recovery: 'Reflect', calls: 4, step: 4 })
  task.observations.set(3, { tool: 'Execute', status: 'completed', content: [] })
  const diagnosis = await Reflect.execute({ evidence: '0 mm opening', conclusion: 'missed the object' }, exec)
  assert.equal(diagnosis.nextDecision, 'Observe')
  const change = { strategy: 'offset the pinch', check: 'measure finger separation after closing' }
  assert.equal((await Explore.execute(change, exec)).needsEvidence, true)
  task.progress.sample('camera/agentview', 2)
  assert.equal((await Explore.execute(change, exec)).nextDecision, 'Plan')
  assert.equal(task.recovery, undefined)
  task.calls = 99
  assert.equal((await Plan.execute(proposed, exec)).nextDecision, 'Exit')
})
