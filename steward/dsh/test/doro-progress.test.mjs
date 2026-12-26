import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { createProgress } from '../packages/dsh-bundle-rsi/progress.js'
import { actionFields, buildDecisions } from '../packages/dsh-bundle-rsi/decisions.js'

const pick = (x, arm = 'R') => [
  { action: 'move_tcp', arm, frame: 'base', position: [x, .1, .4], orientation: [1, 0, 0, 0] },
  { action: 'gripper', arm, mode: 'close' },
]
const open = { action: 'gripper', arm: 'R', mode: 'open' }

test('a hidden measurement remains uncertain until the same goal can be checked after motion', () => {
  const p = createProgress(.02)
  const read = (stamp, facts) => p.observe('inventory', new Map(Object.entries(facts)), stamp)
  assert.deepEqual(read(1, { lamp: true }).gained, ['lamp'])
  p.executed(2, [...pick(.4), open])
  assert.deepEqual(read(2, {}).missing, ['lamp'])
  assert.equal(read(1, { lamp: false }), undefined)
  p.executed(3, [{ action: 'navigate', x: 1, y: 2 }])
  assert.deepEqual(read(3, { lamp: false }).lost, ['lamp'])
  p.executed(4, pick(.6))
  assert.deepEqual(read(4, { lamp: true }).restored, ['lamp'])
  p.executed(5, pick(.39))
  assert.deepEqual(read(5, { lamp: false }).cycles, [{ id: 'lamp', steps: [2,5], repeatedApproach: true }])
  assert.equal(p.conflict(pick(.4)).riskStep, 2)
  assert.equal(p.conflict(pick(.4,'L')), undefined)
  assert.equal(p.conflict(pick(.6)), undefined)
  assert.equal(p.conflict([{ action: 'navigate', x: 1, y: 2 }]), undefined)
  assert.deepEqual(read(6, { lamp: true }).gained, [])
  assert.ok(p.conflict(pick(.401)))
  assert.deepEqual(read(7, { lamp: true, switch: true }).gained, ['switch'])
  assert.equal(p.conflict(pick(.4)), undefined)
})

test('different approaches to a repeated loss request review without blocking either repair', () => {
  const p = createProgress(.02)
  const read = (stamp, met) => p.observe('fixture', new Map([['secured', met]]), stamp)
  read(1, true)
  p.executed(2, pick(.2))
  read(2, false)
  p.executed(3, pick(.3))
  read(3, true)
  p.executed(4, pick(.45))
  assert.equal(read(4, false).cycles[0].repeatedApproach, false)
  assert.equal(p.conflict(pick(.2)), undefined)
  assert.equal(p.conflict(pick(.45)), undefined)
})

test('a verified delivery disturbed twice requires sensor evidence and guards both Plan and raw Execute', async () => {
  const arm = { type: 'string', enum: ['L', 'R'] }
  const vector = { type: 'array', items: { type: 'number' } }
  const body = { embodiment: 'cobot-magic', guide: 'Two arms', arms: ['L','R'], sensors: [], joints: [],
    controls: { gripper: { arm, mode: { type: 'string' } },
      move_tcp: { arm, frame: { type: 'string' }, position: vector, orientation: vector } } }
  let stamp = 0, support = 'shelf', moves = 0
  const ego = {
    summary: async () => ({ cameraSnapshot: { t: stamp }, objects: [
      { id: 'glass', observedAt: stamp, position: [1,0,1], on: support },
      { id: 'shelf', observedAt: stamp, position: [1,0,1] }] }),
    bodyFeedback: async () => ({ stamp, grippers: { R_link6: { holding: false } } }),
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async () => { moves++; return { state: 'succeeded', finished: stamp, postcondition: {} } },
  }
  const task = { step: 0, observations: new Map(), calls: 0 }
  const tools = new Map(buildDecisions(ego, actionFields(body), task, { retryPositionM: .02, maxModelCalls: 70 }, body).map(t => [t.name,t]))
  const call = (tool, input) => {
    task.step++
    return tools.get(tool).execute(input, { concludeTurn() {} })
  }
  const check = { kind: 'placed', target: 'glass', support: 'shelf', arm: 'R' }
  const first = await call('Observe', { source: 'state', verify: check })
  assert.deepEqual(first.progress.gained, ['glass'])
  async function move(x, on) {
    await call('Execute', { actions: pick(x) })
    stamp++
    support = on
    return call('Observe', { source: 'state' })
  }
  assert.deepEqual((await move(.5,'floor')).progress.lost, ['glass'])
  assert.deepEqual((await move(.2,'shelf')).progress.restored, ['glass'])
  const cycle = await move(.505,'floor')
  assert.equal(cycle.nextDecision, 'Explore')
  assert.equal(cycle.progress.cycles[0].repeatedApproach, true)
  const explore = { strategy: 'Use a separate approach.', check: 'The glass stays on the shelf.' }
  assert.equal((await call('Explore', explore)).needsEvidence, true)
  assert.equal(task.recovery, 'Explore')
  assert.equal((await call('Observe', { source: 'state' })).hasNewObservation, false)
  assert.equal((await call('Explore', explore)).needsEvidence, true)
  stamp++
  assert.equal((await call('Observe', { source: 'state' })).hasNewObservation, true)
  await call('Explore', explore)
  assert.equal(task.recovery, undefined)
  const blocked = await call('Plan', { actions: pick(.499), expected: 'New wording.' })
  assert.equal(blocked.feasible, false)
  assert.equal(blocked.affected, 'glass')
  assert.equal((await call('Execute', { actions: pick(.5) })).state, 'rejected')
  assert.equal(moves, 3)
  const alternative = await call('Plan', { actions: pick(.66), expected: 'Approach from outside.' })
  assert.equal(alternative.feasible, true)
  assert.equal((await call('Execute', { planStep: alternative.step })).state, 'succeeded')
  assert.equal(moves, 4)
})

test('unverified blocks can recur across intervening work until an outcome is measured', () => {
  const p = createProgress(.015)
  const unknown = { status: 'unknown' }
  const a = pick(.2)
  assert.equal(p.executed(1, a, unknown), undefined)
  assert.equal(p.executed(2, pick(.4), unknown), undefined)
  assert.equal(p.executed(3, pick(.2), unknown), 1)
  p.executed(4, [open], { status: 'met' })
  assert.equal(p.executed(5, a, unknown), undefined)
  p.observe('sensor', new Map([['level', true]]), 6)
  assert.equal(p.executed(7, a, unknown), undefined)
  assert.equal(p.executed(8, a, unknown), 7)
})

test('a sibling goal protects only the implicated approach, including a changed destination', () => {
  const p = createProgress(.02)
  const read = (stamp, met) => p.observe('receivers', new Map([['left',met]]), stamp)
  const carry = (x, y) => [
    { action: 'navigate', x, y: 1, yaw: 0 }, { action: 'extend', metres: .3 }, { action: 'set_lift', metres: .1 },
    { action: 'gripper', mode: 'close' }, { action: 'navigate', x: 2, y, yaw: 0 },
    { action: 'gripper', mode: 'open' },
  ]
  read(1,true)
  p.executed(2, carry(1,2))
  read(2,false)
  p.executed(3, carry(2,1))
  read(3,true)
  p.executed(4, carry(1.01,3))
  assert.equal(read(4,false).cycles[0].repeatedApproach,true)
  assert.ok(p.conflict(carry(1,4)))
  assert.equal(p.conflict(carry(2,1)), undefined)
  p.observe('unrelated', new Map([['other',true]]),5)
  assert.ok(p.conflict(carry(1,4)))
  assert.equal(createProgress(.02).conflict(carry(1,4)), undefined)
})

test('a fresh independent result separates two losses and stationary rechecks cannot create a cycle', () => {
  const p = createProgress(.01)
  const read = (stamp, a, b) => p.observe('tray', new Map([['A',a], ['B',b]]), stamp)
  read(1,true,false)
  p.executed(2,pick(.3))
  read(2,false,false)
  read(3,true,false)
  assert.deepEqual(read(4,false,false).cycles,[])
  p.executed(5,pick(.6))
  read(5,true,true)
  p.executed(6,pick(.3))
  assert.deepEqual(read(6,false,true).cycles,[])
  assert.equal(p.conflict(pick(.3)),undefined)
})

test('missing support, unverified placement and stale frames never establish a regression', () => {
  const p = createProgress(.01)
  const goal = { kind: 'placed', target: 'tray', support: 'trolley' }
  const seen = (t, observedAt, on) => p.supports({ cameraSnapshot: { t }, objects: [{ id: 'tray', observedAt, on }] })
  p.placement(goal, { status: 'unknown' })
  assert.equal(seen(1,1,'trolley'),undefined)
  p.placement(goal, { status: 'met' })
  assert.deepEqual(seen(2,2,'trolley').gained,['tray'])
  p.executed(3, pick(.3))
  assert.deepEqual(seen(3,2,'floor').missing,['tray'])
  assert.deepEqual(seen(4,4,null).missing,['tray'])
  assert.deepEqual(seen(5,5,'floor').lost,['tray'])
})

test('Reflect stops automatic continuation after a repeated regression and asks for a fresh measurement', async () => {
  const fixture = JSON.parse(readFileSync(new URL('./snapshots/doro-decisions/print-transfer.json', import.meta.url)))
  const body = { embodiment: 'steward-bot', printGrid: true, guide: 'Sliding arm', arms: [], sensors: [],
    controls: { navigate: { alignment: { type: 'string' } }, gripper: { expect: { type: 'string' } }, turn_wrist: {} },
    joints: Object.entries({ reach: [.05, .70], lift: [0, 1.4], wrist_yaw: [-3.14, 3.14], wrist_roll: [-3.14, 3.14] })
      .map(([id, [lo, hi]]) => ({ id, limits: { lo, hi } })) }
  const view = { ...fixture.firstView, stamp: 0 }
  const task = { step: 0, observations: new Map(), calls: 0 }
  const ego = {
    printGrid: async () => structuredClone(view), summary: async () => ({ self: fixture.self }),
    bodyFeedback: async () => ({ tcpInBase: { p: [.36, 0, .8] }, joints: { reach: .1, lift: .8 }, grippers: { gripper: { holding: false } } }),
    previewBlock: async () => ({ feasible: true }),
    executeBlock: async () => ({ state: 'succeeded', postcondition: {} }),
  }
  const tools = new Map(buildDecisions(ego, actionFields(body), task, { retryPositionM: .02, maxModelCalls: 100 }, body).map(t => [t.name,t]))
  const call = async (tool, input) => {
    task.step++
    const output = await tools.get(tool).execute(input, { concludeTurn() {} })
    if (tool === 'Execute') task.observations.set(task.step, { tool, status: 'completed', content: [] })
    return output
  }
  const inspect = { printGrid: { side: fixture.side, widthM: fixture.widthM }, strategy: 'Verify position.', check: 'Has a resting item moved?' }
  const { workspace } = await call('Explore', inspect)
  const at = dx => [workspace.board[0] + dx, ...workspace.board.slice(1)]
  const before = { ...fixture.openView.tiles[0], row: 1, col: 1, source: at(0), turnDeg: 0 }
  const after = { ...before, source: at(.18) }
  Object.assign(view, { status: 'matched', stamp: 1, tiles: [before], plainFaces: [{ source: at(.06) }] })
  assert.deepEqual((await call('Explore', inspect)).progress.gained, ['[1,1]'])
  async function act(plan, tile, plainFaces = []) {
    const execute = await call('Execute', { planStep: plan.step })
    view.stamp++
    view.tiles = [tile]
    view.plainFaces = plainFaces
    return call('Reflect', { memoryStep: execute.step, evidence: 'Open hand.', conclusion: 'Inspect.', prepareNext: true })
  }
  const first = await call('Plan', { transfer: { operation: 'next' }, expected: 'Expose a new item.' })
  assert.equal(first.transfer.flip, true)
  const loss = await act(first, after)
  assert.deepEqual(loss.progress.lost, ['[1,1]'])
  assert.deepEqual(loss.readyPlan.transfer.cell, [1, 1])
  const repair = await act(loss.readyPlan, before, [{ source: at(.065) }])
  assert.deepEqual(repair.progress.restored, ['[1,1]'])
  assert.equal(repair.readyPlan.transfer.flip, true)
  const risk = await act(repair.readyPlan, after)
  assert.equal(risk.nextDecision, 'Explore')
  assert.equal(risk.progress.cycles[0].repeatedApproach, true)
  assert.equal(risk.readyPlan, undefined)
  assert.equal((await call('Explore', inspect)).needsEvidence, true)
  view.stamp++
  await call('Explore', inspect)
  assert.equal(task.recovery, undefined)
  const plan = await call('Plan', { transfer: { source: at(.061), target: at(.23) }, expected: 'Move to a different spot.' })
  assert.equal(plan.feasible, false)
  assert.equal(plan.affected, '[1,1]')
  const restore = await call('Plan', { transfer: { operation: 'next' }, expected: 'Restore.' })
  assert.equal(restore.feasible, true)
  const guarded = await act(restore, before, [{ source: at(.06) }])
  assert.equal(guarded.readyPlan, undefined)
  assert.match(guarded.previewIssue, /repeatedly disturbed/)
  assert.equal(guarded.nextDecision, 'Explore')
})
