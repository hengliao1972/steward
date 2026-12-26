/** Replay measured geometry and motion outcomes without a model or simulator. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { budget, compact, executeTabletop, options } from './tabletop.mjs'

function state(used = 0, holding = false, q = [0, 1, 0, 0]) {
  return {
    tcpInBase: { p: [.6, .04, .18], q },
    grippers: { gripper: { holding, openingM: holding ? .04 : .08, controlStep: used, controlLimit: 50 } },
  }
}
const block = { color: 'blue', xyM: [.48, .1], visibleSpanXYM: [.04, .04], topZM: .04 }
const tray = { color: 'neutral', xyM: [.6, -.08], visibleSpanXYM: [.055, .05], topZM: .015 }
const surface = { tableZM: 0, raised: [block], flatPigment: [] }
const target = { action: 'move_tcp', frame: 'base', position: [.6, .02, .12], orientation: [0, 1.001, 0, 0] }
const open = { action: 'gripper', mode: 'open' }

test('Plan merges repeated poses but preserves turns and release of a load', () => {
  const turn = { ...target, orientation: [0, 0, 1, 0] }
  const plan = compact([open, target, target, turn], state())
  assert.equal(plan.removed, 2)
  assert.deepEqual(plan.actions[0].orientation, [0, 1, 0, 0])
  assert.deepEqual(plan.actions[1], turn)
  assert.deepEqual(compact([open], state(0, true)).actions, [open])
  assert.throws(() => compact([{ ...target, orientation: [0, 0, 0, 0] }], state()), /near-unit/)
  assert.throws(() => budget(state(51)), /clock/)
})

test('A tray and a load produce one low release plan, without a second pickup', () => {
  const choices = options({ ...surface, raised: [block, tray] }, state())
  const expected = JSON.parse(readFileSync(new URL('deposit.expected.json', import.meta.url)))
  assert.deepEqual(choices, expected)
  assert.deepEqual(Object.keys(choices), ['deposit'])
  const { actions } = choices.deposit
  assert.deepEqual(actions[5].position, [.6, -.08, .038])
  assert.equal(actions[6].mode, 'open')
  assert.deepEqual(options(surface, state(10, true)), {})
  assert.deepEqual(options(surface, state(50)), {})
})

test('A hidden target produces no transport proposal. Stacking follows both measured colors and the wrist yaw.', () => {
  assert.deepEqual(Object.keys(options(surface, state())), ['lift'])
  const other = { ...block, xyM: [.34, -.1], color: 'green' }
  const q = [0, Math.SQRT1_2, Math.SQRT1_2, 0]
  const plans = options({ ...surface, raised: [block, other] }, state(0, false, q))
  assert.deepEqual(plans.stack_blue.actions[4].position.slice(0, 2), other.xyM)
  assert.deepEqual(plans.stack_green.actions[4].position.slice(0, 2), block.xyM)
  assert.ok(plans.stack_green.actions[0].orientation.every((v, i) => Math.abs(v - q[i]) < 1e-12))
})

test('A rod pivots about its measured axis. Contact with a block requires an aligned rod and target.', () => {
  const rod = { color: 'red', xyM: [.6, .04], longAxisXY: [1, 0], visibleSpanXYM: [.19, .04], topZM: .04 }
  const candidate = { ...rod, axisXY: [1, 0], widthM: .04, halfLengthM: .095, graspDownQ: [0, 1, 0, 0] }
  const scene = { ...surface, raised: [rod, { ...rod, color: 'blue' }], rodCandidates: [candidate] }
  const moves = options(scene, state()).stand.actions
  assert.equal(moves[1].expect, 'holding')
  assert.ok(moves[2].position[0] < moves[0].position[0])
  assert.ok(moves[2].position[2] > .095 && Math.abs(moves[2].orientation[3]) > .7)
  const poke = { ...surface, raised: [block, { ...rod, xyM: [.3, .1] }], flatPigment: [{ ...tray, xyM: [.7, .1] }] }
  assert.equal(options(poke, state()).poke.actions.length, 8)
  assert.equal(options({ ...poke, flatPigment: [tray] }, state()).poke, undefined)
})

test('The executor stops at the control horizon and after a lost grasp', async () => {
  for (const step of [3, 50]) {
    let count = 0
    const ego = {
      bodyFeedback: async () => state(count ? step : 0),
      async executeBlock() {
        count++
        return { state: 'succeeded', postcondition: { bodyFeedback: state(step, true) } }
      },
    }
    const result = await executeTabletop(ego, [{ action: 'gripper', mode: 'close', expect: 'holding' }, target], undefined, 2)
    assert.equal(result.state, 'failed')
    assert.match(result.message, step === 50 ? /horizon/ : /Grip/)
    assert.equal(result.postcondition.checkpoints[0].end, step)
    assert.equal(count, 1)
  }
})

test('A slow stop must be confirmed before any following motion', async () => {
  const log = []
  const ego = {
    bodyFeedback: async () => state(),
    async executeBlock(_, id) { log.push('start'); return { id, state: 'running' } },
    async wait(id) { return { id, state: log.includes('cancel') ? 'stopped' : 'running' } },
    async cancelBlock() { log.push('cancel') },
  }
  const result = await executeTabletop(ego, [target, open], undefined, 1)
  assert.deepEqual(log, ['start', 'cancel'])
  assert.equal(result.state, 'stopped')
  ego.wait = async () => { throw new Error('lost connection') }
  ego.cancelBlock = async () => { throw new Error('stop unconfirmed') }
  await assert.rejects(executeTabletop(ego, [target, open], undefined, 1), AggregateError)
})
