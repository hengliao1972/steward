/** Keyless replay of the camera, plan and clock checks through a prepared RSI bundle. */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const fixture = JSON.parse(readFileSync(new URL('stand.session.json', import.meta.url)))
const bundle = resolve(process.argv[2], 'rsi/profiles/rsi/node_modules/@steward/dsh-bundle-rsi')
const { buildDecisions, actionFields } = await import(pathToFileURL(resolve(bundle, 'decisions.js')))
const body = { embodiment: 'maniskill3-panda', guide: 'Panda', arms: [], sensors: [], joints: [], controls: { move_tcp: {}, gripper: {} }, feedbackSignals: { cameraFrames: ['base_camera'] } }
const gripper = { controlStep: 0, controlLimit: 50, openingM: .08, holding: false }
const ego = {
  observe: async (_, camera) => ({ t: 0, camera, snapshotId: 'start', surfaceLandmarks: { tabletop: fixture.tabletop } }),
  bodyFeedback: async () => ({ tcpInBase: fixture.tcpInBase, grippers: { gripper } }),
  previewBlock: async actions => {
    assert.deepEqual(actions, fixture.actions)
    return { feasible: true }
  },
  executeBlock: async () => assert.fail('A stale plan reached the robot'),
}
const task = { step: 1, calls: 1, observations: new Map(), rejectedPlans: 0 }
const config = { version: 'v8', maxModelCalls: 100, waitSeconds: 600 }
const tools = Object.fromEntries(buildDecisions(ego, actionFields(body), task, config, body).map(t => [t.name, t]))
const exec = { agent: {
  ctx: { get: () => undefined, llm: { resolveModelInfo: async () => ({ inputModalities: ['text'] }) } },
  session: { requestHeader: () => ({ config: { model: 'deepseek-flash' } }) },
} }
const camera = await tools.Observe.execute(fixture.observe, exec)
assert.deepEqual(camera.tabletopOptions, fixture.tabletopOptions)
assert.deepEqual(camera.controlBudget, fixture.budget)
task.step = task.calls = 2
const plan = await tools.Plan.execute(fixture.plan, exec)
assert.deepEqual(plan.actions, fixture.actions)
assert.deepEqual(plan.cost, fixture.cost)
assert.equal(plan.nextDecision, 'Execute')
assert.equal(plan.executeStep, 2)
task.step = task.calls = 3
gripper.controlStep = 1
await assert.rejects(tools.Execute.execute({ planStep: plan.executeStep }, exec), /arm moved after preview/)
console.log('Recorded Observe and Plan matched. Execute rejected a stale preview.')
