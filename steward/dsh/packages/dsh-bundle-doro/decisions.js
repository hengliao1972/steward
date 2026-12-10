/** Model-visible Doro decisions and the Ego operations each can perform. */
import { randomUUID } from 'node:crypto'
import { isDeepStrictEqual } from 'node:util'
import { measure, movementResult, unchangedEvidence, validateCheck, verificationSchema } from './evidence.js'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { egoTools } from '@steward/dsh-tool-ego'
import { boardReport, previewTransfer, printWorkspace, transferField } from './transfer.js'

const requiredText = description => ({ type: 'string', required: true, description })
const output = { schema: { type: 'json' }, render: (_args, { cameraImage, ...result }) => [
  { type: 'text', text: JSON.stringify(result) }, ...(cameraImage ? [{ type: 'image', attachment: cameraImage }] : []),
] }
/** Operator guidance indexed by the live Ego embodiment ID. */
export const bodyGuides = {
  'steward-bot': '直线臂沿底盘 +X 前伸，升降沿 +Z。用 tcpInBase 和 Plan 的预测位姿对齐夹取位置，闭爪后读取 holding。',
  'cobot-magic': '使用头部和腕部观测区分左右操作空间。按本局可用手侧选择 Piper 手臂。',
  'agilex-usd': '平面底盘承载双 Piper 臂。升降后重新观察，按本局列出的手侧和行程规划。',
  'robocasa-panda-omron': '用环境相机定位，腕部相机核对 Panda 单臂的操作。',
  'simplerenv-google-robot': '使用 overhead_camera 观察。以本局底座和手臂可达范围选择目标。',
}

/**
 * Select action parameters for the identified body and its current adapter.
 * Body fields default to required. DSH represents optional fields by omitting the marker.
 * @param body - live Ego body guide.
 * @returns ordered action array accepted by Plan and Execute.
 */
export function actionFields(body) {
  if (!Object.hasOwn(bodyGuides, body.embodiment) || !body.guide || !body.controls
      || !Array.isArray(body.sensors) || !Array.isArray(body.joints) || !Array.isArray(body.arms)) {
    throw new Error('Doro requires an identified Ego instance with body controls enabled.')
  }
  const variants = Object.entries(body.controls).map(([name, fields]) => {
    const properties = { action: { type: 'string', enum: [name], required: true } }
    for (const [key, { length, minimum, maximum, required = true, ...schema }] of Object.entries(fields)) {
      const details = [schema.description, length && `Exactly ${length} numbers.`,
        minimum !== undefined && `Range [${minimum}, ${maximum}].`].filter(Boolean).join(' ')
      properties[key] = { ...schema, ...(required !== false && { required }), ...(details && { description: details }),
        ...(schema.type === 'array' && { items: { type: 'number' } }) }
    }
    return { type: 'object', additionalProperties: false, properties }
  })
  if (!variants.length) throw new Error('The connected adapter provides no body actions.')
  return { actions: { type: 'array', required: true, description: 'Ordered, nonempty body action block.',
    items: variants.length === 1 ? variants[0] : { oneOf: variants } } }
}

/**
 * Create the six decision tools for this agent.
 * @param ego - client pinned to this task's robot instance.
 * @param fields - motion parameters supported by that body.
 * @param task - current call count and recorded feedback.
 * @param config - model budget and maximum wait per body job.
 * @param body - controls and observable signals of the identified body.
 * @returns the six native tool definitions.
 */
export function buildDecisions(ego, fields, task, config, body) {
  const native = new Map(egoTools(ego, 'general').map(tool => [tool.name, tool]))
  const verify = verificationSchema(body)
  const cameras = body.feedbackSignals?.cameraFrames ?? []
  const transfers = body.embodiment === 'steward-bot' && body.controls.navigate?.alignment && body.controls.gripper?.expect
  const optionalActions = { ...fields.actions }
  delete optionalActions.required
  async function inspectPrint(parameters, signal) {
    const grid = await ego.printGrid(parameters.side, parameters.widthM, signal)
    const key = [parameters.side, parameters.widthM]
    if (!isDeepStrictEqual(task.printKey, key)) task.workspace = undefined
    task.printKey = key
    task.printParameters = parameters
    task.grid = grid
    if (!task.workspace && grid.tabletop) task.workspace = printWorkspace(grid, (await ego.summary(signal)).self)
    return { grid, ...(task.workspace && { workspace: task.workspace, board: boardReport(grid, task.workspace.board) }) }
  }
  async function handoffIssue(actions, check, signal) {
    const lastGrasp = actions.findLastIndex(a => a.action === 'gripper' && a.mode === 'close')
    let grippers
    for (let i = 0; i < lastGrasp; i++) {
      const release = actions[i]
      if (release.action !== 'gripper' || release.mode !== 'open') continue
      const travel = actions.findIndex((a, index) => index > i && index < lastGrasp && a.action === 'navigate')
      if (travel < 0) continue
      const previous = actions.slice(0, i).findLast(a => a.action === 'gripper' && a.arm === release.arm)
      if (previous?.mode !== 'close' && check?.kind !== 'placed') {
        grippers ??= (await ego.bodyFeedback(signal)).grippers
        const hand = release.arm ? grippers?.[release.arm + '_link6'] : Object.values(grippers ?? {})[0]
        if (hand?.holding === false || hand?.holdingHandle === true) continue
      }
      return { feasible: false, actionIndex: travel + 1, reason: 'Split the delivery before travel to the next manipulation. Release, clear the view, and verify the target on its support before continuing.' }
    }
  }
  const memoryStep = { type: 'integer', description: 'Optional step number of an earlier Observe or Execute result to recall from this task.' }
  function tool(name, description, parameters, execute) {
    return defineTool({ name, description, parameters, output, async execute(args, exec) {
      const { memoryStep = name === 'Reflect' ? (task.recovery === 'Reflect' ? task.reviewStep : task.lastExecuteStep) : undefined, ...input } = args
      const recall = memoryStep
      if (name === 'Reflect' && task.observations.get(recall)?.tool !== 'Execute') throw new Error('Choose an Execute result from this task to reflect on.')
      if (recall !== undefined && !task.observations.has(recall)) throw new Error('Choose an Observe or Execute step from this task.')
      if (name === 'Reflect' && task.recovery === 'Reflect' && recall !== task.reviewStep)
        throw new Error('Reflect on Execute step ' + task.reviewStep + ' before planning further motion.')
      const result = await execute(input, exec)
      if (name === 'Exit' || task.calls >= config.maxModelCalls) exec.concludeTurn()
      return { ...result, remainingModelCalls: config.maxModelCalls - task.calls, step: task.step, ...(recall === undefined ? {} : { memoryStep: recall, fromMemory: task.observations.get(recall) }) }
    } })
  }
  return [
    tool('Plan', 'Check a proposed body action block and record its expected result. Consult verifier experience and current observations.', {
      ...(transfers ? { actions: optionalActions, transfer: transferField } : fields), verify, memoryStep, expected: requiredText('Observable result expected after the block.'),
    }, async ({ expected, actions, transfer, verify }, exec) => {
      if (Boolean(actions) === Boolean(transfer)) throw new Error('Plan exactly one of actions or transfer.')
      validateCheck(verify)
      let preview
      if (transfer) {
        const feedback = await ego.bodyFeedback(exec.signal)
        const pending = transfer.operation === 'decant' && task.pendingPour
        if (pending) {
          if (!Object.values(feedback.grippers ?? {}).some(hand => hand.holding)) {
            task.pendingPour = undefined
            task.recovery = 'Explore'
            throw new Error('Test grasp was lost. Explore the rim and start a new grasp.')
          }
          const phase = pending.phase ?? 'restore'
          const block = { pour: pending.carry, clear_tile: pending.clearTile, restore: pending.restore }[phase]
          const check = await ego.previewBlock(block, exec.signal)
          preview = { ...check, actions: block, transfer: { ...pending.transfer, phase } }
        } else {
          preview = await previewTransfer(transfer, task.grid, task.workspace, body, feedback,
            block => ego.previewBlock(block, exec.signal))
        }
        actions = preview.actions
      } else {
        preview = await handoffIssue(actions, verify, exec.signal) ?? await ego.previewBlock(actions, exec.signal)
      }
      const { pendingPour, ...visible } = preview
      if (preview.feasible) {
        task.plan = { step: task.step, expected, actions, verify, transfer: preview.transfer, pendingPour }
        task.rejectedPlans = 0
      } else if (++task.rejectedPlans >= 2) {
        task.recovery = 'Explore'
      }
      return { expected, ...(actions && { actions }), ...visible, nextDecision: preview.feasible ? 'Execute' : 'Explore', ...(verify && { verify }),
        ...(verify?.kind === 'surface_contact' && { evidence: measure(verify) }) }
    }),
    tool('Explore', 'Use this task’s previous attempts to propose a different strategy and a way to test it.', {
      memoryStep,
      ...(body.printGrid && { printGrid: { type: 'object', additionalProperties: false, description: 'Register RGB-D tile faces to the same-scale square reference print. Capture the lid before opening, then repeat over exposed tiles.',
        properties: { side: { type: 'integer', required: true, description: 'Tiles per side.' },
          widthM: { type: 'number', required: true, description: 'Width of the assembled picture in metres.' } } } }),
      strategy: requiredText('An alternative to the attempts in Memory.'),
      check: requiredText('Feedback that would distinguish success from failure.'),
    }, async ({ printGrid, ...args }, exec) => {
      const previousStamp = task.grid?.stamp
      const seen = printGrid ? await inspectPrint(printGrid, exec.signal) : {}
      task.rejectedPlans = 0
      if (task.recovery === 'Explore') task.recovery = undefined
      const complete = seen.board && seen.board.aligned === seen.board.required
      const sameView = seen.grid && seen.grid.stamp === previousStamp
      return { ...args, ...seen, ...(complete && { nextDecision: 'Exit' }),
        ...(sameView && { sameView: true, viewHint: 'Compare a different camera pose if the current measurement is inconclusive.' }),
        previousFeedbackStep: task.feedbackStep }
    }),
    tool('Reflect', 'Read an Execute result from Memory, compare it with the intended result and record the lesson.', {
      memoryStep,
      ...(transfers && body.printGrid && { prepareNext: { type: 'boolean', description: 'After confirming a printed tile, optionally preview the next transfer. Execute readyPlan.step to run it.' } }),
      evidence: requiredText('What actually happened after an attempted action.'),
      conclusion: requiredText('What worked or should change in the next attempt.'),
    }, async ({ prepareNext, ...args }, exec) => {
      if (task.recovery !== 'Reflect') return { ...args }
      const seen = task.reviewTransfer && task.printParameters ? await inspectPrint(task.printParameters, exec.signal) : {}
      const cell = task.reviewTransfer?.cell
      const observed = cell && seen.board?.tiles.find(t => t.row === cell[0] && t.col === cell[1])
      const room = task.workspace
      if (task.pendingPour && seen.grid) {
        const pending = task.pendingPour
        const atGrasp = seen.grid.observedRims?.filter(p => Math.hypot(p[0]-pending.rim[0], p[1]-pending.rim[1]) < room.size * 0.42) ?? []
        const rise = atGrasp.length ? Math.max(...atGrasp.map(p => p[2])) - pending.rim[2] : null
        pending.phase = rise !== null && rise > 0.018 ? 'pour' : rise !== null && Math.abs(rise) < 0.012 ? 'clear_tile' : 'restore'
        task.recovery = undefined
        return { ...args, ...seen, rimRiseM: rise, continuation: pending.phase, nextDecision: 'Plan',
          hint: 'Plan transfer.operation decant again to run the indicated continuation. Only a measured rise of the rim permits pouring.' }
      }
      const movedBox = task.reviewTransfer?.operation === 'decant' && !['clear_tile','restore'].includes(task.reviewTransfer.phase) && seen.grid && room
        ? seen.grid.observedRims?.some(p => Math.hypot(p[0]-room.boxPark[0], p[1]-room.boxPark[1]) < room.size*0.36)
        : undefined
      const movedLid = task.reviewTransfer?.operation === 'uncover' && seen.grid && room
        ? seen.grid.referenceVisibleAt.some(p => Math.hypot(p[0]-room.lidPark[0], p[1]-room.lidPark[1]) < room.size*0.36)
        : undefined
      const complete = seen.board && seen.board.aligned === seen.board.required
      const flipUnconfirmed = task.reviewTransfer?.flip && seen.grid?.plainFaces?.some(face =>
        Math.hypot(face.source[0]-task.reviewTransfer.source[0], face.source[1]-task.reviewTransfer.source[1]) < seen.grid.pitchM * 0.36)
      const canFlip = seen.board?.plainFaces.some(face => Math.abs(face.source[2]-room.tableZ) < seen.grid.pitchM*0.45)
      const noCandidate = task.reviewTransfer?.operation === 'next' && seen.board
        && !seen.board.nextCell && !canFlip && !complete
      const needsView = movedBox === false || task.reviewFailed || (cell && !observed?.aligned)
        || seen.grid?.status === 'need_reference' || noCandidate || flipUnconfirmed
      task.recovery = needsView ? 'Explore' : undefined
      let readyPlan
      if (prepareNext && task.reviewTransfer?.operation === 'next' && !task.recovery && !complete && seen.board) {
        let checked
        try {
          checked = await previewTransfer({ operation: 'next' }, task.grid, room, body, await ego.bodyFeedback(exec.signal),
            block => ego.previewBlock(block, exec.signal))
        } catch (error) {
          if (exec.signal?.aborted) throw error
          checked = { feasible: false, reason: error.message }
        }
        if (checked.feasible) {
          const expected = checked.transfer.flip ? 'Turn over the measured plain face and reobserve it.' : 'Place the matched tile in the selected empty cell.'
          task.plan = { step: task.step, expected, actions: checked.actions, transfer: checked.transfer }
          readyPlan = task.plan
        } else {
          task.recovery = 'Explore'
          seen.previewIssue = checked.reason
        }
      }
      return { ...args, ...seen, ...(readyPlan && { readyPlan }), ...(movedBox !== undefined && { emptyBoxAtParkingArea: movedBox }),
        ...(movedLid !== undefined && { lidAtParkingArea: movedLid }), ...(cell && { placement: observed?.aligned ? 'aligned' : 'unconfirmed' }),
        nextDecision: task.recovery ?? (complete ? 'Exit' : readyPlan ? 'Execute' : 'Plan') }
    }),
    tool('Observe', 'Read sensor detections or the current pose, encoders and hand feedback.', {
      source: { ...requiredText('Choose one observation.'), enum: ['sensors', 'state'] },
      verify,
      ...(cameras.length && { camera: { type: 'string', enum: cameras,
        description: 'Choose a camera with source sensors to inspect its actual RGB image.' } }),
    }, async ({ source, camera, verify }, exec) => {
      if (verify) {
        if (source !== 'state' || camera !== undefined) throw new Error('Use Observe(state) to recheck current evidence.')
        validateCheck(verify)
        const state = await native.get('ego_state').execute({}, exec)
        const bodyFeedback = await ego.bodyFeedback(exec.signal)
        return { ...state, bodyFeedback, verify, evidence: measure(verify, state, bodyFeedback, undefined, config.maxObservationAgeS) }
      }
      if (camera === undefined) return source === 'sensors' ? native.get('ego_observe').execute({}, exec)
        : { ...await native.get('ego_state').execute({}, exec), bodyFeedback: await ego.bodyFeedback(exec.signal) }
      if (source !== 'sensors') throw new Error('Choose source sensors to inspect a camera.')
      const { jpeg, ...sample } = await ego.observe(exec.signal, camera)
      const attachments = exec.agent.ctx.get('attachments')
      const route = exec.agent.session.requestHeader()?.config ?? exec.agent.options
      const model = await exec.agent.ctx.llm.resolveModelInfo(route.provider, route.model, exec.signal)
      if (!model.inputModalities?.includes('image')) return { ...sample, imageUnavailable: 'The current model accepts text only.' }
      if (!attachments || typeof jpeg !== 'string') throw new Error('Camera image or attachment storage unavailable.')
      const byteCap = Math.min(attachments.imageLimits.maxImageBytes, attachments.imageLimits.maxMessageImageBytes)
      if (!jpeg.length || jpeg.length > 4 * Math.ceil(byteCap / 3)) throw new Error('Camera image outside the attachment size limit.')
      const cameraImage = await attachments.saveImage({ data: Buffer.from(jpeg, 'base64'), mediaType: 'image/jpeg', name: camera + '.jpg' })
      return { ...sample, cameraImage }
    }),
    tool('Execute', 'Run the ordered block. An exact match uses the last feasible Plan expectation. Check evidence after execution.',
      { actions: optionalActions, planStep: { type: 'integer', description: 'Run the latest feasible Plan by step number, without repeating its actions.' }, verify }, async ({ actions, planStep, verify }, exec) => {
        if (planStep !== undefined) {
          if (actions || !task.plan || task.plan.step !== planStep) throw new Error('Choose the latest feasible planStep or supply actions.')
          actions = task.plan.actions
        }
        if (!actions) throw new Error('Supply actions or the latest feasible planStep.')
        const plan = isDeepStrictEqual(actions, task.plan?.actions) ? task.plan : undefined
        task.plan = undefined
        task.grid = undefined
        task.pendingPour = undefined
        const check = verify ?? plan?.verify
        validateCheck(check)
        let issue
        if (plan?.transfer) {
          const hand = Object.values((await ego.bodyFeedback(exec.signal)).grippers ?? {})[0]
          const startsHolding = ['pour', 'restore', 'clear_tile'].includes(plan.transfer.phase)
          if (hand?.holding !== startsHolding || hand.holdingHandle) {
            issue = { feasible: false, reason: 'Gripper state changed after the transfer preview. Observe the hand before replanning.' }
          }
        } else {
          issue = await handoffIssue(actions, check, exec.signal)
        }
        if (issue) {
          if (plan?.transfer) {
            task.recovery = 'Reflect'
            task.reviewStep = task.step
            task.reviewFailed = true
            task.reviewTransfer = plan.transfer
          }
          return { ...issue, state: 'rejected', ...(task.recovery && { nextDecision: task.recovery }),
            postcondition: { completed: 0, total: actions.length } }
        }
        let before
        if (check?.kind === 'closer') {
          before = measure(check, await ego.summary(exec.signal), await ego.bodyFeedback(exec.signal), undefined, config.maxObservationAgeS)
        }
        const requestId = randomUUID()
        let job
        try {
          job = await ego.executeBlock(actions, requestId, exec.signal)
          if (job.state === 'running') job = await ego.wait(job.id, config.waitSeconds, exec.signal)
        } catch (error) {
          try {
            await ego.cancelBlock(requestId)
          } catch (cancelError) {
            throw new AggregateError([error, cancelError], `Execution failed (${error.message}) and stop was unconfirmed (${cancelError.message}). Observe the body before continuing.`)
          }
          throw error
        }
        if (job.state === 'running') {
          await ego.cancelBlock(requestId)
          job = await ego.wait(job.id, config.waitSeconds, exec.signal)
          if (job.state === 'running') throw new Error('Block is still stopping. Observe the body before continuing.')
        }
        const feedback = job.postcondition?.bodyFeedback
        let evidence
        if (check) {
          try {
            const state = check.kind === 'surface_contact' || (check.kind === 'holding' && !check.target)
              ? undefined : await ego.summary(exec.signal)
            evidence = measure(check, state, feedback, feedback?.stamp ?? job.started, config.maxObservationAgeS)
            if (check.kind === 'closer') evidence = movementResult(before, evidence)
          } catch (error) {
            evidence = { status: 'unknown', reason: 'Post-motion observation unavailable: ' + error.message }
          }
        } else {
          evidence = { status: 'unknown', reason: 'No observable check selected. Joint arrival alone does not establish task progress.' }
        }
        const jointProbe = actions.every(a => ['extend', 'set_lift', 'turn_wrist'].includes(a.action))
        const sameQuestion = check ? isDeepStrictEqual(task.lastCheck, check) : !task.lastCheck && jointProbe && task.lastJointProbe
        const noNewEvidence = sameQuestion && unchangedEvidence(task.lastEvidence, evidence)
        task.pendingPour = job.state === 'succeeded' ? plan?.pendingPour : undefined
        task.reviewTransfer = plan?.transfer
        const released = plan?.transfer && check?.kind === 'holding' && !check.target && evidence.held === false
          && job.postcondition?.handSamples?.some(s => Object.values(s.grippers ?? {}).some(g => g.holding))
        task.reviewFailed = job.state !== 'succeeded' || (evidence.status === 'not_met' && !released)
        if (task.reviewFailed || (plan?.transfer && task.printParameters)) {
          task.recovery = 'Reflect'
          task.reviewStep = task.step
        }
        else if (noNewEvidence) task.recovery = 'Explore'
        task.lastJointProbe = jointProbe
        task.lastCheck = check
        task.lastEvidence = evidence
        return { ...job, ...(plan && { planStep: plan.step, expected: plan.expected }), ...(check && { verify: check }),
          evidence, ...(task.recovery && { nextDecision: task.recovery }), ...(noNewEvidence && { noNewEvidence: true, hint: 'Repeated block without a verifiable outcome. Choose a supported signal or change viewpoint.' }) }
      }),
    tool('Exit', 'End this task and pass the trajectory to the external verifier.', {
      reason: { ...requiredText('Why the model is stopping.'), enum: ['completed', 'gave_up'] },
      summary: requiredText('Report the evidence or unsuccessful attempts to the operator.'),
    }, async ({ reason, summary }) => {
      if (!summary.trim()) throw new Error('Exit requires an explanation.')
      return { reason, summary }
    }),
  ]
}
