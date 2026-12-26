/** Model-visible RSI decisions and the Ego operations each can perform. */
import { frameIssue, alignLandmarkField, approachPairField, compareApproaches, compareSideRoll, landmarkIssue, measureScrewEntry, previewLandmark, rollSetup, rollSetupField, screwEntryField, sideRollField } from './assembly-plan.js'
import { randomUUID } from 'node:crypto'
import { isDeepStrictEqual } from 'node:util'
import { measure, movementResult, unchangedEvidence, validateCheck, verificationSchema } from './evidence.js'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { egoTools } from '@steward/dsh-tool-ego'
import { handFor, motionProfile } from './cartesian.js'
import { boardReport, previewTransfer, printWorkspace, registeredPositions, transferField } from './transfer.js'
import { createProgress } from './progress.js'
import { bindSkill, distillField, distillSkill, skillField, transferVariant } from './task-skills.js'
import { fitField, fitIssue, pressReview, previewFit, shaftInHand } from './fit.js'
import { previewWork, workField } from './workbench.js'

const requiredText = description => ({ type: 'string', required: true, description })
/** The controller reserves the final request attempt for an Exit summary. */
export const limitReason = 'model_call_limit'
const limitNotice = '模型调用预算已达上限。'

/**
 * Keep the model's evidence when available and identify a controller-generated fallback.
 * @param task - last tool feedback before the reserved call.
 * @param summary - model summary, if the final Exit supplied one.
 * @param failure - request failure code, if the final attempt failed.
 * @returns the reason and operator-facing summary for Memory and the tool result.
 */
export function budgetExit(task, summary, failure) {
  const requestError = failure ? '最后一次模型请求失败（' + failure + '）。' : ''
  if (task.awaitingSuccessExit) {
    return { reason: limitReason, summary: limitNotice + requestError + '任务执行已成功，但未收到模型的有效 Exit 总结。' }
  }
  let text = summary?.trim()
  if (!text || text === limitNotice) {
    const previous = task.lastFeedback
    const progress = previous
      ? '最近一次工具调用为第 ' + previous.step + ' 步 ' + previous.name + (previous.error ? '，返回错误。' : '，已返回结果。')
      : '本轮没有可用的工具反馈。'
    text = (requestError || '模型未提供有效的 Exit 总结。') + progress + '任务完成情况未确认。'
  }
  return { reason: limitReason, summary: text.startsWith(limitNotice) ? text : limitNotice + text }
}

const output = { schema: { type: 'json' }, render: (_args, { cameraImages = [], ...result }) => [
  { type: 'text', text: JSON.stringify(result) }, ...cameraImages.map(attachment => ({ type: 'image', attachment })),
] }

async function cameraAttachments(exec, samples) {
  const { agent, signal } = exec
  const route = agent.session.requestHeader()?.config ?? agent.options
  const model = await agent.ctx.llm.resolveModelInfo(route.provider, route.model, signal)
  if (!model.inputModalities?.includes('image')) return { imageUnavailable: 'The current model accepts text only.' }
  const attachments = agent.ctx.get('attachments')
  if (!attachments) throw new Error('Camera image or attachment storage unavailable.')
  const limits = attachments.imageLimits
  if (samples.length > limits.maxImagesPerMessage) throw new Error('Too many camera images. Choose fewer views.')
  let remaining = limits.maxMessageImageBytes
  const buffers = samples.map(({ jpeg }) => {
    const cap = Math.min(limits.maxImageBytes, remaining)
    if (typeof jpeg !== 'string' || !jpeg.length || jpeg.length > 4 * Math.ceil(cap / 3))
      throw new Error('Camera image outside the attachment size limit.')
    const data = Buffer.from(jpeg, 'base64')
    if (!data.length || data.length > cap) throw new Error('Camera image outside the attachment size limit.')
    remaining -= data.length
    return data
  })
  const cameraImages = []
  for (const [i, data] of buffers.entries()) {
    cameraImages.push(await attachments.saveImage({ data, mediaType: 'image/jpeg', name: samples[i].sample.camera + '.jpg' }))
  }
  return { cameraImages }
}

/** Operator guidance indexed by the live Ego embodiment ID. */
export const bodyGuides = {
  'libero-mounted-panda': '固定 Panda 单臂，agentview 环境相机与腕部相机，使用基座坐标下的绝对 TCP。',
  'libero-mounted-panda-floor': '固定 Panda 单臂，agentview 环境相机与腕部相机，使用基座坐标下的绝对 TCP。',
  'robotwin-aloha-agilex': '固定底座，双 Piper 臂。使用头部和腕部观测区分左右操作空间。按本局可用手侧选择手臂。',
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
    throw new Error('RSI requires an identified Ego instance with body controls enabled.')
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
  const batchViews = config.version === 'v11' && cameras.length > 0
  const directPlan = config.version === 'v10' || config.version === 'v11'
  const v9 = config.version === 'v9' || directPlan
  const motion = !directPlan && v9 && motionProfile(body, config.motion)
  const sliding = v9 ? motion?.kind === 'slide' : body.embodiment === 'steward-bot' && body.controls.navigate?.alignment && body.controls.gripper?.expect
  const transfers = v9 ? Boolean(motion) : sliding
  const landmarks = sliding && body.objectLandmarks && cameras.length > 0
  const wristAxes = body.controls.turn_wrist?.axis?.enum ?? []
  const refreshCamera = body.refreshCamera && cameras.length > 0
  const shaftSetup = landmarks && ['wrist_yaw', 'wrist_roll'].every(axis => wristAxes.includes(axis))
  const fitting = shaftSetup && body.assemblyMeasurements && body.controls.set_lift?.toleranceM && body.controls.extend?.toleranceM
  const workbench = fitting && refreshCamera && config.work && ['head_camera', 'wide_camera', 'hand_camera'].every(c => cameras.includes(c))
  if (workbench && config.work.offerFastening !== undefined && typeof config.work.offerFastening !== 'boolean')
    throw new Error('Set work.offerFastening to true or false.')
  if (workbench && (!['aisleM', 'partRiseM'].every(key => Number.isFinite(config.work[key]) && config.work[key] > 0) ||
      !Number.isFinite(config.work.turnOffsetDeg) || Math.abs(config.work.turnOffsetDeg) >= 90))
    throw new Error('Set positive work.aisleM, work.partRiseM and a turnOffsetDeg within a quarter turn.')
  if (fitting && (!['clearanceM', 'toleranceM', 'releaseGapM', 'dwellS'].every(key =>
    Number.isFinite(config.fit?.[key]) && config.fit[key] > 0) || config.fit.toleranceM > body.controls.set_lift.toleranceM.maximum ||
    config.fit.toleranceM > body.controls.extend.toleranceM.maximum || config.fit.dwellS > body.controls.set_lift.holdS?.maximum))
    throw new Error('Set positive fit clearanceM, toleranceM, releaseGapM and dwellS within the sliding arm limits.')
  const optionalActions = { ...fields.actions }
  delete optionalActions.required
  task.skills = new Map()
  task.executions = new Map()
  if (config.retryPositionM !== undefined && !(Number.isFinite(config.retryPositionM) && config.retryPositionM > 0))
    throw new Error('Set retryPositionM to a positive distance in metres.')
  function progress() {
    return task.progress ??= createProgress(config.retryPositionM)
  }
  function requireExploration() {
    task.recovery = 'Explore'
    task.plan = undefined
    progress().requireObservation()
  }
  async function cameraSample(camera, fresh, signal) {
    task.cameraObservation = undefined
    const upright = fitting && task.fitLoad?.operation === 'stand'
    const hand = upright && camera === 'head_camera' && cameras.includes('hand_camera')
      ? await ego.observe(signal, 'hand_camera', fresh) : undefined
    const { jpeg, trajectoryCapture, ...sample } = await ego.observe(signal, camera, !hand && fresh)
    if (upright && (hand || camera === 'hand_camera')) {
      sample.heldShaft = hand && hand.snapshotId !== sample.snapshotId
        ? { status: 'unknown', reason: 'Refresh the head view for synchronized shaft measurements.' }
        : shaftInHand(hand ?? sample, task.fitLoad)
      if (hand?.elapsedSinceSnapshotS !== undefined) sample.elapsedSinceSnapshotS = hand.elapsedSinceSnapshotS
    }
    if (landmarks && Array.isArray(sample.objects)) {
      sample.objects = sample.objects.map((object, regionIndex) => ({ ...object, regionIndex }))
      // Fit uses an observed contact point, not the scalar height of the highest pixels.
      const regions = sample.objects.map(object => ({ ...object, centreM: object.centerM,
        spanM: object.sizeM, topM: object.faceTopM }))
      if (task.lastPress) sample.pressReview = pressReview(task.lastPress, regions)
      if (Number.isSafeInteger(sample.snapshotId)) {
        task.cameraObservation = { step: task.step, id: sample.snapshotId, regions, shaft: sample.heldShaft, baseYaw: sample.baseYaw }
        sample.observationStep = task.step
      }
    }
    return { jpeg, sample, trajectoryCapture }
  }
  async function workPlan(input, signal, prior) {
    const [state, feedback] = await Promise.all([ego.summary(signal), ego.bodyFeedback(signal)])
    const dock = task.executions.get(task.lastExecuteStep)?.actions.at(-1)
    return previewWork(input, { frame: task.cameraObservation, state, feedback, body, load: task.fitLoad, dock,
      fit: config.fit, settings: config.work, route: task.route, before: prior, lastPress: task.lastPress },
    actions => ego.previewBlock(actions, signal))
  }
  async function afterWork({ pendingWork: pending, cameraObservation }, signal, release) {
    task.route = pending.route
    const { sample } = await cameraSample('head_camera', release || pending.step.stage === 'press', signal)
    if (!task.cameraObservation || task.cameraObservation.id === cameraObservation.id) {
      task.cameraObservation = undefined
      return { nextDecision: 'Observe', previewIssue: 'No new head exposure after motion. Refresh the head camera before planning.' }
    }
    if (release && !(sample.elapsedSinceSnapshotS > 0))
      return { nextDecision: 'Observe', previewIssue: 'A later exposure is needed after opening. Refresh the head camera.' }
    if (release) task.releaseToInspect = undefined
    const result = await workPlan(pending.input, signal, pending.step)
    const report = { work: { ...result.work, snapshotId: sample.snapshotId,
      ...(sample.elapsedSinceSnapshotS !== undefined && { elapsedSinceSnapshotS: sample.elapsedSinceSnapshotS }) } }
    if (result.finished && !result.offerScrew) return { ...report, nextDecision: 'Plan' }
    const { pendingWork, work, feasible, reason, actions, fit } = result.offerScrew
      ? await workPlan({ kit: pending.input.kit, operation: 'fasten' }, signal) : result
    if (result.offerScrew && (!feasible || work.stage !== 'take'))
      return { ...report, nextDecision: 'Plan', screwPickupIssue: reason || 'Recheck the part before selecting a screw.' }
    if (!feasible) return { ...report, previewIssue: reason, nextDecision: 'Observe' }
    const expected = [work.kit, work.operation, work.stage, work.blockGoal].join(' / ')
    const readyPlan = { step: task.step, expected, actions, ...(fit && { fit }), ...(fit?.pick && { verify: { kind: 'holding' } }),
      ...(result.offerScrew && { screwPickup: work.selection }) }
    task.plan = { ...readyPlan, pendingWork, measured: fit, fit: pendingWork.step.fit, cameraObservation: task.cameraObservation }
    return { ...report, readyPlan, nextDecision: 'Execute' }
  }
  async function inspectPrint(parameters, signal) {
    const grid = await ego.printGrid(parameters.side, parameters.widthM, signal)
    const key = [parameters.side, parameters.widthM]
    if (!isDeepStrictEqual(task.printKey, key)) task.workspace = undefined
    task.printKey = key
    task.printParameters = parameters
    task.grid = grid
    if (!task.workspace && grid.tabletop) task.workspace = printWorkspace(grid, (await ego.summary(signal)).self)
    progress().sample('registration', grid.stamp)
    if (!task.workspace) return { grid }
    const board = boardReport(grid, task.workspace.board)
    const change = progress().observe('registration/' + key.join('/'), registeredPositions(board), grid.stamp)
    return { grid, workspace: task.workspace, board, ...(change && { progress: change }) }
  }
  async function handoffIssue(actions, check, signal) {
    if (v9 && task.printParameters && actions.filter(a => a.action === 'gripper' && a.mode === 'close').length > 1)
      return { feasible: false, reason: 'Check the intended object and support after each grasp before starting another.' }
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
  const memoryStep = { type: 'integer', description: 'Optional step number of a previous Plan, Observe or Execute result in this task.' }
  function tool(name, description, parameters, execute) {
    return defineTool({ name, description, parameters, output, async execute(args, exec) {
      if (task.calls >= config.maxModelCalls && name !== 'Exit') throw new Error(limitNotice + '只能调用 Exit。')
      const { memoryStep = name === 'Reflect' ? (task.recovery === 'Reflect' ? task.reviewStep : task.lastExecuteStep) : undefined, distill, ...input } = args
      const recall = memoryStep
      if (name === 'Reflect' && task.observations.get(recall)?.tool !== 'Execute') throw new Error('Choose an Execute result from this task to reflect on.')
      if (recall !== undefined && !task.observations.has(recall)) throw new Error('Choose a Plan, Observe or Execute step from this task.')
      if (name === 'Reflect' && task.recovery === 'Reflect' && recall !== task.reviewStep)
        throw new Error('Reflect on Execute step ' + task.reviewStep + ' before planning further motion.')
      const result = await execute(input, exec)
      if (name === 'Observe') {
        const views = Array.isArray(result.views) ? result.views : result.camera ? [result] : []
        for (const view of views) progress().sample('camera/' + view.camera, view.snapshotId ?? view.t)
        const state = result.state ?? (views.length ? undefined : result)
        if (state && !state.cameraSnapshot?.error) progress().sample('state', state.cameraSnapshot?.t ?? state.t)
        progress().placement(input.verify, result.evidence)
        const change = state && progress().supports(state)
        if (change) result.progress = change
        if (task.recovery === 'Explore') {
          result.nextDecision = 'Explore'
          result.hasNewObservation = progress().hasObservation
        }
      }
      if (result.progress?.cycles.length && task.recovery !== 'Reflect') {
        requireExploration()
        result.nextDecision = 'Explore'
      }
      if (directPlan && task.recovery === 'Explore' && !progress().hasObservation) {
        result.nextDecision = 'Observe'
        result.hint = 'Observe the affected region after motion. Use this evidence to Explore one change and a test.'
      }
      if (name === 'Reflect' && distill && !directPlan) Object.assign(result, distillSkill(task, distill))
      const remainingModelCalls = config.maxModelCalls - task.calls
      if (name === 'Exit') exec.concludeTurn()
      return { ...result, remainingModelCalls, step: task.step,
        ...(name !== 'Exit' && remainingModelCalls === 1 && !task.awaitingSuccessExit && { nextDecision: 'Exit', exitReason: limitReason }),
        ...(recall === undefined ? {} : { memoryStep: recall, ...(!directPlan && { fromMemory: task.observations.get(recall) }) }) }
    } })
  }
  return [
    tool('Plan', 'Check a proposed body action block and record its expected result. Consult verifier experience and current observations.', {
      actions: optionalActions, ...(transfers && { transfer: transferField }), ...(!directPlan && { skill: skillField }),
      ...(landmarks && { alignLandmark: alignLandmarkField }),
      ...(fitting && { fit: fitField }),
      ...(workbench && { work: workField }),
      verify, memoryStep, expected: requiredText('Observable result expected after the block.'),
    }, async ({ expected, actions, transfer, skill, verify, alignLandmark, fit, work }, exec) => {
      if ([actions, transfer, skill, alignLandmark, fit, work].filter(Boolean).length !== 1) throw new Error('Plan exactly one movement from the available options.')
      if (directPlan && !actions) throw new Error('Plan requires primitive actions on this body.')
      const direct = directPlan && actions
      validateCheck(verify)
      let variant
      if (skill) {
        task.plan = undefined
        const bound = bindSkill(task.skills, skill)
        actions = bound.actions
        transfer = bound.transfer
        variant = bound.variant
      }
      let preview
      if (work) {
        task.plan = undefined
        if (!workbench) throw new Error('No measured workbench on this body.')
        preview = await workPlan(work, exec.signal)
        actions = preview.actions
        fit = preview.pendingWork?.step.fit
        if (preview.fit?.pick) verify ??= { kind: 'holding' }
      } else if (fit) {
        task.plan = undefined
        const [state, feedback] = await Promise.all([ego.summary(exec.signal), ego.bodyFeedback(exec.signal)])
        preview = await previewFit(fit, { frame: task.cameraObservation, state, feedback, body, load: task.fitLoad, settings: config.fit },
          block => ego.previewBlock(block, exec.signal))
        actions = preview.actions
        if (preview.fit?.pick) verify ??= { kind: 'holding' }
      } else if (alignLandmark) {
        task.plan = undefined
        const [state, feedback] = await Promise.all([ego.summary(exec.signal), ego.bodyFeedback(exec.signal)])
        preview = landmarkIssue(task.cameraObservation, alignLandmark.observationStep, state, feedback)
          ?? await previewLandmark(alignLandmark, state, feedback, body.joints, block => ego.previewBlock(block, exec.signal))
        actions = preview.actions
      } else if (transfer) {
        if (v9) {
          task.plan = undefined
          if (!transfers) return { feasible: false, reason: 'This body lacks checked transfer controls. Use measured primitive actions.', nextDecision: 'Explore' }
        }
        const feedback = await ego.bodyFeedback(exec.signal)
        const pending = transfer.operation === 'decant' && task.pendingPour
        if (pending) {
          if (!handFor(feedback, pending.transfer.arm)?.holding) {
            task.pendingPour = undefined
            requireExploration()
            throw new Error('Test grasp was lost. Explore the rim and start a new grasp.')
          }
          const phase = pending.phase ?? 'restore'
          const block = { pour: pending.carry, clear_tile: pending.clearTile, restore: pending.restore }[phase]
          const check = await ego.previewBlock(block, exec.signal)
          if (v9 && !check.feasible && phase !== 'restore') {
            const restore = await ego.previewBlock(pending.restore, exec.signal)
            preview = { ...restore, actions: pending.restore, transfer: { ...pending.transfer, phase: 'restore' },
              previewIssue: check.reason }
          } else preview = { ...check, actions: block, transfer: { ...pending.transfer, phase } }
        } else {
          preview = await previewTransfer(transfer, task.grid, task.workspace, body, feedback,
            block => ego.previewBlock(block, exec.signal), motion)
        }
        if (variant && preview.feasible && transferVariant(preview.transfer) !== variant) {
          preview = { feasible: false, reason: 'Current observations call for a different transfer than the saved ' + variant + ' stage. Inspect the scene and choose a matching stage.' }
        }
        actions = preview.actions
      } else {
        preview = await handoffIssue(actions, verify, exec.signal) ?? await ego.previewBlock(actions, exec.signal)
      }
      const conflict = preview.feasible && progress().conflict(actions)
      if (conflict) {
        task.plan = undefined
        return { expected, ...conflict, nextDecision: 'Explore' }
      }
      const { pendingPour, pendingWork, ...visible } = preview
      if (preview.feasible) {
        task.plan = { step: task.step, expected, actions, verify, transfer: preview.transfer, transferSpec: transfer, pendingPour,
          pendingWork, fit, measured: preview.fit, cameraObservation: (alignLandmark || fit || work) && task.cameraObservation }
        task.rejectedPlans = 0
      } else if (++task.rejectedPlans >= 2) {
        requireExploration()
      }
      if (direct) {
        const { scope, ...check } = visible
        return { ...check, nextDecision: preview.feasible ? 'Execute' : 'Explore' }
      }
      return { expected, ...(actions && { actions }), ...visible, ...(skill && { skill: { name: skill.name, stage: skill.stage ?? 1, when: task.skills.get(skill.name).when } }),
        nextDecision: preview.feasible ? 'Execute' : 'Explore', ...(verify && { verify }),
        ...(verify?.kind === 'surface_contact' && { evidence: measure(verify) }) }
    }),
    tool('Explore', 'Use this task’s previous attempts to propose a different strategy and a way to test it.', {
      memoryStep,
      ...(shaftSetup && { rollSetup: rollSetupField, sideRoll: sideRollField }),
      ...(sliding && { approachPair: approachPairField }),
      ...(landmarks && { screwEntry: screwEntryField }),
      ...(body.printGrid && { printGrid: { type: 'object', additionalProperties: false, description: 'Register RGB-D tile faces to the same-scale square reference print. Capture the lid before opening, then repeat over exposed tiles.',
        properties: { side: { type: 'integer', required: true, description: 'Tiles per side.' },
          widthM: { type: 'number', required: true, description: 'Width of the assembled picture in metres.' } } } }),
      strategy: requiredText('An alternative to the attempts in Memory.'),
      check: requiredText('Feedback that would distinguish success from failure.'),
    }, async ({ printGrid, rollSetup: shaft, screwEntry, sideRoll, approachPair, ...args }, exec) => {
      const previousStamp = task.grid?.stamp
      const seen = printGrid ? await inspectPrint(printGrid, exec.signal) : {}
      if (approachPair) seen.approachPair = await compareApproaches(approachPair, block => ego.previewBlock(block, exec.signal))
      if (screwEntry || shaft || sideRoll) {
        const state = await ego.summary(exec.signal)
        if (screwEntry) seen.screwEntry = measureScrewEntry(screwEntry, task.cameraObservation, state)
        if (shaft || sideRoll) {
          const feedback = await ego.bodyFeedback(exec.signal)
          if (shaft) seen.rollSetup = rollSetup(shaft, feedback, body.joints, task.cameraObservation, state)
          if (sideRoll) seen.sideRoll = compareSideRoll(sideRoll, task.cameraObservation, state, feedback, body.joints)
        }
      }
      if (task.recovery === 'Explore') {
        if (!progress().hasObservation && !approachPair && !shaft && !screwEntry && !sideRoll) {
          return { ...args, ...seen, nextDecision: 'Observe', needsEvidence: true,
            hint: 'Recovery still needs a new measurement. Observe a different or refreshed view, then Explore with a changed strategy and a test.' }
        }
        task.recovery = undefined
      }
      task.rejectedPlans = 0
      const complete = seen.board && seen.board.aligned === seen.board.required
      const sameView = seen.grid && seen.grid.stamp === previousStamp
      if (directPlan) return { ...args, previousFeedbackStep: task.feedbackStep, nextDecision: 'Plan' }
      return { ...args, ...seen, ...(complete && { nextDecision: 'Exit' }),
        ...(sameView && { sameView: true, viewHint: 'Compare a different camera pose if the current measurement is inconclusive.' }),
        previousFeedbackStep: task.feedbackStep }
    }),
    tool('Reflect', directPlan ? 'Compare the expected effect of an Execute step with actual TCP, gripper and scene evidence. Identify the failed action or uncertain assumption.' : 'Compare execution with its intended result. Judge which confirmed work blocks could recur in this task. Optionally distill them as a named, parameterized skill for Plan.', {
      memoryStep, ...(!directPlan && { distill: distillField }),
      ...(transfers && body.printGrid && { prepareNext: { type: 'boolean', description: 'After confirming a printed tile, optionally preview the next transfer. Execute readyPlan.step to run it.' } }),
      evidence: requiredText('What actually happened after an attempted action.'),
      conclusion: requiredText('What worked or should change in the next attempt.'),
    }, async ({ prepareNext, ...args }, exec) => {
      if (task.recovery !== 'Reflect') return { ...args }
      const seen = task.reviewTransfer && task.printParameters ? await inspectPrint(task.printParameters, exec.signal) : {}
      const cell = task.reviewTransfer?.cell
      const observed = cell && seen.board?.tiles.find(t => t.row === cell[0] && t.col === cell[1])
      const room = task.workspace
      const block = task.executions.get(task.reviewStep)
      if (task.pendingPour && seen.grid) {
        const pending = task.pendingPour
        const atGrasp = seen.grid.observedRims?.filter(p => Math.hypot(p[0]-pending.rim[0], p[1]-pending.rim[1]) < room.size * 0.42) ?? []
        const rise = atGrasp.length ? Math.max(...atGrasp.map(p => p[2])) - pending.rim[2] : null
        pending.phase = rise !== null && rise > 0.018 ? 'pour' : rise !== null && Math.abs(rise) < 0.012 ? 'clear_tile' : 'restore'
        if (block && pending.phase === 'pour') block.confirmed = true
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
      const printExposed = task.reviewTransfer?.flip && !flipUnconfirmed && seen.board?.tiles.some(tile =>
        Math.hypot(tile.source[0] - task.reviewTransfer.source[0], tile.source[1] - task.reviewTransfer.source[1]) < seen.grid.pitchM * 0.36)
      if (block && (observed?.aligned || movedLid || movedBox || printExposed)) block.confirmed = true
      const canFlip = seen.board?.plainFaces.some(face => Math.abs(face.source[2]-room.tableZ) < seen.grid.pitchM*0.45)
      const noCandidate = task.reviewTransfer?.operation === 'next' && seen.board
        && !seen.board.nextCell && !canFlip && !complete
      const needsView = movedBox === false || task.reviewFailed || (cell && !observed?.aligned)
        || seen.grid?.status === 'need_reference' || noCandidate || flipUnconfirmed
      task.recovery = undefined
      if (needsView || seen.progress?.cycles.length || (block?.repeated && !block.confirmed && !seen.progress?.gained.length)) requireExploration()
      let readyPlan
      const retryRim = v9 && block && task.reviewTransfer?.phase === 'clear_tile' && seen.grid?.stamp > block.printStamp
      const prepareTile = prepareNext && task.reviewTransfer?.operation === 'next'
      if ((retryRim || prepareTile) && !task.recovery && !complete && seen.board) {
        const operation = retryRim ? 'decant' : 'next'
        let checked
        try {
          checked = await previewTransfer({ operation }, task.grid, room, body, await ego.bodyFeedback(exec.signal),
            block => ego.previewBlock(block, exec.signal), motion)
        } catch (error) {
          if (exec.signal?.aborted) throw error
          checked = { feasible: false, reason: error.message }
        }
        if (checked.feasible) checked = progress().conflict(checked.actions) ?? checked
        if (checked.feasible) {
          const expected = retryRim ? 'Test the exposed rim again and measure its rise before pouring.'
            : checked.transfer.flip ? 'Turn over the measured plain face and reobserve it.' : 'Place the matched tile in the selected empty cell.'
          readyPlan = { step: task.step, expected, actions: checked.actions, transfer: checked.transfer }
          task.plan = { ...readyPlan, transferSpec: { operation }, pendingPour: checked.pendingPour }
        } else {
          requireExploration()
          seen.previewIssue = checked.reason
        }
      }
      return { ...args, ...seen, ...(readyPlan && { readyPlan }), ...(movedBox !== undefined && { emptyBoxAtParkingArea: movedBox }),
        ...(movedLid !== undefined && { lidAtParkingArea: movedLid }), ...(cell && { placement: observed?.aligned ? 'aligned' : 'unconfirmed' }),
        nextDecision: task.recovery ?? (complete ? 'Exit' : readyPlan ? 'Execute' : 'Plan') }
    }),
    tool('Observe', 'Read sensor detections or the current pose, encoders and hand feedback.', {
      source: { ...requiredText(batchViews ? 'Use sensors for one or more cameras, state for state alone.' : 'Choose one observation.'), enum: ['sensors', 'state'] },
      ...(batchViews && {
        cameras: { type: 'array', items: { type: 'string', enum: cameras },
          description: 'With sensors, select distinct cameras in image order instead of camera. Each view has its own object IDs and time.' },
        includeState: { type: 'boolean', description: 'With sensors, also return current state and bodyFeedback in state.' },
      }),
      verify,
      ...(refreshCamera && landmarks && { releaseStep: { type: 'integer', description: 'For state + placed, recheck this release after clearing the hand. Use the latest releaseStep.' } }),
      ...(refreshCamera && { refresh: { type: 'boolean', description: 'Capture a new synchronized exposure for a named camera. Check elapsedSinceSnapshotS before judging stability.' } }),
      ...(cameras.length && { camera: { type: 'string', enum: cameras,
        description: fitting ? 'Inspect objects in map metres. Select regionIndex from the same observation. Use observationStep in Plan.fit or Plan.alignLandmark. After stand the head view includes a synchronized hand measurement when available.'
          : landmarks ? 'Inspect RGB-D objects in map metres. For Plan.alignLandmark use the returned observationStep.'
          : 'Inspect RGB and objects from one camera exposure. Check frame before using centerM, sizeM, yawDeg and topM. IDs are local to this view.' } }),
    }, async ({ source, camera, cameras: names, includeState, verify, refresh, releaseStep: requestedRelease }, exec) => {
      if (names !== undefined || includeState !== undefined) {
        if (!batchViews || source !== 'sensors') throw new Error('Use source sensors for cameras and includeState.')
        if (names !== undefined && (camera !== undefined || !Array.isArray(names) || !names.length ||
          names.some(name => !cameras.includes(name)) || new Set(names).size !== names.length))
          throw new Error('Choose camera or a nonempty cameras list of distinct advertised views.')
      }
      if (refresh && (source !== 'sensors' || (camera === undefined && names === undefined))) throw new Error('Choose source sensors and a named camera to refresh.')
      if (requestedRelease !== undefined && (verify?.kind !== 'placed' || requestedRelease !== task.lastReleaseStep))
        throw new Error('Choose the latest releaseStep with Observe(state, verify=placed) before the next grasp.')
      if (verify) {
        if (source !== 'state' || camera !== undefined) throw new Error('Use Observe(state) to recheck current evidence.')
        validateCheck(verify)
        const state = await native.get('ego_state').execute({}, exec)
        const bodyFeedback = await ego.bodyFeedback(exec.signal)
        const released = verify.kind === 'placed' && task.executions.get(task.lastReleaseStep)
        const block = released || task.executions.get(task.lastExecuteStep)
        let evidence = measure(verify, state, bodyFeedback, released ? released.finished : undefined, config.maxObservationAgeS)
        if (released && !(state.cameraSnapshot?.t > released.finished)) {
          evidence = { status: 'unknown', reason: 'Capture the released object and support together at a later time.' }
        }
        const sameRelease = released && (released.verify?.kind === 'placed'
          ? isDeepStrictEqual(released.verify, verify) : released.releaseTarget === verify.target)
        if (block && !block.confirmed && !block.sceneCheck && evidence.status === 'met') {
          if (released) {
            block.confirmed = sameRelease
          } else if (!block.releaseReview && (!block.verify || isDeepStrictEqual(block.verify, verify))) {
            block.confirmed = measure(verify, state, bodyFeedback, block.finished, config.maxObservationAgeS).status === 'met'
          }
        }
        return { ...state, bodyFeedback, verify, evidence, ...(released && { releaseStep: task.lastReleaseStep,
          releaseReview: { status: sameRelease && released.confirmed && evidence.status === 'met' ? 'confirmed' : 'unverified' } }) }
      }
      const readState = async () => ({ ...await native.get('ego_state').execute({}, exec), bodyFeedback: await ego.bodyFeedback(exec.signal) })
      if (camera === undefined && names === undefined) {
        if (source === 'state') return readState()
        const inventory = await native.get('ego_observe').execute({}, exec)
        return includeState ? { ...inventory, state: await readState() } : inventory
      }
      if (source !== 'sensors') throw new Error('Choose source sensors to inspect a camera.')
      const releaseStep = task.releaseToInspect
      let samples
      if (names) {
        const { views } = await ego.observe(exec.signal, names, Boolean(refresh))
        if (!Array.isArray(views) || views.length !== names.length ||
          views.some((view, i) => view?.camera !== names[i] || !Number.isFinite(view.t)))
          throw new Error('Requested cameras do not match the returned views.')
        samples = views.map(({ jpeg, trajectoryCapture, ...sample }) => ({ jpeg, trajectoryCapture, sample }))
      } else {
        samples = [await cameraSample(camera, Boolean(refresh || releaseStep !== undefined), exec.signal)]
      }
      const state = includeState ? { state: await readState() } : {}
      const imageResult = await cameraAttachments(exec, samples)
      for (const [index, { trajectoryCapture }] of samples.entries()) {
        if (trajectoryCapture) task.capture?.(exec.callId, trajectoryCapture, index)
      }
      const { sample } = samples[0]
      if (names) return { t: sample.t, views: samples.map(v => v.sample), ...state, ...imageResult }
      if (releaseStep !== undefined) {
        sample.releaseStep = releaseStep
        if (sample.elapsedSinceSnapshotS > 0) task.releaseToInspect = undefined
      }
      return { ...sample, ...state, ...imageResult }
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
        const conflict = progress().conflict(actions)
        if (conflict) return { ...conflict, state: 'rejected', nextDecision: 'Explore',
          postcondition: { completed: 0, total: actions.length } }
        const printStamp = task.grid?.stamp
        task.grid = undefined
        task.pendingPour = undefined
        const check = verify ?? plan?.verify
        validateCheck(check)
        let issue
        if (plan?.cameraObservation) {
          const [state, feedback] = await Promise.all([ego.summary(exec.signal), ego.bodyFeedback(exec.signal)])
          if (plan.fit) issue = fitIssue(plan.fit, task.cameraObservation, state, feedback, task.fitLoad)
          else if (plan.pendingWork) {
            issue = frameIssue(task.cameraObservation, plan.cameraObservation.step, state)
            const hands = Object.values(feedback.grippers ?? {})
            if (hands.length !== 1 || hands[0].holding !== Boolean(task.fitLoad) || hands[0].holdingHandle)
              issue = { feasible: false, reason: 'Grasp changed after preview. Inspect the load before travelling.' }
          } else issue = landmarkIssue(task.cameraObservation, plan.cameraObservation.step, state, feedback)
        } else if (plan?.transfer) {
          const hand = handFor(await ego.bodyFeedback(exec.signal), plan.transfer.arm)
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
        const reviewOpening = refreshCamera && landmarks && !plan?.transfer && actions.some(a => a.action === 'gripper' && a.mode === 'open')
        let heldBeforeOpen = false
        if (reviewOpening && actions.find(a => a.action === 'gripper').mode === 'open') {
          const hands = Object.values((await ego.bodyFeedback(exec.signal)).grippers ?? {})
          heldBeforeOpen = hands.length === 1 && hands[0].holding === true && !hands[0].holdingHandle
        }
        const releaseTarget = check?.kind === 'placed' ? check.target
          : heldBeforeOpen ? (await ego.summary(exec.signal)).self?.holding : undefined
        task.cameraObservation = undefined
        task.lastPress = undefined
        const orienting = plan?.pendingWork?.step.stage === 'orient' && task.fitLoad?.operation === 'stand' && task.fitLoad
        const pressing = plan?.measured?.operation === 'press' && task.fitLoad
        if (actions.some(a => a.action === 'gripper' || a.action === 'turn_wrist')) task.fitLoad = undefined
        if (actions.some(a => a.action === 'gripper' && a.mode === 'close'))
          task.lastReleaseStep = task.releaseToInspect = undefined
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
        if (config.version === 'v11' && job.state === 'succeeded' && job.postcondition?.taskCompleted === true) {
          task.awaitingSuccessExit = true
          return { ...job, ...(plan && { planStep: plan.step }), nextDecision: 'Exit', exitReason: 'completed' }
        }
        const feedback = job.postcondition?.bodyFeedback
        if (job.state === 'succeeded' && plan?.measured?.pick && Object.values(feedback?.grippers ?? {})[0]?.holding === true)
          task.fitLoad = { ...plan.measured.load, frame: plan.cameraObservation }
        if (orienting && job.state === 'succeeded' && Object.values(feedback?.grippers ?? {})[0]?.holding === true)
          task.fitLoad = { ...orienting, wristRoll: feedback.joints.wrist_roll }
        if (pressing && job.state === 'succeeded' && Object.values(feedback?.grippers ?? {})[0]?.holding === true) {
          task.fitLoad = pressing
          task.lastPress = { step: task.step, frame: plan.cameraObservation, head: plan.cameraObservation.regions[plan.fit.regionIndex] }
        }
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
        let releaseReview = false
        if (reviewOpening) {
          for (const sample of job.postcondition?.handSamples ?? []) {
            const hands = Object.values(sample.grippers ?? {})
            const command = actions[sample.actionIndex - 1]
            if (hands.length !== 1 || command?.action !== 'gripper') continue
            releaseReview = command.mode === 'open' && heldBeforeOpen && hands[0].holding === false
            heldBeforeOpen = hands[0].holding === true && !hands[0].holdingHandle
          }
          if (releaseReview) {
            task.releaseToInspect = task.step
            if (check?.kind === 'holding' || check?.kind === 'placed')
              evidence = { status: 'unknown', held: false, reason: 'Released. A later observation must check placement.' }
          }
        }
        const repeatedStep = progress().executed(task.step, actions, evidence)
        progress().placement(check, evidence)
        const jointProbe = actions.every(a => ['extend', 'set_lift', 'turn_wrist'].includes(a.action))
        const sameQuestion = check ? isDeepStrictEqual(task.lastCheck, check) : !task.lastCheck && jointProbe && task.lastJointProbe
        const noNewEvidence = repeatedStep !== undefined || (!releaseReview && sameQuestion && unchangedEvidence(task.lastEvidence, evidence))
        task.pendingPour = job.state === 'succeeded' ? plan?.pendingPour : undefined
        const manual = v9 && task.printParameters && actions.some(a => a.action === 'gripper')
        task.reviewTransfer = plan?.transfer ?? (manual ? { operation: 'manual' } : undefined)
        const released = plan?.transfer && check?.kind === 'holding' && !check.target && evidence.held === false
          && job.postcondition?.handSamples?.some(s => Object.values(s.grippers ?? {}).some(g => g.holding))
        task.reviewFailed = job.state !== 'succeeded' || (evidence.status === 'not_met' && !released)
        if (!task.reviewFailed && (job.postcondition?.completed === undefined || job.postcondition.completed === actions.length)) {
          if (releaseReview) task.lastReleaseStep = task.step
          const sceneCheck = task.printParameters && (manual || plan?.transfer?.operation || plan?.transfer?.cell || plan?.transfer?.flip)
          task.executions.set(task.step, { actions, printStamp, transferSpec: plan?.transferSpec, variant: plan?.transfer && transferVariant(plan.transfer),
            repeated: noNewEvidence,
            verify: check, finished: job.finished ?? feedback?.stamp ?? job.started, sceneCheck: Boolean(sceneCheck),
            releaseReview, releaseTarget, confirmed: evidence.status === 'met' && !sceneCheck && !releaseReview })
        }
        if (task.reviewFailed || (task.reviewTransfer && task.printParameters)) {
          task.recovery = 'Reflect'
          task.reviewStep = task.step
        }
        else if (noNewEvidence) requireExploration()
        task.lastJointProbe = jointProbe
        task.lastCheck = check
        task.lastEvidence = evidence
        let followup
        if (plan?.pendingWork && !task.recovery) {
          try {
            followup = await afterWork(plan, exec.signal, releaseReview)
          } catch (error) {
            followup = { nextDecision: 'Observe', previewIssue: 'Post-action view or preview unavailable. Inspect before continuing. ' + error.message }
          }
        }
        return { ...job, ...(plan && { planStep: plan.step, expected: plan.expected }), ...(check && { verify: check }),
          ...(plan?.measured && { fit: plan.measured }),
          evidence, ...(landmarks && check?.kind === 'holding' && !check.target && evidence.held && { identityCheck: 'A load is present. Verify the intended part moved and its support stayed in place.' }),
          ...(releaseReview && { releaseStep: task.step, releaseReview: { status: 'unverified',
            check: followup?.work?.elapsedSinceSnapshotS > 0
              ? 'A later head exposure is included in work. Check the visible part and support. Refresh only for missing evidence.'
              : 'Observe a named camera for a later exposure. Check object and support together, then Observe(state, releaseStep, verify=placed). Only a known released target can confirm this block.' }, nextDecision: 'Observe' }),
          ...followup, ...(task.recovery && { nextDecision: task.recovery }), ...(repeatedStep !== undefined && { repeatedStep }),
          ...(noNewEvidence && { noNewEvidence: true, hint: 'Repeated block without a verifiable outcome. Choose a supported signal or change viewpoint.' }) }
      }),
    tool('Exit', 'End this task and pass the trajectory to the external verifier.', {
      reason: { ...requiredText('Why the model is stopping.'), enum: ['completed', 'gave_up', limitReason] },
      summary: requiredText('Report the evidence or unsuccessful attempts to the operator.'),
    }, async ({ reason, summary }) => {
      if (task.awaitingSuccessExit) {
        if (reason !== 'completed') throw new Error('任务已成功完成，请调用 Exit，reason 填 completed。')
      } else if (task.calls >= config.maxModelCalls) return budgetExit(task, summary)
      if (reason === limitReason) throw new Error('The model call budget has not been reached.')
      if (!summary.trim()) throw new Error('Exit requires an explanation.')
      return { reason, summary }
    }),
  ]
}
