/** Doro's six decisions for one task on an instance-bound Ego Runtime. */
import { readFileSync, appendFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { createUserMessage } from '@deepseek-ai/dsh-llm'

import { actionFields, bodyGuides, buildDecisions } from './decisions.js'

export const name = 'doro-tools'
export const inject = ['tools', 'ego', 'systemPrompt']

const rules = (workbench, version = 'v8') => '每次只调用 Plan、Explore、Reflect、Observe、Execute、Exit 中的一项。'
  + '先 Observe。参考 Experience 将本体可直接执行的动作编成有序工作块。Plan 检查工作块。执行已通过的 Plan 只需 Execute(planStep=该步骤号)，长动作块也用这个引用。'
  + '每步的操作与反馈形成 Memory。按 nextDecision 用 Reflect 对照执行证据，或用 Explore 实测并检验替代方案。'
  + 'Doro ' + version + ' 会比较已核实的结果。环境改变后先复核后续操作的前提、空间占用和遮挡。抓取后检查目标是否移动、邻近物体是否被误动。'
  + 'progress 中 missing 表示暂时看不见，lost 表示已确认的结果被破坏，restored 只算修复，cycles 表示修复后再次受损。'
  + '遇到异常先用新观测检验原因。要求 Explore 时要实测，或先 Observe 获取新证据再 Explore。若反复破坏同一结果，保留临时空间，先解除干扰、改变接近位置或推进独立目标。没有可验证的新方案时如实 Exit。'
  + '任务中还要做相似操作且缺少适用的本局技能时，成功后主动 Reflect。判断哪些已核实的动作块值得复用，用 distill 写下名字、可观察的适用条件和各阶段代表性的 Execute 步号。只做一次的操作记录证据和结论即可。'
  + '按当前观测选择 taskSkill 的阶段，用 Plan.skill 和新的参数预检，再 Execute(planStep)。阶段之间核对反馈，条件改变就重新观察或探索。'
  + 'Plan 的 feasible 只表示通过已列的检查。'
  + (workbench ? '工序的预检已按当前块选择检查项。执行工序只传 planStep，不另填 verify。到取件处是空手导航，下一块才抓取。'
    : '操作时选择可观测的 verify，')
  + 'Execute 后核对 evidence、各夹爪 holding 和剩余调用。'
  + (workbench ? '交付物体后先核验再进入下一工位。Execute.work 已提供动作后的新观测，先检查目标与支撑关系。证据不足再换视角 Observe。'
    : '交付物体后先核验再进入下一工位。用 placed 检查目标和支撑物；要求居中时另给 toleranceM。证据 unknown 时在原工位换视角 Observe 后复核。')
  + '靠桌前检查手臂收拢情况与桌边净空；导航使用感知地图，遇到遮挡或桌边不确定时，先从较远位置观察再靠近。'
  + '接触不可观测时用夹爪位置与 RGB-D 估计对齐。分类有歧义且会影响选择时，用 Observe(sensors,camera) 核对。仅观察的任务可以直接报告。'
  + '确认完成或多次尝试后决定放弃时调用 Exit，并用中文说明依据。'

/**
 * Bind the tool schema and system prompt to the live body before admitting an agent.
 * @param ctx - Doro profile context.
 * @param config - per-task model call limit, motion limits and optional verifier experience file.
 */
export function apply(ctx, config) {
  if (config.version !== undefined && !['v8', 'v9'].includes(config.version)) throw new Error('Unknown Doro version')
  ctx.on('agent/created', async ({ agent }) => {
    if (!Number.isSafeInteger(config.maxModelCalls) || config.maxModelCalls < 1
        || !Number.isFinite(config.waitSeconds) || config.waitSeconds <= 0) throw new Error('Invalid Doro call or motion limits')
    if (config.maxObservationAgeS !== undefined && !(Number.isFinite(config.maxObservationAgeS) && config.maxObservationAgeS > 0)) {
      throw new Error('maxObservationAgeS must be a positive finite number.')
    }
    const local = agent.ctx
    const body = await ctx.ego.bindBody()
    const fields = actionFields(body)
    const experience = config.experienceFile ? readFileSync(config.experienceFile, 'utf8').trim() : ''
    const guide = { robot: body.robotId, embodiment: body.embodiment, instance: body.instance,
      guide: bodyGuides[body.embodiment], body: body.guide, sensors: body.sensors,
      frames: '导航使用 Ego 地图坐标；末端位姿使用 base 坐标系（m，四元数 wxyz），关节行程以 m 或 rad 表示。',
      feedbackSignals: body.feedbackSignals, jointLimits: body.joints, controls: body.controls, maxModelCalls: config.maxModelCalls, maxBlockActions: body.maxBlockActions, arms: body.arms, fixedBase: Boolean(body.fixedBase) }
    const task = { observations: new Map() }
    const decisions = buildDecisions(ctx.ego, fields, task, config, body)
    const plan = decisions.find(tool => tool.name === 'Plan').parameters.properties
    const workbench = plan.work
    const v9 = config.version === 'v9'
    const capabilities = v9 && { embodiment: body.embodiment, arms: body.arms, controls: body.controls,
      decisions: Object.fromEntries(decisions.map(tool => [tool.name, Object.keys(tool.parameters.properties)])) }
    const printing = body.printGrid && (v9 && !plan.transfer
      ? '可用 Explore.printGrid 测量图案。工具未提供自动转移，只能按本局 controls 规划单次抓取并复测。'
      : '同尺度图案任务在第一次 Observe 后先用 Explore.printGrid 实测当前视野。已有完整参考和桌面时，用 Plan.transfer 选操作并用 Execute.planStep 执行。')
    const fitting = body.assemblyMeasurements && (workbench
      ? '装配这两套玩具优先用 Plan.work。先 Observe(source=sensors,camera=wide_camera)，再 visit。Execute 返回 readyPlan 时，先核对 work 和预检的新动作，再直接 Execute(planStep=readyPlan.step)。每块只执行一次。工序结束后检查 work.consider，再选下一道 Plan.work。Plan.fit 用于单步恢复，需最新的 observationStep 和 regionIndex。'
      : '装配时用 Observe(source=sensors,camera=head_camera) 读取 surfaceLandmarks，按本帧 observationStep 和 regionIndex 用 Plan.fit 预检单次抓取或交付。抓后重拍再规划。')
      + 'spanM 为可见长宽高，topM 是上表面估计，upRims 为朝上候选孔沿，rimPair 表示成对朝上。用外观、支撑和尺寸辨认身份。观察夹持的立杆时核对 heldShaft 两端。撤刀后读 pressReview，复拍核验螺帽与支撑。'
    local.effect(() => local.systemPrompt.section({ name: 'doro-body', order: 50, interpolate: false,
      text: [rules(workbench, config.version), JSON.stringify(guide), fitting, printing,
        v9 && '只用当前工具参数和本体能力。经验中缺少适用能力的操作应跳过。持物信号只说明有负载，须复测目标和周围物体。', experience && 'Verifier Experience（只读）\n' + experience].filter(Boolean).join('\n\n') }))
    local.effect(() => local.tools.restrict({ allow: [] }))
    const names = new Set(decisions.map(tool => tool.name))
    for (const tool of decisions) local.effect(() => local.tools.register(tool))
    const record = entry => {
      if (task.memoryError) throw task.memoryError
      appendFileSync(task.path, JSON.stringify(entry) + '\n', 'utf8')
    }
    function finish(reason, summary) {
      record({ type: 'exit', reason, summary, modelCalls: task.calls })
      task.ended = true
    }
    function storeEvent(session, event) {
      const data = event.data
      switch (event.type) {
        case 'turn/start': {
          task.plan = task.lastCheck = task.lastEvidence = task.lastJointProbe = undefined
          task.lastExecuteStep = task.cameraObservation = task.releaseToInspect = task.lastReleaseStep = undefined
          task.fitLoad = task.lastPress = task.route = undefined
          task.grid = task.recovery = task.workspace = task.printParameters = task.printKey = undefined
          task.pendingPour = task.reviewTransfer = task.reviewFailed = task.reviewStep = undefined
          task.rejectedPlans = 0
          task.progress = undefined
          task.observations.clear()
          task.skills.clear()
          task.executions.clear()
          Object.assign(task, { calls: 0, ended: false, feedbackStep: null, allowedCall: null, chosenTool: null })
          const directory = resolve(config.memoryDirectory, 'conversation-' + encodeURIComponent(session.id))
          task.path = config.memoryFile || join(directory, 'turn-' + data.turn + '.jsonl')
          mkdirSync(dirname(task.path), { recursive: true })
          writeFileSync(task.path, JSON.stringify({ type: 'task', session: session.id, turn: data.turn, instance: body.instance, maxModelCalls: config.maxModelCalls,
            ...(v9 && { version: config.version, capabilities }) }) + '\n', { flag: 'wx' })
          break
        }
        case 'user/message':
          if (data.source.kind === 'user') record({ type: 'input', message: data.content })
          break
        case 'assistant/message': {
          const calls = data.message.content.filter(block => block.type === 'tool-call')
          task.allowedCall = calls.length === 1 ? calls[0].id : null
          task.chosenTool = calls.length === 1 ? calls[0].name : null
          task.step = data.step
          record({ type: 'decision', step: data.step, content: data.message.content.filter(block => block.type === 'text' || block.type === 'tool-call') })
          break
        }
        case 'tool/result': {
          const content = data.message.content
          const status = data.message.isError ? 'error' : 'completed'
          record({ type: 'feedback', step: data.step, call: data.message.toolCallId, status, content })
          task.feedbackStep = data.step
          if (task.allowedCall === data.message.toolCallId) {
            if (['Plan', 'Observe', 'Execute'].includes(task.chosenTool)) {
              if (task.chosenTool === 'Execute') task.lastExecuteStep = data.step
              task.observations.set(data.step, { tool: task.chosenTool, status, content })
            } else if (status === 'completed' && task.chosenTool === 'Exit') {
              const result = JSON.parse(content[0].text)
              finish(result.reason, result.summary)
            }
          }
          break
        }
      }
    }
    local.on('session/event', (session, event) => {
      if (session !== agent.session || task.memoryError) return
      try {
        storeEvent(session, event)
      } catch (error) {
        task.memoryError = new Error('Doro could not record the task trajectory', { cause: error })
      }
    })
    local.effect(() => local.tools.guard(exec => {
      if (task.memoryError) return task.memoryError.message
      if (!names.has(exec.name) || task.ended || task.allowedCall !== exec.callId) return 'Choose exactly one Doro tool per model call.'
      if (task.recovery && ['Execute', 'Plan'].includes(exec.name)) return 'Before further motion choose ' + task.recovery + ' to review the failed observation or change the approach.'
      return undefined
    }))
    local.on('agent/request', async (_payload, next) => {
      if (task.calls >= config.maxModelCalls) throw new Error('Doro model call limit exhausted')
      task.calls++
      record({ type: 'model_call', modelCalls: task.calls })
      return next()
    })
    // A failed request can consume the last call before a retry reaches pre-step.
    local.on('agent/request-error', async ({ failure, signal }, next) => {
      if (task.calls < config.maxModelCalls || task.ended || signal.aborted) return next()
      finish('model_call_limit', '最后一次模型请求失败（' + failure.code + '），本次任务的模型调用已达上限。')
    }, { prepend: true })
    local.on('agent/pre-step', async (_payload, next) => {
      if (task.memoryError) throw task.memoryError
      if (task.ended) return { kind: 'reject' }
      if (task.calls < config.maxModelCalls) return next()
      finish('model_call_limit', '已达到本次任务的模型调用上限。')
      return { kind: 'reject' }
    })
    local.on('agent/turn-stopping', ({ signal }) => {
      if (task.memoryError) throw task.memoryError
      if (signal.aborted || task.ended) return
      if (task.calls >= config.maxModelCalls) finish('model_call_limit', '已达到本次任务的模型调用上限。')
      else agent.steer(createUserMessage({ source: { kind: 'doro-decision' },
        content: [{ type: 'text', text: '请选择一项 Doro 工具。完成或放弃任务时调用 Exit。' }] }))
    })
  })
}
