/** Additional tools and receipt details advertised by Universal Ego. */
import { defineTool, type InferValue, type ParameterSchemaSpec, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import type { AtomicMotion, EgoService, EgoSkill, JsonObject, PredictionReceipt, SkillJob } from '@steward/dsh-ego'

function record(value: unknown): value is JsonObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

type ResearchParameter = { description: string } & (
  { type: 'string', maxLength: number } | { type: 'number', minimum: number, maximum: number } | { type: 'boolean' }
)

function researchParameters(raw: string): Record<string, ResearchParameter> {
  function invalid(): never { throw new Error('Invalid STEWARD_RESEARCH_TOOLS_JSON') }
  if (raw.length > 16384) invalid()
  const config: unknown = JSON.parse(raw)
  if (!record(config)) invalid()
  if (Object.keys(config).length === 0) return {}
  const tool = config.ego_run_python
  if (Object.keys(config).length !== 1 || !record(tool) || Object.keys(tool).length !== 1) invalid()
  const fields = tool.parameters
  if (!record(fields) || Object.keys(fields).length < 1 || Object.keys(fields).length > 4) invalid()
  const reserved = new Set('source reuse camera previous sam constructor prototype action owner signal route method headers path revision receipt program_id command token session authorization'.split(' '))
  const extra: Record<string, ResearchParameter> = {}
  for (const [key, spec] of Object.entries(fields)) {
    if (!/^[a-z][a-z0-9_]{0,31}$/.test(key) || reserved.has(key) || !record(spec)) invalid()
    const { description, type } = spec
    if (typeof description !== 'string' || !description.trim() || [...description].length > 192 ||
        /[\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]/u.test(description)) invalid()
    if (type === 'string') {
      const { maxLength = 128 } = spec
      if (typeof maxLength !== 'number' || !Number.isInteger(maxLength) || maxLength < 1 || maxLength > 256) invalid()
      extra[key] = { description, type, maxLength }
    } else if (type === 'number') {
      const { minimum, maximum } = spec
      if (typeof minimum !== 'number' || typeof maximum !== 'number' || !Number.isFinite(minimum) ||
          !Number.isFinite(maximum) || minimum < -1e6 || minimum > maximum || maximum > 1e6) invalid()
      extra[key] = { description, type, minimum, maximum }
    } else if (type === 'boolean') {
      extra[key] = { description, type }
    } else invalid()
    if (Object.keys(spec).some(k => !Object.hasOwn(extra[key], k))) invalid()
  }
  return extra
}

type PythonService = Pick<EgoService, 'runPerceptionPython'>

/**
 * Add bounded research arguments without executing research code in the harness.
 * @param ego - runtime provider for validated arguments.
 * @param create - native Python definition with its validation and image handling.
 * @returns the Python tool for this session.
 */
export function researchPython(ego: PythonService, create: (service: PythonService) => ToolDefinition): ToolDefinition {
  const tool = create(ego)
  const raw = process.env.STEWARD_RESEARCH_TOOLS_JSON
  if (!raw) return tool
  const extra = researchParameters(raw)
  if (!Object.keys(extra).length) return tool
  const original = tool.parameters.properties ?? {}
  if (Object.keys(extra).some(key => Object.hasOwn(original, key))) throw new Error('Duplicate perception parameter')
  // DSH renders an entire argument list as unknown if any field uses unsupported range keywords.
  const extensions: Record<string, Pick<ResearchParameter, 'type' | 'description'>> = {}
  for (const [key, spec] of Object.entries(extra)) {
    const limits = spec.type === 'string' ? ' Maximum ' + spec.maxLength + ' characters.'
      : spec.type === 'number' ? ' Range ' + spec.minimum + ' to ' + spec.maximum + ' inclusive.' : ''
    extensions[key] = { type: spec.type, description: spec.description + limits }
  }
  return {
    ...tool,
    parameters: { ...tool.parameters, properties: { ...original, ...extensions } },
    async execute(args, exec) {
      if (!record(args)) throw new Error('Expected perception arguments')
      const native: JsonObject = {}, values: JsonObject = {}
      for (const [key, value] of Object.entries(args)) {
        if (Object.hasOwn(original, key)) {
          native[key] = value
          continue
        }
        if (!Object.hasOwn(extra, key)) throw new Error('Undeclared perception parameter')
        const spec = extra[key]
        if (typeof value !== spec.type ||
            (spec.type === 'string' && (typeof value !== 'string' || [...value].length > spec.maxLength || value.includes('\0'))) ||
            (spec.type === 'number' && (typeof value !== 'number' || !Number.isFinite(value) || value < spec.minimum || value > spec.maximum))) {
          throw new Error('Invalid perception parameter: ' + key)
        }
        values[key] = value
      }
      // Keep extras local to this invocation. The native definition validates its own arguments first.
      return create({
        runPerceptionPython: (body, signal) => ego.runPerceptionPython({ ...body, ...values }, signal),
      }).execute(native, exec)
    },
  }
}

const gate = 'Before motion complete ego_run_python(sam=true) successfully and install on_estimate, on_plan and on_motion together. '
const verify = 'Check postcondition.actual and fresh RGB-D. A successful job only confirms controller execution.'
const explore = 'Inspect the current view. Automatic base turns are blocked and can stop this job. Use ego_observe for a stationary refresh or navigate explicitly.'
const effects: Partial<Record<EgoSkill, string>> = {
  navigate: 'Explicit base navigation. Check clearance for turns, arm motion and the carried load.',
  look_around: explore,
  pick: 'Reach, close and lift at the current base pose. A missed pick returns control. Verify identity and grip.',
  place: 'Reach, release and withdraw at the current base pose. Verify the object and release location.',
  fasten_onto: 'Attempt assembly and screw seating at the current base pose. Powered screw driving requires drive=true.',
}

function xy(value: unknown): value is [number, number] {
  return Array.isArray(value) && value.length === 2 && value.every(Number.isFinite)
}

function placementRequest({ params, plan }: PredictionReceipt) {
  const { at, offset } = params
  if (plan.floor && xy(at)) return at
  if (!plan.spot || !xy(offset) || !record(plan.supportBox)) return
  const { cx, cy, yaw } = plan.supportBox
  if (typeof cx !== 'number' || typeof cy !== 'number' || typeof yaw !== 'number' || ![cx, cy, yaw].every(Number.isFinite)) return
  const c = Math.cos(yaw), s = Math.sin(yaw)
  return [cx + c * offset[0] - s * offset[1], cy + s * offset[0] + c * offset[1]]
}

/**
 * Describe the permitted base motion and the difference between requested and planned placement.
 * @param r - native prediction in odometry coordinates.
 * @returns motion hints for a robot with explicit control.
 */
export function motionView(r: PredictionReceipt): JsonObject {
  const { plan, skill } = r
  const navigate = skill === 'navigate'
  const motion: JsonObject = {
    frame: 'odometry',
    mayMoveBase: navigate && r.feasible && r.withinRiskLimit !== false,
    effects: effects[skill] ?? 'Attempt this skill at the current base pose. Check the actual effect afterwards.',
    pathScope: navigate ? 'Planned route only. Monitor turns and load clearance.'
      : 'Automatic base motion is blocked. Dock proposals are advisory. Reposition explicitly, then predict again.',
  }
  if (!r.feasible) return motion
  if (typeof plan.pathLength === 'number') motion.routeLengthM = plan.pathLength
  if (Array.isArray(plan.predock)) motion.basePredockXYM = plan.predock
  if (Array.isArray(plan.dock)) motion.baseDockXYM = plan.dock
  if (typeof plan.yaw === 'number' && (plan.dock || navigate)) motion.baseYawRad = plan.yaw
  if (skill === 'place') {
    const point = plan.floor ?? plan.spot
    const target = Array.isArray(point) ? point.slice(0, 2) : undefined
    if (xy(target)) {
      motion.objectTargetXYM = target
      const requested = placementRequest(r)
      if (requested) {
        motion.requestedObjectXYM = requested
        motion.targetShiftM = Math.hypot(target[0] - requested[0], target[1] - requested[1])
      }
    }
    if (plan.floor) motion.destination = 'floor'
    else if (plan.support) motion.destination = plan.support
  }
  return motion
}

/**
 * Extend the native skill list with capabilities advertised by the connected robot.
 * @param skills - stock native actions.
 * @param explicit - embodied waypoint support.
 * @param contactSkills - whether Ego supports pushing and shaking.
 * @returns Universal prediction fields for defineTool.
 */
export function predictionFields(skills: readonly EgoSkill[], explicit: boolean, contactSkills = false) {
  const contact = ['push', 'push_to', 'shake'] as const
  const native = [...skills, 'press', 'turn_on', 'turn_off', 'look_around', ...(contactSkills ? contact : [])] as const
  return {
    skill: {
      type: 'string', required: true, enum: explicit ? [...native, 'move_arms'] as const : native,
      description: 'Use navigate with target or x,y. Use pick, open, close, press, turn_on or turn_off with target. Use place on a support or at XY. '
        + (contactSkills ? 'Use push with target and direction_xy, push_to with target and dest, or shake while holding. ' : '')
        + 'Availability depends on the body and planner.' + (explicit ? ' Use move_arms for measured waypoints.' : ''),
    },
    target: { type: 'string', description: 'Ego ID of the requested object or control.' },
    into: { type: 'boolean', description: 'For place on a container, request placement inside.' },
    offset: { type: 'array', items: { type: 'number' }, description: 'Local [dx,dy] in metres from support centre. For controls, optional [dx,dy] or [dx,dy,dz] from object centre.' },
    at: { type: 'array', items: { type: 'number' }, description: 'Placement destination [x,y] in odometry metres. Omit on.' },
    ...(contactSkills && {
      dest: { type: 'string', description: 'For push_to, a different observed destination ID.' },
      direction_xy: { type: 'array', items: { type: 'number' }, description: 'For push, a nonzero [dx,dy] direction in the robot base frame.' },
      distance_m: { type: 'number', description: 'For push, positive travel in metres. Defaults to 0.20.' },
      axis: { type: 'string', enum: ['horizontal', 'vertical'], description: 'Shake axis. Defaults to horizontal.' },
      amplitude_m: { type: 'number', description: 'Shake amplitude in metres, 0.03 to 0.14. Defaults to 0.08.' },
      cycles: { type: 'integer', description: 'Shake repetitions, 1 to 4. Defaults to 2.' },
    } as const),
    ...(explicit && {
      waypoints: { type: 'array', items: { type: 'object', properties: {}, additionalProperties: true },
        description: 'Only for move_arms. Supply 1–40 absolute waypoints in odometry metres and radians. See ego_state.motionAPI.' },
      program_id: { type: 'string', description: 'Only for move_arms. Use one fresh Python result with waypoints. Omit inline waypoints. Rerunning invalidates prior waypoints and receipts even on failure.' },
    } as const),
  } as const
}

/**
 * Annotate tools with the active movement policy and add supported atomic actions.
 * @param ego - runtime provider.
 * @param tools - native skills, sensor Python and hook operations.
 * @param explicit - whether this robot accepts waypoint predictions.
 * @returns ordered Universal tools.
 */
export function universalTools(ego: EgoService, tools: ToolDefinition[], explicit: boolean): ToolDefinition[] {
  const descriptions: Record<string, string> = {
    ego_state: (explicit ? 'Read motionAPI before control. ' : '') + 'Read robot pose, native estimates, program tracks, cameras, current job and plugin status.',
    ego_run_python: ' Read robot_json, native_objects_json, program_tracks_json and last_motion_json with json.loads(str(f[key])) when present. '
      + 'Return result={"ego_updates":[{"key":"stable_alias","label":"category","center_m":[x,y,z],"size_m":[l,w,h]}]} in odometry metres. '
      + 'Include id to update an existing ego_state object. Check accepted IDs, then remeasure after motion.'
      + (explicit ? ' To plan precise motion return result={"waypoints":[...]} and pass program_id to ego_predict(skill="move_arms").' : ''),
    ego_observe: 'Refresh perception from physical cameras and SAM. Read ego_state for fused estimates and IDs.',
    ego_explore: gate + (explicit ? explore : 'Start exploration. The robot may move its base. Use ego_observe for a stationary refresh.'),
    ego_predict: gate + 'Plan without moving. Check issues, risk, destination and load clearance. Predict again after plugin changes, motion or object updates. '
      + (explicit ? 'Use ego_state.motionAPI for explicit waypoints. No automatic approach, retreat or compensation. Only navigate may drive the base among native skills. A missed pick returns control.'
        : 'Native skills may reposition a mobile base, including pick and place.'),
    skill_run: gate + 'Execute a single-use receipt. If still running, call skill_status. ' + verify,
    body_stop: 'Stop for a collision, wrong target or safety hazard. A running job alone does not require a stop.',
    ego_plugin_install: 'Install one Python bundle defining on_estimate, on_plan and on_motion. Inspect first. Check all planned motions and carried-load clearance.',
    ego_plugin_update: 'Replace all three callbacks in one bundle. Shared state resets. Predict again after edits.',
    ego_plugin_remove: 'Remove the bundle and its shared state. Reinstall before further motion.',
  }
  const result = tools.map(tool => {
    if (tool.name === 'skill_status') return defineTool({
      name: tool.name,
      description: 'Wait for a running job or inspect a completed job. Check the actual outcome before further motion.',
      parameters: {
        job: { type: 'string', required: true, description: 'Job ID from the motion command.' },
        timeoutS: { type: 'number', description: 'Maximum wait in seconds, default 120.' },
      },
      output,
      async execute(args, exec) {
        const job = await ego.wait(args.job, Math.max(0, Math.min(180, args.timeoutS ?? 120)), exec.signal)
        return jobResult(job)
      },
    })
    if (tool.name === 'ego_run_python') return { ...tool, description: tool.description + descriptions.ego_run_python }
    return descriptions[tool.name] ? { ...tool, description: descriptions[tool.name] } : tool
  })
  if (explicit) result.push(...atomicTools(ego))
  // defineTool accepts extra root fields. Only forward the declared arguments to Ego.
  return result.map(tool => ({
    ...tool,
    parameters: { ...tool.parameters, additionalProperties: false },
    async execute(args, exec) {
      if (!record(args) || Object.keys(args).some(key => !Object.hasOwn(tool.parameters.properties ?? {}, key))) {
        throw new Error('Unexpected arguments for ' + tool.name)
      }
      return tool.execute(args, exec)
    },
  }))
}

const schema = { type: 'json' } as const
const output = {
  schema,
  render: (_args: unknown, value: InferValue<typeof schema>) => [{ type: 'text' as const, text: JSON.stringify(value, null, 1) }],
}

function jobResult(job: SkillJob): InferValue<typeof schema> {
  return JSON.parse(JSON.stringify({ ...job, job: job.id }))
}

function atomicTools(ego: EgoService): ToolDefinition[] {
  const arm = { type: 'string', enum: ['L', 'R'], description: 'Required on a dual arm. Omit for a single arm.' } as const
  const ticks = { type: 'integer', description: 'LIBERO or RoboCasa control ticks. Omit to auto-scale. Omit on RoboTwin.' } as const
  const dx = { type: 'number', required: true, description: 'Odometry +X displacement in metres.' } as const
  const dy = { type: 'number', required: true, description: 'Odometry +Y displacement in metres.' } as const
  const dyaw = { type: 'number', description: 'Relative rotation about +Z in radians. Limit 0.52 for TCP or 3.15 for base.' } as const
  function atomic(name: string, action: AtomicMotion, description: string, parameters: ParameterSchemaSpec) {
    return defineTool({
      name, parameters, output,
      description: gate + 'Executes one motion immediately after planning and plugin checks. ' + description + ' No automatic approach or retreat. ' + verify,
      async execute(args, exec) {
        const job = await ego.atomicMotion(action, args, exec.signal)
        return jobResult(job.state === 'running' ? await ego.wait(job.id, 180, exec.signal) : job)
      },
    })
  }
  return [
    atomic('ego_move_tcp_delta', 'move-tcp-delta', 'Shift the gripper by up to 0.12 m in odometry coordinates. Orientation stays fixed unless dyaw is specified.',
      { dx, dy, dz: { type: 'number', required: true, description: 'Vertical displacement in metres, positive up.' }, dyaw, arm, ticks }),
    atomic('ego_gripper', 'gripper', 'Open or close a stationary gripper. Opening can release a load.',
      { action: { type: 'string', required: true, enum: ['open', 'close'] }, arm, ticks }),
    atomic('ego_base_delta', 'base-delta', 'RoboCasa only. Translate up to 1.50 m and rotate up to 3.15 radians. Check arm and load clearance.',
      { dx, dy, dyaw: { ...dyaw, required: true }, ticks }),
  ]
}
