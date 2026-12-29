/** Object instructions for the bound Ego body. Only skill_run can execute a predicted plan. */
import { defineTool, type InferValue, type ParameterSchemaSpec, type ToolDefinition } from '@deepseek-ai/dsh-tools'
import { EgoError, type EgoService, type EgoSkill, type JsonObject, type PredictionReceipt } from '@steward/dsh-ego'

const schema = { type: 'json' } as const
const output = {
  schema,
  render: (_args: unknown, value: unknown) => [{ type: 'text' as const, text: JSON.stringify(value) }],
}
function json(value: unknown): InferValue<typeof schema> {
  return JSON.parse(JSON.stringify(value))
}

function record(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function id(value: unknown): value is string {
  return typeof value === 'string' && value.length > 0 && value === value.trim()
}

const target = { type: 'string', required: true, description: 'Exact perceived object ID from ego_state.' } as const
const on = { type: 'string', required: true, description: 'Exact destination or surface ID from ego_state.' } as const
const hook = { type: 'string', required: true, description: 'Exact perceived hook ID from ego_state.' } as const
const point = { type: 'array', items: { type: 'number' }, required: true, description: '[dx, dy] in metres from the surface centre in its frame.' } as const

interface Instruction {
  skill: EgoSkill
  purpose: string
  parameters: ParameterSchemaSpec
}

const instructions: Instruction[] = [
  { skill: 'pick', purpose: 'Grasp one target and keep holding it.', parameters: { target } },
  { skill: 'place', purpose: 'Release the working gripper’s load on the named support.', parameters: { on } },
  { skill: 'hang', purpose: 'Thread the held target’s handle onto the specified hook, release, withdraw and check suspension.',
    parameters: { target, hook } },
  { skill: 'open', purpose: 'Open the target drawer.', parameters: { target } },
  { skill: 'close', purpose: 'Close the target drawer.', parameters: { target } },
  { skill: 'pour', purpose: 'Pour the held container onto a surface.', parameters: { on } },
  { skill: 'wipe', purpose: 'Wipe a surface with the held cloth in one axis-aligned stroke.',
    parameters: { on, offset: point, endOffset: point } },
  { skill: 'navigate', purpose: 'Move the base to world x and y in metres, with optional yaw in radians.',
    parameters: { x: { type: 'number', required: true }, y: { type: 'number', required: true }, yaw: { type: 'number' } } },
]

// X5 keeps the same grasp across separate observations, motion and release receipts.
const binding = {
  target, hook,
  graspId: { type: 'string', required: true, description: 'Current graspId from ego_state.stageArgs.' },
  epoch: { type: 'integer', required: true, description: 'Copy the latest stageArgs epoch even if the step did not change.' },
} as const
const x5Stages: Instruction[] = [
  { skill: 'observe', purpose: 'Measure the held aperture and selected shaft without moving.', parameters: binding },
  { skill: 'assist', purpose: 'Answer a pending X5 observation request. Only the free wrist can move. The holding arm and both grippers keep their targets.',
    parameters: {
      ...binding,
      requestId: { type: 'string', required: true, description: 'Current assistance request from ego_state.' },
      observerArm: { type: 'string', enum: ['left', 'right'], required: true, description: 'Free wrist opposite the grasp arm.' },
    } },
  { skill: 'align', purpose: 'Align the held aperture and approach the tip without opening the gripper.',
    parameters: {
      ...binding,
      relation: { type: 'string', required: true, enum: ['coaxial', 'center_on_axis'] },
      standoffMM: { type: 'number', required: true, description: 'Outer alignment distance in mm, 25 to 35.' },
      maxTurnDeg: { type: 'number', required: true, description: 'Wrist turn limit, 0 to 8 degrees. Use 0 for center_on_axis.' },
    } },
  { skill: 'move', purpose: 'Move along the selected axis while retaining the grasp. Recovery requires explicit permission.',
    parameters: {
      ...binding,
      direction: { type: 'string', required: true, enum: ['inward', 'outward'] },
      depthMM: { type: 'number', required: true, description: 'Depth inside the tip, 18 to 25 mm, or outward travel, 12 to 24 mm.' },
      preserveGrasp: { type: 'boolean', required: true, const: true },
      constraints: { type: 'object', additionalProperties: false,
        description: 'Inward only. Omitting this disables retries and rotation during recovery.',
        properties: {
          maintain: { type: 'string', enum: ['coaxial'] },
          maxLateralErrorMM: { type: 'number', description: '0.5 to 5 mm at stroke boundaries. Default 3.' },
          allowRotation: { type: 'boolean' },
          allowBackoff: { type: 'boolean' },
          maxRetries: { type: 'integer', enum: [0, 1, 2], description: 'Positive counts require allowBackoff.' },
        } },
    } },
  { skill: 'release', purpose: 'Authorize opening only after through and releasePermitted. This does not assess support.',
    parameters: { ...binding, allowRelease: { type: 'boolean', required: true, const: true } } },
  { skill: 'retreat', purpose: 'Withdraw and return home after release.', parameters: binding },
]

function checkIds(args: JsonObject, fields: ParameterSchemaSpec): void {
  for (const key of Object.keys(args)) {
    if (!Object.hasOwn(fields, key)) throw new EgoError('Unexpected instruction argument: ' + key)
  }
  for (const key of ['target', 'on', 'hook']) {
    if (key in args && !id(args[key])) throw new EgoError('Use a nonempty Ego object ID for ' + key)
  }
}

function checkPoint(value: unknown): void {
  if (!Array.isArray(value) || value.length !== 2 || !value.every(Number.isFinite)) {
    throw new EgoError('A wipe offset requires two finite numbers')
  }
}

// A missing observation is different from a measured contradiction.
function relation(state: JsonObject, object: string, support?: string, hanging = false): JsonObject {
  const result = { relation: hanging ? 'hanging' : support === undefined ? 'held' : 'on', target: object, on: support,
    version: state.version, t: state.t, source: 'ego_state' }
  const unknown = { ...result, status: 'unknown' }
  if (state.runtimeError || !Array.isArray(state.objects)) return unknown
  const objects = state.objects.filter(record)
  const item = objects.find(o => o.id === object)
  const self = state.self
  if (!item || !record(self) || item.unsupported === true) return unknown
  const grips = self.holdingByGripper
  const holding = record(grips) ? Object.values(grips) : [self.holding]
  if (holding.some(v => v !== null && !id(v))) return unknown
  if (record(grips) && id(self.holding) && !holding.includes(self.holding)) return unknown
  if (support === undefined) {
    return { ...result, status: holding.includes(object) ? 'satisfied' : 'contradicted', holding }
  }
  if (hanging) {
    const proof = item.hangingEvidence
    if (!objects.some(o => o.id === support) || holding.includes(object) || !record(proof)
      || proof.hook !== support || proof.target !== object || proof.step !== state.version
      || typeof proof.step !== 'number' || proof.released !== true) return unknown
    if (proof.fallen === true) return { ...result, status: 'contradicted', evidence: proof }
    if (proof.stable !== true || proof.threaded !== true) return unknown
    return { ...result, status: 'satisfied', evidence: proof }
  }
  if (!objects.some(o => o.id === support) || !id(item.on) || holding.includes(object)) return unknown
  if (record(item.placementEvidence) && item.placementEvidence.ok === false) return unknown
  return { ...result, status: item.on === support ? 'satisfied' : 'contradicted', observedOn: item.on }
}

/** Build only the verbs supported by this runtime. Bind before publishing any tools.
 * @param ego - live Ego client.
 * @param view - standard prediction receipt projection.
 * @returns instruction tools and read-only discovery and observation tools.
 */
export async function system1Tools(ego: EgoService, view: (r: PredictionReceipt) => JsonObject): Promise<ToolDefinition[]> {
  const body = await ego.bindBody()
  const { skills, arms } = body
  if (!Array.isArray(skills) || !skills.every(id) || !Array.isArray(arms) || !arms.every(id)) {
    throw new EgoError('Missing Ego skill or arm list')
  }
  const staged = body.embodiment === 'RoboDojo-ARX-X5' && skills.includes('move')
  const catalog = staged ? [...instructions.filter(i => i.skill === 'pick'), ...x5Stages] : instructions
  const verbs = catalog.filter(i => body.prediction === true && skills.includes(i.skill)
    && !(body.fixedBase && i.skill === 'navigate'))
  const available = verbs.map(({ skill, purpose, parameters }) => {
    const fields: ParameterSchemaSpec = skill === 'navigate' || !arms.length ? parameters
      : { ...parameters, arm: staged
        ? { type: 'string', enum: arms, required: true, description: 'Copy the arm from pickOptions or stageArgs.' }
        : { type: 'string', enum: arms, description: 'Optional working arm.' } }
    return { name: 's1_' + skill, skill, purpose, parameters: fields }
  })
  const tools: ToolDefinition[] = [
    defineTool({
      name: 's1_catalog',
      description: 'Read the System 1 instructions and parameters supported by this robot. Use ego_state for object IDs.',
      parameters: {}, output,
      async execute() {
        return json({ version: 1, robot: body.robotId, embodiment: body.embodiment, instance: body.instance,
          instructions: available, execute: 'skill_run', status: 'skill_status', stop: 'body_stop', ...(staged ? {} : { check: 's1_check' }) })
      },
    }),
    ...available.map(({ name, skill, purpose, parameters }) => defineTool({
      name, parameters, output,
      description: purpose + ' Predict only. Inspect the receipt, then call skill_run once if allowed.'
        + (staged ? ' Refresh ego_state for the next stage.' : ' Verify with ego_state or s1_check.'),
      async execute(args, exec) {
        checkIds(args, parameters)
        if (staged && (!id(args.arm) || !arms.includes(args.arm)
          || (skill !== 'pick' && (!id(args.graspId) || !Number.isInteger(args.epoch))))) {
          throw new EgoError('Use the bound arm and current stageArgs from ego_state')
        }
        if (skill === 'assist' && (!id(args.requestId) || args.observerArm === args.arm || !arms.includes(String(args.observerArm)))) {
          throw new EgoError('Supply the pending request and a different observer arm')
        }
        if (skill === 'hang' && (!id(args.hook) || !id(args.target) || args.target === args.hook)) {
          throw new EgoError('Hang requires a held target and a distinct hook')
        }
        if (skill === 'wipe') {
          checkPoint(args.offset)
          checkPoint(args.endOffset)
        }
        const receipt = await ego.predict(skill, args, exec.signal)
        if (receipt.skill !== skill || !id(receipt.id) || !record(receipt.params)
          || Object.entries(args).some(([key, v]) => JSON.stringify(receipt.params[key]) !== JSON.stringify(v))) {
          throw new EgoError('Prediction changed the requested instruction. Refresh ego_state and replan.')
        }
        const ready = receipt.feasible === true && receipt.withinRiskLimit === true
          && Number.isFinite(receipt.risk) && receipt.risk >= 0 && Number.isFinite(receipt.maxRisk)
          && receipt.risk <= receipt.maxRisk && receipt.maxRisk <= 1 && Number.isFinite(receipt.expiresAt)
          && !receipt.used && !receipt.expired && (receipt.now === undefined || receipt.now <= receipt.expiresAt)
        return json({ ...view(receipt), receipt: ready ? receipt.id : null, status: ready ? 'ready' : 'blocked',
          requested: args, next: ready ? 'skill_run' : 'ego_state' })
      },
    })),
  ]
  if (staged) return tools
  return [
    ...tools,
    defineTool({
      name: 's1_check',
      description: skills.includes('hang')
        ? 'Read current evidence. Provide hook for suspension, on for support, or neither for holding. Unknown is inconclusive.'
        : 'Read current Ego evidence. Omit on to check whether a gripper holds target. Supply on to check support. Unknown means observe again.',
      parameters: { target, on: { type: 'string', description: on.description },
        ...(skills.includes('hang') ? { hook: { type: 'string' as const, description: hook.description } } : {}) }, output,
      async execute(args, exec) {
        checkIds(args, skills.includes('hang') ? { target, on, hook } : { target, on })
        if (args.hook !== undefined) {
          if (args.on !== undefined || args.target === args.hook) throw new EgoError('Use one distinct support or hook')
          return json(relation(await ego.summary(exec.signal), args.target, args.hook, true))
        }
        if (args.target === args.on) throw new EgoError('An object cannot support itself')
        return json(relation(await ego.summary(exec.signal), args.target, args.on))
      },
    }),
  ]
}
