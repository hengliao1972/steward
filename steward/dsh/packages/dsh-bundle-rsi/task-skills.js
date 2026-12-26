/** Task-local skills derived from measured execution results. Each stage is planned separately. */
const nameField = { type: 'string', required: true, description: 'A skill name chosen by the model for this task.' }

/** Reflect input selecting the source blocks and the conditions under which to reuse them. */
export const distillField = { type: 'object', additionalProperties: false, properties: {
  name: nameField,
  when: { type: 'string', required: true, description: 'Observable conditions for using this skill again.' },
  steps: { type: 'array', required: true, items: { type: 'integer' },
    description: 'Execute step numbers with confirmed outcomes in this task. Select one representative per stage, in intended use order.' },
} }

/** Plan input for binding one learned stage to the current observation. */
export const skillField = { type: 'object', additionalProperties: false, properties: {
  name: nameField,
  stage: { type: 'integer', description: 'One-based stage from taskSkill. Defaults to 1.' },
  values: { type: 'array', description: 'Current values in the order shown by the stage parameters. Omit for a stage with no parameters.',
    items: { oneOf: [{ type: 'number' }, { type: 'array', items: { type: 'number' } }] } },
} }

// The recorded command, hand and gripper conditions retain their meaning. Motion values
// come from the current observation. Automatic transfers bind their geometry in previewTransfer.
function makeStage(executeStep, block) {
  const inputs = block.transferSpec ? [block.transferSpec] : block.actions
  const parameters = []
  const template = inputs.map((input, i) => {
    const fixed = {}
    for (const [field, value] of Object.entries(input)) {
      if (typeof value === 'number' || Array.isArray(value)) {
        parameters.push({ input: i, field, label: block.transferSpec ? field : `${i + 1}.${input.action}.${field}`,
          length: Array.isArray(value) ? value.length : null })
      } else fixed[field] = value
    }
    return fixed
  })
  return { executeStep, template, parameters, transfer: Boolean(block.transferSpec), variant: block.variant }
}

/**
 * Save stages only after all selected examples have confirmed outcomes.
 * @param task - execution evidence and saved skills for this turn.
 * @param spec - model-selected name, conditions and source steps.
 * @returns the model-visible stages or an issue that leaves the review result available.
 */
export function distillSkill(task, { name, when, steps }) {
  if (!name.trim() || !when.trim() || !steps.length) return { skillIssue: 'Supply a name, observable use conditions and at least one Execute step.' }
  if (task.skills.has(name)) return { skillIssue: 'That skill name is already in this task. Use the saved skill or choose another name.' }
  const stages = []
  for (const step of steps) {
    const block = task.executions.get(step)
    if (!block?.confirmed) return { skillIssue: `Execute step ${step} has no confirmed outcome in this task. Select a measured success or verify the latest block first.` }
    stages.push(makeStage(step, block))
  }
  task.skills.set(name, { when, stages })
  return { taskSkill: { name, when, stages: stages.map((s, i) => ({
    stage: i + 1, executeStep: s.executeStep, parameters: s.parameters.map(p => p.label),
    ...(s.transfer ? { transfer: s.template[0], variant: s.variant } : { actions: s.template.map(a => a.action) }),
  })) } }
}

/**
 * Instantiate one stage for ordinary Plan validation and preview.
 * @param skills - skills distilled in the current turn.
 * @param selection - name, stage and current motion values.
 * @returns the action block or transfer request and the expected transfer variant.
 */
export function bindSkill(skills, { name, stage = 1, values = [] }) {
  const saved = skills.get(name)?.stages[stage - 1]
  if (!saved) throw new Error('Choose a taskSkill name and stage returned by Reflect in this task.')
  if (values.length !== saved.parameters.length) throw new Error('Supply one current value per stage parameter: ' + saved.parameters.map(p => p.label).join(', '))
  const inputs = saved.template.map(input => ({ ...input }))
  for (const [i, { input, field, length, label }] of saved.parameters.entries()) {
    const v = values[i]
    const valid = length === null ? Number.isFinite(v) : Array.isArray(v) && v.length === length && v.every(Number.isFinite)
    if (!valid) throw new Error('Supply ' + (length === null ? 'a finite number' : length + ' finite components') + ' for ' + label + '.')
    inputs[input][field] = v
  }
  return saved.transfer ? { transfer: inputs[0], variant: saved.variant } : { actions: inputs }
}

/**
 * Identify the operation a transfer stage must reproduce on fresh input.
 * @param transfer - resolved transfer from a feasible preview.
 * @returns the operation, including the phase of a multi-stage transfer.
 */
export function transferVariant(transfer) {
  return transfer.phase ?? (transfer.flip ? 'flip' : transfer.cell ? 'place' : transfer.operation ?? 'transfer')
}
