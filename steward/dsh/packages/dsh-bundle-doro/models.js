/** Model routes for Doro's headless profile and native robot tools. */
import catalog from './models.json' with { type: 'json' }

/** Per-task default shared by the console and standalone Doro profiles. */
export const defaultMaxModelCalls = catalog.defaultMaxModelCalls

/**
 * Select the route and initial effort for a new or resumed Doro session.
 * @param configured - model selected by the deployment.
 * @returns the headless default-model plugin configuration.
 */
export function defaultSelection(configured) {
  const model = configured || catalog.default
  let provider = 'openai'
  if (Object.hasOwn(catalog.responses, model)) provider = 'doro-openai-responses'
  if (Object.hasOwn(catalog.deepseek, model)) provider = 'deepseek-official'
  if (Object.hasOwn(catalog.gemini, model)) provider = 'google'
  const reasoningEffort = catalog.defaultEfforts[model]
  return reasoningEffort ? { provider, model, reasoningEffort } : { provider, model }
}

/** Responses models declared explicitly for Harness versions with an older built-in catalog. */
export const responsesModels = Object.entries(catalog.responses).map(([id, efforts]) => ({
  id,
  reasoningEfforts: Object.fromEntries(efforts.map(effort => [effort === 'none' ? 'off' : effort, effort])),
}))

/** Gemini models on the Google GenerateContent route, including the smaller Robotics context. */
export const geminiModels = Object.entries(catalog.gemini).map(([id, efforts]) => ({
  id,
  ...(id === 'gemini-robotics-er-2-preview' && { contextWindow: 131072 }),
  reasoningEfforts: efforts.length ? Object.fromEntries(efforts.map(effort => [effort, effort])) : false,
}))
