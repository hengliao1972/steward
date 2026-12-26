import assert from 'node:assert/strict'
import { once } from 'node:events'
import { createServer } from 'node:http'
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { test } from 'node:test'
import { launchProfile } from './profile-test.mjs'
import { readTrace } from './read-trace.mjs'

async function installRSIProfile(home) {
  const profile = join(home, 'profiles/rsi')
  await mkdir(join(profile, 'node_modules/@steward'), { recursive: true })
  const bundle = resolve(import.meta.dirname, '../packages/dsh-bundle-rsi')
  await symlink(bundle, join(profile, 'node_modules/@steward/dsh-bundle-rsi'), 'junction')
  await writeFile(join(profile, 'package.json'), JSON.stringify({ name: 'test-doro', private: true,
    dependencies: { '@steward/dsh-bundle-rsi': 'link:' + bundle },
    dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-headless', '@steward/dsh-bundle-rsi'] } } }))
  await writeFile(join(profile, 'cordis.yml'), '[]\n')
}

test('RSI reserves the final call for Exit even when replay returns text, Observe or Execute', { timeout: 180000 }, async t => {
  const root = await mkdtemp(join(tmpdir(), 'steward-doro-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const requests = []
  const body = { robotId: 'robot', embodiment: 'cobot-magic', instance: 'sim-A', guide: 'Dual arm.', prediction: true,
    sensors: ['head'], joints: [], arms: ['R'] }
  body.controls = {
    navigate: { x: { type: 'number' }, y: { type: 'number' }, yaw: { type: 'number', required: false } },
    gripper: { arm: { type: 'string', enum: ['R'] }, mode: { type: 'string', enum: ['open', 'close'] } },
  }
  const job = { id: 'job-1', skill: 'work_block', state: 'succeeded', message: 'Opened right hand.', postcondition: { completed: 1 } }
  let holding = true
  const server = createServer(async (req, res) => {
    const path = new URL(req.url, 'http://localhost').pathname
    requests.push(path)
    if (path.endsWith('/body/execute')) holding = false
    const response = { '/ego/body': body, '/instance/sim-A/ego/summary': { holding: null, cameraSnapshot: { t: 0, error: null },
      objects: [{ id: 'cup', observedAt: 0, position: [0, 0, 1], on: holding ? null : 'tray' }, { id: 'tray', observedAt: 0, position: [0, 0, 1] }] },
      '/instance/sim-A/body/preview': { feasible: true }, '/instance/sim-A/body/feedback': { stamp: 0, grippers: { R_link6: { holding } } },
      '/instance/sim-A/body/execute': job, '/instance/sim-A/skill/wait': job }[path]
    res.writeHead(response ? 200 : 404, { 'content-type': 'application/json' })
    res.end(JSON.stringify(response ?? { error: 'Unknown request' }))
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise(ok => server.close(ok)) })
  await once(server, 'listening')
  const env = { ...process.env, DSH_HOME: join(root, 'home'), RSI_MODEL: 'deepseek-flash',
    DSH_SNAPSHOT_FILE: join(import.meta.dirname, 'snapshots/doro-decisions/session.v4.jsonl') }
  delete env.OPENAI_API_KEY
  const launch = args => launchProfile(args, root, env)
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root, 'test.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint: 'http://127.0.0.1:' + server.address().port, owner: 'operator' } },
    { id: 'llm-deepseek', disabled: true }, { id: 'llm-deepseek-account', disabled: true },
    { insert: [{ id: 'llm-replay', name: pathToFileURL(createRequire(import.meta.url).resolve('@deepseek-ai/dsh-llm-replay')).href,
      config: { providers: [{ id: 'deepseek-official', models: [{ id: 'deepseek-flash', contextWindow: 128000, reasoningEfforts: ['high'] }] }] } }] },
  ]))
  const prompt = 'Release the cup onto the tray. Verify placement and prepare the same release for another cup.'
  for (const limit of [11, 6, 3, 1]) {
    holding = true
    if (limit === 11) env.STEWARD_DECISION_TRACE_DIR = join(root, 'traces')
    else delete env.STEWARD_DECISION_TRACE_DIR
    env.RSI_MAX_MODEL_CALLS = String(limit)
    env.RSI_MEMORY_FILE = join(root, 'memory-' + limit + '.jsonl')
    const run = launch(['--profile', 'rsi', '--patch', patch, '--json', prompt])
    if (limit === 6 || limit === 3) await assert.rejects(run, /"phase":"turn_end".*"kind":"blocked"/)
    else await run
    const rows = (await readFile(env.RSI_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
    if (limit === 11) {
      const { run, read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
      assert.equal(run.profile, 'rsi')
      const requests = await read('requests')
      assert.equal(requests.length, limit)
      assert.match(requests[0].messages.find(m => m.role === 'system').content[0].text, /You are RSI/)
      assert.ok(requests.slice(0, -1).every(r => r.tools.length === 6 && r.attempt === 1))
      assert.deepEqual(requests.at(-1).tools.map(tool => tool.name), ['Exit'])
      const responses = await read('responses')
      assert.equal(responses.length, limit)
      assert.deepEqual(responses.map(r => r.content), rows.filter(r => r.type === 'decision').map(r => r.content))
      const tools = await read('tools')
      const calls = responses.flatMap(r => r.content.filter(b => b.type === 'tool-call').map(b => [r.step, b.id]))
      assert.deepEqual(tools.filter(t => t.type === 'tool/result').map(t => [t.step, t.callId]), calls)
      assert.equal(tools.filter(r => r.step === 2 && r.isError).length, 2)
      assert.equal((await read('turns')).length, 1)
    }
    assert.equal(rows[0].maxModelCalls, limit)
    assert.deepEqual(rows.filter(row => row.type === 'model_call').map(row => row.modelCalls), Array.from({ length: limit }, (_, i) => i + 1))
    assert.ok(rows.some(row => row.type === 'input' && row.message.some(block => block.text === prompt)))
    assert.equal(rows.at(-1).reason, 'model_call_limit')
    assert.match(rows.at(-1).summary, /模型调用预算已达上限/)
    assert.equal(rows.filter(r => r.type === 'exit').length, 1)
    assert.equal(rows.at(-1).modelCalls, limit)
    assert.equal(rows.filter(row => row.type === 'decision').length, limit)
    if (limit >= 3) assert.deepEqual(rows.filter(row => row.type === 'feedback' && row.step === 2).map(row => row.status), ['error', 'error'])
    if (limit > 3) {
      const observed = rows.find(row => row.type === 'feedback' && row.step === 3)
      assert.deepEqual(JSON.parse(observed.content[0].text).cameraSnapshot, { t: 0, error: null })
    }
    if (limit === 11) {
      const summary = rows.find(row => row.type === 'feedback' && row.step === 7)
      const reflection = JSON.parse(summary.content[0].text)
      assert.equal(reflection.memoryStep, 6)
      assert.equal(reflection.fromMemory.tool, 'Execute')
      assert.equal(reflection.fromMemory.status, 'completed', reflection.fromMemory.content[0].text)
      const executed = JSON.parse(reflection.fromMemory.content[0].text)
      assert.equal(executed.planStep, 5)
      assert.equal(executed.expected, 'The right hand is open.')
      assert.equal(executed.evidence.status, 'unknown')
      assert.equal(executed.remainingModelCalls, limit - 6)
      assert.equal(executed.state, 'succeeded')
      assert.equal(executed.postcondition.completed, 1)
      assert.equal(Object.hasOwn(executed, 'receipt'), false)
      const result = step => JSON.parse(rows.find(r => r.type === 'feedback' && r.step === step).content[0].text)
      assert.match(reflection.skillIssue, /no confirmed outcome/)
      assert.equal(result(8).evidence.status, 'met')
      assert.deepEqual(result(9).taskSkill.stages, [{ stage: 1, executeStep: 6, parameters: [], actions: ['gripper'] }])
      assert.deepEqual(result(10).actions, [{ action: 'gripper', arm: 'R', mode: 'open' }])
      assert.equal(result(10).feasible, true)
      assert.equal(result(10).nextDecision, 'Exit')
      assert.equal(result(11).summary, rows.at(-1).summary)
      const recorded = (await readFile(env.DSH_SNAPSHOT_FILE, 'utf8')).trimEnd().split('\n').map(JSON.parse)
      for (const { data } of recorded.filter(e => e.type === 'tool/result' && e.data.step >= 7)) {
        assert.deepEqual(result(data.step), JSON.parse(data.message.content[0].text))
      }
    } else {
      assert.match(rows.at(-1).summary, /未提供有效的 Exit 总结/)
      if (limit === 6) assert.match(rows.at(-1).summary, /第 5 步 Plan/)
      if (limit > 1) {
        const denied = rows.find(row => row.type === 'feedback' && row.step === limit)
        assert.equal(denied.status, 'error')
        assert.match(denied.content[0].text, /只能调用 Exit/)
      }
    }
  }
  // Runs with tracing disabled leave the first run as the only trace.
  await readTrace(join(root, 'traces'))
  assert.equal(requests.filter(path => path.endsWith('/body/execute')).length, 1)
  assert.equal(requests.filter(path => path.endsWith('/ego/observe')).length, 0)
})

async function observationServer(t, generate) {
  const jpeg = await readFile(join(import.meta.dirname, '../../src/steward/assets/images/cat.jpg'), 'base64')
  const server = createServer(async (req, res) => {
    if (req.method === 'GET') {
      const body = { robotId: 'robot', embodiment: 'steward-bot', instance: 'one', guide: 'Mobile base',
        prediction: true, sensors: ['head'], feedbackSignals: { cameraFrames: ['head'] }, joints: [], controls: { gripper: { mode: { type: 'string', enum: ['open', 'close'] } },
          navigate: { x: { type: 'number' }, y: { type: 'number' } } }, arms: [] }
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify(req.url === '/ego/body' ? body : { holding: null }))
      return
    }
    let data = ''
    for await (const chunk of req) data += chunk
    if (req.url === '/instance/one/body/camera') {
      assert.equal(JSON.parse(data).camera, 'head')
      res.setHeader('content-type', 'application/json')
      res.end(JSON.stringify({ camera: 'head', t: 7, objects: [], jpeg }))
      return
    }
    generate(req, res, JSON.parse(data))
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise(done => server.close(done)) })
  await once(server, 'listening')
  const endpoint = 'http://127.0.0.1:' + server.address().port
  return endpoint
}

test('Sys-2 replays an observation and Exit through the normal RSI tool checks', async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-sys2-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const replies = JSON.parse(await readFile(join(import.meta.dirname, 'snapshots/doro-decisions/sys2.json'), 'utf8'))
  const calls = []
  const endpoint = await observationServer(t, (req, res, body) => {
    calls.push({ path: req.url, auth: req.headers.authorization, body })
    res.end(JSON.stringify({ complete: true, text: JSON.stringify(replies[calls.length - 1]) }))
  })
  const env = { ...process.env, DSH_HOME: join(root, 'home'), RSI_MEMORY_FILE: join(root, 'memory.jsonl'),
    STEWARD_DECISION_TRACE_DIR: join(root, 'traces'), RSI_MAX_MODEL_CALLS: '2', NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  for (const key of ['RSI_MODEL', 'DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY']) delete env[key]
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root, 'sys2.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } },
    { id: 'agent-default-model', config: { provider: 'sys-2', model: 'sys-2' } },
    { insert: [{ id: 'steward-sys-2', name: new URL('../sys2.js', import.meta.url).href, config: { endpoint: endpoint + '/3dvlm/' } }] },
  ]))
  await launchProfile(['--profile', 'rsi', '--patch', patch, '--json', 'Observe the robot state.'], root, env)
  assert.equal(calls.length, 2)
  for (const { path, auth, body } of calls) {
    assert.equal(path, '/3dvlm/generate')
    assert.equal(auth, undefined)
    assert.equal(body.thinking, false)
    assert.equal(body.tools, undefined)
    assert.match(body.question, /Return exactly one JSON object/)
    assert.match(body.question, /Observe the robot state/)
  }
  const { directory, read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
  const requests = await read('requests')
  const images = request => request.messages.flatMap(m => m.content.filter(b => b.type === 'image'))
  assert.deepEqual(images(requests[0]), [])
  const [image] = images(requests[1])
  const observation = (await read('tools')).find(t => t.type === 'tool/result' && t.step === 1)
  assert.ok(image.attachmentId)
  assert.equal(image.attachmentId, observation.content.find(b => b.type === 'image').attachmentId)
  const bytes = await readFile(join(directory, 'images', image.sha256))
  assert.equal('data:' + image.mediaType + ';base64,' + bytes.toString('base64'), calls[1].body.images[0])
  assert.equal(calls[0].body.layout, 'text_only')
  assert.equal(calls[1].body.layout, 'single_image')
  assert.match(calls[1].body.images[0], /^data:image\/[^;]+;base64,.+/)
  assert.match(calls[1].body.question, /"tool":"Observe"/)
  const rows = (await readFile(env.RSI_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  assert.deepEqual(rows.filter(row => row.type === 'decision').map(row => row.content[0].name), ['Observe', 'Exit'])
  assert.deepEqual(requests[1].tools.map(tool => tool.name), ['Exit'])
  assert.match(calls[1].body.question, /最后一次模型调用/)
  assert.equal(rows.at(-1).reason, 'model_call_limit')
  assert.equal(rows.at(-1).summary, '模型调用预算已达上限。Observed the robot state.')
  assert.equal(rows.at(-1).modelCalls, 2)
})

test('Gemini receives six native functions and the signed observation on the next decision', async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-gemini-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const model = 'gemini-4-hydrogen'
  const signature = Buffer.from('signed-observe').toString('base64')
  const calls = []
  const endpoint = await observationServer(t, (req, res, body) => {
    calls.push({ url: new URL(req.url, 'http://localhost'), key: req.headers['x-goog-api-key'], body })
    const functionCall = calls.length === 1 ? { name: 'Observe', args: { source: 'sensors', camera: 'head' } }
      : { name: 'Exit', args: { reason: 'completed', summary: 'Observed the robot state.' } }
    res.setHeader('content-type', 'text/event-stream')
    const candidate = { content: { role: 'model', parts: [{ functionCall, thoughtSignature: signature }] }, finishReason: 'STOP' }
    res.end('data: ' + JSON.stringify({ candidates: [candidate] }) + '\n\n')
  })
  const env = { ...process.env, DSH_HOME: join(root, 'home'), GEMINI_API_KEY: 'test-gemini-key',
    RSI_MODEL: model, RSI_GEMINI_BASE_URL: endpoint + '/v1beta',
    RSI_MEMORY_FILE: join(root, 'memory.jsonl'), NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  delete env.OPENAI_API_KEY
  delete env.GOOGLE_API_KEY
  delete env.RSI_MAX_MODEL_CALLS
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root, 'ego.json')
  await writeFile(patch, JSON.stringify([{ id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } }]))
  await launchProfile(['--profile', 'rsi', '--patch', patch, '--json', 'Observe the robot state.'], root, env)
  assert.equal(calls.length, 2)
  for (const { url, key, body } of calls) {
    assert.equal(url.pathname, '/v1beta/models/' + model + ':streamGenerateContent')
    assert.equal(key, 'test-gemini-key')
    assert.deepEqual(body.tools[0].functionDeclarations.map(tool => tool.name).sort(),
      ['Execute', 'Exit', 'Explore', 'Observe', 'Plan', 'Reflect'])
    assert.equal(body.generationConfig.thinkingConfig.thinkingLevel, 'HIGH')
  }
  const parts = calls[1].body.contents.flatMap(message => message.parts)
  assert.equal(parts.find(part => part.functionCall?.name === 'Observe')?.thoughtSignature, signature)
  assert.ok(parts.some(part => part.functionResponse?.name === 'Observe'))
  const imageParts = parts.flatMap(part => [part, ...(part.functionResponse?.parts ?? [])])
  assert.ok(imageParts.some(part => part.inlineData?.mimeType?.startsWith('image/') && part.inlineData.data.length > 0))
  const rows = (await readFile(env.RSI_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  assert.equal(rows[0].maxModelCalls, 100)
  assert.equal(rows.at(-1).modelCalls, 2)
  assert.ok(rows.find(row => row.type === 'feedback' && row.step === 1).content.some(block => block.type === 'image' && block.attachment))
  assert.equal(rows.at(-1).reason, 'completed')
})

for (const [title, failed, cap] of [
  ['DeepSeek retries malformed tool JSON before admitting a body action', 0],
  ['a one-call budget only offers Exit to DeepSeek, even before the first observation', 0, 1],
  ['the last DeepSeek retry can summarize the task but cannot move the body', 1, 2],
  ['toy retries charge transient failures to the same call budget without repeating motion', 7],
  ['the last failed request closes the call ledger and preserves the provider failure', 7, 3],
]) test(title, { timeout: 90000 }, async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-flash-retry-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const model = 'deepseek-flash'
  let requests = 0, motions = 0
  const offered = []
  const body = { robotId: 'test', instance: 'test-A', embodiment: 'steward-bot', guide: 'Slide', sensors: [],
    joints: [], arms: [], controls: { extend: { metres: { type: 'number' } } } }
  const server = createServer(async (req, res) => {
    if (req.url === '/ego/body') return res.end(JSON.stringify(body))
    if (req.url.endsWith('/models')) return res.end(JSON.stringify({ data: [{ id: model, name: 'Flash',
      context_window: 1048576, max_output_tokens: 393216, input_modalities: ['text'], output_modalities: ['text'],
      api_capabilities: { anthropic_messages: {} } }] }))
    if (req.url.endsWith('/messages')) {
      let text = ''
      for await (const chunk of req) text += chunk
      offered.push(JSON.parse(text).tools.map(tool => tool.name))
      requests++
      if (requests <= failed) {
        res.writeHead(503, { 'content-type': 'application/json', 'retry-after': '1' })
        return res.end(JSON.stringify({ error: { type: 'api_error', message: 'Temporarily unavailable' } }))
      }
      if (cap) return sendTool(res, model, requests, 'Exit', '{"reason":"model_call_limit","summary":"尚未取得任何观测，无法确认结果。"}')
      const name = requests === failed + 1 ? 'Execute' : 'Exit'
      const args = requests === failed + 1 ? '{"actions":[' : '{"reason":"gave_up","summary":"No body motion required."}'
      return sendTool(res, model, requests, name, args)
    }
    if (req.url.endsWith('/body/execute')) motions++
    res.writeHead(404)
    res.end()
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  t.after(async () => { server.closeAllConnections(); await new Promise(ok => server.close(ok)) })
  const endpoint = 'http://127.0.0.1:' + server.address().port
  const env = { ...process.env, DSH_HOME: join(root,'home'), RSI_MODEL: model, DEEPSEEK_API_KEY: 'fixture', DEEPSEEK_BASE_URL: endpoint,
    RSI_MEMORY_FILE: join(root,'memory.jsonl'), NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  delete env.STEWARD_ASSEMBLY_PROFILE
  delete env.RSI_MAX_MODEL_CALLS
  if (failed) env.STEWARD_ASSEMBLY_PROFILE = 'toy'
  if (cap) {
    env.RSI_MAX_MODEL_CALLS = String(cap)
    env.STEWARD_DECISION_TRACE_DIR = join(root, 'traces')
  }
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root,'test.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } },
  ]))
  const task = launchProfile(['--profile','rsi','--patch',patch,'--json','End this turn.'],root,env)
  const exhaustedWithError = cap !== undefined && failed >= cap
  if (exhaustedWithError) await assert.rejects(task, /"kind":"error".*"code":"SERVER".*"status":503/)
  else await task
  const rows = (await readFile(env.RSI_MEMORY_FILE,'utf8')).trim().split('\n').map(JSON.parse)
  assert.equal(rows[0].maxModelCalls, cap ?? 100)
  assert.equal(requests, cap ?? (failed + 2))
  assert.equal(rows.filter(r => r.type === 'model_call').length, requests)
  if (cap) {
    assert.ok(offered.slice(0, -1).every(names => names.length === 6))
    assert.deepEqual(offered.at(-1), ['Exit'])
    if (failed < cap) {
      assert.equal(rows.at(-1).summary, '模型调用预算已达上限。尚未取得任何观测，无法确认结果。')
      assert.equal(rows.filter(r => r.type === 'decision').length, 1)
      assert.equal(rows.at(-2).status, 'completed')
    }
  }
  if (exhaustedWithError) {
    const { read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
    assert.match(rows.at(-1).summary, /模型调用预算已达上限.*SERVER/)
    const responses = await read('responses')
    assert.deepEqual(responses.map(r => r.failureCode), ['SERVER', 'SERVER', 'SERVER'])
    assert.deepEqual(responses.map(r => r.attempt), [1, 2, 3])
  }
  assert.equal(motions, 0)
  assert.equal(rows.at(-1).modelCalls, requests)
  assert.equal(rows.at(-1).reason, cap ? 'model_call_limit' : 'gave_up')
  assert.equal(rows.filter(r => r.type === 'exit').length, 1)
})

function sendTool(res, model, requests, name, args) {
  const events = [
    { type: 'message_start', message: { id: 'msg'+requests, model, usage: { input_tokens: 5, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'tool'+requests, name, input: {} } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: args } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } }, { type: 'message_stop' },
  ]
  res.writeHead(200, { 'content-type': 'text/event-stream' })
  return res.end(events.map(event => 'event: '+event.type+'\ndata: '+JSON.stringify(event)+'\n\n').join(''))
}

for (const batch of [false, true]) test(batch
  ? 'RSI v11 sends three requested images and state after one Observe decision'
  : 'RSI records the exposure and exact serialized DeepSeek image without changing tool text', async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-observations-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const model = 'deepseek-flash'
  const jpeg = await readFile(join(import.meta.dirname, '../../src/steward/assets/images/cat.jpg'))
  const requests = []
  const token = '72640ac4c6214736b7afa7e90551ea31'
  const cameras = ['head', 'left', 'right']
  const batchArgs = { source: 'sensors', cameras: ['right', 'head', 'left'], includeState: true }
  const observed = []
  const server = createServer(async (req, res) => {
    if (req.url === '/ego/body') return res.end(JSON.stringify({
      robotId: 'robot', instance: 'test', guide: 'Test', joints: [], ...(batch ? {
        embodiment: 'robotwin-aloha-agilex', arms: ['L', 'R'], sensors: cameras, feedbackSignals: { cameraFrames: cameras },
        controls: { gripper: { mode: { type: 'string', enum: ['open', 'close'] } }, move_tcp: { position: { type: 'array', length: 3 } } },
      } : { embodiment: 'steward-bot', arms: [],
        controls: { extend: { metres: { type: 'number' } } }, sensors: ['head'], feedbackSignals: { cameraFrames: ['head'] },
      }),
    }))
    if (req.url.endsWith('/models')) return res.end(JSON.stringify({ data: [{ id: model, name: 'Flash',
      context_window: 1048576, max_output_tokens: 393216, input_modalities: ['text', 'image'], output_modalities: ['text'],
      api_capabilities: { anthropic_messages: {} } }] }))
    if (req.url.endsWith('/ego/summary')) return res.end(JSON.stringify({ t: 7, objects: [] }))
    if (req.url.endsWith('/body/feedback')) return res.end(JSON.stringify({ stamp: 7, joints: { joint: 1 } }))
    if (req.url.endsWith('/body/cameras')) {
      let text = ''
      for await (const chunk of req) text += chunk
      const input = JSON.parse(text)
      observed.push(input)
      return res.end(JSON.stringify({ views: input.cameras.map((camera, i) => ({
        camera, t: 7, frame: 'base', objects: [], jpeg: jpeg.toString('base64'), trajectoryCapture: token.slice(0, -1) + i,
      })) }))
    }
    if (req.url.endsWith('/body/camera')) return res.end(JSON.stringify({
      t: 7, camera: 'head', frame: 'base', objects: [{ id: 'head:1', category: 'bottle', maskId: 1, centerM: [.3, 0, .8] }], jpeg: jpeg.toString('base64'), trajectoryCapture: token,
    }))
    if (req.url.endsWith('/files')) {
      const chunks = []
      for await (const chunk of req) chunks.push(chunk)
      const form = Buffer.concat(chunks)
      const filename = form.toString('latin1').match(/filename="([^"]+)"/)[1]
      assert.ok(form.includes(jpeg))
      return res.end(JSON.stringify({ type: 'file', id: 'file-abc', mime_type: 'image/jpeg',
        created_at: new Date().toISOString(), size_bytes: jpeg.length, filename }))
    }
    if (req.url.endsWith('/messages')) {
      let text = ''
      for await (const chunk of req) text += chunk
      requests.push(JSON.parse(text))
      if (requests.length === 1) return sendTool(res, model, 1, 'Observe', batch ? JSON.stringify(batchArgs) : '{"source":"sensors","camera":"head"}')
      return sendTool(res, model, 2, 'Exit', '{"reason":"completed","summary":"Checked the camera."}')
    }
    res.writeHead(404)
    res.end()
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise(done => server.close(done)) })
  await once(server, 'listening')
  const endpoint = 'http://127.0.0.1:' + server.address().port
  const env = { ...process.env, DSH_HOME: join(root, 'home'), RSI_MODEL: model, DEEPSEEK_API_KEY: 'fixture', RSI_VERSION: batch ? 'v11' : 'v9',
    STEWARD_TRAJECTORY_DIR: root, RSI_MEMORY_FILE: join(root, 'memory.jsonl'), DEEPSEEK_BASE_URL: endpoint,
    NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1', RSI_MAX_MODEL_CALLS: '2' }
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root, 'test.json')
  await writeFile(patch, JSON.stringify([{ id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } }]))
  await launchProfile(['--profile', 'rsi', '--patch', patch, '--json', 'Look at the camera.'], root, env)
  const rows = (await readFile(join(root, 'inputs.jsonl'), 'utf8')).trim().split('\n').map(JSON.parse)
  assert.equal(requests.length, 2)
  assert.equal(requests[0].tools.length, 6)
  assert.deepEqual(requests[0].tools.find(t => t.name === 'Exit').input_schema.properties.reason.enum, ['completed', 'gave_up'])
  assert.deepEqual(requests[1].tools.map(t => t.name), ['Exit'])
  assert.deepEqual(requests[1].tools[0].input_schema.properties.reason.enum, ['model_call_limit'])
  assert.deepEqual(requests[1].tools[0].input_schema.required, ['reason', 'summary'])
  assert.match(requests[1].tools[0].description, /预算已达上限/)
  const memory = (await readFile(env.RSI_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  const first = JSON.parse(memory.find(r => r.type === 'feedback').content[0].text)
  const fields = requests[0].tools.find(t => t.name === 'Observe').input_schema.properties
  if (batch) {
    assert.deepEqual(fields.cameras.items.enum, cameras)
    assert.equal(fields.includeState.type, 'boolean')
    assert.deepEqual(observed, [{ cameras: batchArgs.cameras, refresh: false }])
    assert.deepEqual(first.views.map(v => v.camera), batchArgs.cameras)
    assert.deepEqual(first.state.bodyFeedback.joints, { joint: 1 })
    const result = requests[1].messages.flatMap(m => m.content).find(b => b.type === 'tool_result')
    assert.deepEqual(JSON.parse(result.content[0].text), first)
    assert.equal(result.content.filter(b => b.type === 'image').length, 3)
    const labels = result.content.slice(1).filter(b => b.type === 'text')
    assert.deepEqual(labels.map(b => b.text.match(/"([^"]+)[.]jpg"/)?.[1]), batchArgs.cameras)
    assert.equal(memory.filter(r => r.type === 'model_call').length, 2)
    assert.ok(!JSON.stringify(first).includes('trajectoryCapture'))
  } else {
    assert.equal(fields.cameras, undefined)
    assert.deepEqual(first.objects, [{ id: 'head:1', category: 'bottle', maskId: 1, centerM: [.3, 0, .8] }])
  }
  assert.ok(!('visible' in first || 'surfaceLandmarks' in first || 'rgbdInBase' in first))
  assert.equal(first.remainingModelCalls, 1)
  assert.equal(first.nextDecision, 'Exit')
  assert.equal(first.exitReason, 'model_call_limit')
  assert.deepEqual(memory.at(-1), { type: 'exit', reason: 'model_call_limit',
    summary: '模型调用预算已达上限。Checked the camera.', modelCalls: 2 })
  assert.ok(!JSON.stringify(requests).includes(token))
  assert.ok(!JSON.stringify(requests).includes('steward_trajectory'))
  assert.ok(JSON.stringify(requests[1]).includes('"file_id":"file-abc"'))
  const exposures = rows.filter(r => r.type === 'camera')
  assert.deepEqual(exposures.map(r => r.token), batch ? [0, 1, 2].map(i => token.slice(0, -1) + i) : [token])
  const serialized = rows.filter(r => r.type === 'serialized')
  assert.deepEqual(serialized.map(r => r.images), [[], exposures.map(({ call }) => ({ call, transport: 'file' }))])
  const stream = rows.find(r => r.type === 'stream' && r.request === 2)
  assert.deepEqual(stream.images, exposures.map(({ call, slot }, i) => {
    assert.equal(slot ?? 0, i)
    return { call, ...(i && { slot: i }), original: true }
  }))
})

async function replayBenchmark(t, { fixture, version, embodiment, failure, instruction, limit }) {
  const root = await mkdtemp(join(tmpdir(), 'doro-benchmark-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const steps = JSON.parse(await readFile(join(import.meta.dirname, 'snapshots/doro-decisions', fixture)))
  const controls = { gripper: { mode: { type: 'string', enum: ['open', 'close'] },
    expect: { type: 'string', enum: ['holding', 'empty'], required: false } } }
  const arms = embodiment === 'robotwin-aloha-agilex' ? ['L', 'R'] : []
  if (embodiment === 'robocasa-panda-omron') {
    controls.contact = { motion: { type: 'string', enum: ['base_button', 'upper_button'] } }
  }
  if (version === 'v11') {
    controls.move_tcp = { frame: { type: 'string', enum: ['base'] },
      position: { type: 'array', length: 3 }, orientation: { type: 'array', length: 4 } }
  }
  if (arms.length) {
    for (const control of Object.values(controls)) control.arm = { type: 'string', enum: arms }
  }
  const executions = []
  const requests = []
  const robotRequests = []
  const model = 'deepseek-flash'
  const hand = { holding: false, openingM: .001 }
  let stamp = 0
  const server = createServer(async (req, res) => {
    if (req.url.endsWith('/messages')) {
      let text = ''
      for await (const chunk of req) text += chunk
      const [name, args] = steps[requests.length]
      requests.push(JSON.parse(text))
      return sendTool(res, model, requests.length, name, JSON.stringify(args))
    }
    if (req.url.endsWith('/models')) return res.end(JSON.stringify({ data: [{ id: model, name: 'Flash',
      context_window: 1048576, max_output_tokens: 393216, input_modalities: ['text', 'image'], output_modalities: ['text'],
      api_capabilities: { anthropic_messages: {} } }] }))
    const path = new URL(req.url, 'http://localhost').pathname
    robotRequests.push(path)
    if (path.endsWith('/body/execute')) {
      let text = ''
      for await (const chunk of req) text += chunk
      executions.push(JSON.parse(text).actions)
      stamp++
    }
    const total = executions.at(-1)?.length ?? 0
    const feedback = { stamp, grippers: arms.length ? { L_link6: hand, R_link6: hand } : { gripper: hand } }
    const reply = {
      '/ego/body': { robotId: 'robot', instance: 'sim', embodiment, guide: arms.length ? 'Dual arm' : 'Panda',
        sensors: [], joints: [], arms, controls },
      '/instance/sim/ego/summary': { t: stamp, cameraSnapshot: { t: stamp }, objects: [] },
      '/instance/sim/body/preview': { feasible: true, checked: Object.keys(controls), scope: 'kinematics' },
      '/instance/sim/body/feedback': feedback,
      '/instance/sim/body/execute': failure
        ? { id: 'job-1', state: 'failed', message: failure, started: 0, finished: stamp,
          postcondition: { bodyFeedback: feedback, completed: 0 } }
        : { id: 'job-1', state: 'running' },
      '/instance/sim/skill/wait': { id: 'job-1', state: 'succeeded', started: 0, finished: stamp,
        postcondition: { bodyFeedback: feedback, completed: total - 1, total, actionIndex: total, taskCompleted: true } },
    }[path]
    res.writeHead(reply ? 200 : 404, { 'content-type': 'application/json' })
    res.end(JSON.stringify(reply ?? { error: 'Unknown request' }))
  })
  server.listen(0, '127.0.0.1')
  t.after(async () => { server.closeAllConnections(); await new Promise(done => server.close(done)) })
  await once(server, 'listening')
  const endpoint = 'http://127.0.0.1:' + server.address().port
  const env = { ...process.env, DSH_HOME: join(root, 'home'), RSI_MODEL: model, DEEPSEEK_API_KEY: 'fixture', RSI_VERSION: version,
    RSI_MEMORY_FILE: join(root, 'memory.jsonl'), DEEPSEEK_BASE_URL: endpoint, RSI_MAX_MODEL_CALLS: String(limit ?? steps.length),
    NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  await installRSIProfile(env.DSH_HOME)
  const patch = join(root, 'test.json')
  await writeFile(patch, JSON.stringify([{ id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } }]))
  await launchProfile(['--profile', 'rsi', '--patch', patch, '--json', instruction], root, env)
  const memory = (await readFile(env.RSI_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  assert.deepEqual(memory.filter(r => r.type === 'feedback' && r.status === 'error').map(r => r.content), [])
  return { requests, robotRequests, memory, steps, executions }
}

for (const [suite, version, embodiment, failure, instruction] of [
  ['LIBERO', 'v10', 'libero-mounted-panda', 'Empty grip', 'Check the grip.'],
  ['RoboCasa', 'v11', 'robocasa-panda-omron', 'Panel not visible', 'Press the button.'],
]) test(`${suite} ${version} requires fresh evidence and exploration after a failed action`, async t => {
  const fixture = `${suite.toLowerCase()}-${version}-recovery.json`
  const { requests, memory } = await replayBenchmark(t, { fixture, version, embodiment, failure, instruction })
  const names = requests.map(r => r.tools.map(t => t.name).sort())
  assert.deepEqual(names.slice(3), [['Exit', 'Reflect'], ['Exit', 'Observe'], ['Exit', 'Explore'], names[0], ['Exit']])
  assert.equal(memory.at(-1).reason, 'model_call_limit')
})

for (const [suite, embodiment, limit, fixture, instruction] of [
  ['RoboCasa', 'robocasa-panda-omron', 100, 'robocasa-v11-completed.json', 'Turn on the coffee machine.'],
  ['RoboCasa', 'robocasa-panda-omron', 4, 'robocasa-v11-completed.json', 'Turn on the coffee machine.'],
  ['RoboCasa', 'robocasa-panda-omron', 100, 'robocasa-v11-motion.json', 'Press the selected control.'],
  ['RoboTwin', 'robotwin-aloha-agilex', 100, 'robotwin-v11-motion.json', 'Press the switch.'],
  ['RoboTwin', 'robotwin-aloha-agilex', 4, 'robotwin-v11-motion.json', 'Press the switch.'],
]) test(`${suite} v11 offers only a model-authored success Exit after ${fixture} with ${limit} calls`, async t => {
  const { requests, robotRequests, memory, steps, executions } = await replayBenchmark(t, {
    version: 'v11', embodiment, instruction, fixture, limit,
  })
  assert.equal(requests.length, 4)
  assert.deepEqual(executions, [steps[1][1].actions])
  assert.deepEqual(robotRequests.slice(robotRequests.indexOf('/instance/sim/body/execute')),
    ['/instance/sim/body/execute', '/instance/sim/skill/wait'])
  const result = memory.find(row => row.type === 'feedback' && row.step === 3)
  assert.equal(result.status, 'completed')
  const execute = JSON.parse(result.content[0].text)
  assert.equal(execute.state, 'succeeded')
  assert.equal(execute.postcondition.taskCompleted, true)
  assert.equal(execute.postcondition.completed, steps[1][1].actions.length - 1)
  assert.equal(execute.nextDecision, 'Exit')
  assert.equal(execute.exitReason, 'completed')
  assert.equal(execute.remainingModelCalls, limit - 3)
  const last = requests.at(-1)
  assert.ok(JSON.stringify(last.messages.at(-1)).includes('taskCompleted'))
  assert.deepEqual(last.tools.map(tool => tool.name), ['Exit'])
  assert.deepEqual(last.tools[0].input_schema.properties.reason.enum, ['completed'])
  assert.match(last.tools[0].input_schema.properties.summary.description, /第一人称.*成功完成/)
  assert.deepEqual(memory.at(-1), { type: 'exit', ...steps.at(-1)[1], modelCalls: 4 })
})
