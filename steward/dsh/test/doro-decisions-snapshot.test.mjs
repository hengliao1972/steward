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

async function installDoroProfile(home) {
  const profile = join(home, 'profiles/doro')
  await mkdir(join(profile, 'node_modules/@steward'), { recursive: true })
  const bundle = resolve(import.meta.dirname, '../packages/dsh-bundle-doro')
  await symlink(bundle, join(profile, 'node_modules/@steward/dsh-bundle-doro'), 'junction')
  await writeFile(join(profile, 'package.json'), JSON.stringify({ name: 'test-doro', private: true,
    dependencies: { '@steward/dsh-bundle-doro': 'link:' + bundle },
    dsh: { profile: { bundles: ['@deepseek-ai/dsh-base', '@deepseek-ai/dsh-headless', '@steward/dsh-bundle-doro'] } } }))
  await writeFile(join(profile, 'cordis.yml'), '[]\n')
}

test('Doro profile replays a task, enforces single decisions and ends at Exit or the configured call limit', { timeout: 180000 }, async t => {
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
  const env = { ...process.env, DSH_HOME: join(root, 'home'), DORO_MODEL: 'deepseek-flash',
    DSH_SNAPSHOT_FILE: join(import.meta.dirname, 'snapshots/doro-decisions/session.v4.jsonl') }
  delete env.OPENAI_API_KEY
  const launch = args => launchProfile(args, root, env)
  await installDoroProfile(env.DSH_HOME)
  const patch = join(root, 'test.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint: 'http://127.0.0.1:' + server.address().port, owner: 'operator' } },
    { id: 'llm-deepseek', disabled: true }, { id: 'llm-deepseek-account', disabled: true },
    { insert: [{ id: 'llm-replay', name: pathToFileURL(createRequire(import.meta.url).resolve('@deepseek-ai/dsh-llm-replay')).href,
      config: { providers: [{ id: 'deepseek-official', models: [{ id: 'deepseek-flash', contextWindow: 128000, reasoningEfforts: ['high'] }] }] } }] },
  ]))
  const prompt = 'Release the cup onto the tray. Verify placement and prepare the same release for another cup.'
  for (const [limit, reason] of [[11, 'completed'], [3, 'model_call_limit'], [1, 'model_call_limit']]) {
    holding = true
    if (limit === 11) env.STEWARD_DECISION_TRACE_DIR = join(root, 'traces')
    else delete env.STEWARD_DECISION_TRACE_DIR
    env.DORO_MAX_MODEL_CALLS = String(limit)
    env.DORO_MEMORY_FILE = join(root, 'memory-' + limit + '.jsonl')
    const stdout = await launch(['--profile', 'doro', '--patch', patch, '--json', prompt])
    const rows = (await readFile(env.DORO_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
    if (limit === 11) {
      const { run, read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
      assert.equal(run.profile, 'doro')
      const requests = await read('requests')
      assert.equal(requests.length, limit)
      assert.match(requests[0].messages.find(m => m.role === 'system').content[0].text, /You are Doro/)
      assert.ok(requests.every(r => r.tools.length === 6 && r.attempt === 1))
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
    assert.equal(rows.at(-1).reason, reason, stdout)
    assert.equal(rows.at(-1).modelCalls, limit)
    assert.equal(rows.filter(row => row.type === 'decision').length, limit)
    if (limit >= 3) assert.deepEqual(rows.filter(row => row.type === 'feedback' && row.step === 2).map(row => row.status), ['error', 'error'])
    if (limit >= 3) {
      const observed = rows.find(row => row.type === 'feedback' && row.step === 3)
      assert.deepEqual(JSON.parse(observed.content[0].text).cameraSnapshot, { t: 0, error: null })
    }
    if (reason === 'completed') {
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
      const recorded = (await readFile(env.DSH_SNAPSHOT_FILE, 'utf8')).trimEnd().split('\n').map(JSON.parse)
      for (const { data } of recorded.filter(e => e.type === 'tool/result' && e.data.step >= 7 && e.data.step <= 10)) {
        assert.deepEqual(result(data.step), JSON.parse(data.message.content[0].text))
      }
    }
  }
  // The two disabled runs must leave the first run as the only trace.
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
      res.end(JSON.stringify({ camera: 'head', t: 7, visible: [], jpeg }))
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

test('Sys-2 replays an observation and Exit through the normal Doro tool checks', async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-sys2-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const replies = JSON.parse(await readFile(join(import.meta.dirname, 'snapshots/doro-decisions/sys2.json'), 'utf8'))
  const calls = []
  const endpoint = await observationServer(t, (req, res, body) => {
    calls.push({ path: req.url, auth: req.headers.authorization, body })
    res.end(JSON.stringify({ complete: true, text: JSON.stringify(replies[calls.length - 1]) }))
  })
  const env = { ...process.env, DSH_HOME: join(root, 'home'), DORO_MEMORY_FILE: join(root, 'memory.jsonl'),
    STEWARD_DECISION_TRACE_DIR: join(root, 'traces'), DORO_MAX_MODEL_CALLS: '2', NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  for (const key of ['DORO_MODEL', 'DEEPSEEK_API_KEY', 'OPENAI_API_KEY', 'GOOGLE_API_KEY', 'GEMINI_API_KEY']) delete env[key]
  await installDoroProfile(env.DSH_HOME)
  const patch = join(root, 'sys2.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } },
    { id: 'agent-default-model', config: { provider: 'sys-2', model: 'sys-2' } },
    { insert: [{ id: 'steward-sys-2', name: new URL('../sys2.js', import.meta.url).href, config: { endpoint: endpoint + '/3dvlm/' } }] },
  ]))
  await launchProfile(['--profile', 'doro', '--patch', patch, '--json', 'Observe the robot state.'], root, env)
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
  const rows = (await readFile(env.DORO_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  assert.deepEqual(rows.filter(row => row.type === 'decision').map(row => row.content[0].name), ['Observe', 'Exit'])
  assert.equal(rows.at(-1).reason, 'completed')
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
    DORO_MODEL: model, DORO_GEMINI_BASE_URL: endpoint + '/v1beta',
    DORO_MEMORY_FILE: join(root, 'memory.jsonl'), NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  delete env.OPENAI_API_KEY
  delete env.GOOGLE_API_KEY
  delete env.DORO_MAX_MODEL_CALLS
  await installDoroProfile(env.DSH_HOME)
  const patch = join(root, 'ego.json')
  await writeFile(patch, JSON.stringify([{ id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } }]))
  await launchProfile(['--profile', 'doro', '--patch', patch, '--json', 'Observe the robot state.'], root, env)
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
  const rows = (await readFile(env.DORO_MEMORY_FILE, 'utf8')).trim().split('\n').map(JSON.parse)
  assert.equal(rows[0].maxModelCalls, 100)
  assert.equal(rows.at(-1).modelCalls, 2)
  assert.ok(rows.find(row => row.type === 'feedback' && row.step === 1).content.some(block => block.type === 'image' && block.attachment))
  assert.equal(rows.at(-1).reason, 'completed')
})

for (const [title, failed, cap] of [
  ['DeepSeek retries malformed tool JSON before admitting a body action', 0],
  ['toy retries charge transient failures to the same call budget without repeating motion', 7],
  ['the last failed request closes the call ledger and preserves the provider failure', 7, 3],
]) test(title, { timeout: 90000 }, async t => {
  const root = await mkdtemp(join(tmpdir(), 'doro-flash-retry-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const model = 'deepseek-flash'
  let requests = 0, motions = 0
  const body = { robotId: 'test', instance: 'test-A', embodiment: 'steward-bot', guide: 'Slide', sensors: [],
    joints: [], arms: [], controls: { extend: { metres: { type: 'number' } } } }
  const server = createServer(async (req, res) => {
    if (req.url === '/ego/body') return res.end(JSON.stringify(body))
    if (req.url.endsWith('/models')) return res.end(JSON.stringify({ data: [{ id: model, name: 'Flash',
      context_window: 1048576, max_output_tokens: 393216, input_modalities: ['text'], output_modalities: ['text'],
      api_capabilities: { anthropic_messages: {} } }] }))
    if (req.url.endsWith('/messages')) {
      for await (const _ of req) { /* Drain the request before sending the provider stream. */ }
      requests++
      if (requests <= failed) {
        res.writeHead(503, { 'content-type': 'application/json', 'retry-after': '1' })
        return res.end(JSON.stringify({ error: { type: 'api_error', message: 'Temporarily unavailable' } }))
      }
      const name = requests === failed + 1 ? 'Execute' : 'Exit'
      const args = requests === failed + 1 ? '{"actions":[' : '{"reason":"gave_up","summary":"No body motion required."}'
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
    if (req.url.endsWith('/body/execute')) motions++
    res.writeHead(404)
    res.end()
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  t.after(async () => { server.closeAllConnections(); await new Promise(ok => server.close(ok)) })
  const endpoint = 'http://127.0.0.1:' + server.address().port
  const env = { ...process.env, DSH_HOME: join(root,'home'), DORO_MODEL: model, DEEPSEEK_API_KEY: 'fixture', DEEPSEEK_BASE_URL: endpoint,
    DORO_MEMORY_FILE: join(root,'memory.jsonl'), NO_PROXY: '127.0.0.1', no_proxy: '127.0.0.1' }
  delete env.STEWARD_ASSEMBLY_PROFILE
  delete env.DORO_MAX_MODEL_CALLS
  if (failed) env.STEWARD_ASSEMBLY_PROFILE = 'toy'
  if (cap) {
    env.DORO_MAX_MODEL_CALLS = String(cap)
    env.STEWARD_DECISION_TRACE_DIR = join(root, 'traces')
  }
  await installDoroProfile(env.DSH_HOME)
  const patch = join(root,'test.json')
  await writeFile(patch, JSON.stringify([
    { id: 'steward-ego-runtime', config: { endpoint, owner: 'operator' } },
  ]))
  const task = launchProfile(['--profile','doro','--patch',patch,'--json','End this turn.'],root,env)
  if (cap) await assert.rejects(task, /"kind":"error".*"code":"SERVER".*"status":503/)
  else await task
  const rows = (await readFile(env.DORO_MEMORY_FILE,'utf8')).trim().split('\n').map(JSON.parse)
  assert.equal(rows[0].maxModelCalls, cap ?? (failed ? 300 : 100))
  assert.equal(requests, cap ?? (failed + 2))
  assert.equal(rows.filter(r => r.type === 'model_call').length, requests)
  if (cap) {
    const { read } = await readTrace(env.STEWARD_DECISION_TRACE_DIR)
    const responses = await read('responses')
    assert.deepEqual(responses.map(r => r.failureCode), ['SERVER', 'SERVER', 'SERVER'])
    assert.deepEqual(responses.map(r => r.attempt), [1, 2, 3])
  }
  assert.equal(motions, 0)
  assert.equal(rows.at(-1).modelCalls, requests)
  assert.equal(rows.at(-1).reason, cap ? 'model_call_limit' : 'gave_up')
  assert.equal(rows.filter(r => r.type === 'exit').length, 1)
})
