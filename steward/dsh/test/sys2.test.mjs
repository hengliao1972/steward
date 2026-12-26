/** Console adapter requests and refusal of unsafe or incomplete tool decisions. */
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { apply } from '../sys2.js'

function fixture(t) {
  let adapter
  const requests = []
  const responses = []
  const ctx = {
    effect: install => install(),
    llm: { registerAdapter: (providers, value) => { assert.deepEqual(providers, ['sys-2']); adapter = value } },
    systemPrompt: { section() {} },
  }
  apply(ctx, { endpoint: 'https://example.invalid/3dvlm', timeoutMs: 10000 })
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    assert.equal(url, 'https://example.invalid/3dvlm/generate')
    assert.equal(init.headers.authorization, undefined)
    requests.push(JSON.parse(init.body))
    return responses.shift()
  })
  const run = async (reply, options = {}) => {
    responses.push(reply instanceof Response ? reply : Response.json({ complete: true, ...reply }))
    const stream = adapter.stream({ provider: 'sys-2', model: 'sys-2',
      messages: [{ role: 'user', content: [{ type: 'text', text: 'Report status' }] }],
      tools: [{ name: 'world_status', parameters: { type: 'object' } }], ...options })
    return Array.fromAsync(stream)
  }
  return { requests, run }
}

test('Sys-2 reports the rejected input size and server limits in the console error', async t => {
  const { run } = fixture(t)
  const error = 'sys2_live_request: 16978 text + 0 maximum visual prefix; limits text=16384, total=32768; no truncation'
  await assert.rejects(run(Response.json({ error, prompt: 'private input' }, { status: 400 })), err => {
    assert.equal(err.code, 'BAD_REQUEST')
    assert.equal(err.failure.status, 400)
    assert.equal(err.failure.message, err.message)
    assert.match(err.message, /HTTP 400.*上下文超限.*新建会话/)
    assert.ok(err.message.includes(error))
    assert.doesNotMatch(err.message, /private input/)
    return true
  })
})

test('Sys-2 keeps the HTTP failure class and shows a short single-line service message', async t => {
  const { run } = fixture(t)
  await assert.rejects(run(Response.json({ error: { message: 'Too many\nrequests' } }, { status: 429 })),
    { code: 'RATE_LIMIT', message: /HTTP 429.*Too many requests/ })
  await assert.rejects(run(new Response('Service unavailable', { status: 503 })),
    { code: 'SERVER', message: /HTTP 503.*Service unavailable/ })
  await assert.rejects(run(Response.json({ detail: 'Invalid image ' + 'x'.repeat(600) }, { status: 422 })),
    { code: 'BAD_REQUEST', message: /^.{1,80}HTTP 422.*Invalid image x{1,260}…$/ })
})

test('Sys-2 preserves the HTTP status when the error body cannot be displayed', async t => {
  const { run } = fixture(t)
  const status = 502
  for (const response of [
    new Response(null, { status }),
    new Response('<html>internal proxy details</html>', { status }),
    new Response('{"error":', { status, headers: { 'content-type': 'application/json' } }),
    Response.json({ error: 'Authorization: Bearer private' }, { status }),
    Response.json({ error: 'x'.repeat(20000) }, { status }),
    new Response(new ReadableStream({ start(controller) { controller.error(new Error('broken stream')) } }), { status }),
  ]) {
    await assert.rejects(run(response), { code: 'SERVER', message: 'Sys-2 请求失败（HTTP 502），请检查服务状态或稍后重试' })
  }
})

test('long tool descriptions and history reach Sys-2 in order with the user request intact', async t => {
  const { run, requests } = fixture(t)
  const system = 'x'.repeat(31991) + '🚗'.repeat(18000)
  const result = await run({ text: '{"answer":"Ready"}' }, { system })
  const [request] = requests
  assert.ok(request.messages.every(m => m.role === 'user' && m.text.length <= 32000 && m.text.isWellFormed()))
  const text = request.messages.map(m => m.text).join('')
  assert.ok(text.startsWith('system: ' + system))
  assert.match(text, /world_status.*\n\nuser: Report status$/)
  assert.equal(result.find(c => c.type === 'block-end').block.text, 'Ready')
  assert.equal(result.at(-1).reason.kind, 'stop')
})

test('malformed, truncated, multiple or unlisted decisions never produce tool calls', async t => {
  const { run } = fixture(t)
  const text = '{"tool":"Execute","arguments":{"planStep":1}}'
  const tools = [{ name: 'Execute' }, { name: 'Exit' }]
  for (const bad of [{ text: text.slice(0, -1) }, { text, complete: false }, { text, cancelled: true },
    { text, output_limit_reached: true }, { text: '[' + text + ',' + text + ']' },
    { text: '{"tool":"Execute","arguments":[]}' }, { text: '{"tool":"bash","arguments":{}}' },
    { text: '{"answer":"done"}' }, { text: '{"tool":"Execute","arguments":{},"answer":"done"}' }]) {
    await assert.rejects(run(bad, { tools }), { code: 'MALFORMED_RESPONSE' })
  }
})
