import assert from 'node:assert/strict'
import { test } from 'node:test'
import { Context } from '@deepseek-ai/cordis'
import { renderToolsSdk } from '@deepseek-ai/dsh-tools'
import { EgoRuntimeClient } from '@steward/dsh-ego-runtime-client'
import { apply } from '@steward/dsh-tool-ego'

const hit = { ok: true, found: true, target: 'red shoe', camera: 'head_camera', stamp: 10, status: 'confirmed',
  point_xy: [1, 0], bbox_xyxy: [1, 0, 2, 1], pixel_count: 4, mask: { size_hw: [2, 3], counts: [1, 2, 1, 2] },
  position_camera_m: [0, 0.1, 0.6], position_odom_m: null }
const miss = { ...hit, found: false, status: 'abstain', point_xy: null, bbox_xyxy: null, pixel_count: 0,
  mask: { size_hw: [2, 3], counts: [6] }, position_camera_m: null }

async function connect(t, control, locate = () => Response.json(hit), config = {}) {
  const ctx = new Context()
  t.after(() => ctx.fiber.dispose())
  const ego = new EgoRuntimeClient(ctx, EgoRuntimeClient.Config({ endpoint: 'http://ego.invalid', ...config }))
  const calls = [], tools = []
  t.mock.method(console, 'error', () => {})
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const path = new URL(url).pathname
    calls.push({ method: init.method, path, body: init.body && JSON.parse(init.body) })
    if (path === '/ego/control') return Response.json(control)
    assert.equal(path, '/ego/perception/locate')
    return locate(init)
  })
  assert.equal(ego.supportsPointSegmentation(), false)
  await apply({ ego, tools: { register(tool) { tools.push(tool) } } })
  const registered = tools.filter(tool => tool.name === 'ego_locate')
  assert.equal(registered.length, control.pointSegmentation === true ? 1 : 0)
  return { calls, ego, tool: registered[0] }
}

for (const pointSegmentation of [undefined, false, 'true', 1]) {
  test(`pointSegmentation=${JSON.stringify(pointSegmentation)} keeps localization disabled`, async t => {
    const { calls, ego } = await connect(t, { pointSegmentation })
    await assert.rejects(ego.locate(hit.target), /unavailable/)
    assert.deepEqual(calls, [{ method: 'GET', path: '/ego/control', body: undefined }])
  })
}

for (const assemblyProfile of ['off', 'toy']) {
  test(`${assemblyProfile} exposes localization to native and program calls using the same control response`, async t => {
    const { calls, ego, tool } = await connect(t, { pointSegmentation: true, assemblyProfile })
    assert.equal(await ego.assemblyProfile(), assemblyProfile)
    assert.deepEqual(tool.parameters.required, ['target'])
    assert.match(renderToolsSdk([{ ...tool, output: tool.output.schema }]), /ego_locate/)
    const timeout = t.mock.method(AbortSignal, 'timeout')
    const args = { target: hit.target, camera: hit.camera }
    const result = await tool.execute(args, { signal: new AbortController().signal })
    assert.deepEqual(result, hit)
    assert.deepEqual(tool.output.render(args, result), [{ type: 'text', text: JSON.stringify(hit) }])
    assert.deepEqual(timeout.mock.calls[0].arguments, [65_000])
    assert.deepEqual(calls, [{ method: 'GET', path: '/ego/control', body: undefined },
      { method: 'POST', path: '/ego/perception/locate', body: args }])
  })
}

test('localization preserves review uncertainty and leaves camera selection to the runtime', async t => {
  const responses = [{ ...hit, status: 'mixed' }, { ...hit, status: 'relative', position_camera_m: null }, miss]
  let index = 0
  const { calls, tool } = await connect(t, { pointSegmentation: true }, () => Response.json(responses[index++]))
  for (const expected of responses) {
    const args = { target: hit.target }
    assert.deepEqual(await tool.execute(args, {}), expected)
    assert.deepEqual(calls.at(-1).body, args)
  }
})

test('invalid target and empty camera fail before sending an image request', async t => {
  const { calls, tool } = await connect(t, { pointSegmentation: true })
  for (const target of ['', 'a'.repeat(96), 'red/shoe', 'shoe\n', '鞋', ' shoe']) {
    await assert.rejects(tool.execute({ target }, {}), /English target phrase/)
  }
  await assert.rejects(tool.execute({ target: hit.target, camera: ' ' }, {}), /camera id/)
  assert.equal(calls.length, 1)
})

test('untrusted coordinates, review status and corrupt masks never reach the model', async t => {
  let response
  const { tool } = await connect(t, { pointSegmentation: true }, () => Response.json(response))
  for (response of [{ ...hit, camera: 'wrong' }, { ...hit, target: 'blue cup' }, { ...hit, status: 'unknown' },
    { ...hit, found: false }, { ...hit, point_xy: [3, 1] }, { ...hit, position_camera_m: [1, 2] },
    { ...hit, mask: { size_hw: [2, 3], counts: [-1, 4, 3] } }, { ...hit, pixel_count: 1 },
    { ...hit, mask: { size_hw: [2, 3], counts: [1, 4] } }, { ...miss, position_camera_m: [1, 2, 3] }]) {
    await assert.rejects(tool.execute({ target: hit.target, camera: hit.camera }, {}), /localization/i)
  }
})

for (const assemblyProfile of ['off', 'toy']) {
  test(`${assemblyProfile} checks omitted mask runs against the runtime's public JSON limit`, async t => {
    const counts = { rawSamplesOmitted: true, shape: [65], elementCount: 65 }
    const mask = { size_hw: [8, 10], counts }
    const sample = { ...hit, pixel_count: 32, bbox_xyxy: [1, 0, 9, 7], mask }
    let response = sample
    const { tool } = await connect(t, { pointSegmentation: true, assemblyProfile }, () => Response.json(response))
    const locate = () => tool.execute({ target: hit.target }, {})
    if (assemblyProfile === 'toy') {
      assert.deepEqual(await locate(), sample)
      assert.match(tool.description, /rawSamplesOmitted/)
    } else {
      await assert.rejects(locate(), /mask omission/)
    }
    for (const invalid of [{ rawSamplesOmitted: 'true' }, { shape: [65, 1] }, { shape: [66] },
      { elementCount: 64, shape: [64] }, { elementCount: 65.5, shape: [65.5] }, { samples: [] }]) {
      response = { ...sample, mask: { ...mask, counts: { ...counts, ...invalid } } }
      await assert.rejects(locate(), /mask omission/)
    }
    response = { ...sample, pixel_count: 1 }
    await assert.rejects(locate(), /mask omission/)
    response = { ...sample, mask: { ...mask, counts: [1, 32, 46] } }
    await assert.rejects(locate(), /reported pixel count/)
    for (const runs of [2048, 2049]) {
      response = { ...sample, pixel_count: 1024, bbox_xyxy: [1, 0, 63, 47], mask: { size_hw: [48, 64],
        counts: { rawSamplesOmitted: true, elementCount: runs, shape: [runs] } } }
      if (assemblyProfile === 'off' && runs === 2048) await assert.rejects(locate(), /mask omission/)
      else assert.deepEqual(await locate(), response)
    }
  })
}

test('the model sees up to 512 runs while program results keep the original array', async t => {
  let response
  const { tool } = await connect(t, { pointSegmentation: true }, () => Response.json(response))
  for (const runs of [512, 513, 2048]) {
    const counts = Array(runs).fill(1)
    counts[0] += 2048 - runs
    response = { ...hit, pixel_count: Math.floor(runs / 2), bbox_xyxy: [0, 0, 63, 31], mask: { size_hw: [32, 64], counts } }
    const args = { target: hit.target }
    const result = await tool.execute(args, {})
    const rendered = JSON.parse(tool.output.render(args, result)[0].text)
    const visible = runs <= 512 ? counts : { rawSamplesOmitted: true, elementCount: runs, shape: [runs] }
    assert.deepEqual(rendered, { ...response, mask: { ...response.mask, counts: visible } })
    assert.deepEqual(result, response)
  }
})

test('runtime errors and caller cancellation remain separate from a reviewed miss', async t => {
  const { tool, calls } = await connect(t, { pointSegmentation: true }, init => {
    init.signal.throwIfAborted()
    return Response.json({ error: 'Camera offline' }, { status: 503 })
  }, { locateTimeoutMs: 800 })
  const timeout = t.mock.method(AbortSignal, 'timeout')
  await assert.rejects(tool.execute({ target: hit.target }, {}), { name: 'EgoError', status: 503, message: 'Camera offline' })
  assert.deepEqual(timeout.mock.calls[0].arguments, [800])
  await assert.rejects(tool.execute({ target: hit.target }, { signal: AbortSignal.abort() }), { name: 'AbortError' })
  assert.equal(calls.length, 3)
})
