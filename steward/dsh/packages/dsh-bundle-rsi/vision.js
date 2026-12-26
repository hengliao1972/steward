/** Private, per-episode image references. No prompt text, credentials or model-visible fields. */
import { appendFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

/**
 * Observe the final Messages image blocks without contributing a request extension.
 * @param ctx - scoped RSI context.
 * @param directory - temporary directory of a single benchmark run.
 * @returns a map keyed by the running session, released with each agent.
 */
export function captureRequests(ctx, directory) {
  const sessions = new Map()
  const write = entry => appendFileSync(join(directory, 'inputs.jsonl'), JSON.stringify(entry) + '\n', { mode: 0o600 })
  let variants = 0
  ctx.on('llm/stream', async function* (options, next) {
    const task = !options.purpose && sessions.get(options.sessionId)
    if (task) {
      const { model, provider, signal } = options
      const images = []
      const info = await ctx.llm.resolveModelInfo(provider, model, signal)
      if (info.inputModalities?.includes('image')) {
        for (const message of options.messages) {
          if (message.role !== 'tool') continue
          let index = 0
          for (const block of message.content) {
            if (block.type !== 'image') continue
            // An offloaded image still occupies its original slot in the observation.
            const slot = index++
            if (block.offloaded) continue
            const ref = block.attachment
            const key = JSON.stringify([provider, model, ref.attachmentId])
            if (!task.versions.has(key)) {
              const target = ctx.llm.imageRequestTarget(provider, model, ref)
              // A request within the encoder limits reuses the original camera JPEG.
              if (target.width >= ref.width && target.height >= ref.height && target.maxBytes >= ref.bytes) {
                task.versions.set(key, { original: true })
              } else {
                const image = await ctx.attachments.readImageRequest(ref, target, signal)
                const variant = 'input-' + ++variants
                writeFileSync(join(directory, variant), image.data, { flag: 'wx', mode: 0o600 })
                task.versions.set(key, { variant, mediaType: image.mediaType })
              }
            }
            images.push({ call: message.toolCallId, ...(slot && { slot }), ...task.versions.get(key) })
          }
        }
      }
      write({ type: 'stream', request: task.calls, provider, model, images })
    }
    yield* next()
  })
  ctx.get('deepseekLlmApiExtensions')?.register('steward_trajectory', {
    prepare({ sessionId, purpose, body }) {
      const task = !purpose && sessions.get(sessionId)
      if (!task) return
      const images = []
      for (const message of body.messages) {
        if (message.role !== 'user') continue
        for (const result of message.content) {
          if (result.type !== 'tool_result' || !Array.isArray(result.content)) continue
          for (const block of result.content) {
            if (block.type !== 'image') continue
            images.push({ call: result.tool_use_id, transport: block.source.type })
          }
        }
      }
      write({ type: 'serialized', request: task.calls, images })
    },
  })
  return (agent, task) => {
    task.versions = new Map()
    task.capture = (call, token, slot) => write({ type: 'camera', call, token, ...(slot && { slot }) })
    agent.ctx.effect(() => {
      sessions.set(agent.session.id, task)
      return () => { sessions.delete(agent.session.id) }
    })
  }
}
