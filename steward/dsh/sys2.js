/** Sys-2 adapter for Steward console turns. Tool execution stays in the profile's tool pipeline. */
import { randomUUID } from 'node:crypto'
import z from '@deepseek-ai/schemastery'
import { attributionHeaders, LlmAdapter, LlmError, offloadedImageText, projectOffloadedImages,
  projectToolUpdates, ToolCallId } from '@deepseek-ai/dsh-llm'

/** Console-only provider registration. */
export const name = 'steward-sys-2'
/** Images are read from the same attachment store as the rest of the conversation. */
export const inject = ['llm', 'attachments', 'systemPrompt']
/** Service root and per-request deadline. */
export const Config = z.object({
  endpoint: z.string().required(),
  timeoutMs: z.number().min(1).max(2147483647).step(1).default(120000),
})

const model = { provider: 'sys-2', id: 'sys-2', name: 'Sys-2', inputModalities: ['text', 'image'] }
const format = 'Return exactly one JSON object without Markdown. To call one listed tool, use {"tool":"NAME","arguments":{}} with the actual arguments. '
  + 'If Exit is listed, finish by calling Exit. Otherwise use {"answer":"your reply"} for a final reply.'

// The service limits each message to 32,000 characters. A single Ego tool catalog can exceed that.
function encodeRequest(question, images, maxTokens) {
  const controls = { thinking: false, max_new_tokens: maxTokens }
  if (question.length <= 32000) {
    const layout = images.length === 0 ? 'text_only' : images.length === 1 ? 'single_image' : 'temporal_frames'
    return JSON.stringify({ question, images, layout, ...controls })
  }
  const messages = []
  let text = ''
  for (const char of question) {
    if (text.length + char.length > 32000) {
      messages.push({ role: 'user', text, images: [] })
      text = ''
    }
    text += char
  }
  messages.push({ role: 'user', text, images })
  return JSON.stringify({ messages, ...controls })
}

async function requestBody(options, attachments, target) {
  if (options.stop?.length || options.temperature != null || (options.reasoningEffort && options.reasoningEffort !== 'off')) {
    throw new LlmError('Sys-2 不支持当前生成参数，请检查模型设置', 'UNSUPPORTED_OPTION')
  }
  const { messages, tools } = projectToolUpdates(options.messages, options.tools, undefined, options.toolHistory)
  const images = []
  const lines = options.system ? ['system: ' + options.system] : []
  if (tools?.length) lines.push('Tools: ' + JSON.stringify(tools))
  for (const message of projectOffloadedImages(messages, offloadedImageText)) {
    const parts = []
    for (const block of message.content) {
      switch (block.type) {
        case 'text': parts.push(block.text); break
        case 'tool-call': parts.push(`{"tool":${JSON.stringify(block.name)},"arguments":${block.arguments}}`); break
        case 'image': {
          const actual = await attachments.readImageRequest(block.attachment, target(block.attachment), options.signal)
          images.push('data:' + actual.mediaType + ';base64,' + Buffer.from(actual.data).toString('base64'))
          parts.push('[image ' + images.length + ']')
          break
        }
        // Private reasoning and provider-specific extensions are not conversation text.
        default: break
      }
    }
    if (parts.length) lines.push(message.role + (message.isError ? ' error' : '') + ': ' + parts.join('\n'))
  }
  const body = encodeRequest(lines.join('\n\n'), images, options.maxTokens)
  if (images.length > 96 || Buffer.byteLength(body) > 32 * 1024 * 1024) {
    throw new LlmError('Sys-2 请求过长，请新建会话或换用支持更长上下文的模型', 'CONTEXT_OVERFLOW')
  }
  return { body, tools }
}

function decode(result, tools) {
  if (result?.complete !== true || result.cancelled || result.output_limit_reached || typeof result.text !== 'string' || !result.text.trim()) {
    throw new LlmError('Sys-2 未返回完整结果，请缩短任务后重试', 'MALFORMED_RESPONSE')
  }
  if (!tools?.length) return { type: 'text', text: result.text }
  let value
  try {
    value = JSON.parse(result.text)
  } catch (cause) {
    throw new LlmError('Sys-2 的回复不是有效 JSON，本次未调用工具，请重试', 'MALFORMED_RESPONSE', { cause })
  }
  if (!tools.some(tool => tool.name === 'Exit') && typeof value?.answer === 'string' && value.answer.trim() && Object.keys(value).length === 1) {
    return { type: 'text', text: value.answer }
  }
  if (!tools.some(tool => tool.name === value?.tool) || !value.arguments || typeof value.arguments !== 'object'
      || Array.isArray(value.arguments) || Object.keys(value).length !== 2) {
    throw new LlmError('Sys-2 必须选择一个可用工具并提供参数，本次未调用工具，请重试', 'MALFORMED_RESPONSE')
  }
  return { type: 'tool-call', name: value.tool, id: ToolCallId(randomUUID()), arguments: JSON.stringify(value.arguments) }
}

/** Keep the HTTP status even when the service sends an unreadable or oversized diagnostic. */
async function errorDetail(response, signal) {
  if (!response.body) return ''
  const chunks = []
  let size = 0
  let detail
  try {
    for await (const chunk of response.body) {
      size += chunk.byteLength
      if (size > 8192) return ''
      chunks.push(chunk)
    }
    const text = Buffer.concat(chunks).toString('utf8').trim()
    const type = response.headers.get('content-type')?.split(';')[0].trim().toLowerCase()
    if (type?.endsWith('json') || text.startsWith('{') || text.startsWith('[')) {
      const data = JSON.parse(text)
      detail = [data?.error?.message, data?.error, data?.detail, data?.message]
        .find(value => typeof value === 'string' && value.trim())
    } else if (!type || type === 'text/plain') {
      detail = text
    }
  } catch (error) {
    if (signal.aborted) throw error
    return ''
  }
  // Console errors also reach the session log and the robot's alert feed.
  const line = detail?.replace(/\s+/g, ' ').trim()
  if (!line || /^(?:<|Traceback\b)|[\p{Cc}\p{Cf}]|authorization:|bearer\s|(?:api[_-]?key|password|token)\s*[:=]|data:image\//iu.test(line)) return ''
  return line.length > 240 ? line.slice(0, 240).toWellFormed() + '…' : line
}

class Sys2Adapter extends LlmAdapter {
  constructor(config, attachments) {
    super()
    const url = new URL(config.endpoint)
    if (!['https:', 'http:'].includes(url.protocol) || url.search || url.hash || url.username || url.password) {
      throw new Error('请将 STEWARD_SYS2_BASE_URL 设置为不含凭据、查询参数或片段的 HTTP(S) 服务地址')
    }
    this.url = url.href.replace(/\/+$/, '') + '/generate'
    this.timeoutMs = config.timeoutMs
    this.attachments = attachments
  }

  async listModels() { return [model] }

  async resolveModel(provider, id) {
    if (id !== model.id) throw new LlmError('请选择 Sys-2 模型', 'UNKNOWN_MODEL')
    return model
  }

  async *stream(options) {
    const { body, tools } = await requestBody(options, this.attachments, ref => this.imageRequestTarget(options.provider, options.model, ref))
    const timeout = AbortSignal.timeout(this.timeoutMs)
    const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout
    let result
    try {
      const response = await fetch(this.url, { method: 'POST', redirect: 'error', signal, body,
        headers: { ...attributionHeaders(), 'content-type': 'application/json' } })
      if (!response.ok) {
        const status = response.status
        const detail = await errorDetail(response, signal)
        const hint = detail.startsWith('sys2_live_request:') && detail.includes('limits text=')
          ? '上下文超限，请新建会话或切换模型。' : ''
        throw new LlmError('Sys-2 请求失败（HTTP ' + status + '），' + (detail ? hint + detail : '请检查服务状态或稍后重试'),
          status === 429 ? 'RATE_LIMIT' : status >= 500 ? 'SERVER' : 'BAD_REQUEST', { status })
      }
      result = await response.json()
    } catch (cause) {
      if (cause instanceof LlmError) throw cause
      if (options.signal?.aborted) throw new LlmError('已停止 Sys-2 请求', 'ABORTED', { cause })
      if (timeout.aborted) throw new LlmError('Sys-2 请求超时，请稍后重试', 'TIMEOUT', { cause })
      if (cause instanceof SyntaxError) throw new LlmError('Sys-2 返回了无效响应，请检查服务地址', 'MALFORMED_RESPONSE', { cause })
      throw new LlmError('无法连接 Sys-2，请检查网络和服务地址', 'TRANSPORT', { cause })
    }
    const block = decode(result, tools)
    yield { type: 'block-start', index: 0, blockType: block.type }
    if (block.type === 'text') yield { type: 'text-delta', index: 0, text: block.text }
    else yield { type: 'tool-call-delta', index: 0, id: block.id, name: block.name, argumentsDelta: block.arguments }
    yield { type: 'block-end', index: 0, block }
    yield { type: 'finish', reason: { kind: block.type === 'text' ? 'stop' : 'tool-calls' } }
  }
}

/**
 * Publish the response format in the logged system prompt for the selected console turn.
 * @param ctx - profile context.
 * @param config - Sys-2 transport settings.
 */
export function apply(ctx, config) {
  ctx.effect(() => ctx.llm.registerAdapter([model.provider], new Sys2Adapter(config, ctx.attachments)))
  ctx.effect(() => ctx.systemPrompt.section({ name: 'sys-2-format', order: 1000, interpolate: false, text: format }))
}
