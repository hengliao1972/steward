/** Opt-in Steward decision traces at the DSH stream, before downstream proxies. */
import { createHash, randomUUID } from 'node:crypto'
import { appendFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'node:fs'
import { isAbsolute, join } from 'node:path'
import type { Context } from '@deepseek-ai/cordis'
import type {} from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-attachment'
import type {} from '@deepseek-ai/dsh-tools'
import { BlockAssembler, offloadedImageText, projectImagesForTextModel, projectOffloadedImages, projectToolUpdates,
  type ContentBlock, type GenerateOptions, type ToolSchema } from '@deepseek-ai/dsh-llm'

export const name = 'steward-decision-recorder'
export const inject = ['llm', 'attachments']

interface Config {
  directory: string
  profile: string
}

function redact(key: string, value: unknown) {
  if (/^(authorization|cookie|password|api[_-]?key|access[_-]?token|secret|reasoning_content|replayState)$/i.test(key)) return '[redacted]'
  if (typeof value !== 'string') return value
  return value
    .replace(/(\b(?:[\w-]+_)?(?:api[_-]?key|password|access[_-]?token|secret|reasoning_content)["']?\s*[:=]\s*["']?)[^\s"',}]+/gi, '$1[redacted]')
    .replace(/\bBearer\s+[^\s"']+|\bsk-[\w-]{8,}/gi, '[redacted]')
}

function visible(block: ContentBlock) {
  switch (block.type) {
    case 'text': return { type: block.type, text: block.text }
    case 'tool-call': return { type: block.type, id: block.id, name: block.name, arguments: block.arguments }
    case 'file':
    case 'image': return { type: block.type, attachmentId: block.attachment.attachmentId }
    case 'tool-addition':
    case 'tool-removal': return { type: block.type, toolName: block.toolName }
    default: return undefined
  }
}

function schema({ name, description, parameters, deferLoading }: ToolSchema) {
  return { name, description, parameters, deferLoading }
}

interface ToolPosition {
  turn: number
  step: number
  attempt?: number
}

class Trace {
  readonly pending = new Map<string, ToolPosition>()
  private readonly directory: string
  private readonly images = new Set<string>()
  private failed = false
  position = { turn: 0, step: 0, attempt: 0 }

  constructor(config: Config, sessionId: string) {
    mkdirSync(config.directory, { recursive: true, mode: 0o700 })
    this.directory = mkdtempSync(join(config.directory, 'decision-'))
    const env = process.env
    this.write('run', { formatVersion: 1, runId: randomUUID(), sessionId, profile: config.profile,
      capturedAt: 'dsh/llm/stream', startedAt: new Date().toISOString(),
      codeVersion: env.STEWARD_CODE_VERSION || null, policyVersion: env.STEWARD_POLICY_VERSION || null,
      experienceVersion: env.STEWARD_EXPERIENCE_VERSION || null, perceptionMode: env.STEWARD_PERCEPTION_MODE || null })
  }

  write(file: string, data: object) {
    if (this.failed) return
    try {
      appendFileSync(join(this.directory, file + '.jsonl'), JSON.stringify(data, redact) + '\n', { mode: 0o600 })
    } catch (error) {
      this.failed = true
      console.warn('Steward decision trace incomplete. Check trace storage.')
    }
  }

  async request(ctx: Context, options: GenerateOptions, position: Trace['position']) {
    if (this.failed) return
    const { provider, model, system, reasoningEffort, temperature, maxTokens, stop } = options
    const { inputModalities, toolUpdate } = await ctx.llm.resolveModelInfo(provider, model, options.signal)
    const inputs = inputModalities && !inputModalities.includes('image')
      ? projectImagesForTextModel(options.messages) : options.messages
    const projected = projectToolUpdates(inputs, options.tools, toolUpdate, options.toolHistory)
    const messages = []
    for (const msg of projectOffloadedImages(projected.messages, offloadedImageText)) {
      const content = []
      for (const block of msg.content) {
        const item = block.type === 'file'
          ? { type: 'text', text: ctx.llm.fileRequestText(block.attachment) } : visible(block)
        if (block.type !== 'image') {
          if (item) content.push(item)
          continue
        }
        const target = ctx.llm.imageRequestTarget(provider, model, block.attachment)
        const { data, mediaType } = await ctx.attachments.readImageRequest(block.attachment, target, options.signal)
        const sha256 = createHash('sha256').update(data).digest('hex')
        if (!this.images.has(sha256)) {
          mkdirSync(join(this.directory, 'images'), { recursive: true, mode: 0o700 })
          writeFileSync(join(this.directory, 'images', sha256), data, { mode: 0o600, flag: 'wx' })
          this.images.add(sha256)
        }
        content.push({ ...item, sha256, mediaType })
      }
      messages.push({ role: msg.role, content, ...(msg.role === 'tool' && { toolCallId: msg.toolCallId, isError: msg.isError }) })
    }
    this.write('requests', { ...position, provider, model, system, reasoningEffort, temperature, maxTokens, stop,
      tools: projected.tools?.map(schema) ?? [], messages })
  }
}

/**
 * Record foreground decisions and tool feedback without changing stream delivery.
 * @param ctx - Profile services and events.
 * @param config - Private output directory and profile label.
 */
export function apply(ctx: Context, config: Config) {
  if (!isAbsolute(config.directory)) throw new Error('STEWARD_DECISION_TRACE_DIR must be an absolute path')
  const traces = new Map<string, Trace>()
  ctx.on('session/disposed', session => { traces.delete(session.id) })
  ctx.on('session/event', (session, event) => {
    const id = session.id
    let trace = traces.get(id)
    if (event.type === 'step/start' || event.type === 'turn/end') {
      if (!trace) {
        try {
          trace = new Trace(config, id)
          traces.set(id, trace)
        } catch (error) {
          console.warn('Cannot create Steward decision trace. Check STEWARD_DECISION_TRACE_DIR permissions.')
          return
        }
      }
      if (event.type === 'step/start') {
        const { turn, step } = event.data
        trace.position = { turn, step, attempt: 0 }
        return
      }
    }
    if (!trace) return
    const base = { type: event.type, seq: event.seq, time: event.time }
    switch (event.type) {
      case 'tool/call':
      case 'tool/result': {
        const { turn, step } = event.data
        const callId = event.type === 'tool/call' ? event.data.callId : event.data.message.toolCallId
        const origin = trace.pending.get(callId) ?? trace.position
        const attempt = origin.turn === turn && origin.step === step ? origin.attempt : undefined
        const position = { turn, step, attempt }
        if (event.type === 'tool/call') {
          trace.pending.set(callId, position)
          trace.write('tools', { ...base, ...position, callId, name: event.data.name, arguments: event.data.arguments })
        } else {
          trace.pending.delete(callId)
          const { content, isError } = event.data.message
          trace.write('tools', { ...base, ...position, callId, isError: !!isError, content: content.map(visible).filter(Boolean) })
        }
        break
      }
      case 'tool/ptc-dispatch-start':
      case 'tool/ptc-dispatch': {
        const { rootCallId, parentCallId, subCallId, name, arguments: args } = event.data
        trace.write('tools', { ...base, ...trace.pending.get(rootCallId), rootCallId, parentCallId, callId: subCallId, name, arguments: args,
          ...(event.type === 'tool/ptc-dispatch' && { isError: !!event.data.isError, content: event.data.content.map(visible).filter(Boolean) }) })
        break
      }
      case 'turn/end': {
        const { turn, reason } = event.data
        const last = trace.position.turn === turn ? trace.position : undefined
        trace.write('turns', { ...base, ...last, turn, reason: reason.kind })
        trace.pending.clear()
        break
      }
      default: break // Other session events can contain private state.
    }
  })
  ctx.on('llm/stream', async function* (options, next) {
    const trace = options.sessionId && !options.purpose && traces.get(options.sessionId)
    if (!trace) {
      yield* next()
      return
    }
    trace.position.attempt++
    const position = { ...trace.position, requestedAt: new Date().toISOString() }
    try {
      await trace.request(ctx, options, position)
    } catch (error) {
      trace.write('requests', { ...position, provider: options.provider, model: options.model, incomplete: true })
      console.warn('Steward could not capture this request. Exclude the incomplete attempt.')
    }
    const assembler = new BlockAssembler()
    const start = performance.now()
    let invalid = false
    let finished = false
    let status = 'interrupted'
    try {
      for await (const chunk of next()) {
        if (!invalid) {
          try {
            assembler.push(chunk)
            if (chunk.type === 'finish') finished = true
          } catch (error) {
            invalid = true
          }
        }
        yield chunk
      }
    } catch (error) {
      status = 'error'
      throw error
    } finally {
      const record = { ...position, elapsedMs: performance.now() - start }
      if (!invalid) {
        try {
          const reason = assembler.finish
          const usage = assembler.usage
          const finish = finished ? reason.kind : options.signal?.aborted ? 'aborted' : status
          const blocks = finished && finish !== 'aborted' && finish !== 'error' ? assembler.blocks() : assembler.interruptedBlocks()
          trace.write('responses', { ...record, finish, content: blocks.map(visible).filter(Boolean),
            failureCode: 'failure' in reason ? reason.failure.code : undefined,
            usage: usage && { inputTokens: usage.inputTokens, outputTokens: usage.outputTokens, totalTokens: usage.totalTokens,
              cacheReadTokens: usage.cacheReadTokens, cacheWriteTokens: usage.cacheWriteTokens, reasoningTokens: usage.reasoningTokens } })
        } catch (error) {
          invalid = true
        }
      }
      if (invalid) trace.write('responses', { ...record, finish: 'invalid', content: [] })
    }
  })
}
