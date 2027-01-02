/**
 * Service Provider of `ctx.ego` that calls the robot-local Ego API of a Steward Ego Runtime.
 * @module @steward/dsh-ego-runtime-client
 */

import type { Context } from '@deepseek-ai/cordis'
import z from '@deepseek-ai/schemastery'
import { EgoError, EgoService } from '@steward/dsh-ego'
import type { AtomicMotion, Annotation, Forgetting, Candidate, CandidateQuery, EgoQuery, FailureReport, Reflection, EgoSkill, FaceMatchResult, InspectResult, JsonObject, PredictionReceipt, ProblemReport, SkillJob, RecordingId } from '@steward/dsh-ego'
import { saveCameraCapture } from './camera-capture.ts'
import { parseLocation } from './location.ts'
import { parseCameraCalibration, parseGripperPose } from './sensor-packet.ts'
import { baseUrl, HttpJsonError, requestJson } from '@steward/http-json'

/** Validated plugin configuration. */
export interface Config {
  /** Base URL of the robot's Ego API. */
  endpoint: string
  /** Deadline for ordinary requests in milliseconds. */
  timeoutMs: number
  /** Deadline for a complete visual localization and mask review in milliseconds. */
  locateTimeoutMs: number
  /** Directory for saved camera evidence relative to the robot workspace. */
  cameraCaptureDir: string
  /** Maximum decoded JPEG bytes in one camera snapshot. */
  cameraMaxBytes: number
  /** Control owner sent with skill, exploration and atomic motion requests. */
  owner?: string
}

/** `ctx.ego` provider backed by HTTP calls to the Ego API. */
export class EgoRuntimeClient extends EgoService {
  static Config = z.object({
    endpoint: z.string().default('http://127.0.0.1:7420'),
    timeoutMs: z.number().min(100).default(15_000),
    locateTimeoutMs: z.number().min(100).max(65_000).default(65_000),
    cameraCaptureDir: z.string().default('var/camera-captures'),
    cameraMaxBytes: z.number().min(1).default(16 * 1024 * 1024),
    owner: z.string(),
  })

  private base: string
  private pointSegmentation = false
  private pythonAvailable = false
  private runtimePlugins = false
  private universal?: { explicitWaypoints: boolean, contactSkills?: boolean }
  private nativePandaOmron = false
  private profileRequest?: Promise<'off' | 'toy'>
  private profile: 'off' | 'toy' = process.env.STEWARD_ASSEMBLY_PROFILE === 'toy' ? 'toy' : 'off'

  constructor(ctx: Context, readonly config: Config) {
    super(ctx)
    this.base = baseUrl(config.endpoint)
  }

  /** Resolve and cache the profile from the runtime's unrecorded control response. */
  override assemblyProfile(): Promise<'off' | 'toy'> {
    return this.profileRequest ??= this.readAssemblyProfile()
  }

  private async readAssemblyProfile(): Promise<'off' | 'toy'> {
    const response = await this.call<JsonObject>('GET', '/ego/control')
    this.pythonAvailable = response.perceptionPython === true
    this.runtimePlugins = response.runtimePlugins === true
    const profile = response.assemblyProfile === undefined ? 'off' : response.assemblyProfile
    if (profile !== 'off' && profile !== 'toy') throw new EgoError('Unsupported Ego assembly profile')
    const engine = process.env.STEWARD_EGO_ENGINE?.trim().toLowerCase()
    if (response.nativePandaOmron === true) {
      if (profile !== 'off' || response.engine !== undefined || this.pythonAvailable || this.runtimePlugins ||
          response.explicitWaypoints === true || (engine && engine !== 'universal' && engine !== 'stock')) {
        throw new EgoError('Conflicting native PandaOmron capabilities')
      }
      this.nativePandaOmron = true
    } else if (engine && (engine === 'universal') !== (response.engine === 'universal')) {
      throw new EgoError('Universal engine mismatch. Check STEWARD_EGO_ENGINE and the Ego endpoint.')
    }
    if (response.engine === 'universal') {
      if (profile !== 'off' || !this.pythonAvailable || !this.runtimePlugins || typeof response.explicitWaypoints !== 'boolean') {
        throw new EgoError('Universal requires assemblyProfile=off, perceptionPython, runtimePlugins and a boolean explicitWaypoints')
      }
      this.universal = { explicitWaypoints: response.explicitWaypoints,
        ...(response.contactSkills === true && { contactSkills: true }) }
    }
    const environment = process.env.STEWARD_ASSEMBLY_PROFILE || 'off'
    if (environment !== profile) {
      console.error('STEWARD_HARNESS_PROFILE ' + JSON.stringify({ environment, runtime: profile, selected: profile }))
    }
    this.profile = profile
    this.pointSegmentation = response.pointSegmentation === true
    return profile
  }

  override universalCapabilities() {
    return this.universal
  }

  override atomicMotion(action: AtomicMotion, request: JsonObject, signal?: AbortSignal): Promise<SkillJob> {
    if (!this.universal?.explicitWaypoints) throw new EgoError('This robot does not support atomic motions')
    // The atomic endpoint waits up to 240 seconds before returning a still-running job.
    return this.call('POST', '/ego/' + action, { ...request, owner: this.config.owner }, signal, 240_000 + this.config.timeoutMs)
  }

  private async call<T>(method: 'GET' | 'POST', path: string, body?: unknown, signal?: AbortSignal,
    timeoutMs = this.config.timeoutMs): Promise<T> {
    try {
      return await requestJson<T>(this.base, method, path, body, { signal, timeoutMs })
    } catch (error) {
      if (error instanceof HttpJsonError) throw new EgoError(error.message, error.status)
      throw error
    }
  }

  summary(signal?: AbortSignal): Promise<JsonObject> {
    return this.call('GET', '/ego/summary', undefined, signal)
  }

  override supportsPointSegmentation(): boolean {
    return this.pointSegmentation
  }

  async locate(target: string, camera?: string, signal?: AbortSignal): Promise<JsonObject> {
    if (!this.pointSegmentation) throw new EgoError('Point segmentation is unavailable on this runtime')
    const result = await this.call<unknown>('POST', '/ego/perception/locate', { target, camera },
      signal, this.config.locateTimeoutMs)
    return parseLocation(result, target, camera, this.profile)
  }

  override async bindBody(signal?: AbortSignal): Promise<JsonObject> {
    const body = await this.call<JsonObject>('GET', '/ego/body', undefined, signal)
    if (typeof body.instance !== 'string' || !/^[A-Za-z0-9_-]+$/.test(body.instance)) {
      throw new EgoError('Ego body guide is missing a valid instance identifier')
    }
    const suffix = '/instance/' + body.instance
    if (!this.base.endsWith(suffix)) {
      if (this.base.includes('/instance/')) throw new EgoError('Ego body guide identifies a different instance')
      this.base += suffix
    }
    return body
  }

  previewBlock(actions: JsonObject[], signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/body/preview', { actions }, signal)
  }

  printGrid(side: number, widthM: number, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/body/print-grid', { side, widthM }, signal)
  }

  executeBlock(actions: JsonObject[], requestId: string, signal?: AbortSignal): Promise<SkillJob> {
    return this.call('POST', '/body/execute', { actions, requestId, owner: this.config.owner }, signal)
  }

  cancelBlock(requestId: string): Promise<JsonObject> {
    return this.call('POST', '/body/cancel', { requestId, owner: this.config.owner })
  }

  bodyFeedback(signal?: AbortSignal): Promise<JsonObject> {
    return this.call('GET', '/body/feedback', undefined, signal)
  }

  async query(query: EgoQuery, signal?: AbortSignal): Promise<JsonObject[]> {
    const params = new URLSearchParams()
    if (query.category) params.set('category', query.category)
    if (query.near) params.set('near', query.near)
    if (query.radius !== undefined) params.set('radius', String(query.radius))
    const result = await this.call<{ objects: JsonObject[] }>('GET', `/ego/query?${params}`, undefined, signal)
    return result.objects
  }

  observe(signal?: AbortSignal, camera?: string | string[], refresh = false): Promise<JsonObject> {
    if (Array.isArray(camera)) return this.call('POST', '/body/cameras', { cameras: camera, refresh }, signal)
    if (refresh) {
      if (camera === undefined) throw new EgoError('Choose a camera to refresh.')
      return this.call('POST', '/body/camera/refresh', { camera }, signal)
    }
    return camera === undefined ? this.call('POST', '/ego/observe', {}, signal)
      : this.call('POST', '/body/camera', { camera }, signal)
  }

  override supportsPerceptionPython(): boolean { return this.pythonAvailable }

  override supportsEstimatorPlugins(): boolean { return this.runtimePlugins }
  supportsRuntimePlugins(): boolean { return this.runtimePlugins }

  override estimatorPlugin(request: JsonObject, signal?: AbortSignal): Promise<JsonObject> {
    if (!this.runtimePlugins) throw new EgoError('Estimator plugins unavailable')
    return this.call('POST', '/ego/estimator/plugin', request, signal, Math.max(90_000, this.config.timeoutMs))
  }

  override runPerceptionPython(request: JsonObject, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/perception/python', request, signal, Math.max(180_000, this.config.timeoutMs))
  }

  async captureCameras(signal?: AbortSignal): Promise<JsonObject> {
    const packet = await this.call<unknown>('POST', '/ego/cameras/capture', {}, signal)
    return saveCameraCapture(packet, this.config.cameraCaptureDir, this.config.cameraMaxBytes, signal)
  }


  async cameraCalibration(signal?: AbortSignal): Promise<JsonObject> {
    return parseCameraCalibration(await this.call<unknown>('GET', '/ego/cameras/calibration', undefined, signal), this.profile)
  }


  startRgbRecording(fps: number, maxFrames: number, requestKey: string, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/rgb/record/start', { fps, max_frames: maxFrames, request_key: requestKey }, signal)
  }


  rgbRecordingStatus(id: RecordingId, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('GET', `/ego/rgb/record/status?recording_id=${encodeURIComponent(id)}`, undefined, signal)
  }


  stopRgbRecording(id: RecordingId, cancel: boolean, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/rgb/record/stop', { recording_id: id, cancel }, signal, this.config.timeoutMs + 20_000)
  }


  rgbRecordingEvidence(id: RecordingId, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/rgb/record/export', { recording_id: id }, signal)
  }


  prepareNovelAnything(id: RecordingId, sourceCount: number | undefined, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/rgb/prepare-novelanything', { recording_id: id, num_source_views: sourceCount }, signal)
  }


  async gripperPose(signal?: AbortSignal): Promise<JsonObject> {
    return parseGripperPose(await this.call<unknown>('GET', '/ego/gripper/pose', undefined, signal))
  }


  explore(signal?: AbortSignal, timeoutS = this.profile === 'toy' ? 120 : undefined): Promise<SkillJob> {
    if (this.nativePandaOmron) throw new EgoError('Native PandaOmron only supports navigate')
    return this.call('POST', '/ego/explore', { owner: this.config.owner, ...(timeoutS === undefined ? {} : { timeoutS }) }, signal)
  }

  predict(skill: EgoSkill, params: JsonObject, signal?: AbortSignal): Promise<PredictionReceipt> {
    if (this.nativePandaOmron && skill !== 'navigate') throw new EgoError('Native PandaOmron only supports navigate')
    return this.call('POST', '/ego/predict', { skill, params }, signal)
  }

  receipt(id: string, signal?: AbortSignal): Promise<PredictionReceipt> {
    return this.call('GET', `/ego/receipt?id=${encodeURIComponent(id)}`, undefined, signal)
  }

  inspect(entity: string, px: number, signal?: AbortSignal): Promise<InspectResult> {
    return this.call('POST', '/ego/inspect', { entity, px }, signal)
  }

  screwHoles(entity: string, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/screw-holes', { entity }, signal)
  }

  matchFace(entities: string[], reference: string, px: number, signal?: AbortSignal): Promise<FaceMatchResult> {
    return this.call('POST', '/ego/match-face', { entities, reference, px }, signal)
  }

  annotate(annotation: Annotation, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/annotate', annotation, signal)
  }

  forget(forgetting: Forgetting, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/forget', forgetting, signal)
  }

  async candidates(query: CandidateQuery, signal?: AbortSignal): Promise<Candidate[]> {
    return (await this.call<{ candidates: Candidate[] }>('POST', '/ego/candidates', query, signal)).candidates
  }

  reflect(failure: FailureReport, signal?: AbortSignal): Promise<Reflection> {
    return this.call('POST', '/ego/reflect', failure, signal)
  }

  run(receiptId: string, signal?: AbortSignal): Promise<SkillJob> {
    return this.call('POST', '/skill/run', { receipt: receiptId, owner: this.config.owner }, signal)
  }

  job(jobId: string, signal?: AbortSignal): Promise<SkillJob> {
    return this.call('GET', `/skill/status?job=${encodeURIComponent(jobId)}`, undefined, signal)
  }

  wait(jobId: string, timeoutS: number, signal?: AbortSignal): Promise<SkillJob> {
    return this.call('POST', '/skill/wait', { job: jobId, timeoutS }, signal, timeoutS * 1000 + this.config.timeoutMs)
  }

  stop(signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/skill/stop', {}, signal)
  }

  reportProblem(report: ProblemReport, signal?: AbortSignal): Promise<JsonObject> {
    return this.call('POST', '/ego/alert', { ...report, source: 'agent', level: 'blocked' }, signal)
  }
}

export default EgoRuntimeClient
