/** Evaluate model-selected outcomes using Ego estimates and measured hand state. */
const textField = description => ({ type: 'string', required: true, description })
const object = (kind, properties) => ({ type: 'object', additionalProperties: false, properties: {
  kind: { type: 'string', enum: [kind], required: true }, ...properties,
} })

/** Declare the observations available to this body's Plan and Execute tools. */
export function verificationSchema(body) {
  const hand = body.arms.length ? { arm: { type: 'string', enum: body.arms, required: true } } : {}
  const target = textField('Ego track ID from Observe(state).')
  const toleranceM = { type: 'number', required: true, description: 'Positive horizontal placement or 3-D alignment tolerance in metres.' }
  const offset = { type: 'array', items: { type: 'number' }, description: 'Optional [x,y,z] grasp offset from the target centre in Ego map axes, metres.' }
  return { description: 'Observable outcome to check when this exact ordered block executes.', oneOf: [
    object('holding', { ...hand, target: { type: 'string', description: 'Optional Ego track expected in the hand.' } }),
    object('aligned', { ...hand, target, toleranceM, offset }),
    object('closer', { ...hand, target, offset }),
    object('placed', { ...hand, target, support: textField('Ego track of the receiving surface.'),
      toleranceM: { type: 'number', description: 'Optional maximum horizontal distance from the support centre in metres. Omit for placement anywhere on the support.' } }),
    object('surface_contact', {}),
  ] }
}

/** Reject physically undefined distances or offsets before admitting a motion. */
export function validateCheck(check) {
  if (check?.toleranceM !== undefined && !(Number.isFinite(check.toleranceM) && check.toleranceM > 0)) throw new Error('Choose a positive toleranceM.')
  if (check?.offset && (check.offset.length !== 3 || !check.offset.every(Number.isFinite))) throw new Error('Supply exactly three map-axis offset components.')
  if (check?.kind === 'placed' && check.target === check.support) throw new Error('Choose distinct target and support tracks.')
}

function freshTrack(state, id, after) {
  const frame = state?.cameraSnapshot
  const track = state?.objects?.find(o => o.id === id)
  if (!track || !Number.isFinite(track.observedAt) || track.position?.length !== 3 || !track.position.every(Number.isFinite)) return
  if (track.observedAt < after || (frame && (frame.error || track.observedAt !== frame.t))) return
  return track
}

const unknown = reason => ({ status: 'unknown', reason })

/** Read an observable quantity at one decision, preserving uncertainty and sample times. */
export function measure(check, state, body, after = -Infinity, maxAgeS = Infinity) {
  if (check.kind === 'surface_contact') return unknown('Surface contact is unavailable on this interface. Choose pose, vision or hand feedback.')
  if (!Number.isFinite(body?.stamp) || body.stamp < after) return unknown('No current encoder sample for this block.')
  const grippers = body.grippers ?? {}
  const key = check.arm ? check.arm + '_link6' : Object.keys(grippers).length === 1 ? Object.keys(grippers)[0] : undefined
  const held = grippers[key]?.holding
  if (check.kind === 'holding') {
    if (typeof held !== 'boolean') return unknown('No holding signal from the selected hand.')
    const track = state?.self?.holdingByGripper?.[key] ?? (!check.arm ? state?.self?.holding : undefined)
    if (held && check.target && !track) return unknown('Hand reports a load. Its Ego track is unconfirmed.')
    return { status: held && (!check.target || track === check.target) ? 'met' : 'not_met', held,
      ...(track && { track }), stamp: body.stamp }
  }
  const earliest = Math.max(after, body.stamp - maxAgeS)
  const obj = freshTrack(state, check.target, earliest)
  if (!obj) return unknown('Target absent from the latest relevant camera frame. Change viewpoint or refresh the observation.')
  if (check.kind === 'placed') {
    const support = freshTrack(state, check.support, earliest)
    if (!support || typeof held !== 'boolean') return unknown('Current support observation and holding signal are required.')
    if (check.toleranceM === undefined) {
      const status = held || (obj.on && obj.on !== support.id) ? 'not_met' : obj.on === support.id ? 'met' : 'unknown'
      return { status, on: obj.on, held, observedAt: obj.observedAt }
    }
    const distanceM = Math.hypot(obj.position[0] - support.position[0], obj.position[1] - support.position[1])
    const errorM = obj.uncertaintyM + support.uncertaintyM
    if (!Number.isFinite(errorM)) return unknown('Placement uncertainty is unavailable.')
    const status = held || distanceM - errorM > check.toleranceM || (obj.on && obj.on !== support.id) ? 'not_met'
      : obj.on === support.id && distanceM + errorM <= check.toleranceM ? 'met' : 'unknown'
    return { status, distanceM, errorM, on: obj.on, held, observedAt: obj.observedAt }
  }
  const self = state.self
  const tcp = (check.arm ? body.tcpInBase?.[check.arm] : body.tcpInBase)?.p
  if (tcp?.length !== 3 || ![self?.x, self?.y, self?.yawDeg, ...tcp].every(Number.isFinite)) return unknown('No measured base and pinch point pose.')
  const angle = self.yawDeg * Math.PI / 180
  const c = Math.cos(angle), s = Math.sin(angle)
  const pinch = [self.x + c * tcp[0] - s * tcp[1], self.y + s * tcp[0] + c * tcp[1], tcp[2]]
  const deltaM = obj.position.map((x, i) => x + (check.offset?.[i] ?? 0) - pinch[i])
  const distanceM = Math.hypot(...deltaM), errorM = obj.uncertaintyM
  if (!Number.isFinite(errorM)) return unknown('Target position uncertainty is unavailable.')
  const status = check.kind === 'closer' ? 'measured' : distanceM + errorM <= check.toleranceM ? 'met'
    : distanceM - errorM > check.toleranceM ? 'not_met' : 'unknown'
  return { status, distanceM, deltaM, errorM, observedAt: obj.observedAt, stamp: body.stamp }
}

/** Compare distance before and after the block against the summed positional uncertainty. */
export function movementResult(before, after) {
  if (!Number.isFinite(before?.distanceM) || !Number.isFinite(after.distanceM)) {
    return { ...unknown(after.reason ?? before?.reason ?? 'Both distances are required.'), before, after }
  }
  const decreaseM = before.distanceM - after.distanceM
  const uncertaintyM = before.errorM + after.errorM
  return { status: decreaseM > uncertaintyM ? 'met' : decreaseM < -uncertaintyM ? 'not_met' : 'unknown',
    before, after, decreaseM, uncertaintyM }
}

/** Compare consecutive unsuccessful checks for a change larger than their measurement error. */
export function unchangedEvidence(previous, current) {
  if (!previous || !['unknown', 'not_met'].includes(current.status) || previous.status !== current.status) return false
  const a = previous.after ?? previous
  const b = current.after ?? current
  if (Number.isFinite(a.distanceM) && Number.isFinite(b.distanceM)) {
    return Math.abs(a.distanceM - b.distanceM) <= a.errorM + b.errorM
  }
  return a.reason === b.reason && a.held === b.held && a.track === b.track
    && !Number.isFinite(a.distanceM) && !Number.isFinite(b.distanceM)
}
