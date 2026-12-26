/** Measured movements of a point or directed shaft on the Steward sliding arm. */
const point = description => ({ type: 'array', required: true, items: { type: 'number' }, description })
const isPoint = value => Array.isArray(value) && value.length === 3 && value.every(Number.isFinite)
const reject = reason => ({ feasible: false, reason })

/** Plan input for translating one observed feature while retaining its grasp. */
export const alignLandmarkField = {
  type: 'object', additionalProperties: false,
  description: 'Move a held feature at fixed wrist angles. Preview a hover, then observe again before descending.',
  properties: {
    observationStep: { type: 'integer', required: true, description: 'Integer observationStep returned by the latest Observe(sensors, camera) of these points.' },
    observedPoint: point('Current point on the held part, in Ego map metres [x,y,z].'),
    targetPoint: point('Desired position of the same point, in Ego map metres [x,y,z].'),
    clearanceZ: { type: 'number', required: true, description: 'Safe height of the observed point during horizontal travel, in map metres.' },
  },
}

/** Explore input for shaft orientation measured from two distinguishable ends. */
export const rollSetupField = {
  type: 'object', additionalProperties: false,
  description: 'Identify the working end in a camera view. With an empty hand, solve the angles for pickup. While holding, measure the shaft tilt.',
  properties: {
    observationStep: alignLandmarkField.properties.observationStep,
    tail: point('Back of the shaft in Ego map metres [x,y,z].'),
    tip: point('Working end of the shaft in Ego map metres [x,y,z].'),
    baseHeadingDeg: { type: 'number', description: 'Intended base heading in map degrees. Required for an empty-hand pickup.' },
  },
}

function singleHand(feedback) {
  const hands = Object.values(feedback.grippers ?? {})
  if (hands.length === 1 && !hands[0].holdingHandle) return hands[0]
}

/** Explore input for a screw approaching a visible, upward-facing entrance. */
export const screwEntryField = {
  type: 'object', additionalProperties: false,
  description: 'Measure top-down entry geometry. Identify the screw head, screw tip and upper rim independently.',
  properties: {
    observationStep: alignLandmarkField.properties.observationStep,
    head: point('Centre of the screw head in Ego map metres [x,y,z].'),
    tip: point('Screw tip in the same map frame.'),
    entry: point('Centre of the upper hole rim in the same map frame.'),
  },
}

/**
 * Match a decision's camera reference to the current Ego snapshot.
 * @param reference - latest retained camera observation.
 * @param step - requested observation step.
 * @param state - live Ego summary.
 * @returns a preview refusal for missing or superseded measurements.
 */
export function frameIssue(reference, step, state) {
  if (!reference || reference.step !== step || reference.id !== state.cameraSnapshot?.id || state.cameraSnapshot?.error)
    return reject('Observe the feature with a camera and use its latest observationStep.')
}

/**
 * Check the observation used for a held-feature movement against live feedback.
 * @param reference - camera observation retained by this turn.
 * @param step - model-selected observation step.
 * @param state - current Ego map and snapshot generation.
 * @param feedback - live gripper evidence.
 * @returns a rejection if the feature must be observed or grasped again.
 */
export function landmarkIssue(reference, step, state, feedback) {
  const issue = frameIssue(reference, step, state)
  if (issue) return issue
  if (singleHand(feedback)?.holding !== true) return reject('Confirm the part is held before aligning its feature.')
}

/**
 * Measure a screw tip relative to an upper rim during vertical insertion.
 * @param spec - directed ends and visible rim centre.
 * @param reference - latest camera observation in this turn.
 * @param state - current snapshot generation.
 * @returns relative geometry in millimetres and degrees; engagement requires separate evidence.
 */
export function measureScrewEntry({ head, tip, entry, observationStep }, reference, state) {
  const issue = frameIssue(reference, observationStep, state)
  if (issue) return { status: 'unknown', reason: issue.reason }
  if (![head, tip, entry].every(isPoint) || Math.hypot(...tip.map((v, i) => v - head[i])) < 1e-6)
    return { status: 'unknown', reason: 'Identify distinct screw ends and the upper rim from a clear view.' }
  return { status: 'measured', tipOffsetXYMm: 1000 * Math.hypot(tip[0] - entry[0], tip[1] - entry[1]),
    tipAboveRimMm: 1000 * (tip[2] - entry[2]),
    tiltFromDownDeg: Math.atan2(Math.hypot(tip[0] - head[0], tip[1] - head[1]), head[2] - tip[2]) * 180 / Math.PI,
    fastening: 'unverified' }
}

/**
 * Translate the held feature with lift, extension and fixed-heading base travel.
 * @param spec - observed feature, target point and travel clearance.
 * @param state - current map pose.
 * @param feedback - measured joint positions.
 * @param joints - published joint limits.
 * @param preview - robot action and navigation preflight.
 * @returns a primitive block that retains the grip, or the failed precondition.
 */
export async function previewLandmark({ observedPoint, targetPoint, clearanceZ }, state, feedback, joints, preview) {
  if (!isPoint(observedPoint) || !isPoint(targetPoint) || !Number.isFinite(clearanceZ))
    return reject('Supply two finite 3D points and a clearance height.')
  const { x, y, yawDeg } = state.self
  const { lift, reach } = feedback.joints
  if (![x, y, yawDeg, lift, reach].every(Number.isFinite)) return reject('Read the base pose and joint encoders.')
  const limits = Object.fromEntries(joints.map(joint => [joint.id, joint.limits]))
  const yaw = yawDeg * Math.PI / 180
  const cos = Math.cos(yaw), sin = Math.sin(yaw)
  const delta = targetPoint.map((value, index) => value - observedPoint[index])
  const [dx, dy, dz] = delta
  const forward = cos * dx + sin * dy, left = -sin * dx + cos * dy
  const finalLift = lift + dz, travelLift = lift + clearanceZ - observedPoint[2]
  if (clearanceZ < Math.max(observedPoint[2], targetPoint[2]) || travelLift > limits.lift.hi || finalLift < limits.lift.lo)
    return reject('Choose a clearance above both points and within the lift limits.')
  const armReach = Math.max(limits.reach.lo, Math.min(limits.reach.hi, reach + forward))
  let result
  for (const finalReach of new Set([armReach, reach])) {
    const shift = forward - (finalReach - reach)
    const actions = []
    if (travelLift > lift) actions.push({ action: 'set_lift', metres: travelLift })
    if (Math.hypot(shift, left) > 1e-5) {
      if (reach > limits.reach.lo) actions.push({ action: 'extend', metres: limits.reach.lo })
      actions.push({ action: 'navigate', x: x + cos * shift - sin * left, y: y + sin * shift + cos * left, yaw, alignment: 'fine' })
      if (finalReach > limits.reach.lo) actions.push({ action: 'extend', metres: finalReach })
    } else if (Math.abs(finalReach - reach) > 1e-5) actions.push({ action: 'extend', metres: finalReach })
    actions.push({ action: 'set_lift', metres: finalLift })
    result = await preview(actions)
    if (result.feasible) return { ...result, actions, landmarkTranslationM: delta,
      check: 'Measure the held feature and its counterpart again before descent or release.' }
  }
  return result
}

/**
 * Solve a pre-grasp setup or measure the tilt of an already held shaft.
 * @param spec - directed camera points and intended pickup heading.
 * @param feedback - live occupancy of the gripper.
 * @param joints - published wrist limits.
 * @param reference - camera observation retained by this turn.
 * @param state - current snapshot generation.
 * @returns absolute joint angles for an empty-hand pickup, a measured tilt, or a recovery instruction.
 */
export function rollSetup({ tail, tip, baseHeadingDeg, observationStep }, feedback, joints, reference, state) {
  const issue = frameIssue(reference, observationStep, state)
  if (issue) return { status: 'unknown', reason: issue.reason }
  if (!isPoint(tail) || !isPoint(tip)) return { issue: 'Measure both shaft ends in the Ego map.' }
  const [x, y, z] = tip.map((n, i) => n - tail[i])
  const horizontal = Math.hypot(x, y)
  if (Math.hypot(horizontal, z) < 1e-6) return { issue: 'Measure distinct shaft ends from a side view.' }
  const tiltFromDownDeg = Math.atan2(horizontal, -z) * 180 / Math.PI
  const holding = singleHand(feedback)?.holding
  if (holding === true) return { stage: 'held', tiltFromDownDeg,
    check: 'Verify the working tip in a second view. If the grasp angle is wrong, place the shaft on a visible support before planning another pickup.' }
  if (holding !== false) return { issue: 'Read gripper occupancy and release any fixed handle before planning a pickup.' }
  if (!Number.isFinite(baseHeadingDeg)) return { issue: 'Supply the base heading planned for pickup, in degrees.' }
  if (horizontal < 1e-6) return { stage: 'empty', tiltFromDownDeg, check: 'Verify which end is down from a side view before choosing a grasp.' }
  const limits = Object.fromEntries(joints.map(joint => [joint.id, joint.limits]))
  const heading = baseHeadingDeg * Math.PI / 180
  const setups = []
  for (const sign of [-1, 1]) {
    const perpendicular = Math.atan2(y, x) + sign * Math.PI / 2 - heading
    const yaw = Math.atan2(Math.sin(perpendicular), Math.cos(perpendicular))
    const roll = Math.atan2(sign * horizontal, -z)
    if (yaw < limits.wrist_yaw.lo || yaw > limits.wrist_yaw.hi || roll < limits.wrist_roll.lo || roll > limits.wrist_roll.hi) continue
    setups.push({ beforeClose: { wrist_yaw: yaw, wrist_roll: 0 }, afterLift: { wrist_roll: roll } })
  }
  setups.sort((a, b) => Math.abs(a.beforeClose.wrist_yaw) - Math.abs(b.beforeClose.wrist_yaw))
  if (!setups.length) return { issue: 'Change pickup heading to fit the wrist limits.' }
  return { stage: 'empty', baseHeadingDeg, tiltFromDownDeg, setup: setups[0],
    check: 'Set yaw and zero roll while empty. Close and lift clear. Hold base heading and wrist yaw fixed throughout the roll. Measure both ends again.' }
}

/** Compare rotation about the visible long axis with rotation across it before closing the hand. */
export const sideRollField = {
  type: 'object', additionalProperties: false,
  properties: {
    observationStep: alignLandmarkField.properties.observationStep,
    regionIndex: { type: 'integer', required: true, description: 'Index of an unclipped body with a rimPair, horizontalAxis or two ends in the current view.' },
    rollDeg: { type: 'number', required: true, description: 'Absolute wrist roll to test in degrees. Compare a small test lift/roll before a full turn.' },
    baseHeadingDeg: { type: 'number', description: 'Planned pickup heading in degrees for an empty hand. Held-part predictions use live encoders.' },
  },
}

const degrees = radians => radians * 180 / Math.PI
const radians = degrees => degrees * Math.PI / 180
function tilt(z) {
  return degrees(Math.asin(Math.min(1, Math.abs(z))))
}

/**
 * Predict the visible long-axis tilt after a wrist roll, conditional on a rigid grasp.
 * @param spec - camera reference, region, desired roll and pickup heading.
 * @param reference - latest camera measurements in the turn.
 * @param state - current base pose and camera generation.
 * @param feedback - held state and wrist encoders.
 * @param joints - advertised wrist limits.
 * @returns two empty-hand grasp alternatives or a prediction about the current grasp.
 */
export function compareSideRoll(spec, reference, state, feedback, joints) {
  const issue = frameIssue(reference, spec.observationStep, state)
  if (issue) return { status: 'unknown', reason: issue.reason }
  const region = reference.regions?.[spec.regionIndex]
  if (!Number.isInteger(spec.regionIndex) || !region || region.clipped) {
    return { status: 'unknown', reason: 'Centre the entire body in one camera view. Preserve its pose until the face is visible.' }
  }
  if (region.rimPair?.orientation === 'up') {
    return { status: 'upward_pair', rimPair: region.rimPair, upRims: region.upRims,
      check: 'Two level rims face up. If these are the required mounting holes, preserve the pose and align the next part. Verify identity and support separately.' }
  }
  const ends = region.ends
  const axis = region.horizontalAxis
  const measured = ends?.length === 2 && ends.every(end => isPoint(end.mapM))
  if (!measured && !(axis?.length === 2 && axis.every(Number.isFinite) && isPoint(region.spanM)))
    return { status: 'unknown', reason: 'Use a different oblique view. No distinct ends or horizontal long axis are visible.' }
  const delta = measured ? ends[1].mapM.map((v, i) => v - ends[0].mapM[i]) : [...axis.map(v => v * region.spanM[0]), 0]
  const span = Math.hypot(...delta)
  if (span < 1e-6) return { status: 'unknown', reason: 'The visible ends coincide.' }
  const [x, y, z] = delta.map(v => v / span)
  const limits = Object.fromEntries(joints.map(j => [j.id, j.limits]))
  const target = radians(spec.rollDeg)
  if (!Number.isFinite(target) || target < limits.wrist_roll.lo || target > limits.wrist_roll.hi)
    return { status: 'unknown', reason: 'Choose a roll inside the wrist limits.' }
  const observed = { visibleSpanM: span, ...(measured ? { visibleTiltFromHorizontalDeg: tilt(z) }
    : { assumption: 'Horizontal footprint on a level support. Confirm the face in a fresh view after rolling.' }) }
  const predict = (angle, change) => tilt(z * Math.cos(change) + (y * Math.cos(angle) - x * Math.sin(angle)) * Math.sin(change))
  const holding = singleHand(feedback)?.holding
  if (holding === true) {
    const { wrist_yaw: yaw, wrist_roll: roll } = feedback.joints ?? {}
    if (![yaw, roll, state.self?.yawDeg].every(Number.isFinite)) return { ...observed, status: 'unknown', reason: 'Read the base and wrist encoders.' }
    return { ...observed, stage: 'held', projectedTiltFromHorizontalDeg: predict(radians(state.self.yawDeg) + yaw, target - roll),
      check: 'While still lifted, remeasure both ends and the mounting face. Regrasp on a stable support if they point the wrong way.' }
  }
  if (holding !== false || !Number.isFinite(spec.baseHeadingDeg) || Math.hypot(x, y) < 1e-6)
    return { ...observed, status: 'unknown', reason: 'Verify an empty hand, a visible horizontal span and the intended pickup heading.' }
  const heading = radians(spec.baseHeadingDeg)
  const alternatives = ['along', 'across'].map((direction, index) => {
    const angle = Math.atan2(y, x) + index * Math.PI / 2
    const axes = [angle, angle + Math.PI].map(a => Math.atan2(Math.sin(a - heading), Math.cos(a - heading)))
    const yaw = axes.filter(a => a >= limits.wrist_yaw.lo && a <= limits.wrist_yaw.hi).sort((a, b) => Math.abs(a) - Math.abs(b))[0]
    return yaw === undefined ? { direction, withinWristLimits: false } : { direction, withinWristLimits: true,
      beforeClose: { wrist_yaw: yaw, wrist_roll: 0 }, projectedTiltFromHorizontalDeg: predict(heading + yaw, target) }
  })
  return { ...observed, stage: 'empty', alternatives,
    check: 'Select a grasp with jaw clearance. Test a small roll at clearance and compare the measured long axis and mounting face with the prediction.' }
}

const station = { type: 'object', required: true, additionalProperties: false, properties: {
  x: { type: 'number', required: true, description: 'Ego map x in metres.' },
  y: { type: 'number', required: true, description: 'Ego map y in metres.' },
  yaw: { type: 'number', required: true, description: 'Final base heading in radians.' },
} }

/** Two proposed final base poses to check from the current arm and base configuration. */
export const approachPairField = { type: 'object', additionalProperties: false,
  description: 'Compare two different paths or table-edge approach headings without moving the robot. Plan the selected action before execution.',
  properties: { first: station, second: station } }

/**
 * Compare the ordinary fine-navigation checks for two model-proposed stations.
 * @param pair - two different docking poses in Ego map coordinates.
 * @param preview - normal read-only body preflight.
 * @returns each action with the results of its own preview.
 */
export async function compareApproaches({ first, second }, preview) {
  if (![first, second].every(p => [p.x, p.y, p.yaw].every(Number.isFinite)) ||
      (first.x === second.x && first.y === second.y && Math.abs(Math.sin((first.yaw - second.yaw) / 2)) < 1e-9))
    return { issue: 'Supply two distinct finite base poses.' }
  const alternatives = []
  for (const pose of [first, second]) {
    const action = { action: 'navigate', ...pose, alignment: 'fine' }
    const { feasible, reason } = await preview([action])
    alternatives.push({ action, feasible, ...(reason && { reason }) })
  }
  return { alternatives, check: 'Check grasp reach and visibility at the chosen station. Preview the actual movement with Plan.' }
}
