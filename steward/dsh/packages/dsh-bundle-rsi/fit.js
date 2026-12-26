/** Single-grasp preflights using a camera measurement and the sliding arm's encoder geometry. */
import { alignLandmarkField, frameIssue, rollSetup } from './assembly-plan.js'

const point = p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite)
const reject = reason => ({ feasible: false, reason })
const wrap = a => Math.atan2(Math.sin(a), Math.cos(a))
// Side approaches can report a heading rounded to -0, which DSH rejects in a tool result.
const radians = degrees => degrees === 0 ? 0 : degrees * Math.PI / 180
const taking = operation => ['lift', 'roll', 'stand'].includes(operation)

/** Each choice ends before the next grasp. The model selects the region and intended effect. */
export const fitField = { type: 'object', additionalProperties: false,
  description: 'One measured stage. Pick from an unclipped region, inspect the load, then use a NEW view to place or press. All motions undergo normal body preview.',
  properties: {
    observationStep: alignLandmarkField.properties.observationStep,
    operation: { type: 'string', required: true, enum: ['lift', 'roll', 'stand', 'seat', 'mate', 'stack', 'press', 'park'],
      description: 'Empty hand: lift flat, roll an elongated body, or stand a horizontal shaft tip down. Holding: seat on one rim or round top, mate two measured hole pairs, stack two flat plates, press and withdraw a shaft, or park on a visible surface.' },
    regionIndex: { type: 'integer', description: 'Source for lift/roll/stand. Receiver for seat/press.' },
    rimIndex: { type: 'integer', description: 'Zero-based upRims index on the receiver. Omit only for an unambiguous top.' },
    tipEnd: { type: 'integer', description: 'For stand on a horizontal shaft, identify the working end as index 0 or 1 of ends. Omit for an already upright, tip-down shaft.' },
    pointM: { type: 'array', items: { type: 'number' }, description: 'For park only, a measured [x,y,z] point ON the visible supporting surface. The carried height is added automatically.' },
    headingDeg: { type: 'number', description: 'Optional pickup or placement base heading. Omit to search nearby reachable stations.' },
    rollDeg: { type: 'number', description: 'For roll only, signed quarter turn (+90 by default) or half turn.' },
  },
}

/**
 * Validate the measured stage before preview and again at dispatch.
 * @param spec - chosen operation and camera step.
 * @param reference - last named camera measurement.
 * @param state - latest Ego snapshot.
 * @param feedback - live hand sample.
 * @param load - measured geometry retained through this grasp.
 * @returns a refusal for a stale observation or changed grasp.
 */
export function fitIssue(spec, reference, state, feedback, load) {
  const stale = frameIssue(reference, spec.observationStep, state)
  if (stale) return stale
  const hands = Object.values(feedback.grippers ?? {})
  if (hands.length !== 1 || hands[0].holdingHandle || hands[0].holding !== !taking(spec.operation))
    return reject('Read gripper occupancy. Pick only with an empty hand and place only while holding.')
  if (!taking(spec.operation) && !load) return reject('No measured grip for this load. Measure the held feature and use alignLandmark or explicit controls.')
}

function pickup(spec, region, yaw, frame, state, feedback, joints) {
  const { centreM, topM, spanM, horizontalAxis: axis } = region
  const [length, width, height] = spanM
  const round = width > length * .78 && height < width * .65
  const grasp = round && point(topM) ? [topM[0], topM[1], centreM[2]] : centreM
  const load = { grasp, belowM: height / 2, wristYaw: 0, wristRoll: 0, operation: spec.operation }
  if (spec.operation === 'roll') {
    const angle = spec.rollDeg ?? 90
    if (![90, 180].includes(Math.abs(angle))) return reject('Choose a signed quarter or half turn.')
    if (region.rimPair && Math.abs(angle) === 90) return reject('The pair already faces up. Check its identity and preserve the face.')
    if (!axis) return reject('Use a complete oblique view with a clear horizontal long axis.')
    const a = Math.atan2(axis[1], axis[0]) - yaw
    load.wristYaw = [wrap(a), wrap(a + Math.PI)].sort((x, y) => Math.abs(x) - Math.abs(y))[0]
    load.wristRoll = radians(angle)
    load.pickYaw = yaw + load.wristYaw
    if (Math.abs(angle) === 90) load.belowM = width / 2
    else for (const r of frame.regions) {
      if (!r.clipped && point(r.centreM) && point(r.spanM) && horizontalDistance(r.centreM, grasp) < length / 2)
        load.belowM = Math.max(load.belowM, r.centreM[2] + r.spanM[2] / 2 - grasp[2])
    }
  } else if (spec.operation === 'stand' && height > Math.max(length, width)) {
    if (spec.tipEnd !== undefined)
      return reject('This part appears upright. Verify the tip is down and omit tipEnd to preserve its orientation.')
  } else if (spec.operation === 'stand') {
    if (![0, 1].includes(spec.tipEnd) || region.ends?.length !== 2)
      return reject('Use a side view and choose tipEnd 0 or 1 from two visible ends.')
    const end = i => region.ends[i].capM ?? region.ends[i].mapM
    const tip = end(spec.tipEnd), tail = end(1 - spec.tipEnd)
    const directed = region.restingAxis?.thinEnd === spec.tipEnd
      ? region.restingAxis.towardWide.map((v, i) => tip[i] + length * v) : tail
    const setup = rollSetup({ tail: directed, tip, baseHeadingDeg: yaw * 180 / Math.PI, observationStep: spec.observationStep },
      feedback, joints, frame, state).setup
    if (!setup) return reject('Choose distinguishable shaft ends and a reachable wrist angle.')
    load.wristYaw = setup.beforeClose.wrist_yaw
    load.wristRoll = setup.afterLift.wrist_roll
    load.grasp = tip.map((v, i) => (v + tail[i]) / 2)
    load.belowM = Math.hypot(...tip.map((v, i) => v - tail[i])) / 2
    load.flatBelowM = height / 2
  }
  if (spec.operation === 'lift') load.pickYaw = yaw
  if (spec.operation === 'lift' && region.rimPair) load.pattern = { rims: region.upRims, yaw }
  return { ...load, footprintM: Math.hypot(length, width) / 2 }
}

function receiver(spec, region) {
  if (spec.operation === 'park') return spec.pointM
  if (spec.rimIndex !== undefined || region.upRims?.length) {
    const index = spec.rimIndex ?? (region.upRims?.length === 1 ? 0 : undefined)
    return Number.isInteger(index) ? region.upRims?.[index]?.mapM : undefined
  }
  return region.topM
}

function supportedPoint(frame, [x, y, z], margin, tolerance) {
  for (const { supportPatch: patch } of frame.regions) {
    if (!patch || Math.abs(z - patch.zM) > tolerance) continue
    const inside = patch.outlineXYM.every(([ax, ay], i, outline) => {
      const [bx, by] = outline[(i + 1) % outline.length]
      const dx = bx - ax, dy = by - ay
      return dx * (y - ay) - dy * (x - ax) >= margin * Math.hypot(dx, dy)
    })
    if (inside) return [x, y, patch.zM]
  }
}

/**
 * Associate a single shaft with the measured pinch on a synchronized hand view.
 * @param hand - close-up and pinch point from one RGB-D batch.
 * @param load - pre-grasp length estimate.
 * @returns measured end positions and tilt, or an inconclusive result.
 */
export function shaftInHand(hand, load) {
  const pinch = hand.pinch
  if (!point(pinch?.mapM) || !Number.isFinite(pinch.baseYaw)) return { status: 'unknown' }
  const radius = Math.max(load.belowM, (pinch.jawOpeningM ?? 0) / 2)
  const candidates = hand.objects?.filter(r => !r.clipped && r.ends?.length === 2 &&
    point(r.centerM) && Math.hypot(...r.centerM.map((v, i) => v - pinch.mapM[i])) < radius) ?? []
  if (candidates.length !== 1) return { status: 'unknown', reason: 'No unique shaft at the pinch. Inspect the held part.' }
  const [tip, tail] = candidates[0].ends.map(e => ({ ...e, centre: e.capM ?? e.mapM })).sort((a, b) => a.centre[2] - b.centre[2])
  const low = tip.centre, high = tail.centre
  const delta = high.map((v, i) => v - low[i])
  const length = Math.hypot(...delta)
  if (length < load.belowM || length > 3 * load.belowM || !(low[2] < pinch.mapM[2] && high[2] > pinch.mapM[2]))
    return { status: 'unknown', reason: 'The visible ends do not bracket the pinch as expected.' }
  return { status: 'measured', low, high, pinch, tiltDeg: Math.acos(delta[2] / length) * 180 / Math.PI,
    ...(tip.widthM !== undefined && { lowerWidthM: tip.widthM }),
    ...(tail.widthM !== undefined && { upperWidthM: tail.widthM }), lowerRGB: tip.rgb, upperRGB: tail.rgb,
    polarity: 'Verify that the lower end is the tip.' }
}

const horizontalDistance = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1])

/**
 * Check a partly hidden short shaft against one nearby supporting face.
 * @param head - candidate cap, with its observed span.
 * @param supports - possible supporting surfaces in this exposure.
 * @returns whether the cap protrudes beyond its diameter without a visible resting axis.
 */
export function raisedCap(head, supports) {
  const [diameter, width] = head.spanM
  if (head.clipped || !point(head.topM) || width < diameter * .75 || head.restingAxis) return false
  const beneath = supports.filter(r => {
    if (!point(r.topM) || !point(r.spanM) || r.clipped || r.spanM[1] < diameter * 1.5) return false
    const gap = head.topM[2] - r.topM[2]
    return gap > diameter && gap < diameter * 1.75 && horizontalDistance(r.topM, head.topM) < r.spanM[1] / 2
  })
  return beneath.length === 1
}

function underHead(head, regions) {
  const surfaces = regions.filter(r => point(r.topM) && point(r.spanM) && !r.clipped &&
    r.spanM[1] > head.spanM[0] && r.topM[2] < head.topM[2] &&
    head.topM[2] - r.topM[2] <= Math.max(head.spanM[2], head.spanM[0]) + head.spanM[1] / 2 &&
    horizontalDistance(r.topM, head.topM) < r.spanM[1] / 2)
  return surfaces.sort((a, b) => b.topM[2] - a.topM[2])[0]
}

function bracketDrop(head, before, regions) {
  const brackets = list => list.filter(r => !r.clipped && point(r.centreM) && r.horizontalAxis &&
    point(r.spanM) && r.spanM[0] > 2 * r.spanM[1] && r.spanM[1] > head.spanM[0] &&
    r.spanM[2] < r.spanM[1] && horizontalDistance(r.centreM, head.topM) < r.spanM[0] / 2 &&
    Math.abs(head.topM[2] - r.centreM[2]) <= head.spanM[2] + head.spanM[1] / 2)
  const old = brackets(before)
  if (old.length !== 1) return
  const [first] = old
  const after = brackets(regions).filter(r => first.spanM.every((v, i) => Math.abs(v - r.spanM[i]) < v / 4))
  if (after.length !== 1) return
  const [next] = after
  const relative = (a, b) => a.topM.map((v, i) => v - b.centreM[i])
  const candidates = regions.filter(r => !r.clipped && point(r.topM) && point(r.spanM) &&
    head.spanM.slice(0, 2).every((x, i) => Math.abs(x - r.spanM[i]) < x / 3) &&
    horizontalDistance(relative(head, first), relative(r, next)) < head.spanM[1])
  if (candidates.length !== 1) return
  const [candidate] = candidates
  const drop = Math.round((relative(head, first)[2] - relative(candidate, next)[2]) * 10000) / 10
  return { status: 'measured', reference: 'bracketCentre', headRegionIndex: candidate.regionIndex,
    supportRegionIndex: next.regionIndex, headDropMm: drop || 0,
    check: 'Relative to the bracket centre. Recheck both parts after returning the tool.' }
}

/**
 * Compare visible protrusion above the same apparent support before and after withdrawal.
 * @param before - pressure target, its camera regions and the execution step.
 * @param regions - new, indexed camera measurements.
 * @returns a relative height change when the head and support can be matched uniquely.
 */
export function pressReview(before, regions) {
  const { head, frame, step } = before
  const report = { pressStep: step, fastening: 'unverified' }
  const support = underHead(head, frame.regions)
  const similar = (a, b) => point(b.topM) && point(b.spanM) && !b.clipped &&
    a.spanM.slice(0, 2).every((v, i) => Math.abs(v - b.spanM[i]) < v / 3)
  const relative = (a, b) => a.topM.map((v, i) => v - b.topM[i])
  const matches = support ? regions.filter(r => similar(head, r)).flatMap(candidate => {
    const after = underHead(candidate, regions)
    if (!after || !similar(support, after) || horizontalDistance(support.topM, after.topM) > support.spanM[1] / 2 ||
        horizontalDistance(relative(head, support), relative(candidate, after)) > head.spanM[0]) return []
    return [{ candidate, after }]
  }) : []
  if (matches.length !== 1) {
    const change = !matches.length && bracketDrop(head, frame.regions, regions)
    return change ? { ...report, ...change }
      : { ...report, status: 'unknown', reason: 'Inspect the head and support together after withdrawal.' }
  }
  const [{ candidate, after }] = matches
  const height = head.topM[2] - support.topM[2]
  const now = candidate.topM[2] - after.topM[2]
  const drop = Math.round((height - now) * 10000) / 10
  return { ...report, status: 'measured', headRegionIndex: candidate.regionIndex, supportRegionIndex: after.regionIndex,
    headDropMm: drop === 0 ? 0 : drop, headAboveSupportMm: Math.round(now * 10000) / 10,
    check: 'Recheck the part and head for retention. Height change alone cannot certify a connection.' }
}

function shaftCorrection(hand, feedback, yaw) {
  const { low, high, pinch } = hand
  const { wrist_yaw: wristYaw, wrist_roll: roll } = feedback.joints
  const angle = pinch.baseYaw + wristYaw
  const local = p => [Math.cos(angle) * p[0] + Math.sin(angle) * p[1],
    Math.cos(angle) * p[1] - Math.sin(angle) * p[0], p[2]]
  const axis = local(high.map((v, i) => v - low[i]))
  const change = Math.atan2(axis[1], axis[2])
  const [x, y, z] = local(low.map((v, i) => v - pinch.mapM[i]))
  const across = y * Math.cos(change) - z * Math.sin(change)
  const a = yaw + wristYaw
  return { roll: roll + change, residualM: Math.abs(axis[0]), offset: [x * Math.cos(a) - across * Math.sin(a),
    x * Math.sin(a) + across * Math.cos(a), y * Math.sin(change) + z * Math.cos(change)] }
}

// The pinch and the rim share one exposure. Use the completed fine dock to
// express their relative offset, even if the next odometry sample has drifted.
function insertTarget(observed, shaft, tcp, dock) {
  if (!dock || shaft?.status !== 'measured' || !(shaft.lowerWidthM > 0 && shaft.upperWidthM > shaft.lowerWidthM)) return
  const { pinch, lowerWidthM, upperWidthM } = shaft
  const angle = dock.yaw - pinch.baseYaw
  const dx = observed[0] - pinch.mapM[0], dy = observed[1] - pinch.mapM[1]
  const x = dock.x + tcp[0] * Math.cos(dock.yaw) - tcp[1] * Math.sin(dock.yaw)
  const y = dock.y + tcp[0] * Math.sin(dock.yaw) + tcp[1] * Math.cos(dock.yaw)
  const centre = [x + dx * Math.cos(angle) - dy * Math.sin(angle),
    y + dx * Math.sin(angle) + dy * Math.cos(angle), observed[2]]
  if (horizontalDistance(centre, observed) > upperWidthM) return
  // The hand camera sees the near wall of a short upright shaft at its narrow end.
  return [centre[0] + lowerWidthM / 2 * Math.cos(dock.yaw), centre[1] + lowerWidthM / 2 * Math.sin(dock.yaw), centre[2]]
}

// Separate a change of map heading from motion of the receiver. Only stationary
// features outside the part contribute to the rigid transform between images.
function sharedTurn(pairs, centre, shift, tolerance) {
  if (pairs.length < 3 || new Set(pairs.map(p => p.old)).size !== pairs.length) return false
  const mean = key => centre.map((_, i) => pairs.reduce((sum, p) => sum + p[key][i], 0) / pairs.length)
  const a = mean('now'), b = mean('old')
  let cross = 0, dot = 0
  for (const { now, old } of pairs) {
    const x = now[0] - a[0], y = now[1] - a[1]
    const u = old[0] - b[0], v = old[1] - b[1]
    cross += x * v - y * u
    dot += x * u + y * v
  }
  if (dot <= tolerance * tolerance * pairs.length) return false
  const angle = Math.atan2(cross, dot)
  const c = Math.cos(angle), s = Math.sin(angle)
  const agrees = (now, old) => {
    const x = now[0] - a[0], y = now[1] - a[1]
    return Math.hypot(b[0] + c * x - s * y - old[0], b[1] + s * x + c * y - old[1],
      b[2] + now[2] - a[2] - old[2]) < tolerance / 2
  }
  return pairs.every(({ now, old }) => agrees(now, old)) && agrees(centre, centre.map((v, i) => v + shift[i]))
}

function sharedShift(shift, load, frame, region, tolerance) {
  if (Math.hypot(...shift) <= tolerance) return true
  if (Math.hypot(...shift) > 2 * tolerance || !frame) return false
  // Check whether unrelated, stationary features moved by the same amount in the estimated map.
  const pairs = []
  let witnesses = 0
  for (const r of frame.regions) {
    if (r === region || !point(r.centreM) || !point(r.spanM) || r.clipped ||
        horizontalDistance(r.centreM, region.centreM) <= region.spanM[0]) continue
    const offset = p => Math.hypot(...p.centreM.map((v, i) => v - r.centreM[i] - shift[i]))
    const matches = load.frame.regions.filter(p => point(p.centreM) && point(p.spanM) && !p.clipped &&
      offset(p) < 2 * tolerance && Math.hypot(...p.spanM.map((v, i) => v - r.spanM[i])) < tolerance)
    if (matches.length !== 1) continue
    if (offset(matches[0]) < tolerance / 2) witnesses++
    pairs.push({ now: r.centreM, old: matches[0].centreM })
  }
  if (witnesses >= 2 && new Set(pairs.map(p => p.old)).size === pairs.length) return true
  return Number.isFinite(load.dockYawDelta) && sharedTurn(pairs, region.centreM, shift, tolerance)
}

function pairedTarget(region, target, load, frame) {
  if (!region?.upRims?.length || load?.operation !== 'lift') return
  if (!region.rimPair && region.horizontalAxis) {
    const matches = []
    for (const old of load.frame.regions) {
      if (!old.upRims?.length || !old.horizontalAxis || old.clipped) continue
      const agreement = Math.abs(old.horizontalAxis.reduce((sum, x, i) => sum + x * region.horizontalAxis[i], 0))
      if (agreement < .995) continue
      const rim = region.upRims.find(r => r.mapM === target)
      if (!rim) continue
      for (const other of old.upRims) {
        const shift = other.mapM.map((x, i) => x - target[i])
        const tolerance = Math.min(other.radiusM + rim.radiusM, other.uncertaintyM + rim.uncertaintyM)
        if (!sharedShift(shift, load, frame, region, tolerance) ||
            Math.hypot(...old.centreM.map((v, i) => v - region.centreM[i] - shift[i])) > tolerance ||
            Math.hypot(...[0, 2].map(i => old.spanM[i] - region.spanM[i])) > tolerance) continue
        matches.push([other.mapM[0], other.mapM[1], target[2]])
      }
    }
    if (matches.length === 1) return matches[0]
    return
  }
  if (!region.rimPair) return
  const pairs = load.frame.regions.filter(r => r.rimPair && !r.clipped)
  const matches = []
  for (const old of pairs) {
    if (Number.isFinite(load.dockYawDelta) &&
        Math.hypot(...[0, 2].map(i => old.spanM[i] - region.spanM[i])) >
          Math.min(...region.upRims.map(r => r.radiusM))) continue
    const same = region.upRims.map(r => old.upRims.find(p => sharedShift(p.mapM.map((v, i) => v - r.mapM[i]),
      load, frame, region, Math.min(p.radiusM + r.radiusM, p.uncertaintyM + r.uncertaintyM))))
    if (same.length !== 2 || !same.every(Boolean) || same[0] === same[1]) continue
    const shifts = same.map((p, i) => p.mapM.map((v, k) => v - region.upRims[i].mapM[k]))
    const residual = Math.hypot(...shifts[0].map((v, k) => v - shifts[1][k]))
    if (residual > Math.min(...same.map(p => p.radiusM)) / 2) continue
    const selected = region.upRims.findIndex(p => p.mapM === target)
    if (selected >= 0) matches.push(same[selected].mapM)
  }
  if (matches.length === 1) return matches[0]
}

// Correct only the displacement seen with the wheel and its receiver in one frame.
function dockedWheel(paired, load, region, observed) {
  if (!Number.isFinite(load.dockYawDelta)) return
  const rim = region.upRims.find(r => r.mapM === observed)
  const [x, y] = load.grasp
  const dx = paired[0] - x, dy = paired[1] - y
  const c = Math.cos(load.dockYawDelta), s = Math.sin(load.dockYawDelta)
  const target = [x + c * dx - s * dy, y + s * dx + c * dy, paired[2]]
  if (horizontalDistance(target, paired) <= rim?.radiusM) return target
}

function registration(region, load, frame) {
  if (!region?.rimPair || !load.pattern) return
  const source = load.pattern.rims.map(r => r.mapM)
  const receiver = region.upRims.map(r => pairedTarget(region, r.mapM, load, frame))
  if (!receiver.every(point)) return
  const span = ([a, b]) => horizontalDistance(a, b)
  const axis = ([a, b]) => Math.atan2(b[1] - a[1], b[0] - a[0])
  const midpoint = ([a, b]) => a.map((x, i) => (x + b[i]) / 2)
  const tolerance = Math.min(...[...region.upRims, ...load.pattern.rims].map(r => r.radiusM))
  if (Math.abs(span(source) - span(receiver)) > tolerance) return
  // Preserve the nearer of the two symmetric orientations of a hole pair.
  const delta = axis(receiver) - axis(source)
  const turn = Math.atan2(Math.sin(2 * delta), Math.cos(2 * delta)) / 2
  const [x, y] = midpoint(source).map((v, i) => v - load.grasp[i])
  return { source, receiver, target: midpoint(receiver), turn, yaw: load.pattern.yaw + turn,
    offset: [x * Math.cos(turn) - y * Math.sin(turn), x * Math.sin(turn) + y * Math.cos(turn), -load.belowM] }
}

function stations(target, self, offset, reach, heading) {
  const radial = Math.atan2(target[1] - self.y, target[0] - self.x)
  const headings = heading === undefined ? [0, 15, -15, 30, -30, 60, -60, 90, -90].map(d => radial + radians(d))
    : [radians(heading)]
  const stations = []
  for (const yaw of headings) {
    for (const fraction of [1, .8, .6]) {
      const extension = reach.lo + fraction * (reach.hi - reach.lo)
      const x = target[0] - Math.cos(yaw) * (offset + extension)
      const y = target[1] - Math.sin(yaw) * (offset + extension)
      stations.push({ x, y, yaw: wrap(yaw), extension, distance: Math.hypot(x - self.x, y - self.y) })
    }
  }
  return stations.sort((a, b) => a.distance - b.distance)
}

/**
 * Expand the requested stage to normal controls. No action is sent from this preview.
 * @param spec - one selected grasp or delivery.
 * @param context - camera, current hand, encoder limits, retained grip and motion settings.
 * @param preview - ordinary body preview including path checks.
 * @returns the first feasible block or the last failed preflight.
 */
export async function previewFit(spec, { frame, state, feedback, body, load, settings, approach, pickupDock, wheels }, preview) {
  const issue = fitIssue(spec, frame, state, feedback, load)
  if (issue) return issue
  const { operation } = spec
  const pick = taking(operation), park = operation === 'park', press = operation === 'press'
  if ((park && (spec.regionIndex !== undefined || !point(spec.pointM))) || (!park && spec.pointM !== undefined)
    || (spec.tipEnd !== undefined && operation !== 'stand') || (spec.rollDeg !== undefined && operation !== 'roll')
    || ((park || pick || operation === 'mate' || operation === 'stack') && spec.rimIndex !== undefined))
    return reject('Choose a measured region for pickup or contact, or just a supporting pointM for park.')
  const region = frame.regions?.[spec.regionIndex]
  if (!park && (!Number.isInteger(spec.regionIndex) || !region || region.clipped || !point(region.centreM) || !point(region.spanM)))
    return reject('Choose an unclipped region with measured centreM and spanM in the latest camera view.')
  if (press && (load.operation !== 'stand' || spec.rimIndex !== undefined ||
      (region.spanM[2] < region.spanM[1] && !raisedCap(region, frame.regions)) ||
      region.spanM[0] > load.belowM || !point(region.topM)))
    return reject('Press a protruding, upright screw head with a longer, tip-down shaft. Check the head and support.')
  if (!pick && !park && load.operation === 'stand' && frame.shaft?.status !== 'measured')
    return reject('No reliable tip measurement. Refresh the head or hand view. If the shaft stays unclear, park and regrasp.')
  if (!pick && !park && load.operation === 'stand' && frame.shaft.lowerWidthM > 1.5 * frame.shaft.upperWidthM)
    return reject('The wider end is down. Inspect the hand, park on a clear support and regrasp with the working end down.')
  const limits = Object.fromEntries(body.joints.map(j => [j.id, j.limits]))
  const tcp = feedback.tcpInBase?.p
  if (!point(tcp) || ![state.self?.x, state.self?.y, state.self?.yawDeg, feedback.joints?.reach, feedback.joints?.lift].every(Number.isFinite))
    return reject('Read the current base and pinch point before planning.')
  const offset = tcp[0] - feedback.joints.reach, liftOffset = tcp[2] - feedback.joints.lift
  const { clearanceM, toleranceM, releaseGapM, dwellS } = settings
  const support = park && supportedPoint(frame, spec.pointM, load.footprintM, releaseGapM + toleranceM)
  if (park && !support)
    return reject(`Choose a clear pointM at supportPatch.zM, at least ${Math.ceil(load.footprintM * 1000)} mm inside every visible edge. Check nearby parts.`)
  if (operation === 'seat' && load.operation === 'lift' && !region.upRims?.length)
    return reject('No upward rim measured here. Preserve the pose, clear the view and inspect the receiver again.')
  if (operation === 'stack' && (load.operation !== 'lift' || !point(region.topM) ||
      region.spanM[2] > region.spanM[1] / 8 || load.belowM > load.footprintM / 8 ||
      Math.min(...region.spanM.slice(0, 2)) < load.footprintM))
    return reject('Stack only a thin plate on a complete, broad and level face.')
  const match = operation === 'mate' && registration(region, load, frame)
  if (operation === 'mate' && !match)
    return reject('Need a lifted pair and a consistent receiver pair of matching spacing before and after pickup.')
  const observed = match ? match.target : pick ? region.centreM : park ? support : press || operation === 'stack' ? region.topM : receiver(spec, region)
  if (!point(observed)) return reject('Choose a visible upRims index or an unambiguous upper face.')
  // When both rims agree across views, use the separation measured with the part before lifting it.
  const paired = !pick && !match && pairedTarget(region, observed, load, frame)
  if (operation === 'seat' && Number.isFinite(load?.dockYawDelta) && !paired)
    return reject('No matching wheel rim across the pickup. Keep the grasp and refresh the view before seating.')
  const inserted = operation === 'seat' && load?.operation === 'stand' && insertTarget(observed, frame.shaft, tcp, pickupDock)
  const registered = paired && dockedWheel(paired, load, region, observed)
  const target = registered || paired || inserted || observed
  const lift = (z, fine = false) => ({ action: 'set_lift', metres: z - liftOffset, ...(fine && { toleranceM }) })
  const extend = metres => ({ action: 'extend', metres, toleranceM })
  const wrist = (axis, radians) => ({ action: 'turn_wrist', axis, radians })
  const grip = mode => ({ action: 'gripper', mode, expect: mode === 'open' ? 'empty' : 'holding' })
  const dock = (x, y, yaw) => ({ action: 'navigate', x, y, yaw, alignment: 'fine' })
  let failure
  const choices = stations(target, state.self, offset, limits.reach, spec.headingDeg)
  if (Number.isFinite(approach) && spec.headingDeg === undefined)
    choices.unshift(...stations(target, state.self, offset, limits.reach, approach).slice(0, 1))
  for (const { yaw, extension } of choices) {
    const geometry = pick ? pickup(spec, region, yaw, frame, state, feedback, body.joints) : load
    if (geometry.feasible === false) return geometry
    if (operation === 'roll' && wheels) {
      const sides = wheels.map(([x, y]) => (y - geometry.grasp[1]) * Math.cos(geometry.pickYaw)
        - (x - geometry.grasp[0]) * Math.sin(geometry.pickYaw))
      if (sides.some(v => Math.abs(v) <= releaseGapM) || sides[0] * sides[1] <= 0)
        return reject('The wheel centres disagree about the lower side. Reinspect both wheels and the car body together.')
      geometry.wristRoll = -Math.sign(sides[0]) * Math.PI / 2
    }
    const below = park && geometry.flatBelowM ? geometry.flatBelowM : geometry.belowM
    const correction = !pick && !park && frame.shaft?.status === 'measured' ? shaftCorrection(frame.shaft, feedback, yaw) : undefined
    if (correction && correction.residualM > geometry.belowM)
      return reject('The shaft leans along the roll axis. Park on an open support and regrasp across the shaft.')
    if (correction && (correction.roll < limits.wrist_roll.lo || correction.roll > limits.wrist_roll.hi))
      return reject('The measured upright correction exceeds the roll limits. Set down and regrasp.')
    const offsetM = correction?.offset ?? match?.offset ?? [0, 0, -below]
    const destination = pick ? geometry.grasp : target.map((v, i) => v - offsetM[i] + (i === 2 ? releaseGapM : 0))
    const [x, y, z] = destination
    const travel = Math.min(limits.lift.hi + liftOffset, Math.max(tcp[2], z + clearanceM))
    if (z - liftOffset < limits.lift.lo || z + geometry.belowM > travel)
      return reject('Insufficient lift clearance for the measured grasp. Choose a different grasp or support.')
    const actions = [lift(travel), extend(limits.reach.lo)]
    if (pick) actions.push(grip('open'), wrist('wrist_roll', 0), wrist('wrist_yaw', geometry.wristYaw))
    if (park && geometry.flatBelowM) actions.push(wrist('wrist_roll', 0))
    // The same-frame displacement is valid for an off-centre grasp only if we
    // also cancel the change in base heading between pickup and delivery.
    if (!pick && Number.isFinite(load.pickYaw)) actions.push(wrist('wrist_yaw', wrap((match ? match.yaw : load.pickYaw) - yaw)))
    if (correction) actions.push(wrist('wrist_roll', correction.roll))
    actions.push(dock(x - Math.cos(yaw) * (offset + extension), y - Math.sin(yaw) * (offset + extension), yaw),
      extend(extension), { ...lift(z, true), ...(press && { holdS: dwellS }) })
    if (operation === 'stand' && region.restingAxis?.thinEnd === spec.tipEnd && geometry.wristRoll &&
        body.controls.turn_wrist?.alignShaft) {
      actions.push({ ...wrist('wrist_yaw', geometry.wristYaw), alignShaft: geometry.wristRoll > 0 ? 'wideLeft' : 'wideRight' })
    }
    if (!press) actions.push(grip(pick ? 'close' : 'open'))
    actions.push(lift(travel))
    if (pick && geometry.wristRoll) actions.push(wrist('wrist_roll', geometry.wristRoll))
    actions.push(extend(limits.reach.lo))
    if (park && Number.isFinite(approach) && travel > target[2] + clearanceM)
      actions.push(lift(target[2] + clearanceM))
    const home = dock(state.self.x, state.self.y, radians(state.self.yawDeg))
    const checked = await preview([...actions, home])
    if (checked.feasible) actions.push(home)
    const result = checked.feasible ? checked : await preview(actions)
    if (!result.feasible) { failure = result; continue }
    return { ...result, actions, fit: { operation, targetM: target, pinchM: destination, pick,
      ...(inserted && { observedM: observed, pickupDock }),
      ...(paired && { pairedWithStep: load.frame.step, reobservedM: observed }),
      ...(registered && { measuredRimM: paired, dockYawDelta: load.dockYawDelta }),
      ...(match && { registration: match }),
      ...(correction && { measuredTipCorrection: correction }),
      ...(pick && { load: geometry }), check: pick ? 'Verify identity and orientation after lift. Observe the receiver again before placing.'
        : press ? 'Check the head and part after withdrawing. Dwell does not confirm fastening.'
        : 'Verify support at a later exposure and measure alignment separately.' } }
  }
  return failure
}
