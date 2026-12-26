/** Compile map-frame pick, turn and place requests using the live Ego motion vocabulary. */
const rad = degrees => degrees * Math.PI / 180
const has = (field, ...values) => values.every(value => field?.enum?.includes(value))
const point = p => p?.length === 3 && p.every(Number.isFinite)
const rejected = reason => ({ feasible: false, reason })

/** Determine which control sequence can be expressed before offering a transfer. */
export function motionProfile(body, settings) {
  const positive = x => Number.isFinite(x) && x > 0
  if (!Array.isArray(settings?.depthsM) || !settings.depthsM.length || !settings.depthsM.every(positive)
      || !positive(settings.approachDeg) || settings.approachDeg >= 90
      || !Number.isSafeInteger(settings.maxPreviews) || settings.maxPreviews < 1
      || !['viewDistanceM', 'retractM', 'tiltSeconds', 'dwellSeconds'].every(k => positive(settings[k])))
    throw new Error('Set positive motion depthsM, approachDeg below 90, integer maxPreviews, viewDistanceM, retractM, tiltSeconds and dwellSeconds.')
  const { navigate, gripper, move_tcp: pose, set_lift, extend, turn_wrist: wrist } = body.controls
  if (!navigate?.x || !navigate.y || !navigate.yaw || !has(navigate.alignment, 'fine')
      || !has(gripper?.expect, 'holding', 'empty') || !has(gripper.mode, 'open', 'close')) return
  if (set_lift?.metres && extend?.metres && wrist?.radians && has(wrist.axis, 'wrist_roll', 'wrist_yaw')
      && !gripper.arm && ['reach', 'lift', 'wrist_roll', 'wrist_yaw'].every(id => body.joints.some(j => j.id === id && j.limits)))
    return { kind: 'slide' }
  const arms = body.arms.filter(arm => has(pose?.arm, arm) && has(gripper.arm, arm))
  if (arms.length && has(pose.frame, 'base') && pose.position?.length === 3 && pose.orientation?.length === 4)
    return { kind: 'pose', arms, settings, timed: pose.durationS && pose.holdS }
}

/** Read the selected hand, keeping the single-hand feedback format for unlabelled grippers. */
export function handFor(feedback, arm) {
  const hands = feedback.grippers ?? {}
  return arm ? hands[arm + '_link6'] : Object.values(hands)[0]
}

const wrap = degrees => degrees - 360 * Math.floor((degrees + 180) / 360)
const clean = value => value === 0 ? 0 : value

function compose([w,x,y,z], [a,b,c,d]) {
  return [w*a-x*b-y*c-z*d, w*b+x*a+y*d-z*c, w*c-x*d+y*a+z*b, w*d+x*c-y*b+z*a]
}

// Keep the pitch fixed in the grasp frame while the base turns under the load.
function orientation(yaw, roll, pitch, grasp) {
  const [a,b,c,d] = [yaw, roll, -pitch, grasp].map(deg => rad(deg)/2)
  return [[Math.cos(a),0,0,Math.sin(a)], [Math.cos(b),Math.sin(b),0,0],
    [Math.cos(c),0,Math.sin(c),0], [Math.cos(d),0,0,Math.sin(d)], [0,1,0,0]]
    .reduce(compose).map(clean)
}

function dock(p, heading, depth, lateral) {
  const yaw = rad(heading), c = Math.cos(yaw), s = Math.sin(yaw)
  return { action: 'navigate', x: clean(p[0]-depth*c+lateral*s), y: clean(p[1]-depth*s-lateral*c),
    yaw: clean(yaw), alignment: 'fine' }
}

// Rank the nearest edges first. Only the live navigation preview decides clearance.
function stations(p, intent, lateral, depths, keepAxis) {
  const { heading, lane, fixedHeading, support } = intent
  const offsets = lane || fixedHeading ? [0] : keepAxis ? [0,180] : [0,180,-90,90]
  return offsets.flatMap(offset => {
    const angle = wrap(heading + offset)
    const forward = [Math.cos(rad(angle)), Math.sin(rad(angle))]
    const distance = q => forward.reduce((sum,v,i) => sum + v*(p[i]-q[i]), 0)
    const inset = support ? distance(forward.map((v,i) => (v > 0 ? support.lo : support.hi)[i])) : 0
    return (lane ? [distance(lane)] : depths).filter(d => d > 0).map((depth, index) => ({
      angle, depth, inset, index, sign: offset === 180 ? -1 : 1, nav: dock(p, angle, depth, lateral),
    }))
  })
}

function routes(intent, hands, settings, roll) {
  const pairs = []
  for (const { arm, lateral } of hands) {
    const starts = stations(intent.source, intent, lateral, settings.depthsM, Boolean(roll))
    const ends = stations(intent.target, intent, lateral, settings.depthsM, false)
    for (const from of starts) for (const to of ends) {
      const tilt = from.sign * roll
      const delta = wrap(intent.turnDeg + from.angle - to.angle)
      const opposite = tilt && Math.sign(tilt) !== Math.sign(lateral)
      pairs.push({ arm, lateral, from, to, tilt, delta, opposite })
    }
  }
  return pairs.sort((a,b) => Number(a.opposite) - Number(b.opposite)
    || Math.abs(a.delta) - Math.abs(b.delta)
    || (a.from.inset+a.to.inset) - (b.from.inset+b.to.inset)
    || (a.from.index+a.to.index) - (b.from.index+b.to.index))
}

function compile(intent, route, settings, pitch, grasp) {
  const { source, target, clearance, heading, flip, tipDeg, liftAfterTip, view, stage, test } = intent
  const { arm, lateral, from, to, tilt, delta } = route
  const depth = from.depth
  const grip = (mode, expect) => ({ action: 'gripper', arm, mode, expect })
  const move = (d, z, orientation, durationS, holdS) => ({ action: 'move_tcp', frame: 'base', arm,
    position: [d, lateral, z], orientation, ...(durationS && { durationS }), ...(holdS && { holdS }) })
  const start = orientation(0, -tilt/2, pitch, grasp)
  const finish = orientation(delta, flip ? tilt/2 : -tilt/2, pitch, grasp)
  const approach = move(depth, clearance, start)
  const acquire = [grip('open','empty'), from.nav, approach, move(depth, source[2], start), grip('close','holding')]
  const release = (p, station, q) => [station.nav, move(station.depth, clearance, q), move(station.depth, p[2], q),
    grip('open','empty'), move(station.depth, clearance, q), ...(view ? [
      move(Math.min(settings.retractM, station.depth), clearance, orientation(0, 0, 0, 0)),
      dock(view, heading, settings.viewDistanceM, 0)] : [])]
  const carry = []
  const tipped = orientation(0, tilt/2, pitch, grasp)
  if (tipDeg) {
    const low = source[2] + 0.012
    const half = settings.tiltSeconds / 2
    carry.push(move(depth, low, start, half), move(depth, low, orientation(0, 0, pitch, grasp), half),
      move(depth, low, tipped, half, settings.dwellSeconds),
      move(depth, low + Math.max(liftAfterTip, 0.045), tipped, half),
      move(depth, clearance, start, settings.tiltSeconds))
  } else {
    carry.push(approach)
    if (flip) carry.push(move(depth, clearance, tipped, settings.tiltSeconds))
  }
  carry.push(...release(target, to, finish))
  if (!test) return { actions: [...acquire, ...carry], arm }
  acquire.push(move(depth, source[2] + 0.04, start, settings.tiltSeconds / 2))
  const restore = [move(depth, source[2], start), grip('open','empty'), approach]
  const clearTile = [approach, ...release(stage, { depth, nav: dock(stage, from.angle, depth, lateral) }, start)]
  return { actions: acquire, arm, carry, restore, clearTile }
}

/** Check both stations independently and certify the combined navigation and IK before picking up a load. */
export async function previewCartesian(intent, profile, feedback, preview) {
  const { settings, arms, timed } = profile
  const roll = intent.tipDeg || (intent.flip ? 180 : 0)
  if (roll && !timed) return rejected('Controlled rotation needs timed motion. Use a supported grasp or reobserve.')
  const hands = arms.filter(arm => point(feedback.tcpInBase?.[arm]?.p) && handFor(feedback, arm)?.holding === false)
    .map(arm => ({ arm, lateral: feedback.tcpInBase[arm].p[1] }))
  if (!hands.length) return rejected('Observe an empty hand and its measured base-frame TCP before planning.')
  const navigation = new Map()
  const failedStarts = new Set()
  let failure, attempts = 0
  async function reachable(station) {
    if (!navigation.has(station)) {
      const check = await preview([station.nav])
      navigation.set(station, check.feasible)
      if (!check.feasible) failure ??= check
    }
    return navigation.get(station)
  }
  search: for (const route of routes(intent, hands, settings, roll)) {
    if (!await reachable(route.from) || !await reachable(route.to)) continue
    const vertical = [...new Set([-route.delta/2, 0, 90, 180])].map(grasp => [0, grasp])
    const tilted = [[settings.approachDeg,90], [settings.approachDeg,0]]
    for (const [pitch, grasp] of roll ? [...tilted, ...vertical] : [...vertical, ...tilted]) {
      const plan = compile(intent, route, settings, pitch, grasp)
      const block = plan.carry ? [...plan.actions, ...plan.carry] : plan.actions
      const nextDock = block.indexOf(route.to.nav)
      const startKey = JSON.stringify(block.slice(0, nextDock))
      if (failedStarts.has(startKey)) continue
      if (++attempts > settings.maxPreviews) break search
      const check = await preview(block)
      if (check.feasible) {
        if (!plan.carry) return { ...check, ...plan }
        const lift = await preview(plan.actions)
        return lift.feasible ? { ...lift, ...plan } : lift
      }
      if (check.actionIndex <= nextDock) failedStarts.add(startKey)
      if (!failure || check.actionIndex > failure.actionIndex) failure = check
      if (block[check.actionIndex-1]?.action === 'navigate') break
    }
  }
  return rejected('No checked path for this grasp, rotation and release. ' + (failure?.reason ?? 'Change the approach lane.'))
}
