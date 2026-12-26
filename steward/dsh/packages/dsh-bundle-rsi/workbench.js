/** Toy workbench choices from anonymous RGB-D regions. Each proposal is one ordinary body block. */
import { frameIssue } from './assembly-plan.js'
import { previewFit, pressReview, raisedCap } from './fit.js'

const refuse = reason => ({ feasible: false, reason })
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1])
const dot = (a, b) => a[0] * b[0] + a[1] * b[1]
const xy = (u, x, v, y) => [x * u[0] + y * v[0], x * u[1] + y * v[1]]
const degrees = a => a * 180 / Math.PI
const nearest = (items, p) => items.slice().sort((a, b) => dist(a.centreM, p) - dist(b.centreM, p))[0]
const unique = items => items.length === 1 ? items[0] : undefined
const short = r => r.spanM[0] < .035 && r.spanM[1] < .025 && r.rgb[0] > 60
const tall = r => r.spanM[2] > Math.max(r.spanM[0], r.spanM[1])
const tip = r => r.ends[0].rgb[2] > r.ends[1].rgb[2] ? 0 : 1
const local = (r, p) => dist(r.centreM, p) < r.spanM[0] / 2
const inside = (patch, p, margin = 0) => patch.outlineXYM.every(([x, y], i, polygon) => {
  const [u, v] = polygon[(i + 1) % polygon.length]
  return (u - x) * (p[1] - y) - (v - y) * (p[0] - x) >= margin * Math.hypot(u - x, v - y)
})

/** The model chooses a kit and one operation. Each continuation requires a new Execute decision. */
export const workField = { type: 'object', additionalProperties: false,
  description: 'One measured workbench operation. First Observe wide_camera, visit the kit, then use current head views. Each Execute returns a new work report and may preflight one continuation, including a screw pickup for the same part. Check the target before approval.',
  properties: {
    kit: { type: 'string', required: true, enum: ['car', 'plane'], description: 'Destination kit for visit or driver. Current kit otherwise.' },
    operation: { type: 'string', required: true, enum: ['visit', 'driver', 'turn', 'wheel', 'wing', 'brace', 'gear', 'fasten'],
      description: 'Visit a bench, bring the shared driver, turn a body, fit one loose part, brace an attached wing using both flat instruction boards before inversion, or fasten one free site and park the driver.' },
    rollDeg: { type: 'number', description: 'Required for turn. Use 180° to reverse faces or 90° for a car quarter turn. For a sideways car with wheels fitted, the preview selects the sign to lower the wheels.' },
    regionIndex: { type: 'integer', description: 'Optional current source index to disambiguate a part, or a loose screw for fasten.' },
    rimIndex: { type: 'integer', description: 'Optional visible receiver rim index to start wheel or fasten.' },
  },
}

function shape(r) {
  const [red, green, blue] = r.rgb
  const [length, width, height] = r.spanM
  if (length > .09) {
    if (blue > 1.5 * red && blue > 1.25 * green) return 'car'
    if (red > 3 * green && red > 3 * blue) return 'wing'
    if (green > 2 * blue && red > 1.1 * green && red < 1.5 * green) return 'plane'
    if (red > 1.5 * green && green > 2 * blue && r.ends?.length === 2 && length > width * 2) return 'driver'
  }
  if (length < .09 && length > .055 && width < length * .65 && height < length / 2 && red > 80 && blue >= red) return 'gear'
  if (length > .035 && length < .065 && width > length * .55 && height < width && Math.max(...r.rgb) < 55) return 'wheel'
  if (short(r) && r.topM) return 'screw'
}

function tables(frame) {
  return frame.regions.flatMap(r => r.supportPatch ? [r.supportPatch] : [])
}

// The shared aisle is parallel to the line between the two work surfaces.
function layout(frame, self, aisle) {
  const patches = tables(frame)
  if (patches.length !== 2) return
  const range = (patch, axis) => {
    const values = patch.outlineXYM.map(p => dot(p, axis))
    return [Math.min(...values), Math.max(...values)]
  }
  const middle = (patch, axis) => range(patch, axis).reduce((a, b) => (a + b) / 2)
  const centres = patches.map(p => [middle(p, [1, 0]), middle(p, [0, 1])])
  const [a, b] = centres
  const width = dist(a, b)
  if (!(width > 0)) return
  let u = b.map((x, i) => (x - a[i]) / width)
  let v = [-u[1], u[0]]
  if (dot([self.x, self.y], v) > dot(a, v)) {
    u = u.map(x => -x)
    v = v.map(x => -x)
  }
  const front = Math.min(...patches.map(p => range(p, v)[0])) - aisle
  const result = { u, v, front, yaw: Math.atan2(v[1], v[0]) }
  for (const kit of ['car', 'plane']) {
    const body = unique(frame.regions.filter(r => r.spanM && !r.clipped && shape(r) === kit))
    const patch = body && unique(patches.filter(p => inside(p, body.centreM)))
    if (!patch) return
    const centre = middle(patch, u)
    const target = centre + (dot(body.centreM, u) - centre) / 5
    result[kit] = { at: xy(u, target, v, front), z: patch.zM, centre }
    if (kit === 'plane') {
      const left = range(patch, u)[0] - aisle * 1.25
      result.side = { at: xy(u, left, v, middle(patch, v) + aisle / 4), z: patch.zM,
        corner: xy(u, left, v, front), yaw: Math.atan2(u[1], u[0]) }
      result.boards = { at: xy(u, centre, v, front - aisle * .6), z: patch.zM }
    }
  }
  if (dist(result.car.at, result.plane.at) > width / 2) return result
}

function tableView(frame, kit, settings, anchor) {
  const measured = frame.regions.filter(r => !r.clipped && r.centreM && r.spanM)
  const body = unique(measured.filter(r => shape(r) === kit))
  const at = anchor ?? body?.centreM
  const patch = at ? unique(tables(frame).filter(p => inside(p, at))) : unique(tables(frame))
  if (!patch) return
  const pieces = measured.filter(r => inside(patch, r.centreM) && r.centreM[2] >= patch.zM)
  const all = kind => pieces.filter(r => shape(r) === kind)
  const raised = r => r.centreM[2] - patch.zM > settings.partRiseM
  const wheels = all('wheel')
  const screws = all('screw')
  const seated = wheels.filter(r => raised(r) && body && local(body, r.centreM))
  const wing = unique(all('wing')), gear = unique(all('gear'))
  const panel = [gear, wing].find(r => r && raised(r) && body && local(body, r.centreM))
  const heads = screws.filter(raised)
  const standing = heads.filter(r => tall(r) || raisedCap(r, panel ? [panel] : seated))
  const stock = screws.filter(r => !raised(r) && (r.restingAxis || tall(r)))
  const loose = wheels.filter(r => !raised(r) && body && !local(body, r.centreM) && r.spanM[1] > r.spanM[0] * .65)
  const driver = unique(all('driver'))
  return { patch, body, pieces, loose, wing, gear, seated, panel, heads, standing, driver, stock }
}

function describe(view, kit, frame) {
  if (!view) return { kit, observationStep: frame.step, status: 'Inspect both body and support in the same view.' }
  const { body, driver, loose, seated, stock, standing, wing, gear, panel } = view
  const part = r => r && ({ index: r.regionIndex, centreM: r.centreM, visibleRims: r.upRims?.length ?? 0,
    ...(r.rimPair && { pairSpacingM: r.rimPair.spacingM }) })
  return { kit, observationStep: frame.step, body: part(body) ?? null, driver: part(driver) ?? null,
    ...(kit === 'car' ? { looseWheels: loose.map(r => r.regionIndex), raisedWheels: seated.map(part) }
      : { wing: part(wing) ?? null, gear: part(gear) ?? null, raisedPanel: panel ? shape(panel) : null }),
    looseScrews: stock.map(r => r.regionIndex), standingHeads: standing.map(part), fastening: 'unverified' }
}

// A tall shaft outside the panel cannot be the head occupying its remaining hole.
function displaced(head, panel) {
  if (!head || !panel?.horizontalAxis || !tall(head)) return false
  const [x, y] = panel.horizontalAxis
  const axis = [-y, x]
  const offset = dot(axis, head.centreM) - dot(axis, panel.centreM)
  return Math.abs(offset) > (panel.spanM[1] + head.spanM[0]) / 2
}

function nextOperation(view, input) {
  if (!view?.body) return
  const { body, driver, seated, heads, standing, loose, panel, wing } = view
  const { kit, operation } = input
  const suggest = (operation, check, extra) => ({ kit, operation, ...extra, check })
  const rims = body.upRims?.length ?? 0
  if (!driver && operation !== 'driver' && (rims || panel || seated.length))
    return suggest('driver', 'No driver in view. Bring it here before handling parts if the tool is on the other bench.')
  if (!driver) return
  if (displaced(unique(standing), panel))
    return suggest('fasten', 'A loose shaft is outside the panel. Check the open rim and recover the loose screw. Do not press.')
  if (standing.length === 1) return suggest('fasten', 'Inspect the standing head. Use the driver without adding another screw.')
  if (kit === 'car') {
    if (seated.some(wheel => !heads.some(h => local(wheel, h.topM))))
      return suggest('fasten', 'Check wheel alignment and the absence of any head before inserting one screw.')
    if (loose.length && rims) return suggest('wheel', 'Confirm the previous wheel, if any, and the open body rim.')
    if (seated.length === 2 && heads.length === 2 && !rims)
      return suggest('turn', 'Only after checking both heads on this side. Verify completion of the other side before turning upright.',
        { rollDeg: loose.length ? 180 : 90 })
  } else {
    if (panel?.upRims?.length) return suggest('fasten', 'Check the raised panel and use one open hole at a time.')
    if (panel === wing && wing && heads.length === 2 && operation === 'fasten')
      return suggest('brace', 'Check both wing heads before preparing supports for inversion.')
    if (rims === 2 && wing?.rimPair && !panel)
      return suggest('wing', 'Confirm the wing is loose and both mounting pairs are visible.')
    if (rims === 2 && operation === 'turn' && !panel)
      return suggest('gear', 'Check that the belly is exposed. Inspect the mounting pair from the side.')
  }
}

// Offer a screw pickup on this part only. Repressing and changing parts remain explicit choices.
function canOfferScrew(work, view, review) {
  if (work.consider?.operation !== 'fasten' || !view.driver || view.standing.length || !view.stock.length) return false
  if (work.completedStage === 'seat')
    return work.raisedPart && (work.kit === 'car' || (work.raisedPanel === work.operation && work.visibleRims === 2))
  if (work.completedStage !== 'park' || work.operation !== 'fasten' || work.missingHead ||
      view.panel?.upRims?.length !== 1 || review?.status !== 'measured' ||
      review.supportRegionIndex !== view.panel.regionIndex) return false
  const head = unique(view.heads)
  return !!head && review.headRegionIndex === head.regionIndex && review.headDropMm > head.spanM[2] * 1000
}

function transit(route, kit, state, feedback, body, fit) {
  const limits = Object.fromEntries(body.joints.map(j => [j.id, j.limits]))
  const { front, u, v, yaw } = route
  const { at, z, corner } = route[kit]
  const here = [state.self.x, state.self.y]
  const retreat = xy(u, dot(here, u), v, front)
  const dock = ([x, y], heading = yaw) => ({ action: 'navigate', x, y, yaw: heading, alignment: 'fine' })
  return [
    { action: 'set_lift', metres: Math.min(limits.lift.hi, Math.max(feedback.joints.lift, z + fit.clearanceM)), toleranceM: fit.toleranceM },
    { action: 'extend', metres: limits.reach.lo, toleranceM: fit.toleranceM },
    ...(kit === 'inspect' || dot(here, v) < front + fit.releaseGapM || dist(at, retreat) < fit.clearanceM ? [] : [dock(retreat)]),
    ...(corner && dist(corner, here) > fit.clearanceM ? [dock(corner)] : []),
    dock(at, route[kit].yaw),
  ]
}

function sideRoute(route, clearance) {
  const shift = point => point.map((v, i) => v + clearance * route.u[i])
  return { ...route, side: { ...route.side, at: shift(route.side.at), corner: shift(route.side.corner) } }
}

function outsideApproach(point, route, self, feedback, body) {
  const reach = body.joints.find(j => j.id === 'reach').limits.hi
  const offset = feedback.tcpInBase?.p?.[0] - feedback.joints?.reach
  if (!Number.isFinite(offset)) return
  if (dot(point, route.u) <= route.car.centre || dot(point, route.v) - route.front <= offset + reach) return
  return degrees(Math.atan2(point[1] - self.y, point[0] - self.x)) + 90
}

function inspection(route, kit, self, site, aisle) {
  const here = [self.x, self.y]
  const side = kit === 'plane' && dist(here, route.side.at) < aisle
  const axis = side ? route.v : route.u
  const delta = dot(site.point, axis) - dot(here, axis)
  const offset = (delta > 0 ? 1 : -1) * aisle / 4
  const at = here.map((v, i) => v + offset * axis[i])
  return { ...route, inspect: { at, z: route[kit].z, yaw: side ? route.side.yaw : route.yaw } }
}

function clearPoint(view, size, preferred, ignore) {
  const { patch, pieces } = view
  const free = p => inside(patch, p, size) && pieces.every(r => r === ignore ||
    dist(p, r.centreM) > size + Math.hypot(...r.spanM.slice(0, 2)) / 2)
  if (free(preferred)) return [...preferred.slice(0, 2), patch.zM]
  for (const radius of [size / 2, size, size * 1.5, size * 2]) {
    for (let i = 0; i < 12; i++) {
      const a = Math.PI * i / 6
      const p = [preferred[0] + radius * Math.cos(a), preferred[1] + radius * Math.sin(a)]
      if (free(p)) return [...p, patch.zM]
    }
  }
}

function selectSite(view, kit, input, previous) {
  if (kit === 'car') {
    const free = view.seated.filter(r => !view.heads.some(h => local(r, h.topM)))
    const wheel = previous ? nearest(free, previous.point) : unique(free)
    if (wheel?.topM && (!previous || local(wheel, previous.point))) return { part: wheel, point: wheel.topM }
  } else if (view.panel?.upRims?.length) {
    const panel = view.panel
    const rims = panel.upRims.map((r, i) => ({ part: panel, point: r.mapM, rimIndex: i }))
    if (previous) {
      const target = rims.sort((a, b) => dist(a.point, previous.point) - dist(b.point, previous.point))[0]
      if (dist(target.point, previous.point) < panel.spanM[1] / 2) return target
    } else if (input.rimIndex !== undefined) return rims[input.rimIndex]
    else return rims.sort((a, b) => a.point[2] - b.point[2] || b.point[1] - a.point[1])[0]
  }
}

function measuredSite(point, width, body) {
  return { point, width, ...(body && { origin: body.centreM }) }
}

function sameSite(point, site, body) {
  const drift = dist(point, site.point)
  if (drift < site.width) return true
  if (!body || !site.origin || drift >= 2 * site.width) return false
  const predicted = site.point.map((value, i) => value + body.centreM[i] - site.origin[i])
  return dist(point, predicted) < site.width / 2
}

function choice(view, input, before, context) {
  const { kit, operation, regionIndex, rollDeg } = input
  const { route, load, frame, settings, state } = context
  const { stage, site, origin, rest } = before ?? {}
  const pick = options => regionIndex === undefined ? options[0] : options.find(r => r.regionIndex === regionIndex)
  const go = (destination, stage) => ({ stage, destination })
  const move = (stage, operation, region, args, carry) => ({
    stage, fit: { operation, observationStep: frame.step, ...(region && { regionIndex: region.regionIndex }), ...args }, ...carry,
  })
  const done = report => ({ done: true, report })
  const missing = reason => ({ reason })
  if (operation === 'visit') return stage ? done({ reached: !!view?.body }) : go(kit, 'visit')
  if (operation === 'brace' && kit === 'plane' && !stage && route) return go('boards', 'inspect')
  if (operation === 'gear' && kit === 'plane' && !stage && route &&
      dist([state.self.x, state.self.y], route.side.at) > settings.partRiseM) return go('side', 'inspect')
  const other = kit === 'plane' ? 'car' : 'plane'
  if (operation === 'driver' && !stage) {
    if (view?.driver && view.body) return missing('Driver visible on this bench. Inspect the tool and select the next part.')
    if (load?.operation === 'stand' && load.flatBelowM && load.belowM > settings.partRiseM)
      return go(kit, 'carry')
    if (!view?.driver) return go(other, 'collect')
  }
  if (!view) return missing('Need the active tabletop and part together. Inspect the head camera from the aisle.')
  const { body, patch, driver, loose, wing, gear, stock, standing } = view
  if (stage === 'take' && origin) {
    const stayed = view.pieces.some(r => shape(r) === origin.kind &&
      dist(r.centreM, origin.at) < origin.width / 2 && Math.abs(r.centreM[2] - origin.at[2]) < origin.width / 2)
    if (stayed) return missing('The intended part is still at the pickup. Inspect for a different grasped object before moving it.')
  }
  const take = (how, region, args, extra) => move('take', how, region, args, {
    origin: { kind: shape(region), at: region.centreM, width: region.spanM[1] }, ...extra,
  })
  const park = pointM => pointM ? move('park', 'park', null, { pointM }) : missing('No measured clear landing area. Inspect the support from another view.')
  if (operation === 'driver') {
    if (stage === 'park') return done({ driverVisible: !!driver })
    if (stage === 'take') return go(kit, 'carry')
    if (stage === 'carry') {
      if (!body || !load || !route) return missing('Check the load and destination table before putting down the tool.')
      const { u, v } = route
      const middle = dot(route[kit].at, u)
      const edge = Math.min(...patch.outlineXYM.map(p => dot(p, v)))
      const preferred = kit === 'car' ? xy(u, middle - load.footprintM, v, edge + load.footprintM * 2)
        : xy(u, route.plane.centre + load.footprintM * 2, v, edge + load.footprintM * 5)
      return park(clearPoint(view, load.footprintM, preferred))
    }
    if (!driver) return missing('No isolated two-ended driver at this station. Inspect both tables before travelling.')
    return take('stand', driver, { tipEnd: tip(driver) })
  }
  const boards = view.pieces.filter(r => r.topM && r.spanM[1] > .2 && r.spanM[2] < r.spanM[1] / 12)
  if (operation === 'brace' && kit === 'plane') {
    if (!route || !body || !wing) return missing('Inspect both flat boards and the attached wing from the aisle.')
    if (stage === 'stack') return done({ supportTopM: unique(boards)?.topM ?? null })
    if (stage === 'first') return move('placed', 'park', null, { pointM: [...rest, patch.zM] }, { rest })
    if (stage === 'second') {
      const first = unique(boards.filter(r => local(r, rest)))
      return first ? move('stack', 'stack', first) : missing('Recheck the supporting plate before stacking.')
    }
    if (stage === 'placed') {
      const second = unique(boards.filter(r => !local(r, rest)))
      if (!second || !boards.some(r => local(r, rest))) return missing('Inspect both plates before picking up the second.')
      return move('second', 'lift', second, {}, { rest })
    }
    if (boards.length !== 2 || !local(wing, body.centreM) || wing.upRims?.length)
      return missing('Check both wing screws and both complete boards first.')
    const first = nearest(boards, body.centreM)
    const point = first.topM.slice(0, 2).map((x, i) => x + route.v[i] * Math.max(...first.spanM.slice(0, 2)))
    if (!inside(patch, point, Math.hypot(...first.spanM.slice(0, 2)) / 2) || local(wing, point))
      return missing('Need a broad free surface beside the wing.')
    return move('first', 'lift', first, {}, { rest: point })
  }
  if (operation === 'turn') {
    if (stage === 'park') {
      const edges = kit === 'car' && body && view.pieces.filter(r => local(body, r.centreM) &&
        Math.max(...r.rgb) < 55 && r.spanM[2] > r.spanM[1] && r.centreM[2] < body.centreM[2] &&
        Math.abs(r.centreM[2] - r.spanM[2] / 2 - patch.zM) < context.fit.releaseGapM * 2)
      return done({ bodyVisible: !!body, upward: body?.upRims?.length ?? 0,
        ...(edges && { visibleWheelEdgesAtTable: edges.length }) })
    }
    if (stage === 'take') return park(rest && [...rest.slice(0, 2), patch.zM])
    if (!body?.horizontalAxis) return missing('Need a complete body axis. Take a more oblique head view.')
    if (![90, 180].includes(Math.abs(rollDeg)) || (kit === 'plane' && Math.abs(rollDeg) !== 180))
      return missing('Choose a signed car quarter turn or a half turn to change faces.')
    const first = kit === 'car' && Math.abs(rollDeg) === 90 && body.spanM[1] > body.spanM[2]
    const righting = kit === 'car' && Math.abs(rollDeg) === 90 && !first
    if (righting && (view.seated.length !== 2 || standing.length || loose.length))
      return missing('Check the four wheels, both exposed heads and the empty bench before turning the car upright.')
    const preferred = first && route ? body.centreM.slice(0, 2).map((x, i) =>
      x - route.u[i] * body.spanM[0] * .7 - route.v[i] * body.spanM[1] * .7) : body.centreM
    let landing = first ? clearPoint(view, Math.hypot(...body.spanM.slice(0, 2)) / 2, preferred, body) : preferred
    if (kit === 'plane' && route && wing && wing.centreM[2] > body.centreM[2]) {
      const board = unique(boards.filter(r => r.centreM[2] > patch.zM + r.spanM[2] * .8))
      if (board) landing = board.topM.slice(0, 2).map((x, i) => x - route.u[i] * board.spanM[1] * .38)
    }
    if (kit === 'plane' && route && wing && view.panel === gear && gear) {
      const size = Math.max(wing.spanM[0], body.spanM[0]) / 2
      const front = Math.min(...patch.outlineXYM.map(p => dot(p, route.v)))
      const point = xy(route.u, dot(body.centreM, route.u) - size, route.v, front + size * 1.4)
      landing = clearPoint(view, size, point) ?? preferred
    }
    if (!landing) return missing('Need room around the turned body. Inspect the free surface.')
    return take('roll', body, { rollDeg }, { rest: landing,
      ...(righting && { wheels: view.seated.map(r => r.centreM) }) })
  }
  if (operation === 'fasten') {
    if (stage === 'park') return done({ driverVisible: !!driver, standingCount: standing.length,
      ...(before.missingHead && { missingHead: true, check: 'No press. Inspect the open hole and look for a loose screw before retrying.' }) })
    if (stage === 'press') {
      const { review, fit } = context
      const head = unique(standing)
      if (!before.rechecked && review?.status === 'measured' && review.headDropMm < fit.releaseGapM * 1000 &&
          head && head.regionIndex === review.headRegionIndex && sameSite(head.topM, site, body) &&
          frame.shaft?.status === 'measured') {
        return move('press', 'press', head, {}, { rest, site, rechecked: true })
      }
      return park(rest && clearPoint(view, load.footprintM, rest))
    }
    if (stage === 'tool') {
      const head = unique(standing.filter(r => sameSite(r.topM, site, body)))
      if (!head || displaced(head, view.panel)) {
        const place = rest && clearPoint(view, load.footprintM, rest)
        if (!place) return missing('No unique upright head or clear tool rest. Do not press. Inspect the surface.')
        return { ...park(place), missingHead: true }
      }
      return move('press', 'press', head, {}, { rest, site })
    }
    if (!stage && displaced(unique(standing), view.panel)) {
      const screw = standing[0]
      const target = selectSite(view, kit, input)
      const cap = unique(view.heads.filter(h => h !== screw))
      if (!target || !driver || !body || !gear || gear !== view.panel || !cap || !local(gear, cap.centreM) ||
          !local(gear, screw.centreM) || displaced(cap, gear) || cap.restingAxis ||
          !local(body, screw.centreM) || view.stock.length || view.panel.upRims.length !== 1 ||
          (regionIndex !== undefined && regionIndex !== screw.regionIndex) || screw.ends?.length !== 2 ||
          screw.restingAxis || !screw.ends.every(e => e.capM && e.widthM > 0))
        return missing('Inspect the loose screw, driver, low cap and single open rim together. Do not press.')
      return take('stand', screw, {}, { site: measuredSite(target.point, target.part.spanM[1] / 2, body), displaced: true })
    }
    if (before?.displaced) {
      const shaft = frame.shaft
      if (!gear || gear !== view.panel || gear.upRims?.length !== 1 || !selectSite(view, kit, input, site))
        return missing('Inspect the same open rim on the gear before moving the loose screw.')
      if (shaft?.status !== 'measured' || !(shaft.lowerWidthM > 0 && shaft.upperWidthM > 0) ||
          load?.operation !== 'stand' || dist(shaft.low, shaft.high) >= Math.min(shaft.lowerWidthM, shaft.upperWidthM))
        return missing('Inspect both ends in the hand and the open hole before placing the recovered screw.')
      if (stage === 'take' && shaft.lowerWidthM > 1.5 * shaft.upperWidthM)
        return { stage: 'orient', displaced: true, site, pickupDock: before.pickupDock }
      if (shaft.upperWidthM <= shaft.lowerWidthM * 1.5)
        return missing('Cannot verify a narrow tip below the pinch. Inspect before seating.')
    }
    if (stage === 'insert' || stage === 'inspect' || (!stage && standing.length)) {
      const head = unique(standing.filter(r => !site || sameSite(r.topM, site, body)))
      if (!head && stage === 'insert' && route) return { ...go('inspect', 'inspect'), site }
      if (!head) return missing('No unique upright head after insertion. Inspect the selected hole before continuing.')
      if (displaced(head, view.panel)) return missing('Shaft outside the panel. Recheck the rim and loose shaft before a new pickup.')
      if (!driver) return missing('Locate the horizontal driver on this table before pressing.')
      return move('tool', 'stand', driver, { tipEnd: tip(driver) },
        { site: measuredSite(head.topM, head.spanM[0], body), rest: driver.centreM })
    }
    const target = selectSite(view, kit, input, site)
    if (!target && !stage && route && kit === 'car' && body) {
      const partial = unique(view.heads.filter(r => local(body, r.topM) &&
        r.topM[2] > body.centreM[2] + body.spanM[2] / 2 + r.spanM[0] * 1.5))
      if (partial) return { ...go('inspect', 'inspect'), site: measuredSite(partial.topM, partial.spanM[0], body) }
      if (!stock.length && !loose.length && !body.upRims?.length && view.seated.length === 1)
        return { ...go('inspect', 'inspect'), centre: body.centreM }
    }
    if (!target) return missing('Need an unoccupied hole on the raised panel or one raised wheel without a head.')
    const selected = measuredSite(target.point, target.part.spanM[1] / 2, body)
    if (stage === 'take' || stage === 'orient')
      return move('insert', 'seat', target.part,
        target.rimIndex === undefined ? {} : { rimIndex: target.rimIndex }, { site: selected })
    if (!driver) return missing('Bring the driver to this bench before inserting a screw.')
    const screw = pick(stock.sort((a, b) => Number(!!b.restingAxis) - Number(!!a.restingAxis) || a.centreM[1] - b.centreM[1]))
    if (!screw) return missing('Inspect a free upright or isolated resting shaft on this tabletop.')
    return take('stand', screw, screw.restingAxis ? { tipEnd: screw.restingAxis.thinEnd } : {}, { site: selected })
  }
  if (stage === 'seat') {
    const part = kit === 'car' ? nearest(view.seated, site.point) : view.panel
    return done({ raisedPart: !!part && local(part, site.point), visibleRims: part?.upRims?.length ?? 0 })
  }
  if (!body?.upRims?.length) return missing('Inspect an open upward body rim before taking another part.')
  if (operation === 'wheel' && kit === 'car') {
    if (stage === 'take') {
      const rims = body.upRims
      const rimIndex = rims.map((r, i) => [dist(r.mapM, site.point), i]).sort((a, b) => a[0] - b[0])[0][1]
      if (dist(rims[rimIndex].mapM, site.point) > body.spanM[1] / 2) return missing('The selected rim moved or is occluded. Recheck the pose.')
      return move('seat', 'seat', body, { rimIndex }, { site })
    }
    const rim = body.upRims[input.rimIndex ?? 0]
    const wheel = pick(loose.sort((a, b) => b.centreM[1] - a.centreM[1]))
    if (!rim || !wheel) return missing('Choose a loose wheel and an exposed rim on this face.')
    if (view.seated.some(r => !view.heads.some(h => local(r, h.topM))) || standing.length)
      return missing('Check the previous wheel and its screw before lifting another wheel.')
    return take('lift', wheel, {}, { site: { point: rim.mapM } })
  }
  if (kit === 'plane' && ['wing', 'gear'].includes(operation)) {
    if (stage === 'take') return move('seat', 'mate', body, {}, { site })
    const part = operation === 'wing' ? wing : gear
    if (!body.rimPair || !part?.rimPair || (regionIndex !== undefined && regionIndex !== part.regionIndex))
      return missing('Measure both mounting pairs from an unobstructed view before lifting the panel.')
    return take('lift', part, {}, { site: { point: body.upRims[0].mapM } })
  }
  return missing('Select a part for the current kit.')
}

/**
 * Propose a single checked motion, or just report a newly observed result.
 * @param input - kit and work operation chosen for this sequence.
 * @param context - current measurement and runtime state with the previous completed stage, if any.
 * @param preview - the ordinary body preview function.
 * @returns visible measurements, a preflight and the private continuation data to retain for this turn.
 */
export async function previewWork(input, context, preview) {
  const { frame, state, feedback, body, before, load, settings, fit, lastPress } = context
  const issue = frameIssue(frame, frame?.step, state)
  if (issue) return issue
  const hand = Object.values(feedback.grippers ?? {})
  if (hand.length !== 1 || typeof hand[0].holding !== 'boolean' || hand[0].holdingHandle ||
      hand[0].holding !== Boolean(load)) return refuse('Inspect the hand before starting another measured operation.')
  const { operation, kit } = input
  let route = context.route ?? layout(frame, state.self, settings.aisleM)
  const view = tableView(frame, kit, settings, before?.origin?.at)
  const observation = describe(view, kit, frame)
  const press = lastPress ?? before?.press
  const review = press && pressReview(press, frame.regions)
  const step = choice(view, input, before, { frame, route, load, settings, state, review, fit })
  const work = { operation, ...(before && { completedStage: before.stage }), ...observation,
    ...(step.missingHead && { missingHead: true, check: 'No unique upright head at the selected hole. Only parking the driver is planned.' }),
    ...(step.rechecked && { check: 'The same head is still upright. Check the new measured press before parking. Do not add another screw.' }),
    ...(frame.shaft && { heldShaft: frame.shaft }), ...(review && { pressReview: review }), ...step.report }
  if (step.done) {
    const consider = nextOperation(view, input)
    const report = consider ? { ...work, consider } : work
    return { work: report, finished: true, offerScrew: settings.offerFastening && canOfferScrew(report, view, review) }
  }
  if (step.reason) return { ...refuse(step.reason), work }
  let checked
  let blockGoal
  if (step.stage === 'orient') {
    const actions = [{ action: 'turn_wrist', axis: 'wrist_roll', radians: Math.PI }]
    checked = { ...await preview(actions), actions }
    blockGoal = 'Turn the inverted screw at travel height. Verify the narrow tip below the pinch before insertion.'
  } else if (step.destination) {
    if (!route) return { ...refuse('Observe wide_camera from the aisle with both work surfaces and bodies visible.'), work }
    const options = step.destination === 'side'
      ? [route, sideRoute(route, settings.aisleM / 8), sideRoute(route, settings.aisleM / 4)] : [route]
    for (const candidate of options) {
      const station = step.destination === 'inspect'
        ? inspection(candidate, kit, state.self, step.site ?? { point: step.centre }, settings.aisleM) : candidate
      const actions = transit(station, step.destination, state, feedback, body, fit)
      checked = { ...await preview(actions), actions }
      if (checked.feasible) {
        if (route !== candidate) work.alternateSideStation = candidate.side.at
        route = candidate
        break
      }
      if (actions[checked.actionIndex - 1]?.action !== 'navigate') break
    }
    blockGoal = load ? 'Travel with the current grasp. No release.' : 'Travel empty-handed. No pickup in this block.'
  } else {
    const yaw = route && dist([state.self.x, state.self.y], route.side.at) < settings.aisleM ? route.side.yaw : route?.yaw
    const approach = (yaw === undefined ? state.self.yawDeg : degrees(yaw)) +
      (kit === 'car' && step.fit.operation === 'roll' ? settings.turnOffsetDeg : 0)
    const screw = kit === 'car' && operation === 'fasten' && step.stage === 'take' &&
      view.stock.find(r => r.regionIndex === step.fit.regionIndex)
    // A deep screw near the outer edge may require driving too close to the front of the bench.
    const outside = route && screw && outsideApproach(screw.centreM, route, state.self, feedback, body)
    checked = await previewFit(step.fit, { frame, state, feedback, body, load, settings: fit,
      approach: Number.isFinite(outside) ? outside : approach,
      wheels: step.wheels, pickupDock: before?.pickupDock }, preview)
    const end = checked.actions?.at(-1)
    const dock = context.dock
    if (operation === 'wheel' && step.stage === 'take' && checked.fit?.pick &&
        Number.isFinite(frame.baseYaw) && dock?.action === 'navigate' && dock.alignment === 'fine' &&
        dist([dock.x, dock.y], [state.self.x, state.self.y]) < checked.fit.load.footprintM) {
      const delta = dock.yaw - frame.baseYaw
      checked.fit.load.dockYawDelta = Math.atan2(Math.sin(delta), Math.cos(delta))
    }
    if (operation === 'fasten' && step.stage === 'take' && end?.action === 'navigate' && end.alignment === 'fine')
      step.pickupDock = end
    if (checked.feasible && step.wheels) {
      step.fit.rollDeg = degrees(checked.fit.load.wristRoll)
      work.wheelsDownRollDeg = step.fit.rollDeg
    }
    if (step.displaced) work.recovery = { regionIndex: step.fit.regionIndex, openRimM: step.site.point }
    blockGoal = step.displaced ? 'Recover the loose screw. Inspect both ends before insertion.' : checked.fit?.check
  }
  return { ...checked, work: { ...work, stage: step.stage, ...(blockGoal && { blockGoal }), ...(step.fit && { selection: step.fit }),
    ...(step.destination && { destination: step.destination }) },
    pendingWork: { input, step: lastPress && step.stage === 'park' ? { ...step, press: lastPress } : step, route } }
}
