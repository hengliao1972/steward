/** Printed-tabletop planning from a measured reference. All positions are observed Ego map metres. */
import { handFor, previewCartesian } from './cartesian.js'

const point = description => ({ type: 'array', items: { type: 'number' }, description })
export const transferField = { type: 'object', additionalProperties: false, properties: {
  operation: { type: 'string', enum: ['uncover', 'decant', 'next'], description: 'From the latest Explore printGrid, park the observed lid, tip the exposed box and park it, or place the next clearly matched tile. All coordinates and docking poses are calculated. Omit other fields for automatic planning.' },
  source: point('Measured grasp point [x,y,z]. For a box choose the rim.'),
  target: point('Release point [x,y,z], allowing for the grasp offset.'),
  cell: point('Zero-based [row,column] in the latest Explore printGrid.'),
  boardCenter: point('Fixed [x,y,z] centre of the finished print, z at the tile top.'),
  lane: point('Optional safe point [x,y] on the base travel lane. Otherwise Plan searches for a reachable collision-checked lane.'),
  headingDeg: { type: 'number', description: 'Base heading toward the table in degrees. Defaults to the observed work side.' },
  clearanceZ: { type: 'number', description: 'Safe lifted TCP height in map metres.' },
  turnDeg: { type: 'number', description: 'CCW object rotation. Calculated for a matched cell.' },
  flip: { type: 'boolean', description: 'Turn a measured unprinted tile over in the air before release.' },
  tipDeg: { type: 'number', description: 'Roll a container while lifted and restore upright before parking it.' },
} }

const radians = degrees => degrees * Math.PI / 180
const round = value => Math.round(value * 10000) / 10000
const reliable = tile => (tile.score >= 0.48 && tile.margin >= 0.025) || (tile.score >= 0.38 && tile.margin >= 0.12)
function coordinates(p, n, label) {
  if (p?.length !== n || !p.every(Number.isFinite)) throw new Error(label + ' requires ' + n + ' finite coordinates.')
  return p
}
function cellTarget(grid, center, tile) {
  const mid = (grid.side - 1) / 2
  return [center[0] + (tile.col - mid) * grid.pitchM, center[1] + (mid - tile.row) * grid.pitchM, center[2]]
}

/** Construct disjoint lid, empty box and picture areas on the visible horizontal support. */
export function printWorkspace(grid, self) {
  if (!grid.tabletop || !grid.referenceSampleAt) return
  const { lo, hi, z } = grid.tabletop
  const lid = grid.referenceSampleAt
  const wide = hi[0] - lo[0] >= hi[1] - lo[1] ? 0 : 1
  const cross = 1 - wide
  const size = grid.referenceWidthM
  if (hi[wide] - lo[wide] < 3.6 * size || hi[cross] - lo[cross] < 1.4 * size) return
  const mid = lo.map((v, axis) => (v + hi[axis]) / 2)
  const direction = lid[wide] < mid[wide] ? 1 : -1
  const end = direction > 0 ? hi[wide] : lo[wide]
  const reachSide = [self.x, self.y][cross] < mid[cross] ? 1 : -1
  const headingDeg = wide === 0 ? reachSide * 90 : reachSide === 1 ? 0 : 180
  const at = (along, across, height) => wide === 0 ? [along, across, height] : [across, along, height]
  const park = end - direction * size * 0.62
  const far = mid[cross] + size * 0.54
  const near = mid[cross] - size * 0.54
  // If the support is narrow, park the two items at different positions along its length.
  const tandem = hi[cross] - lo[cross] < size * 2.14
  const boxPark = at(tandem ? park - direction * size * 1.13 : park, tandem ? mid[cross] : near, z)
  const board = at(tandem ? (boxPark[wide] + lid[wide])/2 : park - direction * size * 1.35, mid[cross], z + 0.006)
  return { headingDeg, lidPark: at(park, tandem ? mid[cross] : far, z + 0.007),
    boxPark, board, tableZ: z, direction, wide, size,
    staging: at(lid[wide], lid[cross] < mid[cross] ? hi[cross] - grid.pitchM : lo[cross] + grid.pitchM, z + 0.008) }
}

/** Only reliable correspondences can establish or disprove a registered position. */
export function registeredPositions(board) {
  return new Map(board.tiles.filter(reliable).map(tile => [JSON.stringify([tile.row, tile.col]), tile.aligned]))
}

/** Compare observed tile centres and headings with the intended grid, retaining ambiguous cells. */
export function boardReport(grid, center) {
  const tiles = grid.tiles.map(tile => {
    const target = cellTarget(grid, center, tile)
    const errorM = Math.hypot(tile.source[0] - target[0], tile.source[1] - target[1])
    const aligned = reliable(tile) && errorM <= grid.pitchM * 0.28 && Math.abs(tile.turnDeg) <= 10
      && Math.abs(tile.source[2] - target[2]) < grid.pitchM * 0.35
    const occupied = grid.tiles.some(other => other !== tile
      && Math.hypot(other.source[0]-target[0], other.source[1]-target[1]) < grid.pitchM * 0.83)
    return { ...tile, target, errorM: round(errorM), aligned, occupied }
  })
  const next = tiles.filter(t => reliable(t) && !t.aligned && !t.occupied)
    .sort((a,b) => b.margin - a.margin)[0]
  return { aligned: tiles.filter(t => t.aligned).length, required: grid.side ** 2,
    visible: tiles.length, plainFaces: grid.plainFaces ?? [], nextCell: next ? [next.row, next.col] : null, tiles }
}

function resolveTransfer(spec, grid, workspace, oppositeRim = false) {
  let { source, target, turnDeg = 0, tipDeg, cell } = spec
  let flip = spec.flip
  let liftAfterTip = 0
  const center = spec.boardCenter ?? workspace?.board
  if (spec.operation) {
    if (!workspace || !grid) throw new Error('Explore printGrid with the whole table and lid in view first.')
    if (source || target || cell || spec.flip || tipDeg !== undefined || spec.turnDeg !== undefined) throw new Error('An operation derives its own grasp, release and rotation.')
    const original = grid.referenceSampleAt
    if (spec.operation === 'uncover') {
      if (!grid.referenceVisibleAt.some(p => Math.hypot(p[0]-original[0],p[1]-original[1]) < grid.pitchM))
        throw new Error('Original lid is no longer visible at its initial position. Explore the exposed tiles.')
      source = original
      target = workspace.lidPark
    } else if (spec.operation === 'decant') {
      const inside = grid.tiles.filter(t => Math.hypot(t.source[0]-original[0], t.source[1]-original[1]) < workspace.size * 0.7)
      if (!inside.length) throw new Error('Expose and observe the contents at the original box position before pouring.')
      source = [...original]
      const across = 1 - workspace.wide
      const corner = inside.reduce((sum, t) => sum + Math.sign(t.source[across] - original[across]), 0) >= 0 ? -1 : 1
      source[workspace.wide] += workspace.direction * workspace.size * 0.445
      source[across] += (oppositeRim ? -corner : corner) * workspace.size * 0.415
      source[2] -= 0.009
      target = [...workspace.boxPark]
      target[workspace.wide] += source[workspace.wide] - original[workspace.wide]
      target[across] += source[across] - original[across]
      target[2] += source[2] - workspace.tableZ
      // Positive roll tips toward the base's right. Tip inward along the support's long edge.
      const heading = radians(workspace.headingDeg)
      const right = [Math.sin(heading), -Math.cos(heading)]
      tipDeg = 109 * workspace.direction * Math.sign(right[workspace.wide])
      liftAfterTip = workspace.size * 0.22
    } else {
      cell = boardReport(grid, center).nextCell
      if (!cell) {
        const plain = grid.plainFaces?.find(face => Math.abs(face.source[2]-workspace.tableZ) < grid.pitchM*0.45)
        if (!plain) throw new Error('No unobstructed, confidently unmatched cell in this view. Explore from a closer or different view.')
        source = plain.source
        target = [...source]
        flip = true
      }
    }
  }
  if (cell) {
    const [row, col] = coordinates(cell, 2, 'cell')
    const tile = grid?.tiles.find(t => t.row === row && t.col === col)
    if (!tile || !reliable(tile)) throw new Error('Explore printGrid from a clearer view before transferring this cell.')
    if (source || target || spec.turnDeg !== undefined || spec.tipDeg !== undefined || spec.flip) throw new Error('A matched cell derives its own grasp, release and rotation.')
    source = tile.source
    target = cellTarget(grid, coordinates(center, 3, 'boardCenter'), tile)
    turnDeg = tile.turnDeg
  }
  coordinates(source, 3, 'source')
  coordinates(target, 3, 'target')
  return { source, target, turnDeg, tipDeg, flip, liftAfterTip, cell, center }
}

/** Preview primitive blocks for a transfer, trying reachable parallel lanes when the model leaves lane open. */
export async function previewTransfer(spec, grid, workspace, body, feedback, preview, motion) {
  if (Object.values(feedback.grippers ?? {}).some(hand => hand.holding))
    throw new Error('Transfer needs an empty hand. Inspect and place the held object first.')
  const { source, target, turnDeg, tipDeg, flip, liftAfterTip, cell, center } = resolveTransfer(spec, grid, workspace)
  const heading = spec.headingDeg ?? workspace?.headingDeg
  if (!Number.isFinite(heading)) throw new Error('Specify headingDeg or Explore the complete tabletop.')
  const clearance = spec.clearanceZ ?? Math.max(source[2], target[2]) + (tipDeg ? 0.11 : 0.10)
  if (clearance <= Math.max(source[2], target[2])) throw new Error('clearanceZ must clear both endpoints.')
  const transfer = { source, target, ...(flip && { flip }), ...(spec.operation && { operation: spec.operation }),
    ...(cell && { cell }), ...(center && { boardCenter: center }) }
  const observedRim = spec.operation === 'decant' && grid.observedRims?.find(p =>
    Math.hypot(p[0]-grid.referenceSampleAt[0], p[1]-grid.referenceSampleAt[1]) < workspace.size * 0.45)
  if (spec.operation === 'decant' && !observedRim)
    return { feasible: false, reason: 'Explore the exposed box rim from a closer view to measure the test lift.' }
  if (motion?.kind === 'pose') {
    const origin = grid?.referenceSampleAt
    const view = origin && workspace && workspace.board.map((v, i) => (v + origin[i]) / 2)
    const intent = { source, target, turnDeg, tipDeg, flip, liftAfterTip, clearance, heading, view,
      fixedHeading: spec.headingDeg !== undefined, lane: spec.lane && coordinates(spec.lane, 2, 'lane'),
      support: grid?.tabletop, stage: workspace?.staging, test: Boolean(observedRim) }
    let plan = await previewCartesian(intent, motion, feedback, preview)
    if (!plan.feasible && observedRim) {
      const other = resolveTransfer(spec, grid, workspace, true)
      plan = await previewCartesian({ ...intent, source: other.source, target: other.target }, motion, feedback, preview)
      transfer.source = other.source
      transfer.target = other.target
    }
    const { arm, carry, restore, clearTile, ...checked } = plan
    if (!checked.feasible) return checked
    transfer.arm = arm
    if (observedRim) return { ...checked, transfer: { ...transfer, phase: 'test_lift' },
      pendingPour: { rim: observedRim, carry, restore, clearTile, transfer } }
    return { ...checked, transfer }
  }
  if (motion && (!Number.isFinite(feedback.tcpInBase?.p?.[0]) || !Number.isFinite(feedback.tcpInBase?.p?.[2])
      || !Number.isFinite(feedback.joints?.reach) || !Number.isFinite(feedback.joints?.lift) || handFor(feedback)?.holding !== false))
    return { feasible: false, reason: 'Observe the empty gripper, TCP, reach and lift encoders before transfer.' }
  const yaw = radians(heading), forward = [Math.cos(yaw), Math.sin(yaw)]
  const along = p => p[0]*forward[0] + p[1]*forward[1]
  const offset = feedback.tcpInBase.p[0] - feedback.joints.reach
  const liftOffset = feedback.tcpInBase.p[2] - feedback.joints.lift
  const limits = Object.fromEntries(body.joints.map(j => [j.id, j.limits]))
  const low = Math.max(along(source), along(target)) - offset - limits.reach.hi + 0.004
  const high = Math.min(along(source), along(target)) - offset - limits.reach.lo - 0.004
  const lanes = spec.lane ? [along(coordinates(spec.lane, 2, 'lane'))]
    : [0.15, 0, 0.32, 0.52, 0.75, 1].map(t => low + t * (high-low))
  const lift = z => ({ action: 'set_lift', metres: z - liftOffset })
  const extend = metres => ({ action: 'extend', metres })
  const wrist = (axis, degrees) => ({ action: 'turn_wrist', axis,
    radians: Math.max(limits[axis].lo, Math.min(limits[axis].hi, radians(degrees))) })
  const grip = (mode, expect) => ({ action: 'gripper', mode, ...(expect && { expect }) })
  let failure = { feasible: false, reason: 'Both points must be reachable from the same lane. Change heading or select a closer release point.' }
  for (const lane of lanes) {
    const depth = p => along(p) - lane
    if ([source,target].some(p => depth(p)-offset < limits.reach.lo || depth(p)-offset > limits.reach.hi)) continue
    const dock = p => ({ action: 'navigate', x: p[0]-depth(p)*forward[0], y: p[1]-depth(p)*forward[1], yaw, alignment: 'fine' })
    const acquire = [lift(clearance), extend(limits.reach.lo), wrist('wrist_roll', 0), wrist('wrist_yaw', 0),
      grip('open'), dock(source), extend(depth(source)-offset), lift(source[2]), grip('close','holding')]
    const carry = [
      ...(tipDeg && body.controls.turn_wrist.durationS ? [
        { ...lift(source[2]+0.012), durationS: 0.8 },
        { ...wrist('wrist_roll',tipDeg), durationS: 3.2, holdS: 1.5 },
        { ...lift(source[2]+0.012+Math.max(liftAfterTip,0.045)), durationS: 0.9 },
        { ...wrist('wrist_roll',0), durationS: 2.5 }, lift(clearance),
      ] : [lift(clearance), ...(tipDeg ? [wrist('wrist_roll',tipDeg), wrist('wrist_roll',0)] : [])]),
      extend(limits.reach.lo), dock(target), wrist('wrist_yaw',turnDeg),
      ...(flip ? [{ ...wrist('wrist_roll',180), ...(body.controls.turn_wrist.durationS && { durationS: 1.0 }) }] : []),
      extend(depth(target)-offset), lift(target[2]), grip('open','empty'), lift(clearance), extend(limits.reach.lo)]
    if (spec.operation && workspace) {
      const origin = grid.referenceSampleAt
      const view = spec.operation === 'uncover' ? origin : workspace.board.map((v, i) => (v + origin[i]) / 2)
      carry.push(dock(view))
    }
    if (observedRim && body.controls.set_lift?.durationS) {
      const actions = [...acquire, { ...lift(source[2] + 0.04), durationS: 1.2 }]
      if (motion) {
        const continuation = await preview([...actions, ...carry])
        if (!continuation.feasible) { failure = continuation; continue }
      }
      const checked = await preview(actions)
      if (!checked.feasible) { failure = checked; continue }
      const restore = [lift(source[2]), grip('open','empty'), lift(clearance), extend(limits.reach.lo)]
      const stage = workspace.staging
      const reachable = depth(stage)-offset >= limits.reach.lo && depth(stage)-offset <= limits.reach.hi
      const clearTile = reachable ? [lift(clearance), extend(limits.reach.lo), dock(stage), extend(depth(stage)-offset),
        lift(stage[2]), grip('open','empty'), lift(clearance), extend(limits.reach.lo), dock(source)] : restore
      return { ...checked, actions, transfer: { ...transfer, phase: 'test_lift' },
        pendingPour: { rim: observedRim, carry, restore, clearTile, transfer } }
    }
    const actions = [...acquire, ...carry]
    const checked = await preview(actions)
    if (checked.feasible) return { ...checked, actions, transfer }
    failure = checked
  }
  return failure
}
