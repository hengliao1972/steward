/** Single-arm motion planning from calibrated tabletop observations. Distances are in metres. */
import { randomUUID } from 'node:crypto'
const down = [0, 1, 0, 0]
const norm = a => Math.hypot(...a)
const diff = (a, b) => a.map((v, i) => v - b[i])
const plus = (p, dir, distance) => p.map((v, i) => v + distance * dir[i])
const size = item => Math.max(...item.visibleSpanXYM)
const clamp = (x, a, b) => Math.min(b, Math.max(a, x))
const round = x => Number(x.toFixed(6)) || 0
const move = (p, z, orientation = down) => ({
  action: 'move_tcp', frame: 'base', position: [...p, z].map(round), orientation,
})
const close = { action: 'gripper', mode: 'close', expect: 'holding' }
const release = { action: 'gripper', mode: 'open', expect: 'empty' }

/** Read the measured control budget independently of inference time.
 * @param feedback - Synchronized robot feedback.
 * @returns Physical steps already used and available.
 */
export function budget(feedback) {
  const { controlStep: used, controlLimit: limit } = feedback.grippers.gripper
  if (!Number.isInteger(used) || !Number.isInteger(limit) || used < 0 || used > limit)
    throw new Error('Missing control clock. Refresh the robot state before planning.')
  return { used, limit, remaining: limit - used }
}

function normalize(q) {
  if (!Array.isArray(q) || q.length !== 4 || !q.every(Number.isFinite) || Math.abs(norm(q) - 1) > 0.025)
    throw new Error('Provide a near-unit wxyz orientation from measured pose feedback.')
  return q.map(x => x / norm(q) || 0)
}

function angle(a, b) {
  return 2 * Math.acos(Math.min(1, Math.abs(a.reduce((s, v, i) => s + v * b[i], 0))))
}

/** Remove redundant setpoints before preview. Retain grip checks and near-contact corrections.
 * @param requested - Absolute poses and finger requests.
 * @param feedback - Current encoder readings.
 * @returns Actions shared by Plan and Execute, a motion estimate and a settling margin.
 */
export function compact(requested, feedback) {
  let { p, q } = feedback.tcpInBase
  let { holding, openingM } = feedback.grippers.gripper
  let emptyOpen = holding === false && openingM >= 0.077
  let estimate = 0
  const actions = []
  for (const a of requested) {
    if (a.action === 'gripper') {
      if (a.mode === 'open' && emptyOpen && a.expect !== 'holding') continue
      emptyOpen = a.mode === 'open'
      estimate += a.mode === 'close' ? 3 : 5
      actions.push(a)
    } else if (a.action === 'move_tcp' && a.frame === 'base') {
      const orientation = normalize(a.orientation)
      const distance = norm(diff(a.position, p))
      const turn = angle(q, orientation)
      if (distance < 0.001 && turn < 0.008) continue
      estimate += Math.max(1, Math.ceil(distance / 0.035 + 2), Math.ceil(turn / 0.042))
      actions.push({ ...a, orientation })
      p = a.position
      q = orientation
    } else {
      throw new Error('Use a base-frame TCP goal or a gripper command.')
    }
  }
  const clock = budget(feedback)
  return { actions, estimate, removed: requested.length - actions.length,
    reserve: clock.remaining - estimate, ...clock }
}

function pickup(object, z0, clearance, offset = 0) {
  const p = plus(object.xyM, [1, 0], offset)
  const height = (object.topZM - z0) / 2
  return [move(p, clearance), move(p, z0 + height), close, move(p, clearance)]
}

function direction(start, end) {
  const delta = diff(end, start)
  if (norm(delta) < .015) return
  return delta.map(v => v / norm(delta))
}

/** Construct grasp, transfer and contact options without task names or simulator state.
 * @param table - Regions from the current RGB-D frame.
 * @param feedback - Current pose, hand opening, grip and step count.
 * @returns Measured options keyed by the action a model can select in Plan.
 */
export function options(table, feedback) {
  const result = {}
  const hand = feedback.grippers.gripper
  if (!table || !Number.isFinite(table.tableZM) || hand.holding !== false) return result
  const z0 = table.tableZM
  const add = (name, intent, actions) => {
    // Square and round loads tolerate finger yaw. Retain the measured downward wrist to avoid a long turn.
    const q = feedback.tcpInBase.q
    const vertical = 1 - 2 * (q[1] ** 2 + q[2] ** 2) < -.995
    const aligned = Math.abs(q[1]) > .995
    const prepared = actions.map(a => a.orientation === down && vertical && (name !== 'poke' || aligned)
      ? { ...a, orientation: q } : a)
    const plan = compact([release, ...prepared], feedback)
    if (plan.actions.length && plan.remaining > 0)
      result[name] = { intent, ...plan }
  }
  const colored = table.raised.filter(a => a.color !== 'neutral')
  const small = colored.filter(o => size(o) < .075 && o.topZM - z0 < .075)
  const bars = colored.filter(o => o.longAxisXY && size(o) > .09)
  const trays = table.raised.filter(a => a.color === 'neutral' && a.topZM - z0 < .045)
  const flat = table.flatPigment.length === 1 ? table.flatPigment[0] : null
  if (small.length === 2 && !flat && !bars.length) {
    for (const source of small) {
      const target = small.find(o => o !== source)
      if (target.color === source.color || norm(diff(target.xyM, source.xyM)) < .06) continue
      const clearance = Math.max(source.topZM, target.topZM) + .066
      const z = target.topZM + (source.topZM - z0) / 2 + .003
      add('stack_' + source.color, 'Set ' + source.color + ' onto ' + target.color,
        [...pickup(source, z0, clearance), move(target.xyM, clearance), move(target.xyM, z), release, move(target.xyM, clearance)])
    }
  }
  if (small.length === 1) {
    const source = small[0]
    const h = source.topZM - z0
    const clearance = source.topZM + .07
    const picked = pickup(source, z0, clearance)
    if (!bars.length) {
      if (trays.length !== 1) add('lift', 'Grasp and lift the visible ' + source.color + ' object', picked)
      if (trays.length === 1) {
        const bin = trays[0]
        add('deposit', 'Carry to the visible neutral tray and release', [...picked, move(bin.xyM, clearance),
          move(bin.xyM, bin.topZM + h * .5 + .003), release, move(bin.xyM, clearance)])
      }
    }
    const unit = flat && direction(source.xyM, flat.xyM)
    if (unit && !bars.length) {
      const p = flat.xyM
      add('carry', 'Grasp and draw the object toward the flat target',
        [...picked, move(p, clearance), move(p, z0 + h / 2 + .002), release])
      const behind = plus(source.xyM, unit, -1.65 * h)
      const z = z0 + h / 2 + .002
      add('push', 'Push toward the flat target using closed fingers',
        [move(behind, clearance), { action: 'gripper', mode: 'close' }, move(behind, z),
         move(plus(source.xyM, unit, -.8 * h), z), move(plus(p, unit, -.8 * h), z)])
    }
    if (unit && bars.length === 1 && Math.abs(unit[0]) > .97 && Math.abs(bars[0].longAxisXY[0]) > .97) {
      const bar = bars[0]
      const width = Math.min(...bar.visibleSpanXYM)
      const gripOffset = Math.sign(unit[0]) * width / 2
      const reach = size(bar) / 2 + Math.abs(gripOffset) + h / 2
      const approach = plus(source.xyM, unit, -reach - .015)
      const touch = plus(source.xyM, unit, -reach + .023)
      const margin = Math.min(.85 * h, .37 * Math.min(...flat.visibleSpanXYM))
      const end = plus(flat.xyM, unit, -reach - margin)
      const z = z0 + width / 2 + .004
      const safe = Math.max(bar.topZM, source.topZM) + .06
      add('poke', 'Grip the rod behind its centre and push with its forward end',
        [...pickup(bar, z0, safe, -gripOffset), move(approach, safe), move(approach, z),
         move(touch, z), move(end, z)])
    }
  }
  if (table.rodCandidates?.length === 1 && colored.length === 2 && small.length === 0) {
    const rod = table.rodCandidates[0]
    const width = rod.widthM
    const p = plus(rod.xyM, rod.axisXY, -.6 * width)
    const shift = 1.55 * rod.halfLengthM
    const end = plus(rod.xyM, rod.axisXY, -shift)
    const reach = norm(diff(p, feedback.tcpInBase.p.slice(0, 2)))
    if (rod.axisXY[0] > .98 && end[0] > .31 && reach < width) {
      // Turn toward the base while lifting, leaving room behind the wrist.
      const targetZ = rod.halfLengthM + .71 * width + z0
      const theta = Math.PI * .26
      const az = Math.atan2(rod.axisXY[1], rod.axisXY[0]) / 2
      const [c, s] = [Math.cos(az), Math.sin(az)]
      const [a, b] = [Math.cos(theta), Math.sin(theta)]
      const upright = [s*b, c*a, s*a, -c*b]
      add('stand', 'Pinch across the rod and pivot it upright on the table',
        [move(p, (rod.topZM + z0)/2, rod.graspDownQ), close, move(end, targetZ, upright)])
    }
  }
  return result
}

/** Execute previewed poses in order and recheck the grasp before each loaded move.
 * @param ego - Bound RSI Ego service.
 * @param actions - Previewed primitive sequence.
 * @param signal - DSH turn cancellation.
 * @param waitSeconds - Wall clock limit per individual primitive.
 * @returns Last job and measured progress for the entire block. A failed command stops the sequence.
 */
export async function executeTabletop(ego, actions, signal, waitSeconds) {
  const checkpoints = []
  let job, started
  let carrying = false
  for (const action of actions) {
    const before = await ego.bodyFeedback(signal)
    const start = budget(before)
    if (!start.remaining || (carrying && before.grippers.gripper.holding !== true)) {
      return { state: 'failed', message: start.remaining ? 'Grip was lost. Observe the scene.' : 'Control horizon reached.',
        postcondition: { completed: checkpoints.length, total: actions.length, checkpoints, bodyFeedback: before } }
    }
    const id = randomUUID()
    try {
      job = await ego.executeBlock([action], id, signal)
      started ??= job.started
      if (job.state === 'running') job = await ego.wait(job.id, waitSeconds, signal)
      if (job.state === 'running') {
        await ego.cancelBlock(id)
        job = await ego.wait(job.id, waitSeconds, signal)
        if (job.state === 'running') throw new Error('Motion stop is pending. Check the arm before replanning.')
      }
    } catch (error) {
      try {
        await ego.cancelBlock(id)
      } catch (cancelError) {
        throw new AggregateError([error, cancelError], 'Motion and stop could not be confirmed. Recheck state.')
      }
      throw error
    }
    const feedback = job.postcondition?.bodyFeedback ?? await ego.bodyFeedback(signal)
    checkpoints.push({ action, state: job.state, start: start.used, end: budget(feedback).used,
      held: feedback.grippers.gripper.holding === true })
    if (job.state !== 'succeeded') break
    if (action.action === 'gripper') carrying = action.mode === 'close' && action.expect === 'holding'
  }
  if (!job) throw new Error('The motion plan is empty.')
  const completed = checkpoints.filter(c => c.state === 'succeeded').length
  return { ...job, started: started ?? job.started, message: job.state === 'succeeded' ? 'Completed ' + completed + ' body actions' : job.message,
    postcondition: { ...job.postcondition, completed, actionIndex: checkpoints.length, total: actions.length, checkpoints } }
}
