/** Turn-local motion history. Only sensor-backed outcomes can change a confirmed fact. */
import { isDeepStrictEqual } from 'node:util'

/** Compare the approach at the first grasp independently of the subsequent delivery. */
function pickup(actions) {
  let dock, reach, lift, tcp
  for (const a of actions) {
    if (a.action === 'navigate') dock = a
    if (a.action === 'extend') reach = a.metres
    if (a.action === 'set_lift') lift = a.metres
    if (a.action === 'move_tcp') tcp = a
    if (a.action === 'gripper' && a.mode === 'close') {
      const base = dock ? [dock.x, dock.y] : []
      if (tcp?.position && tcp.arm === a.arm) {
        return { arm: a.arm, frame: tcp.frame, yaw: dock?.yaw, point: [...base, ...tcp.position] }
      }
      if (dock && Number.isFinite(reach) && Number.isFinite(lift)) {
        return { arm: a.arm, yaw: dock.yaw, point: [...base, reach, lift] }
      }
      return
    }
  }
}

function sameApproach(first, second, tolerance) {
  const a = first.pickup, b = second.pickup
  return isDeepStrictEqual(first.actions, second.actions) || Boolean(a && b &&
    a.arm === b.arm && a.frame === b.frame && a.yaw === b.yaw &&
    a.point.length === b.point.length && Math.hypot(...a.point.map((v, i) => v - b.point[i])) <= tolerance)
}

/**
 * Track independently measured goals across motions, including intervening loss of visibility.
 * @param toleranceM - permitted drift when comparing commanded pickup positions.
 * @returns A monitor scoped to one turn. A repair alone cannot clear a repeated regression.
 */
export function createProgress(toleranceM) {
  const scopes = new Map()
  const observations = new Map()
  const placements = new Map()
  let motion
  const unverified = []
  let fresh = false
  function sample(channel, stamp) {
    if (!Number.isFinite(stamp) || observations.get(channel) >= stamp) return false
    observations.set(channel, stamp)
    fresh = true
    return true
  }
  function requireObservation() {
    fresh = false
  }
  function executed(step, actions, evidence) {
    motion = { step, actions, pickup: pickup(actions) }
    if (evidence?.status === 'met') unverified.length = 0
    if (evidence?.status !== 'unknown') return
    const match = unverified.findLast(block => isDeepStrictEqual(block.actions, actions))
    unverified.push(motion)
    return match?.step
  }
  function observe(scope, facts, stamp) {
    if (!Number.isFinite(stamp)) return
    if (!scopes.has(scope)) scopes.set(scope, { goals: new Map(), blocked: new Map() })
    const state = scopes.get(scope)
    if (state.stamp >= stamp) return
    state.stamp = stamp
    const gained = [], restored = [], missing = [], lost = [], cycles = []
    for (const [id, met] of facts) {
      if (met && !state.goals.has(id)) {
        state.goals.set(id, { met: true })
        gained.push(id)
      }
    }
    if (gained.length) {
      state.blocked.clear()
      for (const goal of state.goals.values()) goal.loss = undefined
      unverified.length = 0
    }
    for (const [id, goal] of state.goals) {
      const met = facts.get(id)
      if (met === undefined) {
        if (goal.met) {
          missing.push(id)
          goal.unseenSince ??= motion
        }
        continue
      }
      const attempt = goal.unseenSince ?? motion
      goal.unseenSince = undefined
      if (met === goal.met) continue
      goal.met = met
      if (met) {
        restored.push(id)
        continue
      }
      lost.push(id)
      if (!attempt || gained.length || goal.loss?.step === attempt.step) continue
      if (goal.loss) {
        const steps = [goal.loss.step, attempt.step]
        const repeatedApproach = sameApproach(goal.loss, attempt, toleranceM)
        cycles.push({ id, steps, repeatedApproach })
        if (repeatedApproach) {
          for (const cause of [goal.loss, attempt]) state.blocked.set(cause.step, { id, cause })
        }
      }
      goal.loss = attempt
    }
    if (!(gained.length || restored.length || missing.length || lost.length)) return
    return { scope, gained, restored, missing, lost, cycles,
      ...(cycles.length > 0 && { advice: 'Repeated loss after repair. Recheck identity and support. Change the pickup, free the obstruction or work on a different goal before retrying.' }) }
  }
  function conflict(actions) {
    const proposed = { actions, pickup: pickup(actions) }
    for (const { blocked } of scopes.values()) {
      for (const { id, cause } of blocked.values()) {
        if (sameApproach(cause, proposed, toleranceM)) {
          return { feasible: false, riskStep: cause.step, affected: id,
            reason: 'This approach repeatedly disturbed a confirmed result. Inspect the surrounding objects and change the approach or advance another goal before retrying.' }
        }
      }
    }
  }
  function placement(check, evidence) {
    if (check?.kind === 'placed' && evidence.status === 'met') placements.set(check.target, check.support)
  }
  function supports(state) {
    if (state.cameraSnapshot?.error || !placements.size) return
    const stamp = state.cameraSnapshot?.t
    const facts = new Map()
    for (const item of state.objects ?? []) {
      if (placements.has(item.id) && item.observedAt === stamp && item.on) {
        facts.set(item.id, item.on === placements.get(item.id))
      }
    }
    return observe('support', facts, stamp)
  }
  return { executed, observe, conflict, sample, requireObservation, placement, supports,
    get hasObservation() { return fresh } }
}
