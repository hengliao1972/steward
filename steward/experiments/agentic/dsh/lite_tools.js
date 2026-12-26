function placementRequest(r, plan) {
  // Only compare points in a known common frame. The controller owns the actual plan.
  const { at, offset } = r.params
  const xy = (a) => Array.isArray(a) && a.length === 2 && a.every(Number.isFinite)
  if (plan.floor && xy(at)) return at
  const box = plan.supportBox
  if (!plan.spot || !xy(offset) || !box || ![box.cx, box.cy, box.yaw].every(Number.isFinite)) return
  const c = Math.cos(box.yaw), s = Math.sin(box.yaw)
  return [box.cx + c * offset[0] - s * offset[1], box.cy + s * offset[0] + c * offset[1]]
}

function liteMotionView(r) {
  const plan = r.plan
  const motion = {frame: 'odometry'};
  if (!r.feasible) return motion
  if (typeof plan.pathLength === 'number') motion.routeLengthM = plan.pathLength
  if (Array.isArray(plan.predock)) motion.basePredockXYM = plan.predock
  if (Array.isArray(plan.dock)) motion.baseDockXYM = plan.dock
  if (typeof plan.yaw === 'number' && (plan.dock || r.skill === 'navigate')) motion.baseYawRad = plan.yaw
  if (r.skill === 'place') {
    const point = plan.floor ?? plan.spot
    if (Array.isArray(point) && point.length >= 2 && point.slice(0, 2).every(Number.isFinite)) {
      motion.objectTargetXYM = point.slice(0, 2)
      const requested = placementRequest(r, plan)
      if (requested) {
        motion.requestedObjectXYM = requested
        motion.targetShiftM = Math.hypot(point[0] - requested[0], point[1] - requested[1])
      }
    }
    if (plan.floor) motion.destination = 'floor'
    else if (plan.support) motion.destination = plan.support
  }
  return motion
}

// This process can hold provider credentials. Only accept bounded JSON data.
// The original pythonTool remains responsible for native validation and images.
function liteResearchPython(tool, ego, attachments) {
    const raw = process.env.STEWARD_RESEARCH_TOOLS_JSON;
    if (!raw) return tool;
    const invalid = () => { throw new Error("Invalid STEWARD_RESEARCH_TOOLS_JSON"); };
    if (raw.length > 16384) invalid();
    const config = JSON.parse(raw);
    const object = x => x !== null && typeof x === "object" && !Array.isArray(x);
    const only = (obj, key) => object(obj) && Object.keys(obj).length === 1 && Object.hasOwn(obj, key);
    if (object(config) && Object.keys(config).length === 0) return tool;
    if (!only(config, "ego_run_python") || !only(config.ego_run_python, "parameters")) invalid();
    const extra = config.ego_run_python.parameters;
    if (!object(extra) || !Object.keys(extra).length || Object.keys(extra).length > 4) invalid();
    const reserved = new Set("source reuse camera previous sam constructor prototype action owner signal route method headers path revision receipt program_id command token session authorization".split(" "));
    const original = tool.parameters.properties ?? tool.parameters;
    const props = { ...original };
    for (const [key, spec] of Object.entries(extra)) {
        if (!/^[a-z][a-z0-9_]{0,31}$/.test(key) || reserved.has(key) || Object.hasOwn(original, key) ||
            !object(spec) || typeof spec.description !== "string" || !spec.description.trim() ||
            [...spec.description].length > 192 || /[\x00-\x1f\x7f-\x9f\ud800-\udfff\u2028\u2029]/u.test(spec.description)) invalid();
        const allowed = ["type", "description"];
        if (spec.type === "string") {
            allowed.push("maxLength");
            if (!Object.hasOwn(spec, "maxLength")) spec.maxLength = 128;
            if (!Number.isInteger(spec.maxLength) || spec.maxLength < 1 || spec.maxLength > 256) invalid();
        } else if (spec.type === "number") {
            allowed.push("minimum", "maximum");
            if (!Number.isFinite(spec.minimum) || !Number.isFinite(spec.maximum) ||
                spec.minimum < -1e6 || spec.minimum > spec.maximum || spec.maximum > 1e6) invalid();
        } else if (spec.type !== "boolean") invalid();
        if (Object.keys(spec).some(k => !allowed.includes(k))) invalid();
        props[key] = { ...spec };
    }
    return {
        ...tool,
        parameters: tool.parameters.properties ? { ...tool.parameters, properties: props } : props,
        async execute(args, exec) {
            const native = {}, values = {};
            for (const [key, value] of Object.entries(args)) {
                if (Object.hasOwn(original, key)) {
                    native[key] = value;
                    continue;
                }
                if (!Object.hasOwn(extra, key)) throw new Error("Undeclared perception parameter");
                const spec = extra[key];
                if (typeof value !== spec.type ||
                    (spec.type === "string" && ([...value].length > spec.maxLength || value.includes("\0"))) ||
                    (spec.type === "number" && (!Number.isFinite(value) || value < spec.minimum || value > spec.maximum)))
                    throw new Error("Invalid perception parameter: " + key);
                values[key] = value;
            }
            // The stock defineTool captures its native schema. Append extras only
            // after that check, on a call-local service to avoid cross-talk.
            return pythonTool({
                runPerceptionPython: (body, signal) => ego.runPerceptionPython({ ...body, ...values }, signal),
            }, attachments).execute(native, exec);
        },
    };
}

// The Plus factory and every native method remain available to other profiles.
function universalLiteTools(ego, profile, attachments) {
    const output = { schema: JSON_OUTPUT, render: (_a, value) => text(value) };
    const gate = "Before moving, complete ego_run_python(sam=true). Custom estimator plugin is optional. ";
    const verify = "Check postcondition.actual and fresh RGB-D after each action. A successful job only confirms controller execution. ";
    const legacy = process.env.STEWARD_LITE_LEGACY_SKILLS === "1";
    const allowed = new Set([
        "ego_state", "ego_run_python", "ego_predict", "skill_run", "skill_status", "body_stop", "report_problem",
        "ego_estimator_inspect", "ego_plugin_status", "ego_plugin_test", "ego_plugin_install",
        "ego_plugin_update", "ego_plugin_rollback", "ego_plugin_remove",
    ]);
    const native = universalPlusTools(ego, profile, attachments).filter(t => legacy || allowed.has(t.name));
    const explore = "Inspect the current view with look_around. Automatic base turns are blocked and can stop this job. " +
        "Use ego_observe for a stationary refresh or navigate explicitly for a different view.";
    const nativeEffects = {
        navigate: "Explicit base navigation. The arm can retract or lift before travel. Check clearance for the full robot and load.",
        look_around: explore,
        pick: "Reach, close and attempt to lift at the current base pose. A missed pick returns control. Verify object identity and grip.",
        place: "Reach, lower, release and withdraw at the current base pose. Check the planned object target and verify the release.",
        fasten_onto: "Attempt assembly and screw seating at the current base pose. Powered screw driving requires drive=true.",
    };
    function nativeReceipt(r) {
        // Retain target shifts, docking proposals and telemetry, but describe the Lite execution policy.
        const view = receiptView(r);
        const navigate = r.skill === "navigate";
        const motion = {
            ...liteMotionView(r),
            mayMoveBase: navigate && r.feasible && r.withinRiskLimit !== false,
            effects: nativeEffects[r.skill] ?? "Attempt the requested skill at the current base pose. Inspect the actual effect afterwards.",
            pathScope: navigate
                ? "Planned route only. Monitor turns, arm motion and load clearance throughout navigation."
                : "Automatic base motion is blocked. Base routes and dock locations in a native plan are proposals only. " +
                  "A feasible skill can stop if it requires base movement. Reposition explicitly first, then predict again.",
        };
        return json({ ...view, ...telemetry(r), motion, plan: r.plan, ...(r.plugin ? {plugin: r.plugin} : {}) });
    }
    const arm = { type: "string", enum: ["L", "R"], description: "Required on dual-arm RoboTwin. Omit on a single arm." };
    const ticks = { type: "number", description: process.env.RSI_NATIVE_CORE === "1"
        ? "LIBERO and RoboCasa only, integer control ticks 1–100. Omit for the planner default shown in the predicted plan. Omit on RoboTwin."
        : "LIBERO and RoboCasa only, integer control ticks 1–400. Omit to auto-scale from motion distance (recommended). Omit on RoboTwin." };
    const dx = { type: "number", required: true, description: "Displacement along odometry +X in metres, zero allowed." };
    const dy = { type: "number", required: true, description: "Displacement along odometry +Y in metres, zero allowed." };
    const dyaw = { type: "number", description: "Relative rotation about +Z in radians (<= 0.52 for TCP; <= 3.15 for base_delta)." };
    async function waitForJob(job, signal, maxWaitS = 180) {
        let cur = job;
        const id = cur?.id ?? cur?.job;
        if (!id || cur?.state !== "running") return cur;
        const deadline = Date.now() + maxWaitS * 1000;
        while (cur?.state === "running" && Date.now() < deadline) {
            if (signal?.aborted) {
                const err = new Error("Aborted");
                err.name = "AbortError";
                throw err;
            }
            const remS = Math.max(5, Math.min(60, Math.ceil((deadline - Date.now()) / 1000)));
            cur = await ego.call("POST", "/skill/wait", { job: id, timeoutS: remS }, signal, (remS + 30) * 1000);
        }
        return cur;
    }
    function atomic(name, route, description, parameters) {
        return defineTool({
            name, output, parameters,
            description: gate + "Executes one motion immediately after internal planning and plugin checks. " +
                description + " No automatic approach, retreat or compensation. Waits for completion and returns the job. " + verify,
            async execute(args, exec) {
                const unexpected = Object.keys(args).filter(k => !Object.hasOwn(parameters, k));
                if (unexpected.length) throw new Error("Unexpected action fields: " + unexpected.join(", "));
                let job = await ego.call("POST", route, { ...args, owner: ego.config?.owner }, exec.signal, 240_000);
                job = await waitForJob(job, exec.signal, 180);
                return json({ ...job, job: job.id ?? job.job });
            },
        });
    }
    const tools = native.map(tool => {
        if (tool.name === "ego_state") {
            return defineTool({
                name: tool.name, output, parameters: {},
                description: "Read motionAPI for this robot before any control. Returns measured robot state, native estimates, program_tracks, trialClock, currentSkill, rgbdCameras, and plugin status. No motion.",
                async execute(_args, exec) { return json(await ego.summary(exec.signal)); },
            });
        }
        if (tool.name === "ego_run_python") return liteResearchPython({
            ...tool,
            description: (legacy ? tool.description : tool.description.replace(", then predict a native skill.", ".")) + " Read native_objects_json as JSON. To plan precision motion return " +
                'result={"waypoints":[...]} and pass its program_id to ego_predict(skill="move_arms"). ' +
                "Remeasure after motion. A Python cell cannot issue commands.",
        }, ego, attachments);
        if (tool.name === "ego_explore") return { ...tool, description: gate + explore };
        if (tool.name === "ego_predict") {
            const p = tool.parameters.properties ?? tool.parameters;
            return defineTool({
                name: tool.name, output,
                description: legacy ? gate + "Plan without moving. Prefer move_arms for precise geometry, timed gripper actions or coordination. " +
                    "Use the exact waypoint fields in ego_state.motionAPI. Explicit waypoints have no automatic approach, grasp, base repositioning, compensation or retreat. " +
                    "Native manipulation cannot reposition the base. Approach first via navigate or explicit base commands. A missed pick returns without auto-retry. " +
                    "Inspect target, dock, spot and load clearance. Even a feasible plan can stop in execution. Replan after plugin, object or motion changes."
                    : gate + "Plan explicit waypoints without moving. Follow ego_state.motionAPI. Check clearance and gripper timing. No automatic approach, retreat or recovery.",
                parameters: {
                    ...(legacy ? {
                        ...p,
                        skill: { ...p.skill, required: true, enum: [...p.skill.enum, "move_arms"],
                            description: "move_arms with explicit waypoints or program_id. Among native skills only navigate (target or x,y) may drive the base. " +
                                "look_around can stop if a base turn is required. pick target, place on a support or at XY, open/close " +
                                "or press/turn_on/turn_off a target. Availability depends on embodiment and planner." },
                        at: { ...p.at, description: "For native place use a measured [x,y] destination in odometry metres or on. Explicitly reach a suitable base position first." },
                    } : {skill: {type: "string", required: true, enum: ["move_arms"]}}),
                    waypoints: { type: "array", items: { type: "object", properties: {}, additionalProperties: true },
                        description: "For move_arms only. 1–40 absolute waypoint objects in odometry metres/radians. Follow ego_state.motionAPI. Omit program_id." },
                    program_id: { type: "string",
                        description: "For move_arms only. Use the ID of a fresh successful Python result containing waypoints. Reuse invalidates prior waypoints and receipts even on failure. Predict again after rerunning. Omit waypoints." },
                },
                async execute(args, exec) {
                    const { skill, ...params } = args;
                    if (skill !== "move_arms") {
                        if (!legacy) throw new Error("Only move_arms is available");
                        if (params.program_id !== undefined || params.waypoints !== undefined)
                            throw new Error("Use skill=move_arms for waypoints or program_id");
                        if (skill === "fasten_onto" && params.drive === undefined) params.drive = false;
                        return nativeReceipt(await ego.predict(skill, params, exec.signal));
                    }
                    const keys = Object.keys(params);
                    if (keys.length !== 1 || !["waypoints", "program_id"].includes(keys[0]))
                        throw new Error("move_arms takes exactly one of waypoints or program_id. Put per-arm fields in each waypoint.");
                    const r = await ego.predict(skill, params, exec.signal);
                    return json({ ...r, receipt: r.id });
                },
            });
        }
        if (tool.name === "skill_run") return {
            ...tool,
            description: gate + "Execute a single-use receipt and wait for completion. move_arms sends exactly the planned commands. " +
                "Gripper goals can stay latched. " + (legacy ? "Native manipulation stops if it needs an implicit base drive. " : "") +
                "If still running after wait, call skill_status (do NOT call body_stop just because state is running). " + verify,
            async execute(args, exec) {
                const res = await tool.execute(args, exec);
                let parsed = null;
                if (res && typeof res === "object" && typeof res.state === "string") {
                    parsed = res;
                } else {
                    const text = res?.content?.[0]?.text;
                    if (typeof text === "string") {
                        try { parsed = JSON.parse(text); } catch {}
                    }
                }
                if (parsed?.state === "running" && (parsed?.id || parsed?.job)) {
                    const done = await waitForJob(parsed, exec.signal, 180);
                    return json({ ...done, job: done.id ?? done.job });
                }
                return res;
            },
        };
        if (tool.name === "skill_status") return defineTool({
            name: tool.name, output,
            parameters: {
                job: { type: "string", description: "Job ID to wait on / inspect. Omit to inspect current skill." },
                timeoutS: { type: "number", description: "Optional max seconds to wait for completion (default 120)." },
            },
            description: "Wait for a running job to finish (or return immediately if already terminal). Do NOT call body_stop merely because state is running.",
            async execute(args, exec) {
                if (args?.job) {
                    const maxS = Math.max(5, Math.min(180, Number(args.timeoutS ?? 120)));
                    const done = await waitForJob({ id: args.job, state: "running" }, exec.signal, maxS);
                    return json({ ...done, job: done.id ?? done.job });
                }
                return tool.execute(args, exec);
            },
        });
        if (tool.name === "body_stop") return {
            ...tool,
            description: "Emergency stop ONLY for genuine collision, wrong target, or safety hazard. Never call body_stop just because a healthy motion is still running.",
        };
        if (tool.name === "ego_plugin_install") return {
            ...tool, description: "Install one Python bundle containing on_estimate, on_plan and on_motion. Inspect first. " +
                (legacy ? "Check native plans, explicit waypoints, atomic commands and carried-load clearance."
                        : "Check explicit waypoints, atomic commands and carried-load clearance."),
        };
        return tool;
    });
    tools.push(
        atomic("ego_move_tcp_delta", "/ego/move-tcp-delta",
            "Fine-tune the measured gripper centre along odometry axes by at most 0.12 m total, preserving orientation unless dyaw is specified. Full 3D translation is supported within RoboCasa arm reach.",
            { dx, dy, dz: { type: "number", required: true, description: "Vertical displacement in metres, positive up." }, dyaw, arm, ticks }),
        atomic("ego_gripper", "/ego/gripper",
            "Open or close one gripper at its current position. Opening can release a load. Verify contact and object identity from sensors.",
            { action: { type: "string", required: true, enum: ["open", "close"], description: "Single gripper command." }, arm, ticks }),
        atomic("ego_base_delta", "/ego/base-delta",
            "RoboCasa only. Translate the mobile base by at most 1.50 m total in odometry axes and apply a relative yaw up to 3.15 rad (supports a 180 deg turn in one call). Omit ticks to auto-scale. Check the entire swept volume of the arm and any carried object.",
            { dx, dy, dyaw: { ...dyaw, required: true }, ticks }),
    );
    return tools;
}
