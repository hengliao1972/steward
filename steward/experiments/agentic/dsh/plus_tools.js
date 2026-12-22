// Lite reuses these native parameters in legacy mode.
// The runtime is authoritative for admission, plugin revisions and interruption.
function universalPlusTools(ego, profile, attachments) {
    if (profile === "toy" || !ego.supportsPerceptionPython?.() || !ego.supportsRuntimePlugins?.()) {
        throw new Error("universal_lite needs /ego/control assemblyProfile=off, perceptionPython=true and runtimePlugins=true");
    }
    const gate = "Before motion run ego_run_python with sam=true successfully and install all three callbacks. ";
    const descriptions = {
        report_problem: "Send an operator alert only. This does not stop the robot. Report an unresolved situation such as an unexpected error, a skill that keeps failing, or a task that cannot be done from here. Before calling, review your own tool calls in this turn and diagnose: which prediction or skill failed, the error text, how often it repeated, where you were, and how it relates to blockers, uncertainty, or missing or duplicate objects in the ego state. The operator console shows the report as an alert. Call it once, then stop.",
        ego_annotate: "Explicit affordances replace the entire set, including defaults. [] clears it. Use only observed capabilities, e.g. graspable for pick, support-surface for ordinary place on, receptacle for containment, stackable on the held object for nesting, container, pourable, flat, screwdriver or pullable. Use exact strings. A category label or \"surface\" alone does not grant \"support-surface\". Edit the planning belief only. Record what you have identified an object to be when the perceived category is wrong or unknown (for example \"unknown\" for a box or a puzzle piece). Your label replaces its category, and the affordances you name replace the category's defaults, so prediction and planning treat it accordingly: graspable (can be picked), support-surface (things can be put on it), receptacle (things can be put in it), container, pourable (can be carried with its contents and poured), flat.",
        ego_forget: "Remove a false perception from memory only. The physical object stays in place. Use it only for an object that is physically implausible (marked `unsupported`: floating with nothing under it, or inside another solid object) and that you looked for again, with ego_observe from a place where its spot is in view, without perceiving it (its lastSeenAgoS keeps growing). The robot refuses an object it holds or perceived in the last few seconds.",

        ego_state: "Read native Universal estimates, robot pose, current skill, holding and object IDs. Check current geometry with RGB-D before correcting a native ID.",
        ego_observe: "Refresh Universal perception using physical cameras and native SAM without commanding motion. Use ego_state for the fused estimates and IDs.",
        ego_explore: gate + "Start physical exploration. The robot may move its base. Use ego_observe for a stationary refresh.",
        skill_run: gate + "Execute an admitted Universal receipt once. Even pick and place may move a mobile base. If still running, poll skill_status. Inspect feedback and fresh RGB-D after each attempt. A completed skill does not prove the task succeeded.",
        skill_status: "Read this job's execution state, native feedback, errors and last motion when available. Inspect ego_plugin_status after a hook intervention.",
        body_stop: "Request a stop of the running skill. A synchronous robot command can finish before the stop takes effect.",
        ego_estimator_inspect: "Read callback signatures, shared state, supported decisions, active bundle and current revision. Read before writing the plugin.",
        ego_plugin_status: "Read installed revision, latest proposals, active callbacks, faults and execution counts.",
        ego_plugin_test: "Try all three callbacks against a current sensor sample and synthetic command in a disposable sandbox. No motion or installation.",
        ego_plugin_install: "Install one Python bundle defining on_estimate(ctx), on_plan(ctx), on_motion(ctx). Inspect the API first. Use fresh measurements and check base movement for every mobile skill, including place.",
        ego_plugin_update: "Replace the installed Python bundle under the same name. Send all three callbacks, then predict again. Plugin state resets.",
        ego_plugin_remove: "Remove the installed bundle and its shared state. Reinstall a bundle before further motion.",
    };
    const py = pythonTool(ego, attachments);
    const tools = [
        ...standardTools(ego),
        {
            ...py,
            description: py.description.split(" For an action review")[0] +
                " Read robot_json, program_tracks_json and last_motion_json when present using json.loads(str(f[key])). " +
                'To publish measured objects use result={"ego_updates":[{"key":"stable_alias","label":"category","center_m":[x,y,z],"size_m":[l,w,h]}]}. ' +
                "Use odometry metres and positive extents. Include id with the actual ego_state ID to correct an existing object. Reuse the same key. " +
                "Check the returned writes and ego_state for accepted IDs. Refresh object positions after motion, then predict a native skill.",
        },
        ...pluginTools(ego).filter(t => t.name !== "ego_plugin_select"),
    ];
    return tools.map(tool => {
        if (tool.name === "ego_predict") {
            // DSH turns the argument specification into a JSON Schema and captures it
            // in the execute closure. Recompile the extended schema with defineTool.
            const p = tool.parameters.properties ?? tool.parameters;
            // Preserve native parameters and expose the runtime's extra control skills.
            return defineTool({
                name: tool.name,
                output: { schema: JSON_OUTPUT, render: (_a, v) => text(v) },
                description: gate + "Plan a Universal skill without executing it. Use IDs from ego_state or accepted ego_updates. " +
                    "Inspect the full native plan, targetP, dock, spot, issues and risk before skill_run. A mobile base may drive, turn or retreat even for pick, place and open. " +
                    "The plan can choose a different spot. Check gripper and load clearances. Replan after updating objects or plugins.",
                parameters: {
                    ...p,
                    x: { ...p.x, description: "navigate only. Base goal x in odometry metres." },
                    y: { ...p.y, description: "navigate only. Base goal y in odometry metres." },
                    skill: { ...p.skill, required: true, enum: [...new Set([...p.skill.enum, "look_around", "press", "turn_on", "turn_off"])],
                        description: "navigate to target or x,y. pick target. place on support or at XY. open/close target. press/turn_on/turn_off a control target. look_around explores. Availability depends on embodiment and planner." },
                    arm: { ...p.arm, description: "Dual arm only. Select L or R explicitly or omit for native arm selection." },
                    target: { ...p.target, description: "Native ID for pick, open, close, press, turn_on, turn_off or target-relative navigate." },
                    on: { ...p.on, description: "Support or container ID for place, pour, wipe or insertion. For place omit at." },
                    into: { type: "boolean", description: "For place on a container, request placement inside." },
                    offset: { ...p.offset, description: "Local [dx,dy] in metres from support centre for placement or wiping. For press/turn_on/turn_off, optional [dx,dy] or [dx,dy,dz] from object centre." },
                    yaw: { ...p.yaw, description: "Heading in radians for navigate, or requested yaw in radians for place. Inspect the actual plan and verify after release." },
                    at: { ...p.at, description: "Place at [x,y] in odometry metres. Omit on. The mobile base may reposition." },
                },
                async execute(args, exec) {
                    const { skill, ...params } = args;
                    if (skill === "fasten_onto" && params.drive === undefined) params.drive = false;
                    const r = await ego.predict(skill, params, exec.signal);
                    return json({ ...receiptView(r), plan: r.plan, ...(r.plugin ? {plugin: r.plugin} : {}) });
                },
            });
        }
        const updated = descriptions[tool.name] ? { ...tool, description: descriptions[tool.name] } : tool;
        const spec = updated.parameters.properties ?? updated.parameters;
        if (tool.name === "skill_run") {
            const timeoutS = { ...spec.timeoutS, description: "Seconds to wait for a reply (default 180). The job can continue after timeout. The episode deadline still applies." };
            const params = { ...spec, timeoutS };
            return { ...updated, parameters: updated.parameters.properties ? {...updated.parameters, properties: params} : params };
        }
        if (!tool.name.startsWith("ego_plugin_") || !spec.source) return updated;
        const { frames, ...params } = spec;
        params.source = { ...params.source, description: "Complete Python defining all three callbacks. Consult ego_estimator_inspect. Share memory via ctx['state']." };
        return { ...updated, parameters: updated.parameters.properties ? {...updated.parameters, properties: params} : params };
    });
}
