// Three virtual robot ports. Use the real Steward client for every tool.
function portTools(ego, profile, attachments) {
    const selected=standardTools(ego).filter(t=>['skill_run','skill_status','body_stop','report_problem'].includes(t.name))
    selected.push(...pluginTools(ego).filter(t=>t.name!=='ego_plugin_select'))
    const output={schema:JSON_OUTPUT,render:(_a,v)=>text(v)}
    selected.push(defineTool({name:'ego_state',
      description:'Read current body-specific waypoint contract (motionAPI), measured joints and TCP, cameras, grippers, remaining steps, track registry and hook status. Does not move.',
      parameters:{},output,async execute(_args,exec){return json(await ego.summary(exec.signal))}}))
    const py=pythonTool(ego,attachments)
    selected.push({...py, description:py.description.split(' For an action review')[0]+
      ' f0 also includes robot_json with TCP and encoders, program_tracks_json and last_motion_json (json.loads(str(f[key]))). Only your code creates objects. Optionally publish result={"ego_updates":[{"key":"stable_alias","label":"shape","center_m":[x,y,z],"size_m":[l,w,h]}]}; update the same key on later views. All positions use T_odom_camera and metres. Return result={"waypoints":[...]} to plan from code via program_id. A successful sam=true cell and installation of three hooks are required before motion. No motion from the cell.'})
    selected.push(defineTool({name:'ego_predict',
      description:'No motion. Validate exactly one source of waypoints under move_arms. Consult ego_state.motionAPI for this body. Verify geometry from fresh measurements. Returns single-use receipt id for skill_run. Only schema, arm feasibility where applicable and plugin veto checked. Never assumes collision freedom or task completion. Program waypoints expire after motion. Reusing source revokes its previous waypoints and receipts even if the new run fails.',
      parameters:{
        skill:{type:'string',enum:['move_arms'],description:'Explicit measured waypoints.'},
        program_id:{type:'string',description:'ID of successful ego_run_python result containing waypoints. Use this OR inline waypoints.'},
        waypoints:{type:'json',description:'Array of 1..40 commands as documented in ego_state.motionAPI. Choose all paths and durations. No automatic grasp, placement or compensation.'}
      },output,async execute(args,exec){
        const {skill,...params}=args
        return json(await ego.predict('move_arms',params,exec.signal))
      }}))
    const desc={
      skill_run:'Execute one admitted receipt. Commands and gripper goals may remain latched after it ends. If running, poll skill_status. Inspect actual poses and fresh RGB-D. Task success is determined externally.',
      skill_status:'Poll the same job ID without stepping. Check actual poses and gripper feedback.',
      body_stop:'Request an interruption at the next command boundary. Cannot undo motion already sent.',
      ego_estimator_inspect:'Read the exact Python callback contract and current revision. No motion.',
      ego_plugin_test:'Preview on current sensor data and one synthetic command in a disposable sandbox. Does not install.',
      ego_plugin_install:'Install your own shared Python bundle containing on_estimate, on_plan and on_motion. Call ego_estimator_inspect first and use meaningful sensor checks for this task. No motion.',
      ego_plugin_status:'Inspect the installed revision, counts and most recent decisions.',
      ego_plugin_remove:'Remove callbacks and their state. Install a new bundle to continue.',
      report_problem:'Record an issue. This does not interrupt motion.'
    }
    return selected.map(t=>desc[t.name]?{...t,description:desc[t.name]}:t)
}
