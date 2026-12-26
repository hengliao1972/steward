import assert from 'node:assert/strict';
import {createServer} from 'node:http';
const {apply} = await import(process.argv[2]);
const {EgoRuntimeClient} = await import(process.argv[3]);
const calls = [], signal = AbortSignal.timeout(10000);
const summary = {motionAPI:'waypoints',program_tracks:[{id:'e:2'}],trialClock:{physicsSteps:2},
    rgbdCameras:['head_camera'],currentSkill:null,plugin:{active:true}};
const job = {id:'lite-job-1',state:'succeeded',log:[],postcondition:{actual:{stamp:5}}};
const location = {ok:true,found:true,status:'confirmed',camera:'head_camera',target:'red shoe',stamp:12,
    point_xy:[1,1],bbox_xyxy:[1,1,2,2],pixel_count:4,mask:{size_hw:[3,4],counts:[5,2,2,2,1]},
    position_camera_m:[0,0.1,0.8],position_odom_m:null};
let pointSegmentation=false;
const server = createServer(async (req,res)=>{
    let data = '';
    for await (const chunk of req) data += chunk;
    const args = data ? JSON.parse(data) : null;
    calls.push([req.method,req.url,args]);
    const response = req.url==='/ego/control' ? {assemblyProfile:'off',perceptionPython:true,runtimePlugins:true,pointSegmentation}
        : req.url==='/ego/perception/locate' ? location
        : req.url==='/ego/perception/python' ? {ok:true,program_id:'prog-1',sam:args.sam}
        : req.url==='/ego/estimator/plugin' ? args
        : req.url==='/ego/summary' ? summary : req.url==='/ego/predict'
        ? {...args,id:'lite-receipt-1',feasible:args.params.target!=='e:absent',
           plan:{targetP:[1,2,3],dock:[0.2,0.1],pathLength:0.8,floor:[0.53,.2]},
           trialClock:summary.trialClock,plugin:{revision:2}}
        : job;
    res.writeHead(200,{'content-type':'application/json'});
    res.end(JSON.stringify(response));
});
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
try {
    const ego = Object.assign(Object.create(EgoRuntimeClient.prototype), {
        base:'http://127.0.0.1:'+server.address().port,
        config:{timeoutMs:5000,owner:'test-owner'},
    });
    async function tools(engine,client=ego){
        process.env.STEWARD_EGO_ENGINE=engine;
        const ts=new Map();
        await apply({ego:client,attachments:{},tools:{register(t){assert(!ts.has(t.name));ts.set(t.name,t);}}});
        return ts;
    }
    delete process.env.STEWARD_LITE_LEGACY_SKILLS;
    const slim=await tools('universal_lite');
    assert.deepEqual([...slim.keys()].sort(), [
        'ego_state','ego_run_python','ego_predict','skill_run','skill_status','body_stop','report_problem',
        'ego_estimator_inspect','ego_plugin_status','ego_plugin_test','ego_plugin_install','ego_plugin_update',
        'ego_plugin_rollback','ego_plugin_remove','ego_move_tcp_delta','ego_gripper','ego_base_delta',
    ].sort());
    const plan=slim.get('ego_predict');
    assert.deepEqual(Object.keys(plan.parameters.properties).sort(), ['program_id','skill','waypoints']);
    assert.deepEqual(plan.parameters.properties.skill.enum,['move_arms']);
    await assert.rejects(plan.execute({skill:'pick',target:'e:2'},{signal}));
    assert.deepEqual(calls,[['GET','/ego/control',null]]);
    assert.equal((await plan.execute({skill:'move_arms',program_id:'py1'},{signal})).receipt,'lite-receipt-1');
    assert.doesNotMatch(slim.get('ego_run_python').description,/predict a native skill/);
    process.env.STEWARD_LITE_LEGACY_SKILLS='1';
    const u=await tools('universal'),s=await tools('stock'),l=await tools('universal_lite');
    assert.deepEqual([...u.keys()],[...s.keys()]);
    assert.equal(l.size,32);
    for(const k of u.keys())assert(l.has(k),k);
    for(const standard of [u,s]) {
        assert(!standard.get('ego_predict').parameters.properties.skill.enum.includes('move_arms'));
        assert(!standard.has('ego_gripper'));
    }
    const invoke=(name,args)=>l.get(name).execute(args,{signal});
    assert.deepEqual(await invoke('ego_state',{}),summary);
    assert.equal((await invoke('ego_run_python',{source:'result={}',sam:true})).sam,true);
    assert.equal((await invoke('ego_plugin_install',{name:'guard',source:'three'})).action,'install');
    const waypoints=[{tcp:[0.5,0.15,0.2],gripper:'open',ticks:10}];
    const r=await invoke('ego_predict',{skill:'move_arms',waypoints});
    assert.equal(r.receipt,'lite-receipt-1');
    assert.deepEqual(calls.at(-1),['POST','/ego/predict',{skill:'move_arms',params:{waypoints}}]);
    assert.deepEqual((await invoke('skill_run',{receipt:r.receipt})).postcondition,job.postcondition);
    assert.deepEqual((await invoke('skill_status',{job:job.id})).postcondition,job.postcondition);
    await invoke('ego_predict',{skill:'move_arms',program_id:'prog-1'});
    assert.deepEqual(calls.at(-1)[2].params,{program_id:'prog-1'});
    const pick=await invoke('ego_predict',{skill:'pick',target:'e:2'});
    assert.deepEqual(calls.at(-1)[2],{skill:'pick',params:{target:'e:2'}});
    assert.equal(pick.motion.mayMoveBase,false);
    assert.match(pick.motion.effects,/missed pick/);
    assert.equal(pick.plugin.revision,2);
    assert.deepEqual(pick.trialClock,summary.trialClock);
    assert.deepEqual(pick.plan.targetP,[1,2,3]);
    const place=await invoke('ego_predict',{skill:'place',at:[0.5,0.2]});
    assert.equal(place.motion.mayMoveBase,false);
    assert.match(place.motion.effects,/current base pose/);
    assert.match(place.motion.pathScope,/Automatic base motion is blocked/);
    assert.deepEqual(place.motion.baseDockXYM,[0.2,0.1]);
    assert.deepEqual(place.motion.objectTargetXYM,[0.53,0.2]);
    assert(Math.abs(place.motion.targetShiftM-.03)<1e-8);
    assert.equal(place.motion.routeLengthM,.8);
    assert.match(l.get('ego_explore').description,/Automatic base turns are blocked/);
    assert.doesNotMatch(l.get('ego_explore').description,/may move its base|Rotate a full circle/i);
    for (const skill of ['open','close','pour','wipe','look_around','press','turn_on','turn_off']) {
        const m=(await invoke('ego_predict',{skill})).motion;
        assert.equal(m.mayMoveBase,false);
        assert.match(m.pathScope,/blocked/);
        assert.doesNotMatch(m.effects,/dock|pull by moving|can move the base/i);
    }
    assert.equal((await invoke('ego_predict',{skill:'pick',target:'e:absent'})).motion.mayMoveBase,false);
    assert.equal((await invoke('ego_predict',{skill:'navigate',x:.2,y:.1})).motion.mayMoveBase,true);
    await invoke('ego_predict',{skill:'fasten_onto',part:'e:1',body:'e:2'});
    assert.equal(calls.at(-1)[2].params.drive,false);
    await invoke('ego_predict',{skill:'fasten_onto',part:'e:1',body:'e:2',drive:true});
    assert.equal(calls.at(-1)[2].params.drive,true);
    for(const [name,endpoint,args] of [
        ['ego_move_tcp_delta','/ego/move-tcp-delta',{dx:0,dy:0,dz:0.05,arm:'L'}],
        ['ego_gripper','/ego/gripper',{action:'open',ticks:8}],
        ['ego_base_delta','/ego/base-delta',{dx:0.1,dy:0,dyaw:0.2}]
    ]) {
        const got=await invoke(name,args);
        assert.equal(got.state,'succeeded');
        assert.equal(got.job,job.id);
        assert.deepEqual(got.postcondition,job.postcondition);
        assert.deepEqual(calls.at(-1),['POST',endpoint,{...args,owner:'test-owner'}]);
    }
    const n=calls.length;
    for (const args of [{skill:'move_arms'},{skill:'move_arms',program_id:'x',waypoints},
        {skill:'move_arms',waypoints:[42]},{skill:'pick',waypoints}]) await assert.rejects(invoke('ego_predict',args));
    await assert.rejects(invoke('ego_gripper',{action:'bad'}));
    await assert.rejects(invoke('ego_base_delta',{dx:0.01,dy:0}));
    assert.equal(calls.length,n);
    for (const engine of ['bridge','universal_plus','universal_lite']) {
        const profiles=[];
        for (pointSegmentation of [false,true]) {
            const client=Object.assign(Object.create(EgoRuntimeClient.prototype),{
                base:ego.base,config:EgoRuntimeClient.Config({endpoint:ego.base}),
            });
            const before=calls.length;
            const active=await tools(engine,client);
            profiles.push([...active.keys()]);
            assert.equal(active.has('ego_locate'),pointSegmentation,engine);
            const expected=[['GET','/ego/control',null]];
            if (pointSegmentation) {
                const args={target:location.target,camera:location.camera};
                assert.deepEqual(await active.get('ego_locate').execute(args,{signal}),location);
                expected.push(['POST','/ego/perception/locate',args]);
            }
            assert.deepEqual(calls.slice(before),expected,engine);
        }
        assert.deepEqual(profiles[1],[...profiles[0],'ego_locate'],engine);
    }
    console.log('PASS: stock, universal, lite',s.size,u.size,slim.size,l.size);
} finally {
    await new Promise(resolve=>server.close(resolve));
}
