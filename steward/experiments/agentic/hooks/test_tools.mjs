import assert from 'node:assert/strict';
const {apply} = await import(process.argv[2]);
const calls = [], msg = {signal: undefined};
const ego = {
  assemblyProfile: async () => 'off',
  estimatorPlugin: async p => (calls.push(p), p),
  runPerceptionPython: async p => (calls.push(p), {ok:true, writes:[{id:'e:10'}]}),
  predict: async (skill, params) => ({id:'rcpt-1', skill, params, plan:{targetP:[1,2,3]}, feasible:true}),
  run: async r => ({id:'job-1', receipt:r, state:'running', log:[]}),
  wait: async j => ({id:j, state:'succeeded', log:['ok']}),
};
async function tools(engine) {
  process.env.STEWARD_EGO_ENGINE = engine;
  const ts = new Map();
  await apply({ego, attachments:{}, tools:{register(t) {assert(!ts.has(t.name));ts.set(t.name,t);}}});
  return ts;
}
const native = await tools('universal');
assert(native.has('ego_observe'));
assert(!native.has('ego_run_python'));
assert.deepEqual([...(await tools('stock')).keys()], [...native.keys()]);
delete process.env.STEWARD_EGO_ENGINE;
const defaults = new Set();
await apply({ego, attachments:{}, tools:{register(t) {defaults.add(t.name);}}});
assert.deepEqual([...defaults], [...native.keys()]);
const bridge = await tools('bridge');
for (const k of ['ego_run_python','ego_plugin_install','skill_run','ego_state']) assert(bridge.has(k), k);
assert(!bridge.has('ego_observe'));
assert(!bridge.has('ego_gripper'));
const move = bridge.get('ego_predict');
assert.deepEqual(move.parameters.properties.skill.enum, ['move_arms']);
await assert.rejects(move.execute({skill:'pick'},msg));
assert.equal((await move.execute({skill:'move_arms',program_id:'prog-1'},msg)).params.program_id, 'prog-1');
assert.equal((await bridge.get('ego_run_python').execute({source:'result={}',sam:true},msg)).writes[0].id, 'e:10');
assert.equal((await bridge.get('ego_plugin_install').execute({name:'example',source:'three'},msg)).action,'install');
console.log('PASS: bridge',bridge.size);
