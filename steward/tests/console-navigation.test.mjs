/** Console regressions exercise the shipped camera, chat and label handlers. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('../src/steward/world/console.html', import.meta.url), 'utf8');

test('World, Ego and Doro remember separate models and send only applicable controls', async () => {
  const storage = new Map(), sent = [];
  const select = () => ({ parentElement: {}, replaceChildren(...items) { this.items = items; } });
  const controls = {
    doroModel: select(), doroEffort: select(), doroOptions: { dataset: {} }, sys2Notice: {}, chatInput: {},
    doroBudget: { parentElement: {}, value: '5', valueAsNumber: 5, reportValidity: () => true },
  };
  const ordinary = { available: true, modelOptions: { default: '', models: { '': [], 'sys-2': [] } } };
  const agents = { robot: ordinary, world: ordinary };
  const context = vm.createContext({
    $: id => controls[id], chatState: { agents }, state: { controller: 'robot-1' }, chatTarget: 'world',
    document: { createElement: () => ({ append(...items) { this.items = items; } }) },
    Option: class { constructor(text, value) { Object.assign(this, { text, value }); } },
    localStorage: { getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value) },
    doroFeed: null, refreshChat() {}, showError(error) { throw error; },
    api: (_method, _path, payload) => sent.push(JSON.parse(JSON.stringify(payload))),
  });
  vm.runInContext(html.slice(html.indexOf('const effortNames ='), html.indexOf('function renderStatus()'))
    + html.slice(html.indexOf('async function sendChat()'), html.indexOf("$('chatSend').onclick")), context);
  const render = target => { context.chatTarget = target; context.renderModelOptions(agents[target]); };
  const send = async () => { controls.chatInput.value = 'hello'; await context.sendChat(); };
  const choose = () => {
    const options = controls.doroModel.items.flatMap(item => item.items ?? [item]);
    assert.deepEqual(options.filter(o => o.text === 'Sys-2').map(o => o.value), ['sys-2']);
    controls.doroModel.value = 'sys-2';
    controls.doroModel.onchange();
    assert.equal(controls.sys2Notice.hidden, false);
    assert.equal(controls.doroEffort.parentElement.hidden, true);
  };
  render('world'); choose(); await send();
  render('robot');
  assert.equal(controls.doroModel.value, '');
  assert.equal(controls.doroBudget.parentElement.hidden, true);
  await send();
  context.state.controller = 'doro-bot';
  render('robot');
  await send();
  assert.equal(sent.length, 2);
  const modelOptions = JSON.parse(readFileSync(new URL('expected/doro-chat-models.json', import.meta.url)));
  agents.robot = { available: true, defaultMaxModelCalls: 100, modelOptions };
  render('robot');
  assert.equal(controls.doroModel.value, modelOptions.default);
  assert.equal(controls.doroBudget.parentElement.hidden, false);
  choose(); await send();
  render('world');
  assert.equal(controls.doroModel.value, 'sys-2');
  assert.deepEqual(sent, [
    { agent: 'world', controller: 'robot-1', message: 'hello', model: 'sys-2' },
    { agent: 'robot', controller: 'robot-1', message: 'hello' },
    { agent: 'robot', controller: 'doro-bot', message: 'hello', model: 'sys-2', maxModelCalls: 5 },
  ]);
});

const cameraScript = html.slice(html.indexOf('function cameraFrame('), html.indexOf('function project('));
const script = html.slice(html.indexOf('let viewPosting ='), html.indexOf('// ------------------------------------------------------------------ refresh'));
assert.ok(script.includes('function postView()') && script.includes("vp.addEventListener('keydown'"));

test('World and Ego labels name house objects even when their task role is unknown', () => {
  const world = { labels: [], clearRect() {} }, ego = { labels: [], clearRect() {} };
  const objects = ['table', 'sofa', 'bread'].map((category, i) => ({
    id: `e:${i + 1}`, category, role: i === 0 ? 'unknown' : category,
    center: [i * 2, 0, 0.5], size: [1, 1, 1], existence: 1,
  }));
  const groundTruth = objects.map(o => ({ ...o, id: `w:${o.category}`, role: 'object' }));
  groundTruth.push({ id: 'w:floor/floor', category: 'floor', role: 'environment' });
  const controls = {
    ovWorld: { getContext: () => world }, ovEgo: { getContext: () => ego },
    worldObjectBounds: { value: '' }, worldObjectCollision: { value: '' },
    showGtLabels: { checked: true }, showEgoLabels: { checked: true },
    showSigma: { checked: false }, showError: { checked: false },
  };
  const context = vm.createContext({
    $: id => controls[id], state: { loaded: true, groundTruth, robots: { robot: { ego: { objects } } } },
    robotId: 'robot', panes: { world: { rendered: {} }, ego: { rendered: {} } },
    cameraFrame: camera => camera,
    painter: ctx => ({ text: (_point, text) => ctx.labels.push(text), flush() {} }),
  });
  vm.runInContext(html.slice(html.indexOf('const NAMES ='), html.indexOf('const RENDER_W ='))
    + html.slice(html.indexOf('const label ='), html.indexOf('// ------------------------------------------------------------------ renders')),
  context);
  vm.runInContext('drawOverlays()', context);
  const expected = JSON.parse(readFileSync(new URL('expected/console-labels.json', import.meta.url), 'utf8'));
  assert.deepEqual({ world: world.labels, ego: ego.labels }, expected);
  const scene = JSON.parse(readFileSync(new URL('../src/steward/assets/merom_house/scene.json', import.meta.url), 'utf8'));
  for (const entity of scene.entities) {
    context.category = entity.category.value;
    assert.ok(vm.runInContext('NAMES[category]', context), `missing label for ${entity.category.value}`);
  }
});

function harness(t, { azimuth = 90, fps = 10, api } = {}) {
  let now = 0, nextFrame = 0;
  const frames = new Map(), posts = [], errors = [];
  const document = new EventTarget(), window = new EventTarget();
  document.hidden = false;
  const presets = ['south', 'southeast', 'southwest', 'top'].map(name => ({
    dataset: { view: name }, classList: { remove() {}, toggle() {} },
  }));
  document.querySelectorAll = () => presets;
  const panels = Object.fromEntries(['vpWorld', 'vpEgo'].map(id => {
    const panel = new EventTarget();
    panel.focus = () => {
      if (document.activeElement !== panel) document.activeElement?.blur();
      document.activeElement = panel;
    };
    panel.blur = () => { document.activeElement = null; panel.dispatchEvent(new Event('blur')); };
    panel.closest = () => null;
    panel.setPointerCapture = () => {};
    panel.classList = { add() {}, remove() {} };
    return [id, panel];
  }));
  const context = vm.createContext({
    document, window, performance: { now: () => now },
    requestAnimationFrame: fn => { const id = ++nextFrame; frames.set(id, fn); return id; },
    cancelAnimationFrame: id => frames.delete(id),
    $: id => panels[id], rad: deg => deg * Math.PI / 180,
    view: { lookat: [0, 0, 0.5], distance: 8, azimuth, elevation: -50 },
    state: { loaded: true }, fps, RENDER_W: 1024, RENDER_H: 768,
    panes: { world: {}, ego: {} }, drawOverlays() {},
    showError: message => errors.push(message),
    api: (...args) => { posts.push(structuredClone(args)); return api?.(...args); },
  });
  vm.runInContext(cameraScript + script, context);
  t.after(() => vm.runInContext('stopNavigation(false)', context));
  const event = (target, type, fields = {}) => {
    const e = new Event(type, { cancelable: true });
    Object.assign(e, { shiftKey: false, button: 0, pointerId: 1, ...fields });
    target.dispatchEvent(e);
    return e;
  };
  const key = (code, fields = {}, panel = panels.vpWorld) => event(panel, 'keydown', { code, ...fields });
  const step = async ms => {
    now += ms;
    const pending = [...frames.values()];
    frames.clear();
    for (const frame of pending) frame(now);
    // Flush the real postView promise and its single coalesced successor.
    await Promise.resolve(); await Promise.resolve();
  };
  const advance = async (ms, frameMs = 20) => {
    for (let elapsed = 0; elapsed < ms; elapsed += frameMs) await step(Math.min(frameMs, ms - elapsed));
  };
  return { context, panels, document, window, posts, errors, frames, key, event, step, advance,
    release: code => event(window, 'keyup', { code }),
    camera: () => JSON.parse(vm.runInContext('JSON.stringify(view)', context)),
  };
}

function close(actual, expected) { assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} != ${expected}`); }

function eye(h) { return JSON.parse(vm.runInContext('JSON.stringify(cameraFrame(view).pos)', h.context)); }

test('dragging after WASD turns in place instead of orbiting the translated target', async t => {
  for (const panelId of ['vpWorld', 'vpEgo']) {
    const h = harness(t), panel = h.panels[panelId];
    h.key('KeyD', {}, panel); await h.advance(500); h.release('KeyD');
    const position = eye(h);
    h.event(panel, 'pointerdown', { clientX: 100, clientY: 100 });
    h.event(panel, 'pointermove', { clientX: 200, clientY: 60 });
    eye(h).forEach((v, i) => close(v, position[i]));
    close(h.camera().azimuth, 55); close(h.camera().elevation, -38);
    assert.equal(h.camera().distance, 8);
    h.event(panel, 'pointerup');
  }
});

test('turning while walking retains the new position and subsequent movement follows the heading', async t => {
  const h = harness(t), panel = h.panels.vpWorld;
  h.event(panel, 'pointerdown', { clientX: 0, clientY: 0 });
  h.key('KeyW'); await h.advance(500);
  const position = eye(h);
  h.event(panel, 'pointermove', { clientX: 100, clientY: 0 });
  eye(h).forEach((v, i) => close(v, position[i]));
  await h.advance(500);
  const walked = eye(h), heading = 55 * Math.PI / 180;
  close(walked[0] - position[0], Math.cos(heading));
  close(walked[1] - position[1], Math.sin(heading));
  close(walked[2], position[2]);
  h.event(panel, 'pointermove', { clientX: 120, clientY: -20 });
  eye(h).forEach((v, i) => close(v, walked[i]));
});

test('looking above the horizon keeps the camera position and the displayed frame overlays', t => {
  const h = harness(t), panel = h.panels.vpWorld;
  const rendered = h.camera();
  h.context.panes.world.rendered = h.context.panes.ego.rendered = rendered;
  const position = eye(h);
  h.event(panel, 'pointerdown', { clientX: 0, clientY: 0 });
  h.event(panel, 'pointermove', { clientX: 0, clientY: -300 });
  close(h.camera().elevation, 40);
  eye(h).forEach((v, i) => close(v, position[i]));
  assert.equal(h.context.panes.world.rendered, rendered);
  assert.equal(h.context.panes.ego.rendered, rendered);
});

test('an interrupted drag cannot turn the camera on a later pointer move', t => {
  for (const stop of [
    h => h.event(h.panels.vpWorld, 'lostpointercapture'),
    h => h.panels.vpWorld.blur(),
    h => h.event(h.window, 'blur'),
    h => { h.document.hidden = true; h.event(h.document, 'visibilitychange'); },
  ]) {
    const h = harness(t), panel = h.panels.vpWorld;
    h.event(panel, 'pointerdown', { clientX: 0, clientY: 0 });
    h.event(panel, 'pointermove', { clientX: 100, clientY: -40 });
    stop(h);
    const before = h.camera();
    h.event(panel, 'pointermove', { clientX: 200, clientY: -80 });
    assert.deepEqual(h.camera(), before);
  }
});

test('WASD follows the view heading, keeps height and zoom, and has equal diagonal speed', async t => {
  for (const [code, x, y] of [['KeyW', 0, 2], ['KeyS', 0, -2], ['KeyA', -2, 0], ['KeyD', 2, 0]]) {
    const h = harness(t);
    assert.ok(h.key(code).defaultPrevented);
    await h.advance(1000);
    close(h.camera().lookat[0], x); close(h.camera().lookat[1], y);
    assert.equal(h.camera().lookat[2], 0.5);
    assert.equal(h.camera().distance, 8);
    assert.equal(h.camera().elevation, -50);
  }
  const rotated = harness(t, { azimuth: 0 });
  rotated.key('KeyW'); rotated.key('KeyD');
  await rotated.advance(1000);
  close(rotated.camera().lookat[0], Math.SQRT2);
  close(rotated.camera().lookat[1], -Math.SQRT2);
});

test('movement uses elapsed time, Shift accelerates, and opposing keys cancel', async t => {
  for (const frameMs of [10, 50]) {
    const h = harness(t);
    h.key('KeyW', { shiftKey: true });
    await h.advance(1000, frameMs);
    close(h.camera().lookat[1], 6);
    h.release('ShiftLeft');
    await h.advance(1000, frameMs);
    close(h.camera().lookat[1], 8);
    h.key('KeyS');
    await h.advance(1000, frameMs);
    close(h.camera().lookat[1], 8);
  }
  const delayed = harness(t);
  delayed.key('KeyW'); await delayed.step(5000);
  close(delayed.camera().lookat[1], 0.2);
});

test('release, focus loss, hidden page, Escape and page exit cancel held movement', async t => {
  for (const stop of [
    h => h.release('KeyW'), h => h.panels.vpWorld.blur(),
    h => h.event(h.window, 'blur'), h => h.key('Escape'),
    h => { h.document.hidden = true; h.event(h.document, 'visibilitychange'); },
    h => h.event(h.window, 'pagehide'),
    h => { h.context.state.loaded = false; },
  ]) {
    const h = harness(t);
    h.key('KeyW'); await h.advance(200); stop(h);
    const before = h.camera(); await h.advance(1000);
    assert.deepEqual(h.camera(), before); assert.equal(h.frames.size, 0);
    h.document.hidden = false; h.context.state.loaded = true;
    h.key('KeyW', { repeat: true }); await h.advance(200);
    assert.deepEqual(h.camera(), before);
  }
});

test('input descendants, composition, shortcuts and unloaded scenes do not consume WASD', async t => {
  const h = harness(t);
  for (const fields of [{ ctrlKey: true }, { metaKey: true }, { altKey: true }, { isComposing: true }]) {
    assert.equal(h.key('KeyW', fields).defaultPrevented, false);
    await h.advance(100);
  }
  const childEvent = new Event('keydown', { cancelable: true });
  Object.defineProperties(childEvent, { target: { value: {} }, code: { value: 'KeyW' } });
  h.panels.vpWorld.dispatchEvent(childEvent);
  assert.equal(childEvent.defaultPrevented, false);
  h.context.state.loaded = false;
  assert.equal(h.key('KeyW').defaultPrevented, false);
  await h.advance(100);
  assert.deepEqual(h.camera().lookat, [0, 0, 0.5]);
  assert.equal(h.posts.length, 0);
});

test('both panels acquire focus on click and drive the shared camera endpoint', async t => {
  const h = harness(t), recorded = [];
  for (const [panel, code] of [[h.panels.vpWorld, 'KeyW'], [h.panels.vpEgo, 'KeyD']]) {
    h.event(panel, 'pointerdown', { clientX: 0, clientY: 0, pointerId: 1 });
    assert.equal(h.document.activeElement, panel);
    h.event(panel, 'pointerup');
    h.key(code, {}, panel); await h.advance(500); h.release(code);
    await h.step(0);
    const last = h.posts.at(-1);
    assert.deepEqual(last.slice(0, 2), ['POST', '/console/view']);
    recorded.push(JSON.parse(JSON.stringify(last[2], (_, value) => typeof value === 'number' ? +value.toFixed(6) : value)));
  }
  h.event(h.panels.vpEgo, 'pointerdown', { clientX: 0, clientY: 0 });
  h.event(h.panels.vpEgo, 'pointermove', { clientX: 100, clientY: -40 });
  h.event(h.panels.vpEgo, 'pointerup'); await h.step(0);
  recorded.push(JSON.parse(JSON.stringify(h.posts.at(-1)[2], (_, value) => typeof value === 'number' ? +value.toFixed(6) : value)));
  const expected = JSON.parse(readFileSync(new URL('expected/console-navigation.json', import.meta.url), 'utf8'));
  assert.deepEqual(recorded, expected);
  assert.match(html, /id="vpWorld" tabindex="0"/);
  assert.match(html, /id="vpEgo" tabindex="0"/);
});

test('camera posts follow render FPS and flush the final position when released', async t => {
  const h = harness(t, { fps: 5 });
  h.key('KeyW'); await h.advance(1000);
  assert.equal(h.posts.length, 5);
  await h.advance(40); h.release('KeyW'); await h.step(0);
  assert.equal(h.posts.length, 6);
  close(h.posts.at(-1)[2].camera.lookat[1], 2.08);
});

test('slow updates coalesce to the latest position and failure stops movement visibly', async t => {
  let resolvePost, rejectPost;
  const h = harness(t, { api: () => new Promise((resolve, reject) => { resolvePost = resolve; rejectPost = reject; }) });
  h.key('KeyW'); await h.advance(500);
  assert.equal(h.posts.length, 1);
  resolvePost(); await h.step(0);
  assert.equal(h.posts.length, 2);
  close(h.posts[1][2].camera.lookat[1], 1);
  await h.advance(200);
  rejectPost(new Error('offline')); await h.step(0);
  assert.equal(h.frames.size, 0);
  const before = h.camera(); await h.advance(1000);
  assert.deepEqual(h.camera(), before);
  assert.equal(h.posts.length, 2);
  assert.match(h.errors[0], /视角更新失败.*offline.*重新操作/);
});

function benchmarkHarness(taxonomy) {
  const nodes = new Map();
  const $ = id => {
    if (!nodes.has(id)) nodes.set(id, {
      dataset: {}, get selectedOptions() { return this.options.filter(o => o.value === this.value); },
      hidden: id === 'benchPanel', value: '', classList: { toggle() {} }, focus() {}, setAttribute() {},
      querySelector() { return this; },
      replaceChildren(...options) { this.options = options; this.value = options[0].value; },
    });
    return nodes.get(id);
  };
  const calls = [];
  const rows = Array.from({ length: 52 }, (_, index) => ({ name: 'demo', index, params: { task: 'move-' + index } }));
  const api = async (method, path, body) => {
    if (path === '/console/benchmark/taxonomy') return taxonomy;
    if (path === '/console/benchmarks') return { revision: 'v1', groups: {
      demo: { splits: { train: rows, test: [{ ...rows[0] }] }, missing: [] },
      'libero-plus': { splits: { test: [{ name: 'libero-plus', index: 0, liberoIndex: 150,
        params: { suite: 'libero_spatial' }, taskName: 'bowl_table_12' }] }, missing: [] },
      held: { splits: { test: [{ ...rows[0] }] }, missing: [], portOnly: true },
      steward: { splits: { train: [{ name: 'puzzle-cat', index: 0 }] }, missing: [] },
    } };
    if (method === 'POST') calls.push(JSON.stringify(body));
    return { status: 'idle' };
  };
  const context = vm.createContext({
    esc: String, setHtml: (node, text) => { node.innerHTML = text; },
    $, api, displayBenchmark: job => calls.displayed = job, catalog: [{ name: 'local' },
      { name: 'robocasa365-open-cabinet', fixedBody: 'robocasa-panda-omron', built: true }],
    hostBody: 'steward-bot', bodies: [{ id: 'steward-bot', label: 'Steward' },
      { id: 'robocasa-panda-omron', label: 'PandaOmron' }], state: { loaded: true, scenario: 'puzzle-cat' },
    renderWorldTask: () => { $('task').textContent = '拼图 · 目标进度 0/12'; }, setText: (node, text) => { node.textContent = text; },
    Option: class { constructor(text, value) { Object.assign(this, { text, value }); } },
    clearTimeout, loadWorld: async name => calls.push(name),
  });
  vm.runInContext(html.slice(html.indexOf('function bodyLabel('), html.indexOf('function renderRobotTarget(')), context);
  vm.runInContext(html.slice(html.indexOf('// Benchmark selections'), html.indexOf("$('reset').onclick")), context);
  const choose = (id, value) => { $(id).value = value; $(id).onchange(); };
  return { $, choose, context, calls };
}

test('LIBERO labels include the unified index while dispatch keeps the adapter index', async () => {
  const { $, choose, calls } = benchmarkHarness();
  await $('benchRefresh').onclick();
  choose('benchGroup', 'libero-plus');
  choose('benchSplit', 'test');
  assert.match($('benchScene').options[1].text, /LIBERO #150.*libero_spatial.*bowl_table_12/);
  choose('benchScene', '0');
  await $('benchLoad').onclick();
  assert.deepEqual(JSON.parse(calls[0]), { benchmark: 'libero-plus', split: 'test', index: 0, revision: 'v1', mode: 'smoke' });
});

test('Benchmark selections reset dependent fields and dispatch the original filtered index', async () => {
  const { $, choose, context, calls } = benchmarkHarness();
  await $('benchRefresh').onclick();
  assert.equal($('benchGroup').value, 'steward');
  assert.equal($('benchScene').value, '0');
  assert.match($('task').textContent, /拼图/);
  assert.equal($('worldPanels').hidden, false);
  assert.ok(!html.includes('id="scenario"'));
  choose('benchGroup', 'demo');
  assert.equal($('task').textContent, '');
  assert.equal($('worldPanels').hidden, true);
  choose('benchSplit', 'train');
  $('benchFilter').value = 'move-40';
  $('benchFilter').oninput();
  assert.equal($('benchScene').options.length, 2);
  choose('benchScene', $('benchScene').options[1].value);
  vm.runInContext('picker.renderTask()', context);
  assert.equal($('task').textContent, '任务：move-40');
  await $('benchLoad').onclick();
  assert.deepEqual(JSON.parse(calls[0]), { benchmark: 'demo', split: 'train', index: 40, revision: 'v1', mode: 'smoke' });
  choose('benchGroup', 'held');
  assert.equal($('benchScene').value, '');
  assert.equal($('benchLoad').disabled, true);
  assert.deepEqual($('benchSplit').options.map(o => o.value), ['', 'test']);
  choose('benchSplit', 'test');
  choose('benchScene', '0');
  assert.equal($('benchAgent').hidden, true);
  choose('benchGroup', 'steward');
  choose('benchSplit', 'train');
  choose('benchScene', '0');
  await $('benchLoad').onclick();
  assert.equal(calls[1], 'puzzle-cat');
  choose('benchSplit', 'open');
  choose('benchScene', '0');
  await $('benchLoad').onclick();
  assert.equal(calls[2], 'local');
  choose('benchScene', '1');
  assert.equal($('body').value, 'robocasa-panda-omron');
  assert.equal($('body').options[0].disabled, true);
  assert.match($('body').title, /PandaOmron/);
  choose('benchScene', '0');
  assert.equal($('body').value, 'steward-bot');
  assert.equal($('body').options[1].disabled, true);
  assert.match($('body').title, /Steward/);
  assert.doesNotMatch($('task').textContent, /目标进度/);
  context.api = async (_method, path) => path === '/console/benchmarks'
    ? { revision: 'v2', requiresLinux: true, groups: { metaworld: { preview: true, nativeAgent: true, missing: [],
        splits: { train: [{ index: 0, params: { task: 'bin-picking-v3' } }] } } } }
    : { revision: 'v2', status: 'running', mode: 'preview', benchmark: 'metaworld', split: 'train', index: 0 };
  context.setTimeout = () => 1;
  await $('benchRefresh').onclick();
  assert.equal($('benchGroup').value, 'metaworld');
  assert.equal($('benchCameras').hidden, false);
  assert.equal($('worldPanels').hidden, true);
  vm.runInContext('picker.renderTask()', context);
  assert.equal($('task').textContent, '任务：拿起绿色方块，放入蓝色盒子里。');
  assert.equal($('benchAgent').hidden, false);
  assert.equal($('benchAgent').disabled, false);
  context.confirm = () => false;
  await $('benchAgent').onclick();
  assert.equal(calls.length, 3);
  context.confirm = () => true;
  context.api = async (method, path, body) => {
    assert.equal(path, '/console/benchmark/run');
    calls.push(JSON.stringify(body));
    return { ...body, status: 'running', phase: 'phase1', steps: 2, horizon: 500 };
  };
  await $('benchAgent').onclick();
  assert.deepEqual(JSON.parse(calls[3]), { benchmark: 'metaworld', split: 'train', index: 0, revision: 'v2', mode: 'agent' });
  assert.equal($('benchAgent').hidden, true);
  assert.equal($('benchCameras').hidden, false);
  assert.equal(calls.displayed.steps, 2);
  assert.match($('benchResult').textContent, /运行中.*phase1.*2\/500/);
  choose('benchGroup', 'steward');
  assert.equal($('benchCameras').hidden, true);
  const native = { revision: 'v3', requiresLinux: true, groups: {
    aloha: { preview: true, portOnly: true, missing: [], splits: { train: [{ index: 0, params: { task: 'transfer_cube' } }] } },
    libero: { preview: true, nativeAgent: true, missing: [], install: 'steward benchmark install --benchmark libero',
      splits: { train: [{ index: 0, params: { suite: 'libero_spatial' } }] } },
    robotwin: { missing: [], linuxDependency: 'MPLib 0.2.1', splits: { train: [{ index: 0, params: { key: '0' } }] } },
  } };
  context.api = async (_method, path) => path === '/console/benchmarks' ? native : { status: 'idle' };
  await $('benchRefresh').onclick();
  const select = name => { choose('benchGroup', name); choose('benchSplit', 'train'); choose('benchScene', '0'); };
  select('robotwin');
  assert.match($('benchHint').textContent, /MPLib/);
  assert.equal($('benchLoad').disabled, true);
  select('libero');
  assert.match($('benchHint').textContent, /install --benchmark libero/);
  assert.equal($('benchLoad').disabled, true);
  assert.equal($('benchAgent').disabled, true);
  select('aloha');
  assert.equal($('benchLoad').disabled, false);
  assert.equal($('benchAgent').hidden, true);
  assert.equal($('benchSmoke').hidden, false);
  context.api = async (_method, path, body) => {
    assert.equal(path, '/console/benchmark/run');
    assert.equal(body.mode, 'smoke');
    return { ...body, status: 'preparing' };
  };
  await $('benchSmoke').onclick();
  assert.equal($('benchStop').hidden, false);
  assert.equal($('benchCameras').hidden, true);
  context.api = async () => { throw new Error('offline'); };
  await $('benchRefresh').onclick();
  assert.equal($('benchGroup').options[1].value, 'steward');
  assert.match($('benchError').textContent, /offline/);
});

test('the recording switches opt in to failures only for the selected benchmark agent', async () => {
  const { $, context, choose } = benchmarkHarness();
  const calls = [];
  const selection = { splits: { train: [{ index: 0, params: { task: 'CloseDrawer' } }] }, missing: [] };
  context.confirm = () => true;
  context.api = async (method, path, body) => {
    if (path === '/console/benchmarks') return { revision: 'v1', groups: {
      robocasa: selection, libero: selection, calvin: selection,
      aloha: { splits: { test: [{ index: 0, params: { task: 'transfer_cube' } }] }, missing: [], portOnly: true },
      steward: { splits: { train: [{ name: 'puzzle-example', index: 0 }] }, missing: [] },
    } };
    if (method === 'GET') return { status: 'idle' };
    calls.push(JSON.parse(JSON.stringify(body)));
    const status = body.saveFailedTrajectory ? 'incomplete' : 'passed';
    return { ...body, status, trajectory: body.saveTrajectory ? { status: 'saved', path: 'saved-episode' } : null };
  };
  await $('benchRefresh').onclick();
  assert.equal($('benchSaveLabel').hidden, true);
  choose('benchGroup', 'robocasa');
  choose('benchSplit', 'train');
  choose('benchScene', '0');
  assert.equal($('benchSaveLabel').hidden, false);
  assert.equal($('benchSave').checked, false);
  assert.equal($('benchSaveFailedLabel').hidden, true);
  await $('benchAgent').onclick();
  assert.equal(calls[0].saveTrajectory, undefined);
  $('benchSave').checked = true;
  $('benchSave').onchange();
  assert.equal($('benchSaveFailedLabel').hidden, false);
  assert.equal($('benchSaveFailed').checked, false);
  await $('benchLoad').onclick();
  assert.equal(calls[1].saveTrajectory, undefined);
  await $('benchAgent').onclick();
  assert.equal(calls[2].saveTrajectory, true);
  assert.equal(calls[2].saveFailedTrajectory, undefined);
  assert.match($('benchResult').textContent, /saved-episode/);
  $('benchSaveFailed').checked = true;
  await $('benchAgent').onclick();
  assert.equal(calls[3].saveTrajectory, true);
  assert.equal(calls[3].saveFailedTrajectory, true);
  assert.match($('benchResult').textContent, /任务未成功.*saved-episode/);
  $('benchSave').checked = false;
  $('benchSave').onchange();
  assert.equal($('benchSaveFailed').checked, false);
  assert.equal($('benchSaveFailedLabel').hidden, true);
  $('benchSave').checked = true;
  $('benchSave').onchange();
  $('benchSaveFailed').checked = true;
  choose('benchGroup', 'libero');
  assert.equal($('benchSave').checked, false);
  assert.equal($('benchSaveFailed').checked, false);
  assert.equal($('benchSaveLabel').hidden, false);
  for (const name of ['calvin', 'steward', 'aloha']) {
    choose('benchGroup', name);
    choose('benchSplit', name === 'aloha' ? 'test' : 'train');
    choose('benchScene', '0');
    assert.equal($('benchSaveLabel').hidden, false);
    if (name === 'aloha') assert.match($('benchHint').textContent, /启动端口录制.*外部控制器/);
    assert.equal($('benchSave').checked, false);
    $('benchSave').checked = true;
    $('benchSave').onchange();
    assert.equal($('benchAgent').hidden, false);
    await $('benchAgent').onclick();
    assert.equal(calls.at(-1).benchmark, name);
    assert.equal(calls.at(-1).mode, name === 'aloha' ? 'serve' : 'agent');
    assert.equal(calls.at(-1).saveTrajectory, true);
  }
});

test('Category counts group variants but launch the original split and scene index', async () => {
  const { $, choose, context, calls } = benchmarkHarness({
    revision: 'v1', environments: ['桌面', '工位'], tasks: ['移放', '拼图'], variants: ['基准', '光照'],
    labels: [
      { template: 'move', environment: '桌面', task: '移放', zone: '料箱', description: '移动方块' },
      { template: 'place', environment: '桌面', task: '移放', zone: '托盘', description: '摆盘' },
      { template: 'puzzle', environment: '工位', task: '拼图', zone: '拼图桌', description: '拼图' },
      { template: 'move', environment: '工位', task: '移放', zone: '货架', description: '移动方块' },
    ],
    groups: {
      demo: { train: Array.from({ length: 52 }, (_, i) => [i === 40 ? 0 : 1, 0]), test: [[0, 1]] },
      held: { test: [[3, 0]] },
      steward: { train: [[2, 0]] },
    },
  });
  await $('benchRefresh').onclick();
  await $('benchByTask').onclick();
  assert.equal($('benchCategories').hidden, false);
  assert.equal($('benchTemplate').value, 'puzzle');
  await $('benchLoad').onclick();
  assert.equal(calls[0], 'puzzle-cat');

  const cell = key => $('benchMatrix').onclick({ target: { closest: () => ({ dataset: { cell: key } }) } });
  cell('0:0');
  assert.match($('benchMatrix').innerHTML, /data-cell="0:0"[^>]*>53<\/button>/);
  $('benchTemplates').onclick();
  assert.match($('benchMatrix').innerHTML, /data-cell="0:0"[^>]*>2<\/button>/);
  assert.match($('benchTemplates').textContent, /3$/);
  choose('benchTemplate', 'move');
  assert.equal($('benchInstance').options.length, 2);
  assert.match($('benchCategoryDetail').textContent, /料箱.*移动方块.*train.*40/);
  await $('benchLoad').onclick();
  assert.deepEqual(JSON.parse(calls[1]), { benchmark: 'demo', split: 'train', index: 40, revision: 'v1', mode: 'smoke' });
  choose('benchInstance', '1');
  $('benchInstances').onclick();
  assert.match($('benchCategoryDetail').textContent, /光照.*test.*0/);
  context.confirm = () => true;
  await $('benchAgent').onclick();
  assert.deepEqual(JSON.parse(calls[2]), { benchmark: 'demo', split: 'test', index: 0, revision: 'v1', mode: 'agent' });
  $('benchByGroup').onclick();
  assert.equal($('benchCategories').hidden, true);
  assert.equal($('benchGroup').value, 'demo');
  assert.equal($('benchSplit').value, 'test');
  assert.equal($('benchScene').value, '0');
  await $('benchByTask').onclick();
  assert.equal($('benchInstance').value, '1');
  cell('0:1');
  assert.equal($('benchAgent').hidden, true);
  $('benchByGroup').onclick();
  choose('benchGroup', 'steward');
  choose('benchSplit', 'open');
  choose('benchScene', '0');
  await $('benchByTask').onclick();
  assert.equal($('benchLoad').disabled, true);
  $('benchByGroup').onclick();
  await $('benchLoad').onclick();
  assert.equal(calls[3], 'local');
});

test('Unavailable category data never changes the selected Benchmark scene', async () => {
  const { $, context, calls } = benchmarkHarness();
  await $('benchRefresh').onclick();
  context.api = async () => { throw new Error('分类文件不可用'); };
  await $('benchByTask').onclick();
  assert.equal($('benchCategories').hidden, true);
  assert.match($('benchCategoryError').textContent, /分类文件不可用/);
  await $('benchLoad').onclick();
  assert.equal(calls[0], 'puzzle-cat');
});

test('A mismatched taxonomy leaves the Benchmark picker usable', async () => {
  const { $, choose, calls } = benchmarkHarness({ revision: 'old' });
  await $('benchRefresh').onclick();
  await $('benchByTask').onclick();
  assert.equal($('benchCategories').hidden, true);
  assert.match($('benchCategoryError').textContent, /版本不一致/);
  choose('benchGroup', 'held');
  choose('benchSplit', 'test');
  choose('benchScene', '0');
  await $('benchLoad').onclick();
  assert.deepEqual(JSON.parse(calls[0]), { benchmark: 'held', split: 'test', index: 0, revision: 'v1', mode: 'smoke' });
});

test('Refreshing the catalog discards a delayed classification response', async () => {
  let finish;
  const pending = new Promise(resolve => { finish = resolve; });
  const { $ } = benchmarkHarness(pending);
  await $('benchRefresh').onclick();
  const loading = $('benchByTask').onclick();
  await $('benchRefresh').onclick();
  finish({ revision: 'old' });
  await loading;
  assert.equal($('benchCategoryError').textContent, '');
  assert.equal($('benchCategories').hidden, true);
  assert.equal($('benchByTask').disabled, false);
});
