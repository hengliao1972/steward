/** Local trajectory replay. The catalog is shared, only the selected episode is decompressed. */
(() => {
"use strict";
const $ = id => document.getElementById(id);
const root = document.documentElement.dataset.root;
const catalog = window.trajectoryCatalog;
const esc = value => String(value ?? "").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const pretty = value => JSON.stringify(value, null, 2);
const pre = value => "<pre>" + esc(typeof value === "string" ? value : pretty(value)) + "</pre>";
const option = (value, text) => '<option value="' + esc(value) + '">' + esc(text) + '</option>';
const numeric = value => Number(value).toLocaleString("en-US");
const clamp = (x,max) => Math.min(max, Math.max(0, Math.floor(Number(x) || 0)));
const split = {train:"Train",validation:"Val",test:"Test"};
const benchmarks = {libero:"LIBERO",robotwin:"RoboTwin",robocasa:"RoboCasa"};
const bench = m => benchmarks[m.benchmark] || m.benchmark;
const label = m => (split[m.split] || m.split) + " " + m.index;
const status = m => '<span class="badge ' + (m.success?"pass":"fail") + '">' + (m.success?"成功":"未成功") + '</span>';
const group = m => m.suite || bench(m);
const count = (rows, test) => rows.filter(test).length;
const tabs = {play:"同步回放",chat:"完整对话",vision:"图像与请求",action:"动作与状态",files:"数据文件"};
const link = (href,name,download=false) => '<a href="' + esc(href) + '" ' +
  (download?'download':'target="_blank" rel="noopener"') + '>' + esc(name) + '</a>';
const details = (name,body,open=false) => '<details' + (open?' open':'') + '><summary>' + esc(name) + '</summary>' + body + '</details>';
const folder = r => root + r.path.split("/").map(encodeURIComponent).join("/") + "/";
const local = path => {
  if(!path || path.split("/").some(k=>!k || k===".." || k===".")) throw Error("无效的相对路径");
  return folder(current) + "observations/" + path.split("/").map(encodeURIComponent).join("/");
};
function parse(text) {
  if(typeof text !== "string") return text;
  try { return JSON.parse(text); } catch(error) {
    if(error instanceof SyntaxError) return text;
    throw error;
  }
}
function bytes(s) {
  return Uint8Array.from(atob(s), c => c.charCodeAt(0));
}
function load(src) {
  return new Promise((resolve,reject)=>{
    const script=document.createElement("script");
    script.src=root+".browser/"+src+".js";
    script.onload=()=>{script.remove();resolve(script.payload);};
    script.onerror=()=>{script.remove();reject(Error("无法读取 "+src));};
    document.head.append(script);
  });
}
async function unpack(id) {
  const compressed = await load("episodes/"+encodeURIComponent(id));
  const stream = new Blob([bytes(compressed)]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}
let toastTimer;
function toast(text) {
  $("toast").textContent=text;
  $("toast").hidden=false;
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>{$("toast").hidden=true;},3200);
}
function show(title,content) {
  $("dialog-title").textContent=title;
  $("dialog-content").innerHTML=content;
  $("dialog").showModal();
  $("dialog").scrollTop=0;
}
function download(content,suffix,type="application/json") {
  const url=URL.createObjectURL(new Blob([content],{type}));
  const a=document.createElement("a");
  a.download=current.episode_id+suffix;
  a.href=url;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
const collections=new Map();
let current, data, rows=[], selection=[], generation=0, tab="play", tool=0, frame=0, request=0;
let byCall, byId, byStep, toolEvents, activePhoto, clock, videoFrame=0;
const dir=()=>$("datasets").value;
const profile=m=>[bench(m),m.version?"RSI "+m.version:"",split[m.split]||m.split].filter(Boolean).join(" · ");
function totals(items) {
  const passed=count(items,i=>i.success);
  const latest=new Map();
  for(const item of items){
    const key=JSON.stringify([item.suite,item.task,item.index]);
    if(!latest.has(key)||latest.get(key).ordinal<item.ordinal) latest.set(key,item);
  }
  const recorded=items.filter(i=>Number.isFinite(i.calls));
  const avg=recorded.length?(recorded.reduce((a,i)=>a+i.calls,0)/recorded.length).toFixed(1):"—";
  const images=items.some(i=>i.images!=null)?items.reduce((sum,i)=>sum+(i.images||0),0):null;
  return {passed, rate:(100*passed/items.length).toFixed(2)+"%",avg,images,latest:[...latest.values()]};
}
function dataset(name) {
  $("datasets").value=name;
  rows=collections.get(name);
  $("dir").textContent=name;
  const t=totals(rows);
  const results=t.latest.length===rows.length?
    [["回合",rows.length],["成功",t.passed+" / "+rows.length],["通过率",t.rate]]:
    [["任务 / 回合",t.latest.length+" / "+rows.length],["任务成功（取最新）",count(t.latest,r=>r.success)+" / "+t.latest.length],
      ["回合成功（含重跑）",t.passed+" / "+rows.length]];
  $("stats").innerHTML=[
    ...results,
    ["平均模型调用",t.avg],["观测图片",t.images==null?"未记录":numeric(t.images)]
  ].map(([k,v])=>'<div><small>'+k+'</small><strong>'+v+'</strong></div>').join("");
  const suites=new Set(rows.map(group));
  $("suite").innerHTML=option("","全部任务组")+[...suites].sort().map(s=>option(s,s)).join("");
  $("suite").hidden=suites.size<2;
  resetFilters();
}
function resetFilters(){
  $("suite").value=$("result").value=$("find").value="";
  filter();
}
function filter(){
  const q=$("find").value.trim().toLowerCase(), suite=$("suite").value;
  const test={
    "":()=>true, pass:r=>r.success,fail:r=>!r.success, errors:r=>r.errors, sam:r=>r.sam,
    images:r=>r.images,warning:r=>r.training_eligible===false
  }[$("result").value];
  selection=rows.filter(r=>(!suite||group(r)===suite)&&test(r)&&
    [r.instruction,r.task,r.episode_id,label(r),...r.tools].join(" ").toLowerCase().includes(q));
  $("count").textContent="显示 "+selection.length+" / "+rows.length+" 个回合";
  $("list").innerHTML=selection.map(r=>`<button class="sample" data-id="${esc(r.episode_id)}">
    ${r.preview?`<img loading="lazy" alt="" src="${esc(folder(r)+"observations/"+r.preview.split("/").map(encodeURIComponent).join("/"))}">`:""}
    <span class="sample-desc"><span class="row apart"><b>${esc(label(r))}</b>${status(r)}</span>
    <span class="instruction" title="${esc(r.instruction)}">${esc(r.instruction||r.task)}</span>
    <small>${esc(group(r))} · ${esc(r.calls??"—")} 次调用</small></span></button>`).join("")||'<p class="notice">没有匹配的回合。</p>';
  highlight();
}
function highlight(){
  for(const b of $("list").querySelectorAll("button")) b.setAttribute("aria-current",String(b.dataset.id===current?.episode_id));
}
function route() {
  if(!current) return;
  const hash=new URLSearchParams({dataset:dir(),episode:current.episode_id,tab,tool:String(tool+1),frame:String(frame)});
  if(tab==="play"&&data.state.video_time_s) hash.set("video",String(videoFrame));
  if(tab==="vision") hash.set("request",String(request+1));
  history.replaceState(null,"","#"+hash);
}
function restore() {
  const params=new URLSearchParams(location.hash.slice(1));
  const match=location.hash?catalog.find(r=>r.episode_id===params.get("episode")):catalog.at(-1);
  const name=match?.dataset||params.get("dataset")||collections.keys().next().value;
  if(!collections.has(name)){
    $("detail").innerHTML='<p class="notice">找不到这个数据集，请从上方重新选择。</p>';
    return;
  }
  dataset(name);
  if(!match&&params.has("episode")){
    toast("原回合已移出目录，显示本数据集最新回合。");
    choose(rows.reduce((a,b)=>a.ordinal>b.ordinal?a:b));
    return;
  }
  choose(match||rows[0],params);
}
async function choose(item,params=new URLSearchParams()){
  stop();
  const token=++generation;
  current=item;
  data=null;
  highlight();
  $("list").classList.remove("expanded");
  $("toggle-list").textContent="展开列表";
  $("detail").innerHTML='<p class="notice" role="status">正在加载 '+esc(label(item))+'…</p>';
  try {
    const episode=await unpack(item.episode_id);
    if(token!==generation) return;
    if(episode.meta.episode_id!==item.episode_id) throw Error("索引与回合 ID 不一致");
    data=episode;
    byCall=new Map();
    for(const f of data.frames){
      if(!byCall.has(f.tool_call_id)) byCall.set(f.tool_call_id,[]);
      byCall.get(f.tool_call_id).push(f);
    }
    byId=new Map(data.frames.map(f=>[f.observation_id,f]));
    byStep=new Map(data.attempts.filter(a=>a.decision_step!=null).map(a=>[a.decision_step,a]));
    toolEvents=new Map(data.annotations.tool_events.map(e=>[e.row,e]));
    tool=clamp(Number(params.get("tool"))-1,Math.max(0,data.calls.length-1));
    frame=clamp(params.get("frame"),data.meta.frames-1);
    request=clamp(Number(params.get("request"))-1,Math.max(0,data.attempts.length-1));
    header();
    switchTab(Object.hasOwn(tabs,params.get("tab"))?params.get("tab"):"play");
    if(tab==="play" && params.has("video") && data.state.video_time_s){
      seekVideoFrame(Number(params.get("video")));
      route();
    }
    const selected=$("list").querySelector('[aria-current="true"]');
    if(selected) $("list").scrollTop=selected.offsetTop-$("list").offsetTop;
  } catch(error){
    if(token!==generation) return;
    $("detail").innerHTML='<p class="notice">回合加载失败。'+esc(error.message)+'。请刷新目录或用 dataset browse 重建索引。</p>';
  }
}
function header(){
  const m=data.meta;
  const exit=data.calls.findLast(c=>c.tool==="Exit")?.arguments;
  const verdict=data.verdict?.["eval.json"];
  const result=data.verdict?.["result.json"];
  const reason=[verdict,result].flatMap(v=>[v?.failure_reason,v?.failureReason,v?.reason,v?.last_error,v?.error,v?.message]).find(Boolean);
  const note=reason?(typeof reason==="string"?reason:pretty(reason)):null;
  $("detail").innerHTML=`<section class="info">
    <div class="row apart"><div class="row"><b class="kicker">${esc(bench(m))}　/　${esc(label(m))}</b>${status(m)}
    ${m.training_eligible===false?'<span class="badge fail">仿真异常 · SFT 排除</span>':""}</div>
    <button class="text" data-op="link">复制回合链接</button></div>
    <h1>${esc(m.instruction||m.task)}</h1>
    <div class="row sub">${[m.suite,m.model,m.robot,m.init!=null?"初始状态 "+m.init:"seed "+(m.seed??"—"),
      (m.calls??"—")+" 次模型调用",data.calls.length+" 次工具调用",m.steps+" 个动作"].filter(Boolean).map(v=>"<span>"+esc(v)+"</span>").join("")}</div>
    <div class="verdict"><div class="row apart"><strong>系统判定 · ${m.success?"成功":"未成功"}</strong>
      <button data-op="verdict" class="text">${verdict?"查看系统返回":"查看判定字段"} ›</button></div>
      ${note?'<p>'+esc(note)+'</p>':!m.success&&verdict?'<small>系统未给出文字失败原因。</small>':""}
      ${!verdict?'<small>仅保存了判定字段，没有完整评测返回。</small>':""}
      ${exit?details("Agent 退出摘要 · "+exit.reason,esc(exit.summary||"无摘要")):"<small>没有记录到 Exit 调用。</small>"}
    </div>
  </section><nav id="tabs">${Object.entries(tabs).map(([k,v])=>`<button data-tab="${k}">${v}</button>`).join("")}</nav>
  <section id="pane"></section>`;
}
function switchTab(name){
  stop();
  tab=name;
  for(const b of $("tabs").children) b.setAttribute("aria-pressed",String(b.dataset.tab===tab));
  ({play:replay,chat:chat,vision:vision,action:actions,files:files})[tab]();
  route();
}

const videoTimes=()=>data.state.video_time_s??data.state.time_s;
const videoRate=()=>data.meta.video_fps??data.meta.control_freq;
const videos=()=>Array.from(document.querySelectorAll(".cameras video"));

function replay(){
  const m=data.meta;
  $("pane").innerHTML=`<div class="play-grid"><section class="media">
    <div class="row apart"><h2>轨迹录像</h2><small>${m.cameras.length} 个视角 · ${videoTimes().length} 帧 · ${Number(videoRate().toFixed(2))} FPS</small></div>
    <div class="cameras">${m.cameras.map((cam,i)=>`<figure>
      <video muted playsinline preload="auto" aria-label="${esc(cam)}" id="cam-${i}"></video>
      <figcaption>${esc(cam)}</figcaption></figure>`).join("")}</div>
    <div class="row apart"><b id="frame"></b><small id="time"></small></div>
    <input type="range" id="seek" aria-label="录像帧" min="0" max="${videoTimes().length-1}" value="0">
    <div class="row controls"><button data-op="back" aria-label="上一帧" title="上一帧（←）">‹</button>
      <button data-op="play" id="play" class="primary">播放</button><button data-op="forward" aria-label="下一帧" title="下一帧（→）">›</button>
      <select id="speed" aria-label="播放速度"><option value="0.25">0.25×</option><option selected value="1">原速</option><option value="2">2×</option><option value="4">4×</option></select>
      <button data-op="end">末帧</button></div>
    <div class="subline" id="motion"></div>
    <div id="observation"></div>
  </section>
  <section id="decision">
    <div class="row apart"><h2>Agent 工具调用</h2><small id="position"></small></div>
    ${data.calls.length?`<div class="row controls"><button data-op="prior" id="prior" aria-label="上一次调用" title="上一次调用">‹</button>
    <select id="step" aria-label="选择工具调用">${data.calls.map((c,i)=>option(i,"Step "+c.step+" · "+c.tool)).join("")}</select>
    <button data-op="next" id="next" aria-label="下一次调用" title="下一次调用">›</button></div>
    <div id="pair"></div>`:'<p class="notice">本回合没有工具调用。</p>'}
  </section></div>
  ${data.calls.length?`<section class="sequence"><div class="row apart"><h2>工具序列</h2>
    <select id="kind" aria-label="筛选工具">${option("","全部工具")+current.tools.map(k=>option(k,k)).join("")}</select></div>
    <div class="chips" id="sequence"></div></section>`:""}`;
  const token=generation;
  m.cameras.forEach((cam,i)=>{
    const video=$("cam-"+i);
    video.onloadedmetadata=()=>{if(token===generation && video.isConnected && clock==null) seekVideo(video);};
    video.muted=true;
    video.onerror=()=>{if(video.isConnected) video.parentNode.insertAdjacentHTML("beforeend",'<small>录像加载失败，请在数据文件中打开 MP4。</small>');};
    video.src=folder(current)+encodeURIComponent(cam)+".mp4";
  });
  $("seek").oninput=e=>{stop();scrub(Number(e.target.value));route();};
  if(data.calls.length){
    $("step").onchange=e=>pickTool(Number(e.target.value));
    $("kind").onchange=sequence;
    displayTool();
  }
  seek(frame);
}
function sequence(){
  const kind=$("kind").value;
  $("sequence").innerHTML=data.calls.map((c,i)=>!kind||kind===c.tool?
    `<button data-tool="${i}" aria-pressed="${tool===i}" class="${c.status==="error"?"error":""}">${c.step} · ${esc(c.tool)}</button>`:"").join("");
}
function seekVideo(video){
  video.currentTime=(videoFrame+0.01)/videoRate();
}
function lowerBound(times,time){
  let lo=0,hi=times.length;
  while(lo<hi){
    const mid=(lo+hi)>>>1;
    if(times[mid]<time) lo=mid+1;
    else hi=mid;
  }
  return Math.min(lo,times.length-1);
}
function seek(control){
  const index=lowerBound(videoTimes(),data.state.time_s[control]);
  seekVideoFrame(index,true,control);
}
function seekVideoFrame(next,reposition=true,control=null){
  videoFrame=clamp(next,videoTimes().length-1);
  const stamp=videoTimes()[videoFrame];
  const times=data.state.time_s;
  const i=lowerBound(times,stamp);
  frame=control??(times[i]>stamp+1e-8?Math.max(0,i-1):i);
  $("seek").value=videoFrame;
  $("frame").textContent="帧 "+videoFrame+" / "+(videoTimes().length-1);
  $("time").textContent=(data.meta.time_source==="control_step"?"控制时间 ":"仿真时间 ")+stamp.toFixed(3)+" s";
  if(reposition) videos().forEach(seekVideo);
  const segment=data.annotations.segments.find(s=>s.level==="primitive" && s.start_step<=frame && frame<s.end_step);
  const tcp=data.state.tcp_xyz_wxyz?.[frame];
  $("motion").textContent=[segment?.label,Array.isArray(tcp)&&typeof tcp[0]==="number"?
    "TCP ("+tcp.slice(0,3).map(x=>x.toFixed(3)).join(", ")+") m":"",frame===data.meta.frames-1?"末帧":""].filter(Boolean).join("　·　");
}
// Scrubbing follows control intervals. Selecting an instantaneous tool keeps that tool at its own frame.
function scrub(next,reposition=true){
  seekVideoFrame(next,reposition);
  const ev=data.annotations.tool_events.find(e=>e.start_step<=frame && frame<e.end_step)
    ?? data.annotations.tool_events.findLast(e=>e.start_step<=frame);
  if(ev&&tool!==ev.row){
    tool=ev.row;
    request=Math.max(0,data.attempts.indexOf(byStep.get(data.calls[tool].step)));
    displayTool();
  }
}
function stop(){
  if(clock!=null) cancelAnimationFrame(clock);
  clock=null;
  for(const video of videos()) video.pause();
  if($("play")) $("play").textContent="播放";
}
function play(){
  if(clock!=null){stop();route();return;}
  const last=videoTimes().length-1;
  if(videoFrame===last) scrub(0);
  const cameras=videos(), master=cameras[0];
  $("play").textContent="暂停";
  // Native playback decodes every exposure. Only correct drift between views.
  const tick=()=>{
    const next=clamp(master.currentTime*videoRate(),last);
    if(next!==videoFrame) scrub(next,false);
    if(master.ended){stop();scrub(last);route();return;}
    for(const other of cameras.slice(1)){
      if(!other.seeking && Math.abs(other.currentTime-master.currentTime)>1/videoRate()){
        other.currentTime=master.currentTime;
      }
    }
    clock=requestAnimationFrame(tick);
  };
  clock=requestAnimationFrame(tick);
  for(const video of cameras){
    video.playbackRate=Number($("speed").value);
    video.play().catch(error=>{
      if(!video.isConnected||clock==null||error.name==="AbortError") return;
      stop();
      toast("录像播放失败 · "+error.message);
    });
  }
}
function pickTool(i){
  stop();
  tool=clamp(i,data.calls.length-1);
  const event=toolEvents.get(tool);
  frame=event?.start_step??0;
  request=Math.max(0,data.attempts.indexOf(byStep.get(data.calls[tool].step)));
  if(tab!=="play") switchTab("play");
  else {displayTool();seek(frame);route();}
}
function displayTool(){
  const c=data.calls[tool], a=byStep.get(c.step), pictures=byCall.get(c.call)??[];
  const ev=toolEvents.get(tool);
  $("position").textContent=(tool+1)+" / "+data.calls.length;
  $("step").value=tool;
  $("prior").disabled=tool===0;
  $("next").disabled=tool===data.calls.length-1;
  const timing=ev?(["tool_stream","between_executions"].includes(ev.timing)?"参考帧 ":"对齐帧 ")+ev.start_step+
    (ev.end_step===ev.start_step?"":" – "+ev.end_step):"未记录帧对齐";
  const assistant=Number.isInteger(a?.target_message)?data.messages[a.target_message]:null;
  $("pair").innerHTML=`<div class="request">${requestCard(a)}</div>
    <div class="row apart"><b>${esc(c.tool)}</b><small>${timing}</small></div>
    ${Array.isArray(assistant?.content)?details("DeepSeek 可见回复",pre(assistant)):assistant?.content?pre(assistant.content):""}
    ${details("Agent 参数",pre(c.arguments),true)}
    ${details("工具返回 · "+c.status,pre(parse(c.feedback)),true)}`;
  const obs=$("observation");
  if(pictures.length) {
    const after=a&&data.attempts.find(r=>r.request>a.request);
    obs.innerHTML=pictures.map(pic=>{
      const has=after&&uses(after,pic.observation_id);
      const next=!a?"未记录对应请求":!after?"取图后没有下一次请求":after.stage!=="serialized"?
        "请求 #"+after.request+" 未记录序列化结果":
        "下一次请求 #"+after.request+(has?" 包含这张图":" 未包含这张图");
      return `<section><div class="row apart"><h2>${esc(pic.camera)}</h2><button class="text" data-photo="${esc(pic.observation_id)}">放大与下载 ›</button></div>
        <div class="hint">${esc(next)}</div><div class="preview">${preview(pic)}</div><p class="caption">${esc(photoTitle(pic))}</p></section>`;
    }).join("");
    pictures.forEach((pic,i)=>drawPreview(obs.children[i],pic));
  } else {
    const message=c.tool==="Observe"&&c.arguments?.source==="state"?
      "本步读取机器人自身状态，返回结构化信息。":c.tool==="Observe"&&(c.arguments?.camera||c.arguments?.cameras)?
      "该次调用没有已保存的相机观测。":"本步没有新增相机观测。";
    obs.innerHTML=`<p class="caption">${message}请求中携带的历史图像见模型输入。</p>`;
  }
  sequence();
}
function uses(a,id){
  return [...(a.prior_serializations||[]),a.inputs].some(list=>list.some(x=>x.observation_id===id));
}
function requestName(a){
  if(!a) return "缺少请求记录";
  if(a.stage==="stream") return "仅有模型输入流记录";
  if(a.stage==="not_serialized") return "未序列化";
  if(a.stage!=="serialized") return "未观测到模型输入";
  return a.inputs.length?"含 "+a.inputs.length+" 张图":"无图";
}
function thumbnails(inputs) {
  return '<div class="thumbs">'+inputs.map(input=>{
    const f=byId.get(input.observation_id);
    if(!f) return "<small>观测未关联</small>";
    return `<button data-photo="${esc(f.observation_id)}" title="${esc(f.camera)} · 查看观测和掩码">
      <img loading="lazy" src="${esc(local(input.path))}" alt="${esc(f.camera)}"><span>Step ${f.step} · ${esc(f.camera)}</span></button>`;
  }).join("")+'</div>';
}
function requestCard(a,full=false){
  if(!a) return "<small>没有保存该步的模型请求，无法确认图像输入。</small>";
  const provider=a.provider==="deepseek-official"?"DeepSeek":a.provider||"模型";
  const index=data.attempts.indexOf(a);
  const heading=`<div class="row apart"><b>${esc(provider)} 请求 #${a.request}</b><span class="badge ${a.inputs.length?"pass":""}">${requestName(a)}</span></div>`;
  const earlier=(a.prior_serializations||[]).map((v,i)=>details("此前序列化 "+(i+1)+" · "+v.length+" 张图",thumbnails(v)+pre(v))).join("");
  const text=a.stage==="serialized"?("请求体已序列化"+(a.status==="reply"?" · 已记录回复":" · 未记录回复")):"无法确认 API 图像输入";
  return heading+thumbnails(a.inputs)+earlier+`<div class="row apart"><small>${text}</small>
    ${full?"":`<button class="text" data-req="${index}">查看输入 ›</button>`}</div>`;
}

function layer(f) {return data.layers[f.observation_id];}
function source(f){
  const seg=f.segmentation;
  if(seg.method==="masks_from_depth") return "深度聚类 · 未使用 SAM3";
  if(seg.backend==="sensor") return "传感器掩码 · 未使用 SAM3";
  const cache=seg.cache_hit===true?"复用缓存":seg.cache_hit===false?"新分割":"缓存状态未知";
  return (seg.backend==="sam3"?"SAM3":seg.service_title||seg.backend)+" · "+cache;
}
function photoTitle(f){
  return f.camera+" · "+source(f)+" · "+f.segmentation.instance_count+" 个实例";
}
function preview(f){
  const d=layer(f);
  return `<figure><img src="${esc(local(f.image.path))}" alt="相机观测原图"><figcaption>原图 · Step ${f.step}</figcaption></figure>
    <figure class="overlay"><img src="${esc(local(f.image.path))}" alt="分割背景"><canvas></canvas>
    <figcaption>${d.sam?"SAM":"Ego"} 掩码</figcaption></figure>`;
}
function drawPreview(node,f) {
  draw(node.querySelector("canvas"),f,layer(f).sam?"sam":"ego",0);
}
function color(id) {
  const hue=id*2.399963;
  return [0,2.094,-2.094].map(d=>Math.round(145+106*Math.cos(hue+d)));
}
function draw(canvas,f,mode,only){
  const layers=layer(f);
  const depth=mode==="depth";
  const [w,h]=depth?[f.depth.width,f.depth.height]:layers.size;
  canvas.width=w;
  canvas.height=h;
  const ctx=canvas.getContext("2d"), image=ctx.createImageData(w,h);
  const pixels=depth?new Uint16Array(bytes(layers.depth).buffer):new Uint32Array(bytes(layers[mode].pixels).buffer);
  const palette=new Map();
  for(let i=0;i<pixels.length;i++){
    const value=pixels[i];
    if(!depth&&(!value||only&&value!==only)) continue;
    if(!palette.has(value)){
      const k=Math.min(1,value/2000);
      palette.set(value,depth?[255*(1-k),220*Math.sin(Math.PI*k),255*k,255]:[...color(value),155]);
    }
    image.data.set(palette.get(value),i*4);
  }
  ctx.putImageData(image,0,0);
  canvas.style.width=depth?"100%":(100*w*layers.transform[0][0]/f.image.width)+"%";
  canvas.style.height=depth?"100%":(100*h*layers.transform[1][1]/f.image.height)+"%";
  canvas.onpointermove=e=>{
    const rect=canvas.getBoundingClientRect();
    const x=clamp((e.clientX-rect.left)*w/rect.width,w-1),y=clamp((e.clientY-rect.top)*h/rect.height,h-1);
    const v=pixels[y*w+x];
    canvas.title=depth?v+" mm":v?"实例 "+v:"背景";
    if(canvas.id==="mask") $("pixel").textContent="("+x+", "+y+") · "+canvas.title;
  };
}
function photo(id){
  const f=activePhoto=byId.get(id);
  const d=layer(f);
  const inputs=data.attempts.filter(r=>uses(r,f.observation_id));
  const stamp=data.state.time_s[f.trajectory_frame];
  show("Step "+f.step+" · "+f.camera,`<p>${esc(photoTitle(f))}</p>
    <p class="caption">曝光 ${f.observation_time_s.toFixed(4)} s　·　状态参考帧 ${f.trajectory_frame}（${stamp.toFixed(4)} s）　·　${esc(f.frame_alignment)}</p>
    <div class="row layers">${d.sam?'<button data-layer="sam">SAM 原始分割</button>':""}
      <button data-layer="ego">Ego 掩码</button><button data-layer="depth">深度</button><button data-layer="rgb">仅原图</button></div>
    <div class="preview large"><figure><img src="${esc(local(f.image.path))}" alt="原始观测"><figcaption>原始 JPEG</figcaption></figure>
      <figure class="overlay"><img src="${esc(local(f.image.path))}" alt="观测叠图"><canvas id="mask"></canvas></figure></div>
    <div class="row apart"><div id="instances" class="row"></div><small id="pixel"></small></div>
    <p class="caption">${esc(f.image.path)}　·　${esc(f.segmentation.path)}</p>
    <div class="row links">${link(local(f.image.path),"原图 JPG",true)}${link(local(f.depth.path),"深度 PNG",true)}
      ${link(local(f.segmentation.path),"掩码 NPZ",true)}<button data-tool="${f.tool_row}">定位回放</button></div>
    <h3>引用该观测的请求（${inputs.length}）</h3><div class="chips">
    ${inputs.map(r=>`<button data-req="${data.attempts.indexOf(r)}">#${r.request}</button>`).join("")||"未记录到引用"}</div>
    ${details("分割与观测记录",pre(f))}`);
  showLayer(d.sam?"sam":"ego");
}
function showLayer(mode){
  const f=activePhoto;
  const list=layer(f)[mode]?.instances;
  for(const b of document.querySelectorAll("[data-layer]")) b.setAttribute("aria-pressed",String(b.dataset.layer===mode));
  $("mask").hidden=mode==="rgb";
  $("pixel").textContent=mode==="depth"?"近红远蓝 · 0–2000 mm":"";
  $("instances").innerHTML=list?.length?`<select id="instance" aria-label="选择分割实例">
    ${option(0,"全部 "+list.length+" 个实例")+list.map(([id,n,l])=>option(id,"#"+id+" · "+n+" px "+(l?JSON.stringify(l):""))).join("")}</select>`:list?"空掩码（0 个实例）":"";
  if(mode==="rgb") return;
  draw($("mask"),f,mode,0);
  if($("instance")) $("instance").onchange=e=>draw($("mask"),f,mode,Number(e.target.value));
}
function vision(){
  const {attempts,frames}=data;
  const sent=count(attempts,a=>a.stage==="serialized"&&a.inputs.length);
  const used=count(frames,f=>attempts.some(r=>uses(r,f.observation_id)));
  $("pane").innerHTML=`<div class="row apart"><h2>模型图像输入</h2><small>${sent} 次带图请求 · 引用了 ${used} / ${frames.length} 次观测</small></div>
    <p class="caption">按每次请求最后一次序列化的图像列表统计。保留重试和重复引用，无法确认服务端逐图解码。</p>
    ${attempts.length?`<div class="row controls"><select id="request" aria-label="选择模型请求">${attempts.map((r,i)=>option(i,
      "#"+r.request+" · "+(r.decision_step!=null?"Step "+r.decision_step:"未收到回复")+" · "+requestName(r))).join("")}</select></div><div id="wire"></div>`:
    '<p class="notice">此回合未保存模型请求记录，无法判断图像输入。</p>'}
    <h2>相机观测与分割结果</h2>
    <div class="gallery">${frames.map(f=>`<button data-photo="${esc(f.observation_id)}"><strong>Step ${f.step} · ${esc(f.camera)}</strong>
      <div class="preview">${preview(f)}</div><small>${esc(source(f))} · ${f.segmentation.instance_count} 个实例</small></button>`).join("")||"没有已保存的观测图像。"}</div>`;
  if(attempts.length){
    $("request").onchange=e=>{request=Number(e.target.value);renderRequest();route();};
    renderRequest();
  }
  document.querySelectorAll(".gallery button").forEach((b,i)=>drawPreview(b,frames[i]));
}
function renderRequest(){
  $("request").value=request;
  const a=data.attempts[request];
  const toolIndex=data.calls.findIndex(c=>c.step===a.decision_step);
  $("wire").innerHTML=`<div class="request">${requestCard(a,true)}
    ${a.inputs.map(input=>{
      const f=byId.get(input.observation_id);
      return f?`<p class="caption">Step ${f.step} · ${f.observation_time_s.toFixed(4)} s · 参考帧 ${f.trajectory_frame} · ${link(local(input.path),input.path)}</p>`:"";
    }).join("")}
    ${details("请求原始记录",pre(a))}
    ${toolIndex>=0?`<button data-tool="${toolIndex}">查看该步工具调用</button>`:""}
    </div>`;
}

function transcriptText(){
  return data.transcriptText ?? (pretty({...data.conversation,messages:data.messages})+"\n");
}
function transcriptMessages(){
  return data.transcriptText ? JSON.parse(data.transcriptText).messages : data.messages;
}
function activeTools(target){
  const catalog=new Map([...data.conversation.tools,...(target.tool_overrides||[])].map(t=>[t.name,t]));
  return target.available_tools.map(name=>{
    if(!catalog.has(name)) throw Error("缺少当步工具定义 "+name);
    return catalog.get(name);
  });
}
function photoLinks(call){
  return (byCall.get(call)??[]).map(pic=>
    `<button class="photo-link" data-photo="${esc(pic.observation_id)}"><img loading="lazy" src="${esc(local(pic.image.path))}" alt="">${esc(photoTitle(pic))} ›</button>`).join("");
}
function nativeChat(){
  const doc=data.conversation;
  const targets=new Map(doc.targets.map(t=>[t.target_message,t]));
  const index=new Map(data.calls.map((c,i)=>[c.call,i]));
  const supervised=count(doc.targets,t=>t.loss===1);
  const reasons={failed_episode:"回合未成功",evaluation:"验证或测试集",ineligible:"回合不可训练",
    tool_error:"工具报错",unavailable_tool:"不在当步工具集",multiple_calls:"一次调用了多个工具"};
  const requests=new Map(data.attempts.map((a,i)=>[a.request,i]));
  const assistant=(msg,t)=>{
    const i=requests.get(t.request), a=data.attempts[i];
    const links=msg.content.filter(b=>b.type==="tool_use").map(b=>
      `<button data-tool="${index.get(b.id)}">${esc(b.name)} · 查看执行 ›</button>`).join("");
    const raw=Object.values(t.arguments_json).map(pre).join("");
    const images=a?.inputs.length?details("本次实际引用的图片 · "+a.inputs.length,thumbnails(a.inputs)):"";
    return `<section class="message assistant" data-step="${t.step}" data-loss="${t.loss}">
      <div class="row apart"><b>DeepSeek · Step ${t.step}</b>
        <div class="row">${a?`<button class="text" data-req="${i}">请求 #${t.request} · ${requestName(a)} ›</button>`:`<small>请求 #${t.request} · 图片未记录</small>`}
        <span class="badge ${t.loss?"pass":""}">${t.loss?"监督目标":"仅上下文 · "+esc(reasons[t.skip_reason])}</span></div></div>
      <div class="tool-menu"><small>当步可用</small>${t.available_tools.map(name=>`<code>${esc(name)}</code>`).join("")}</div>
      ${images}
      <div class="row apart"><strong>assistant · 原生内容块</strong><button class="text" data-copy-reply="${t.target_message}">复制回复 JSON</button></div>
      ${pre(msg)}
      <div class="row apart"><div class="row">${links}</div><button data-schema="${t.target_message}" class="text">当步工具定义 ›</button></div>
      ${raw?details("参数字符串原文",raw):""}
    </section>`;
  };
  $("pane").innerHTML=`<div class="row apart"><h2>完整对话 · ${data.messages.length} 条</h2>
    <div class="row"><button data-op="copy">复制对话 JSON</button><button data-op="conversation">下载 conversation.json</button>
      <button data-op="markdown">下载 Markdown</button>
      ${eligible()?'<button data-op="sft" class="primary">多模态 SFT · JSONL</button>':""}</div></div>
    <div class="chat-summary"><div class="row apart"><b>DeepSeek Messages</b>
      <span>${doc.targets.length} 次回复 · ${supervised} 个监督目标 · ${doc.targets.length-supervised} 次仅作上下文</span></div>
      <p class="caption">${data.transcriptText?"下载和复制只含 messages 与 tools。监督标记和当步工具范围单独展示。":""}保留可见 text 和 tool_use 块。图片按每次请求单独匹配。</p></div>
    <div class="thread">${transcriptMessages().map((msg,i)=>{
      if(msg.role==="assistant") return assistant(msg,targets.get(i));
      const result=Array.isArray(msg.content)&&msg.content[0]?.type==="tool_result"?msg.content[0]:null;
      if(!result) return `<section class="message">${msg.role==="system"?details("system · 系统提示",pre(msg.content)):"<b>user · 任务输入</b>"+pre(msg.content)}</section>`;
      const key=result.tool_use_id, c=data.calls[index.get(key)];
      return `<section class="message result"><div class="row apart"><b>tool_result · ${esc(c.tool)} · Step ${c.step}</b>
        <span class="badge ${result.is_error?"fail":""}">${result.is_error?"工具报错":"工具返回"}</span></div>
        ${details("查看返回内容",pre(parse(result.content[0].text)),result.is_error)}
        ${photoLinks(key)}
        ${details("消息 JSON",pre(msg))}</section>`;
    }).join("")}</div>`;
}
function chat(){
  if(data.conversation?.format==="deepseek-messages-v1") return nativeChat();
  const index=new Map(data.calls.map((c,i)=>[c.call,i]));
  const requests=new Map(data.attempts.map(a=>[a.target_message,a]));
  $("pane").innerHTML=`<div class="row apart"><h2>完整对话 · ${data.messages.length} 条</h2>
    <div class="row"><button data-op="copy">复制对话 JSON</button><button data-op="markdown">下载 Markdown</button></div></div>
    <div class="thread">${data.messages.map((msg,i)=>{
      const a=requests.get(i);
      const tools=(msg.tool_calls||[]).map(t=>`<button data-tool="${index.get(t.id)}">Step ${esc(data.calls[index.get(t.id)]?.step)} · ${esc(t.function.name)} ›</button>
        ${pre(parse(t.function.arguments))}`).join("");
      const input=a?`<button data-req="${data.attempts.indexOf(a)}">请求 #${a.request} · ${requestName(a)} ›</button>`:"";
      return `<div class="message ${msg.role==="assistant"?"assistant":""}">
        <div class="row apart"><b>${esc(msg.role)}</b>${input}</div>
        ${msg.role==="system"?details("系统提示",pre(msg.content)):msg.role==="tool"?
          details("工具返回 · "+(data.calls[index.get(msg.tool_call_id)]?.tool||msg.tool_call_id),pre(parse(msg.content))):
          msg.content?pre(msg.content):""}
        ${tools}${photoLinks(msg.tool_call_id)}
        </div>`;
    }).join("")||"此回合未保存对话。工具与动作记录可在回放中查看。"}</div>`;
  if(!data.messages.length) $("pane").querySelectorAll("button").forEach(b=>b.disabled=true);
}
function actions(){
  $("pane").innerHTML=`<div class="row apart"><h2>按帧检查动作和状态</h2><button data-op="replay">回到当前帧</button></div>
    <div class="row controls"><b id="frame-label"></b><input type="range" aria-label="状态帧" id="state-seek" min="0" max="${data.meta.frames-1}" value="${frame}"></div>
    <div id="state"></div><h2>动作分段</h2><div class="chips">${data.annotations.segments.map(s=>
    `<button data-frame="${s.start_step}" title="${esc(s.level)}">${s.start_step}–${s.end_step} · ${esc(s.label)}</button>`).join("")}</div>
    ${details("全部标注",pre(data.annotations))}`;
  $("state-seek").oninput=e=>{frame=Number(e.target.value);showState();route();};
  showState();
}
function showState(){
  const state=data.state, values={};
  $("frame-label").textContent="帧 "+frame+" / "+(data.meta.frames-1);
  for(const key of ["time_s","sim_time_s","tcp_xyz_wxyz","opening_m","gripper_state","holding","endpose_json","joints"]){
    if(state[key]) values[key]=parse(state[key][frame]);
  }
  const commands=state.command_json?.filter((_,i)=>state.command_step[i]===frame).map(parse)||[];
  $("state").innerHTML=`<div class="state-cols"><section><h3>当前状态</h3>${pre(values)}
      ${state.joint_names?details("关节顺序",pre(state.joint_names)):""}</section>
      <section><h3>动作 · 从当前帧到下一帧</h3>${pre(state.action[frame]??"已到达末帧")}
      <h3>本帧发出的控制指令</h3>${pre(commands.length?commands:"无")}</section></div>`;
}
function eligible(){
  if(data.conversation?.targets) return data.conversation.targets.some(t=>t.loss===1 && t.images!==null);
  return data.meta.split==="train"&&data.meta.success&&data.meta.training_eligible!==false&&
    data.messages.length&&data.attempts.some(a=>Number.isInteger(a.target_message));
}
function files(){
  const m=data.meta;
  const paths=["metadata.json","annotations.json","trajectory.npz","tool_calls.jsonl",
    ...m.cameras.map(c=>c+".mp4"),...(data.messages.length?["conversation.json"]:[]),
    ...(m.observations?["observations/index.jsonl","observations/requests.jsonl"]:[])];
  $("pane").innerHTML=`<h2>回合文件</h2><p class="path">${esc(current.path)}</p>
    <div class="links row">${paths.map(p=>link(folder(current)+p,p)).join("")}
    ${data.conversation?.tools?'<button class="text" data-op="tools">内嵌工具定义 ›</button>':
      data.messages.length?link(root+encodeURIComponent(dir())+"/tools.json","tools.json"):""}</div>
    ${data.messages.length?`<h3>对话与训练样本</h3><div class="row">
      <button data-op="copy">复制对话 JSON</button><button data-op="markdown">下载 Markdown</button>
      <button data-op="sft" ${eligible()?"":"disabled"}>多模态 SFT · JSONL</button></div>
      <p class="caption">仅导出具备请求记录的成功 Train 回合中的监督目标。每行仅监督最后一条助手回复，图片路径相对于数据集根目录。</p>`:""}
    ${details("系统判定",verdictBody(),true)}${details("元数据",pre(m))}`;
}
function verdictBody(){
  const m=data.meta;
  return (m.simulator_instability?pre(m.simulator_instability):"")+(data.verdict?
    Object.entries(data.verdict).map(([key,v])=>"<h3>"+esc(key)+"</h3>"+pre(v)).join(""):
    "<p>没有完整评测返回。以下字段来自 metadata.json。</p>"+pre({success:m.success,success_step:m.success_step,steps:m.steps}));
}
function markdown(){
  const items=transcriptMessages().map((msg,i)=>{
    const a=data.attempts.find(r=>r.target_message===i);
    const heading=a?"Step "+a.decision_step+" · 请求 #"+a.request+" · "+requestName(a):msg.role;
    return "## "+heading+"\n\n~~~~json\n"+pretty(msg)+"\n~~~~";
  });
  return "# "+data.meta.instruction+"\n\n"+items.join("\n\n")+"\n";
}
function nativeSft(){
  const messages=data.messages.map(({images,...rest})=>rest);
  const base=current.path+"/";
  const lines=[];
  for(const t of data.conversation.targets){
    if(t.loss!==1||t.images===null) continue;
    const prefix=messages.slice(0,t.target_message+1);
    const observations=t.images.map(input=>{
      const i=input.tool_message, source=data.messages[i].images[input.slot??0], result=prefix[i].content[0];
      const path=base+input.path;
      prefix[i]={role:"user",content:[{...result,content:[...result.content,{type:"image",path}]}]};
      return {observation_id:source.observation_id,tool_message:i,tool_call_id:result.tool_use_id,camera:source.camera,
        image:path,jpeg:base+source.path,depth:base+source.depth,mask:base+source.mask};
    });
    lines.push(JSON.stringify({episode_id:current.episode_id,request:t.request,step:t.step,
      target_message:t.target_message,messages:prefix,tools:activeTools(t),observations}));
  }
  download(lines.join("\n")+"\n",".sft.jsonl","application/x-ndjson");
}
async function sft(){
  if(!eligible()) return;
  if(data.conversation?.targets) return nativeSft();
  const token=generation;
  const tools=await load("tools/"+encodeURIComponent(dir()));
  if(token!==generation) return;
  if(!tools.length) throw Error("缺少工具定义");
  const messages=data.messages.map(({images,...rest})=>rest);
  const positions=new Map(messages.map((m,i)=>[m.tool_call_id,i]));
  const lines=[];
  for(const a of data.attempts){
    const target=a.target_message;
    if(!Number.isInteger(target)) continue;
    if(messages[target]?.role!=="assistant") throw Error("请求与回复不匹配");
    const prefix=messages.slice(0,target+1);
    const observations=a.inputs.map(input=>{
      const f=byId.get(input.observation_id), key=f.tool_call_id;
      const i=positions.get(key);
      const base=current.path+"/observations/", path=base+input.path;
      if(prefix[i]?.role!=="tool") throw Error("图片没有对应的工具消息");
      const blocks=Array.isArray(prefix[i].content)?prefix[i].content:[{type:"text",text:messages[i].content}];
      prefix[i]={...messages[i],content:[...blocks,{type:"image",path}]};
      return {observation_id:f.observation_id,tool_message:i,tool_call_id:key,camera:f.camera,image:path,
        jpeg:base+f.image.path,depth:base+f.depth.path,mask:base+f.segmentation.path};
    });
    lines.push(JSON.stringify({episode_id:current.episode_id,request:a.request,step:a.decision_step,
      target_message:target,messages:prefix,tools,observations}));
  }
  download(lines.join("\n")+"\n",".sft.jsonl","application/x-ndjson");
}
async function operate(op){
  switch(op){
    case "play": play();break;
    case "back": case "forward": case "end":
      stop();scrub(op==="end"?videoTimes().length-1:videoFrame+(op==="back"?-1:1));route();break;
    case "prior": case "next": pickTool(tool+(op==="prior"?-1:1));break;
    case "verdict": show("系统返回 · "+label(current),verdictBody());break;
    case "replay": switchTab("play");break;
    case "markdown": download(markdown(),".md","text/markdown");break;
    case "conversation": download(transcriptText(),".conversation.json");break;
    case "tools": show("初始工具定义",pre(data.conversation.tools));break;
    case "sft": await sft();break;
    case "link": case "copy": {
      route();
      const text=op==="link"?location.href:transcriptText();
      try {await navigator.clipboard.writeText(text);toast("已复制");}
      catch(error){show("剪贴板不可用，请手动复制",pre(text));}
      break;
    }
  }
}
$("reload").onclick=()=>location.reload();
$("help").onclick=()=>show("数据说明",`
  <h3>回放与观测</h3><p>切换工具调用会跳到标注的起始帧。左右方向键逐帧查看，空格键播放或暂停。视频按固定帧率播放，显示时间来自轨迹记录。观测图取自工具曝光，状态参考帧与曝光时刻可能不同。</p>
  <h3>模型输入</h3><p>工具返回图片后，请求是否携带该图取决于实际输入记录。按请求序号查看序列化时的图片、来源步骤和历史引用。序列化记录不能证明服务端解码。没有请求记录时不推断是否传图。</p>
  <h3>分割与训练</h3><p>掩码来自同一次观测的 NPZ。深度聚类、SAM 原始分割及 Ego 结果按实际保存内容展示。实例颜色仅供区分。空掩码表示没有实例。成功依据环境判定，Agent 的退出原因单独列出。</p>
  <h3>更新目录</h3><p>保存新回合后点击刷新目录。批量复制或修改历史数据后，在对应的 Python 环境运行以下命令。</p>
  ${pre("python -m steward.trajectory.dataset index")}`);
$("close").onclick=()=>$("dialog").close();
$("dialog").onclose=()=>{$("dialog-content").replaceChildren();activePhoto=null;};
$("datasets").onchange=()=>{dataset(dir());choose(rows[0]);};
for(const id of ["suite","result","find"]) $(id).oninput=()=>{
  filter();
  if(selection.length&&!selection.includes(current)) choose(selection[0]);
  if(!selection.length){
    generation++;
    stop();
    current=data=null;
    $("detail").innerHTML='<p class="notice">没有匹配的回合，请调整筛选条件。</p>';
  }
};
$("reset").onclick=()=>{resetFilters();if(!current&&rows.length) choose(rows[0]);};
$("toggle-list").onclick=()=>{
  $("toggle-list").textContent=$("list").classList.toggle("expanded")?"收起列表":"展开列表";
};
document.addEventListener("click",e=>{
  const b=e.target.closest("button");
  if(!b||b.disabled) return;
  const d=b.dataset;
  if(d.id) choose(rows.find(r=>r.episode_id===d.id));
  if(d.dataset){dataset(d.dataset);choose(rows[0]);$("overview").open=false;}
  if(!data) return;
  if(d.tab) switchTab(d.tab);
  if(d.schema!=null){
    const t=data.conversation.targets.find(t=>t.target_message===Number(d.schema));
    show("Step "+t.step+" · 当步工具定义",pre(activeTools(t)));
  }
  if(d.copyReply!=null){
    const text=pretty(data.messages[Number(d.copyReply)]);
    if(!navigator.clipboard) show("复制回复 JSON",pre(text));
    else navigator.clipboard.writeText(text).then(()=>toast("已复制回复"),()=>show("复制回复 JSON",pre(text)));
  }
  if(d.op) operate(d.op).catch(error=>show("操作失败",esc(error.message)));
  if(d.photo!=null){stop();photo(d.photo);}
  if(d.layer) showLayer(d.layer);
  if(d.tool!=null||d.req!=null||d.frame!=null){
    if($("dialog").open) $("dialog").close();
    if(d.tool!=null) pickTool(Number(d.tool));
    if(d.req!=null){request=Number(d.req);switchTab("vision");}
    if(d.frame!=null){frame=Number(d.frame);switchTab("play");}
    if(d.tool!=null && matchMedia("(max-width:1000px)").matches) $("decision").scrollIntoView({block:"nearest"});
    else $("tabs").scrollIntoView({block:"nearest"});
  }
});
document.addEventListener("keydown",e=>{
  if(!data||tab!=="play"||$("dialog").open||e.altKey||e.metaKey||e.ctrlKey||
     e.target.closest("input,button,select,summary,a,textarea")) return;
  const op=({ArrowLeft:"back",ArrowRight:"forward"," ":"play"})[e.key];
  if(op){e.preventDefault();operate(op);}
});
document.addEventListener("change",e=>{
  if(e.target.id==="speed") for(const video of videos()) video.playbackRate=Number(e.target.value);
});
window.addEventListener("hashchange",restore);
if(!catalog?.length){
  $("detail").innerHTML='<p class="notice">'+(catalog?"目录为空，保存回合后刷新。":"未读到目录，请检查 .browser/catalog.js。")+'</p>';
  return;
}
for(const item of [...catalog].reverse()){
  if(!collections.has(item.dataset)) collections.set(item.dataset,[]);
  collections.get(item.dataset).push(item);
}
for(const items of collections.values()) items.sort((a,b)=>a.index-b.index||b.ordinal-a.ordinal);
$("datasets").innerHTML=[...collections].map(([name,items])=>option(name,profile(items[0])+(name.match(/^\d{2}_\d{2}_/)? " · "+name.slice(0,5).replace("_","/") : ""))).join("");
$("groups").innerHTML=[...collections].map(([name,items])=>{
  const t=totals(items);
  return `<button data-dataset="${esc(name)}"><strong>${esc(name)}</strong><span>成功 ${t.passed}/${items.length} · ${t.rate}</span><span>平均调用 ${t.avg} 次</span></button>`;
}).join("");
restore();
})();
