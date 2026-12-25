import {$, element, icon, statuses, appendEvent, filterEvents, progress, diff, metrics, clock} from "./views.js";
import {sample} from "./sample.js";

let settings, active, stream, replayTimer, toastTimer, generation=0, historyVersion=0;
const kinds = ["started","phase","tool","llm","sandbox","diff","paused","resumed","finished"];
const main = document.querySelector("main");
const isDemo = () => active?.run.run_id==="sample";
const base = uid => "/api/runs/"+uid;
const time = run => Math.floor(run.start_time_ns / 1e6);

function message(id,text) {
  $(id).hidden = !text;
  $(id).textContent = text;
}
function toast(text) {
  message("toast", text);
  clearTimeout(toastTimer);
  toastTimer = setTimeout(()=>message("toast",""),3000);
}
async function api(path, body) {
  const response = await fetch(path,body ? {
    method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)
  } : {cache:"no-store"});
  if (response.ok) return response.json();
  const error = await response.json().catch(()=>({}));
  if (Array.isArray(error.detail)) {
    const issue = error.detail[0];
    if (issue.loc.includes("repo_path")) throw Error("请填写服务所在机器上已存在的仓库目录。");
    throw Error(issue.msg);
  }
  throw Error(error.detail || "请求失败 · HTTP "+response.status);
}
function tab(name) {
  main.dataset.view=name;
  for (const button of $("tabs").children) button.setAttribute("aria-selected",button.dataset.view===name);
}
function setConnection(ok) {
  $("connection").className = "flex items-center gap-2 "+(ok?"online":"offline");
  $("connection").lastElementChild.textContent = ok ?
    (settings?.configured ? "服务在线" : "服务在线 · 未配置密钥") : "连接中断";
}
function status(value) {
  active.run.status=value;
  $("status").dataset.status=value;
  $("status").textContent=statuses[value] || value;
  $("review").hidden = value!=="paused" || isDemo();
  if (value==="paused" && !isDemo()) {
    const retries = active.events.at(-1)?.patch_retries ?? active.run.summary.patch_retries;
    const exhausted = (retries || 0) >= active.run.config.max_patch_retries;
    document.querySelector("[data-decision=revise]").disabled = exhausted;
    $("feedback").hidden = exhausted;
    message("reviewError",exhausted ? "本次任务已用完修改次数，可以批准或中止。" : "");
  }
  $("streamState").textContent = isDemo() ? (value==="running"?"正在回放示例":"离线示例 · 不计费") :
    ({running:"实时接收中",paused:"等待审批"}[value] || "追踪已结束");
  $("streamState").parentNode.className = "flex items-center gap-2 "+value;
}
function tick() {
  if (!active) return;
  const run = active.run;
  const end = isDemo() || run.status!=="running" ?
    (run.end_time_ns/1e6 || active.events.at(-1)?.time_ms || time(run)) : Date.now();
  clock(end-time(run));
}
function accumulate(e) {
  const data = active.data;
  const usage=e.usage;
  if (e.type==="llm" && usage) {
    for (const key of ["prompt_tokens","completion_tokens","cache_hit_tokens","cost_cny"])
      data[key]=(data[key] || 0)+(usage[key] || 0);
    data.cache_hit_rate=data.prompt_tokens ? data.cache_hit_tokens/data.prompt_tokens : 0;
    data.model_calls[e.model]=(data.model_calls[e.model] || 0)+1;
  }
  if (e.model_calls) Object.assign(data,{
    model_calls:{...e.model_calls},prompt_tokens:e.prompt_tokens,completion_tokens:e.completion_tokens,
    cache_hit_tokens:e.cache_hit_tokens,cache_hit_rate:e.cache_hit_rate,cost_cny:e.cost_cny
  });
}
function render() {
  progress(active.events,active.run.status);
  filterEvents();
  metrics(active.data);
  tick();
  if (active.patch!==active.visiblePatch) {
    active.visiblePatch=active.patch;
    diff(active.patch);
  }
}
function scrollEnd() {
  if ($("follow").getAttribute("aria-pressed")==="true")
    $("timeline").scrollTop=$("timeline").scrollHeight;
}
function consume(e,live=false) {
  if (e.id<=active.cursor) return;
  active.cursor=e.id;
  active.events.push(e);
  accumulate(e);
  appendEvent(e);
  if (e.patch_diff!==undefined) active.patch=e.patch_diff;
  if (live) {
    if (e.status) status(e.status);
    if (e.type==="paused" || e.type==="finished") {
      stream?.close();
      if (!isDemo()) refresh().catch(()=>setConnection(false));
    }
    render();
    scrollEnd();
  }
}
function listen() {
  const current=active;
  stream?.close();
  const source = stream = new EventSource(base(active.run.run_id)+"/events?after="+active.cursor);
  for (const name of kinds) source.addEventListener(name,event=>{
    if (current!==active || source!==stream) return;
    consume(JSON.parse(event.data),true);
  });
  source.onopen = ()=>{
    if (current!==active) return;
    setConnection(true);
    $("streamState").textContent="实时接收中";
  };
  source.onerror = ()=>{
    if (current!==active || source!==stream || current.run.status!=="running") return;
    $("streamState").textContent="连接中断，正在重连…";
    setConnection(false);
  };
}
function selectRow(uid) {
  for (const row of $("history").children) row.setAttribute("aria-current", row.dataset.uid===uid);
}
function show(run) {
  stream?.close();
  clearInterval(replayTimer);
  active={run,cursor:0,events:[],data:{model_calls:{}},patch:""};
  $("timeline").replaceChildren();
  $("filter").value="all";
  $("feedback").value="";
  message("reviewError","");
  $("title").textContent = run.issue;
  $("meta").textContent = isDemo() ? "离线示例  /  cart.py" : run.run_id.slice(0,8)+"  /  "+run.backend+"  /  "+run.config.retrieval_mode;
  $("meta").title = isDemo() ? "仅供预览，未调用模型" : run.repo_path+"\n"+run.run_id+"\n"+run.config.name;
  $("replay").hidden = !isDemo();
  $("replay").lastChild.textContent="重播";
  selectRow(run.run_id);
  status(run.status);
}
async function select(uid, replay=false) {
  const id = ++generation;
  try {
    const snapshot=uid==="sample" ? sample() : await api(base(uid)+"/trace");
    if (id!==generation) return;
    tab("trace");
    const {run,events,patch_diff}=snapshot;
    show(run);
    if (replay) {
      run.end_time_ns=null;
      status("running");
      render();
      let i=0;
      $("replay").lastChild.textContent="跳过";
      consume(events[i++],true);
      replayTimer=setInterval(()=>{
        consume(events[i++],true);
        if (i===events.length) {
          clearInterval(replayTimer);
          $("replay").lastChild.textContent="重播";
        }
      },600);
      return;
    }
    for (const e of events) consume(e);
    if (!events.length && snapshot.spans) {
      for (const s of snapshot.spans) {
        const common={phase:s.phase,time_ms:s.start_time_ns/1e6};
        if (s.name.startsWith("phase.")) appendEvent({...common,type:"phase"});
        if (s.tool_name) appendEvent({...common,type:"tool",tool_name:s.tool_name,
          arguments:s.events[0]?.attributes.arguments,output:s.events[1]?.attributes.output});
        if (s.model) appendEvent({...common,type:"llm",model:s.model,usage:s.attributes,summary:s.events[0]?.attributes.summary});
      }
      active.data=run.summary;
    }
    active.patch=patch_diff;
    const last=events.at(-1);
    if (last?.status && last.type!=="started") status(last.status);
    render();
    $("timeline").scrollTop=0;
    if (run.status==="running") { scrollEnd(); listen(); }
  } catch (err) { toast(err.message); }
}

function historyRow(run) {
  const row = element("button","run");
  row.dataset.uid=run.run_id;
  row.dataset.status=run.status;
  const title = element("div","min-w-0 flex-1");
  title.append(element("div","truncate",run.issue));
  if (run.run_id==="sample") {
    row.append(icon("play"),title,element("span","badge","离线示例"));
  } else {
    row.title = run.issue+"\n"+run.repo_path;
    const date=new Date(time(run)).toLocaleString("zh-CN",{month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit"});
    title.append(element("span","info truncate",run.run_id.slice(0,8)+" · "+date));
    row.append(element("i","dot"),title,element("span","badge",statuses[run.status]));
  }
  row.onclick=()=>select(run.run_id);
  return row;
}

async function refresh(first=false) {
  const version=++historyVersion;
  const runs=await api("/api/runs");
  if (version!==historyVersion) return;
  setConnection(true);
  $("history").replaceChildren(...runs.map(historyRow),historyRow(sample().run));
  selectRow(active?.run.run_id);
  if (first && !active) await select(runs[0]?.run_id || "sample");
  else if (active && !isDemo() && runs.find(r=>r.run_id===active.run.run_id)?.status!==active.run.status)
    await select(active.run.run_id);
}
function preset() {
  if (!settings) return;
  const current=settings.presets[$("preset").value];
  $("routing").checked=current.enable_model_routing;
  $("retrieval").value=current.retrieval_mode;
  $("hitl").checked=current.enable_hitl;
  message("modeHint",current.enable_verify_loop ? "" : "该预设只生成补丁，不运行验证或重试。");
}
function busy(buttons,value) {
  for (const b of buttons) b.disabled=value;
}
$("create").onsubmit=async e=>{
  e.preventDefault();
  message("formError","");
  const repo_path=$("repo").value.trim(), issue=$("issue").value.trim();
  if (!repo_path || !issue) return message("formError","请填写仓库路径和 Issue 描述。");
  $("start").disabled=true;
  try {
    const run=await api("/api/runs",{
      repo_path,issue,preset:$("preset").value,backend:$("backend").value,
      retrieval_mode:$("retrieval").value,enable_model_routing:$("routing").checked,enable_hitl:$("hitl").checked
    });
    await select(run.run_id);
    await refresh();
  } catch (err) { message("formError",err.message); }
  finally { $("start").disabled=false; }
};
const decisions=document.querySelectorAll("[data-decision]");
for (const button of decisions) button.onclick=async ()=>{
  const current=active;
  const decision=button.dataset.decision, feedback=$("feedback").value.trim();
  if (decision==="revise" && !feedback) {
    message("reviewError","打回前请填写修改意见。");
    $("feedback").focus();
    return;
  }
  const uid=current.run.run_id;
  busy(decisions,true);
  message("reviewError","");
  try {
    await api(base(uid)+"/resume",{decision,feedback});
    if (current===active) {
      $("feedback").value="";
      status("running");
      listen();
    }
    await refresh();
  } catch (err) {
    if (current===active) message("reviewError",err.message);
  } finally {
    busy(decisions,false);
    if (active.run.status==="paused" && $("feedback").hidden)
      document.querySelector("[data-decision=revise]").disabled=true;
  }
};
$("clear").onclick=()=>{
  $("create").reset();
  $("localWarning").hidden=true;
  message("formError","");
  preset();
  $("repo").focus();
};
$("copy").onclick=async ()=>{
  try { await navigator.clipboard.writeText(active.patch); toast("补丁已复制"); }
  catch { toast("剪贴板不可用，请下载补丁文件。"); }
};
$("download").onclick=()=>{
  const a=element("a");
  a.href=URL.createObjectURL(new Blob([active.patch],{type:"text/x-diff;charset=utf-8"}));
  a.download=isDemo()?"sample.diff":"patch.diff";
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),3000);
};
$("helpButton").onclick=()=>$("help").showModal();
$("closeHelp").onclick=()=>$("help").close();
$("preset").onchange=preset;
$("backend").onchange=()=>{ $("localWarning").hidden=$("backend").value!=="local"; };
$("filter").onchange=filterEvents;
$("follow").onclick=()=>{
  $("follow").setAttribute("aria-pressed",$("follow").getAttribute("aria-pressed")!=="true");
  scrollEnd();
};
$("replay").onclick=()=>select("sample",active.run.status!=="running");
$("refresh").onclick=async ()=>{
  try { await refresh(); toast("任务列表已更新"); }
  catch { setConnection(false); toast("刷新失败，请检查本地服务。"); }
};
for (const button of $("tabs").children) button.onclick=()=>tab(button.dataset.view);
tab("trace");
setInterval(tick,1000);
async function init() {
  try {
    settings=await api("/api/presets");
    preset();
    await refresh(true);
  } catch {
    setConnection(false);
    if (!active) await select("sample");
    toast("无法连接本地服务，当前仅显示示例。");
  }
}
init();
