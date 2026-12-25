export const $ = id => document.getElementById(id);
export const statuses = {running:"运行中", paused:"待审批", succeeded:"验证通过", patched:"未验证", failed:"失败", aborted:"已中止"};
const phases = {locate:"定位问题", reproduce:"复现缺陷", patch:"生成补丁", verify:"验证修复", reflect:"反思与回滚", human_review:"人工审批"};
const steps = Object.keys(phases).slice(0, 5);
const names = {locate:"Locate", reproduce:"Reproduce", patch:"Patch", verify:"Verify", reflect:"Reflect", human_review:"Review"};
const numeric = n => Number(n || 0).toLocaleString("en-US");
export function element(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
}
export function icon(name, cls = "") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  const use = document.createElementNS(svg.namespaceURI,"use");
  use.setAttribute("href","#i-"+name);
  svg.setAttribute("class",cls);
  svg.setAttribute("aria-hidden","true");
  svg.append(use);
  return svg;
}
function format(value) {
  try { return JSON.stringify(JSON.parse(value), null, 2); }
  catch { return String(value ?? ""); }
}
function shortTime(t) {
  return new Date(t).toLocaleTimeString("zh-CN",{hour12:false});
}
export function clock(ms) {
  const seconds = Math.floor(Math.max(0,ms)/1000);
  const time = [Math.floor(seconds/60)%60,seconds%60];
  if (seconds >= 3600) time.unshift(Math.floor(seconds/3600));
  $("elapsed").textContent = time.map(n=>String(n).padStart(2,"0")).join(":");
}
export function progress(events, status) {
  const visits = events.filter(e=>e.type==="phase").map(e=>e.phase);
  const current = visits.at(-1);
  $("progress").replaceChildren(...steps.map(id=>{
    let state = visits.includes(id) ? "done" : "";
    if (current===id && status==="running") state = "current";
    if (current===id && status==="failed") state = "bad";
    if (status==="paused" && id==="patch") state = "current";
    const item = element("li",state);
    const button = element("b");
    button.append(icon(state==="done" ? "check" : id));
    item.append(button, names[id]);
    item.title = phases[id] + " · " + ({done:"已执行",bad:"失败",current:"当前阶段"}[state] || "未执行");
    if (state==="current") item.setAttribute("aria-current","step");
    return item;
  }));
  $("stepText").textContent = (events.at(-1)?.steps || visits.length)+" steps";
}

function stage(e) {
  const section = element("section","stage");
  const marker = element("div","node");
  marker.append(icon(e.phase));
  const title = element("div","stage-title flex items-center gap-2");
  title.append(element("strong","",names[e.phase]),element("span","",phases[e.phase]),element("time","",shortTime(e.time_ms)));
  section.append(marker,title);
  $("timeline").append(section);
  return section;
}

function card(e) {
  const detail = element("details","event "+e.type);
  detail.dataset.kind = e.type;
  const head = element("summary");
  const body = element("div","event-body");
  const line = (label,value)=>body.append(element("small","",label),element("pre","",format(value)));
  let name, caption;
  if (e.type==="llm") {
    name = e.model;
    caption = numeric(e.usage.total_tokens)+" tokens";
    line("USAGE", JSON.stringify({...e.usage,prefix_hash:e.prefix_hash}));
  } else if (e.type==="tool") {
    name = e.tool_name;
    try {
      const args = JSON.parse(e.arguments);
      caption = args.path || args.mode || args.symbol_name || "MCP";
    } catch { caption = "MCP"; }
    line("INPUT",e.arguments);
    line("OUTPUT",e.output);
  } else {
    name = "Sandbox";
    caption = Math.round(e.duration_ms)+" ms";
    body.append(element("pre","",e.output));
  }
  head.append(icon({llm:"spark",tool:"tool",sandbox:"terminal"}[e.type],"type"),
    element("code","truncate",name),element("span","caption",caption));
  if (e.type==="sandbox") {
    head.append(element("span","badge "+(e.exit_code ? "negative" : "positive"),e.timed_out ? "TIMEOUT" : "exit "+e.exit_code));
  }
  head.append(icon("arrow","arrow"));
  detail.append(head);
  if (e.type==="llm" && e.summary) head.append(element("span","summary",e.summary));
  detail.append(body);
  return detail;
}

export function appendEvent(e) {
  if (e.type==="phase") { stage(e); return; }
  if (e.type==="started") return;
  const section = $("timeline").querySelector(".stage:last-of-type") || stage({phase:e.phase || "locate",time_ms:e.time_ms});
  if (["tool","llm","sandbox"].includes(e.type)) {
    section.append(card(e));
    return;
  }
  let notice;
  if (e.type==="diff") notice = e.patch_diff ? "已生成补丁，可在补丁预览中查看。" : "已回滚到修复前的版本。";
  if (e.type==="resumed") notice = {approve:"已批准补丁",abort:"已中止任务",revise:"已打回 · "+e.feedback}[e.decision];
  if (e.type==="paused") notice = "补丁已就绪，等待人工审批。";
  if (e.type==="finished") notice = [statuses[e.status],e.failure_reason,e.error].filter(Boolean).join(" · ");
  if (notice) {
    const p = element("p","notice",notice);
    p.dataset.status = e.status || "";
    section.append(p);
  }
}

export function filterEvents() {
  const filter = $("filter").value;
  const timeline = $("timeline");
  let count = 0;
  for (const section of timeline.querySelectorAll(".stage")) {
    let shown = 0;
    for (const child of section.querySelectorAll(".event,.notice")) {
      child.hidden = filter !== "all" && child.dataset.kind !== filter;
      if (!child.hidden) shown++;
    }
    section.hidden = !shown && filter !== "all";
    count += shown;
  }
  $("count").textContent = count+" 条事件";
  if (!count && filter!=="all") {
    if (!$("noResults")) {
      const hint = element("p","hint","当前筛选条件下暂无事件");
      hint.id="noResults";
      timeline.append(hint);
    }
  } else $("noResults")?.remove();
}

export function metrics(data) {
  $("prompt").textContent = numeric(data.prompt_tokens);
  $("completion").textContent = numeric(data.completion_tokens);
  $("cache").textContent = data.prompt_tokens ? (data.cache_hit_rate*100).toFixed(1)+"%" : "—";
  $("cache").title = numeric(data.cache_hit_tokens)+" / "+numeric(data.prompt_tokens);
  $("cost").textContent = "¥"+Number(data.cost_cny || 0).toFixed(6);
  const models = Object.entries(data.model_calls || {});
  const total = models.reduce((n,[,count])=>n+count,0);
  $("calls").textContent = "共 "+total+" 次";
  const meter = element("div","meter");
  $("models").replaceChildren(meter);
  if (!total) $("models").append(element("p","hint","暂无模型调用"));
  for (const [model,count] of models) {
    const part = element("span","segment");
    part.style.flexGrow = count;
    meter.append(part);
    const legend = element("div","legend flex items-center gap-2");
    legend.append(element("i","dot"),element("span","truncate flex-1",model),count+" 次",
      element("span","share",Math.round(count/total*100)+"%"));
    $("models").append(legend);
  }
}

export function diff(text) {
  const root = $("diffView");
  root.replaceChildren();
  $("changes").replaceChildren();
  $("copy").disabled = $("download").disabled = !text;
  if (!text) {
    const placeholder = element("div","empty flex flex-col items-center justify-center");
    placeholder.append(icon("diff"),"暂无补丁");
    root.append(placeholder);
    return;
  }
  let adds=0, deletes=0, left=0, right=0, code, path, inHunk=false;
  const lines = text.replace(/\r\n/g,"\n").replace(/\n$/,"").split("\n");
  for (const line of lines) {
    if (line.startsWith("diff --git ") || !code) {
      const file = element("details","file");
      file.open = true;
      const head = element("summary");
      path = element("code","truncate",line.split(" b/").at(-1));
      head.append(icon("arrow","arrow"),icon("patch","type"),path);
      const scroll = element("div","code");
      code = element("div");
      scroll.append(code);
      file.append(head,scroll);
      root.append(file);
      inHunk=false;
    }
    if (!inHunk && line.startsWith("+++ ")) path.textContent = line.slice(4).replace(/^b\//,"");
    const ranges = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)/);
    if (ranges) {
      left = Number(ranges[1]);
      right = Number(ranges[2]);
      inHunk=true;
      code.append(element("div","line hunk",line));
    } else if (inHunk) {
      const mode=line[0];
      if (mode==="+") adds++;
      if (mode==="-") deletes++;
      const row = element("div","line "+(mode==="+" ? "add" : mode==="-" ? "del" : ""));
      row.append(element("span","num","- ".includes(mode) ? left++ : ""),
        element("span","num","+ ".includes(mode) ? right++ : ""),line);
      code.append(row);
    }
  }
  $("changes").append(element("span","plus","+"+adds),element("span","minus","−"+deletes));
}
