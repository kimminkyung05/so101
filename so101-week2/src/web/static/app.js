// PickAgent dashboard: all state comes from the server (WebSocket events emitted by the real
// agent / controller). Nothing here simulates progress.
const $ = (id) => document.getElementById(id);
const STATES = ["IDLE", "PERCEPTION", "PLANNING", "EXECUTING", "VERIFYING", "COMPLETED", "REPLANNING", "AWAITING_USER", "FAILED"];
const STAGES = ["Approaching", "Grasping", "Lifting", "Transporting", "Placing", "Returning Home"];
const CELLS = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"];
const KO = { red: "빨강", blue: "파랑", green: "초록", yellow: "노랑" };
const OUTCOME_KO = { completed: "성공", rejected: "실행 거부", clarification_needed: "재질문", failed: "실패", error: "오류" };

let S = { busy: false, state: "IDLE", stage: null, layout: "A", outlet: "C3", placements: {}, perception: null,
          decision: null, backend: "gemini", geminiOk: true, stagesSeen: new Set(), statesSeen: new Set() };

// ------------------------------------------------------------------ rendering
function renderStates() {
  $("states").innerHTML = STATES.map((s) => {
    let cls = "chip";
    if (s === S.state) {
      cls += " active" + (s === "COMPLETED" ? " good" : s === "FAILED" ? " bad" : s === "AWAITING_USER" ? " wait" : s === "REPLANNING" ? " warn" : "");
    } else if (S.statesSeen.has(s)) cls += " done";
    return `<span class="${cls}">${s}</span>`;
  }).join("");
  $("stages").innerHTML = STAGES.map((s) =>
    `<span class="chip ${s === S.stage ? "active" : S.stagesSeen.has(s) ? "done" : ""}">${s}</span>`).join("");
  const b = $("stageBanner");
  if (S.stage) { b.textContent = `▶ ${S.stage}`; b.classList.remove("hidden"); } else b.classList.add("hidden");
}

function renderBusy() {
  $("busy").textContent = S.busy ? "작업 중" : "대기";
  $("busy").className = "pill " + (S.busy ? "busy" : "ok");
  $("runBtn").disabled = S.busy;
  $("resetBtn").disabled = S.busy;
  document.querySelectorAll("#layouts button").forEach((x) => (x.disabled = S.busy));
}

function renderBoard() {
  const byCell = {};
  let source = "배치 설정";
  if (S.perception) {
    source = `인식 결과 (${S.perception.backend})`;
    S.perception.detections.forEach((d) => { if (d.grid_cell) (byCell[d.grid_cell] ||= []).push(d.color); });
  } else {
    for (const [name, cell] of Object.entries(S.placements)) {
      if (CELLS.includes(cell)) (byCell[cell] ||= []).push(name.split("_")[0]);
    }
  }
  $("gridSrc").textContent = source;
  const req = (S.decision && S.decision.request) || null;
  $("board").innerHTML = CELLS.map((c) => {
    let cls = "cell";
    if (c === S.outlet) cls += " outlet";
    if (req && c === req.source_cell) cls += " src";
    if (req && c === req.target_cell) cls += " dst";
    const cubes = (byCell[c] || []).map((col) => `<div class="cube ${col}" title="${col}"></div>`).join("");
    return `<div class="${cls}"><span class="lbl">${c}</span>${cubes}</div>`;
  }).join("");
  const outside = S.perception ? S.perception.detections.filter((d) => !d.grid_cell) : [];
  let route = req ? `출발 <b>${req.source_cell}</b> → 목적지 <b>${req.target_cell}</b> (배출구)` : `출발 – → 목적지 ${S.outlet} (배출구)`;
  if (outside.length) route += ` · 격자 밖: ${outside.map((d) => KO[d.color] || d.color).join(", ")}`;
  $("route").innerHTML = route;
}

function renderPerception() {
  const p = S.perception;
  if (!p) { $("request").textContent = "아직 인식 결과가 없습니다."; $("dets").innerHTML = ""; $("detImg").classList.add("hidden"); $("percMeta").textContent = ""; return; }
  const r = p.request;
  $("percMeta").textContent = `${p.backend} · ${p.latency_s}s`;
  $("request").innerHTML = `요청 색상 <b>${KO[r.color] || r.color || "–"}</b> · 모델 판단 <b>${r.status}</b>`;
  const chosen = S.decision && S.decision.request ? S.decision.request.object_id : null;
  $("dets").innerHTML = p.detections.map((d, i) => {
    const id = p.ids ? p.ids[i] : `${d.color}_${i + 1}`;
    const xy = d.world_xy ? `${d.world_xy[0].toFixed(3)}, ${d.world_xy[1].toFixed(3)}` : "–";
    return `<tr class="${id === chosen ? "chosen" : ""}"><td>${id}</td><td><span class="dot" style="background:var(--${d.color})"></span>${KO[d.color] || d.color}</td><td>${d.grid_cell || "격자 밖"}</td><td>${xy}</td></tr>`;
  }).join("");
  if (p.detection_image) {
    $("detImg").src = p.detection_image + "?t=" + Date.now(); $("detLink").href = p.detection_image;
    $("detImg").classList.remove("hidden");
  }
}

function setResult(cls, text, kv) {
  $("result").className = "resultbox " + cls;
  $("result").textContent = text;
  $("resultKv").innerHTML = Object.entries(kv || {}).map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
}

function log(line) {
  const el = $("log");
  const t = new Date().toLocaleTimeString();
  el.textContent += `[${t}] ${line}\n`;
  if (el.textContent.length > 40000) el.textContent = el.textContent.slice(-30000);
  el.scrollTop = el.scrollHeight;
}

function renderLayouts(layouts) {
  $("layouts").innerHTML = Object.keys(layouts).map((k) =>
    `<button data-l="${k}" class="${k === S.layout ? "on" : ""}" title="${layouts[k]}">배치 ${k}</button>`).join("");
  $("layoutDesc").textContent = layouts[S.layout] || "";
  document.querySelectorAll("#layouts button").forEach((b) => (b.onclick = () => post("/api/layout", { layout: b.dataset.l })));
  S.layouts = layouts;
}

// ------------------------------------------------------------------ events from the server
function handle(ev) {
  const d = ev.data;
  switch (ev.kind) {
    case "hello":
      S.busy = d.busy; S.state = d.state; S.stage = d.stage; S.layout = d.layout; S.outlet = d.outlet;
      S.placements = d.layout_placements; S.perception = d.last_perception; S.decision = d.last_decision;
      S.geminiOk = d.gemini_configured;
      if (!S.geminiOk) { selectBackend("offline"); $("cmdMsg").textContent = "서버에 GEMINI_API_KEY가 없어 Offline만 사용할 수 있습니다."; }
      $("camera").value = d.camera;
      renderLayouts(d.layouts);
      if (d.last_result) showFinal(d.last_result);
      break;
    case "busy": S.busy = d.busy; break;
    case "command":
      S.perception = null; S.decision = null; S.stagesSeen = new Set(); S.statesSeen = new Set();
      setResult("run", `실행 중: "${d.instruction}"`, { backend: d.backend, mode: d.mode, 인식: d.perception });
      log(`▶ 명령 수신: ${d.instruction} (${d.backend}, ${d.mode})`);
      break;
    case "state":
      if (S.state) S.statesSeen.add(S.state);
      S.state = d.state; break;
    case "stage":
      if (S.stage) S.stagesSeen.add(S.stage);
      S.stage = d.stage; if (d.stage) log(`  · 단계: ${d.stage} (${d.raw})`); break;
    case "perception": S.perception = d; break;
    case "perception_retry": log(`  · 인식 실패 → 재촬영 재시도 (${d.attempt}회차): ${d.reason}`); break;
    case "decision": S.decision = d; log(`  · 판단: ${d.code} — ${d.message}`); break;
    case "execution":
      log(`  · 실행 ${d.success ? "성공" : "실패"}${d.failed_stage ? " @" + d.failed_stage : ""}${d.failure_reason ? ": " + d.failure_reason : ""}`); break;
    case "verification": log(`  · 검증: ${d.success ? "통과" : "실패"} (관측 칸 ${d.observed_cell}, 중심 오차 ${d.distance_to_center_mm} mm)`); break;
    case "final": showFinal(d); break;
    case "result": if (d.outcome === "error") showFinal(d); break;
    case "scene":
      S.layout = d.layout; S.placements = d.placements; S.perception = null; S.decision = null;
      S.stagesSeen = new Set(); S.statesSeen = new Set(); S.state = "IDLE";
      renderLayouts(S.layouts || {}); setResult("neutral", `${d.why === "reset" ? "초기화" : "배치 " + d.layout + " 적용"} 완료. 명령을 입력하세요.`);
      log(`■ ${d.why}`); break;
    case "log": if (d.line && !d.line.startsWith("[EXEC]  ->")) log(d.line); break;
    case "stats":
      $("fps").textContent = d.fps; $("rms").textContent = d.render_ms; $("simt").textContent = d.sim_time; break;
    case "error": log("‼ " + d.message); setResult("bad", "서버 오류: " + d.message); break;
  }
  renderStates(); renderBusy(); renderBoard(); renderPerception();
}

function showFinal(d) {
  const ko = OUTCOME_KO[d.outcome] || d.outcome;
  const cls = d.success ? "ok" : d.outcome === "clarification_needed" ? "wait" : "bad";
  const kv = { 결과: ko, 로봇실행: d.executed ? "예" : "아니오 (로봇 정지)", 시도: d.attempts };
  if (d.verification) kv["배출구 중심 오차"] = `${d.verification.distance_to_center_mm} mm`;
  if (d.final_position) kv["최종 위치"] = d.final_position.map((v) => v.toFixed(3)).join(", ");
  if (d.timings) kv["시간"] = Object.entries(d.timings).map(([k, v]) => `${k} ${v}s`).join(" · ");
  setResult(cls, `${d.success ? "✔" : d.outcome === "clarification_needed" ? "?" : "✖"} ${d.message}`, kv);
  log(`■ 결과: ${ko} — ${d.message}`);
}

// ------------------------------------------------------------------ actions
async function post(url, body) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { $("cmdMsg").textContent = `요청 거부 (${r.status}): ${j.detail || r.statusText}`; log(`요청 거부 ${url}: ${j.detail}`); }
    else $("cmdMsg").textContent = "";
    return r.ok;
  } catch (e) { $("cmdMsg").textContent = "서버에 연결할 수 없습니다."; return false; }
}

function selectBackend(v) {
  S.backend = v;
  document.querySelectorAll("#backendSeg button").forEach((b) => b.classList.toggle("on", b.dataset.v === v));
  $("mode").disabled = v !== "gemini";
  $("perception").disabled = v !== "gemini";
  if (v !== "gemini") $("mode").value = "pipeline";
}

$("cmdForm").onsubmit = (e) => {
  e.preventDefault();
  if (S.busy) return;
  const instruction = $("instruction").value.trim();
  if (!instruction) return;
  S.busy = true; renderBusy();                      // optimistic lock; the server re-checks (409)
  post("/api/command", { instruction, backend: S.backend, mode: $("mode").value, perception: $("perception").value }).then((ok) => { if (!ok) { S.busy = false; renderBusy(); } });
};
document.querySelectorAll(".examples button").forEach((b) => (b.onclick = () => ($("instruction").value = b.dataset.ex)));
document.querySelectorAll("#backendSeg button").forEach((b) => (b.onclick = () => {
  if (b.dataset.v === "gemini" && !S.geminiOk) return; selectBackend(b.dataset.v);
}));
$("resetBtn").onclick = () => post("/api/reset");
$("camera").onchange = () => post("/api/camera", { camera: $("camera").value });

// ------------------------------------------------------------------ websocket
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { $("conn").textContent = "연결됨"; $("conn").className = "pill ok"; };
  ws.onclose = () => { $("conn").textContent = "연결 끊김 — 재연결 중"; $("conn").className = "pill off"; setTimeout(connect, 1500); };
  ws.onmessage = (m) => {
    const ev = JSON.parse(m.data);
    if (ev.kind === "hello") (ev.history || []).filter((h) => h.kind === "log").slice(-30).forEach((h) => log(h.data.line));
    handle(ev);
  };
}
// keep the MJPEG stream alive if the connection drops
$("stream").onerror = () => setTimeout(() => ($("stream").src = "/stream.mjpg?r=" + Date.now()), 1000);
renderStates(); renderBoard(); connect();
