// PickAgent dashboard: all state comes from the server (WebSocket events emitted by the real
// agent / controller). Nothing here simulates progress.
const $ = (id) => document.getElementById(id);
const STATES = ["IDLE", "PERCEPTION", "PLANNING", "EXECUTING", "VERIFYING", "COMPLETED", "REPLANNING", "AWAITING_USER", "FAILED"];
const STAGES = ["Approaching", "Grasping", "Lifting", "Transporting", "Placing", "Returning Home"];
const CELLS = ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"];
const KO = { red: "빨강", blue: "파랑", green: "초록", yellow: "노랑", orange: "주황", purple: "보라", pink: "분홍", gray: "회색" };
const SHAPE_KO = { cube: "상자", sphere: "공", cylinder: "원통", capsule: "캡슐", toy: "인형", mesh: "인형", round: "원형" };
// one board item: {color, shape, stacked}
const item = (color, shape, stacked) => ({ color, shape: shape === "mesh" ? "toy" : (shape || "cube"), stacked: !!stacked });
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
    S.perception.detections.forEach((d) => { if (d.grid_cell) (byCell[d.grid_cell] ||= []).push(item(d.color, d.shape, (d.support_z || 0) > 0.01)); });
  } else {
    for (const [name, v] of Object.entries(S.placements)) {
      const cell = typeof v === "object" ? v.cell : v;          // week 3 scenes: {cell, color, shape, stacked}
      const it = typeof v === "object" ? item(v.color, v.shape, v.stacked) : item(name.split("_")[0], "cube");
      if (CELLS.includes(cell)) (byCell[cell] ||= []).push(it);
    }
  }
  $("gridSrc").textContent = source;
  const req = (S.decision && S.decision.request) || null;
  $("board").innerHTML = CELLS.map((c) => {
    let cls = "cell";
    if (c === S.outlet) cls += " outlet";
    if (req && c === req.source_cell) cls += " src";
    if (req && c === req.target_cell) cls += " dst";
    const cubes = (byCell[c] || []).map((it) =>
      `<div class="cube ${it.color} ${it.shape}${it.stacked ? " stacked" : ""}" title="${KO[it.color] || it.color} ${SHAPE_KO[it.shape] || it.shape}${it.stacked ? " (쌓임)" : ""}"></div>`).join("");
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
    const z = d.xyz ? ` / z ${(d.xyz[2] * 100).toFixed(1)}cm` : "";
    return `<tr class="${id === chosen ? "chosen" : ""}"><td>${id}</td><td><span class="dot" style="background:var(--${d.color})"></span>${KO[d.color] || d.color}</td><td>${SHAPE_KO[d.shape] || d.shape || "-"}${(d.support_z || 0) > 0.01 ? " (쌓임)" : ""}</td><td>${d.grid_cell || "격자 밖"}</td><td>${xy}${z}</td></tr>`;
  }).join("");
  if (p.detection_image) {
    $("detImg").src = p.detection_image + "?t=" + Date.now(); $("detLink").href = p.detection_image;
    $("detImg").classList.remove("hidden");
  }
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function setResult(cls, text, kv) {           // plain states: idle / running
  $("result").className = "resultbox " + cls;
  $("result").textContent = text;
  $("resultKv").innerHTML = Object.entries(kv || {}).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}

// kind -> panel style. Only the short user message is shown; developer details stay in the event log.
const KIND_CLASS = { success: "ok", clarify: "wait", rejected: "info", failed: "bad", api_error: "warn",
                     recognition_error: "warn", system_error: "warn" };

function renderUser(u, d) {
  const box = $("result");
  box.className = "resultbox user " + (KIND_CLASS[u.kind] || "bad");
  let extra = "";
  if (u.kind === "clarify" && u.candidates && u.candidates.length) {
    // each candidate is a button: it sends "<cell>의 <colour> 굿즈 뽑아줘." through the normal pipeline
    extra = `<div class="cands">${u.candidates.map((c) => c === "격자 밖"
      ? `<span class="cand">${esc(c)}</span>`
      : `<button type="button" class="cand pick" data-cell="${esc(c)}" title="${esc(c)}의 굿즈 선택">${esc(c)}</button>`).join("")}</div>` +
      (u.hint ? `<div class="sub">${esc(u.hint)}</div>` : "");
  }
  if (u.kind === "failed" && u.failed_stage_ko)
    extra = `<div class="sub">실패 단계: <b>${esc(u.failed_stage_ko)}</b>${u.attempts ? ` · 시도 ${esc(u.attempts)}회` : ""}</div>`;
  if (u.kind === "api_error") {
    extra = (u.hint ? `<div class="sub">${esc(u.hint)}</div>` : "") +
            `<button type="button" class="mini" id="useOffline">Offline 모드로 전환</button>`;
  }
  box.innerHTML = `<div class="ur"><span class="uicon">${esc(u.icon)}</span><div><div class="utitle">${esc(u.title)}</div>` +
                  `<div class="umsg">${esc(u.message)}</div>${extra}</div></div>`;
  box.querySelectorAll(".cand.pick").forEach((b) => (b.onclick = () => {
    if (S.busy) return;
    const text = `${b.dataset.cell}의 ${u.color_ko || ""} 굿즈 뽑아줘.`.replace(/\s+/g, " ");
    $("instruction").value = text;
    log(`▶ 후보 선택: ${b.dataset.cell} → "${text}"`);
    runCommand(text);
  }));
  const off = $("useOffline");
  if (off) off.onclick = () => { selectBackend("offline"); $("cmdMsg").textContent = "Offline 모드로 전환했습니다. 다시 실행해 주세요."; };
  const kv = {};
  if (u.kind === "success" && d.verification) kv["배출구 중심 오차"] = `${d.verification.distance_to_center_mm} mm`;
  if (d.executed !== undefined) kv["로봇 동작"] = d.executed ? "실행함" : "움직이지 않음";
  if (d.timings && d.timings.total_s) kv["소요 시간"] = `${d.timings.total_s} s`;
  $("resultKv").innerHTML = Object.entries(kv).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
}

function log(line) {
  line = String(line);
  if (line.length > 240) line = line.slice(0, 240) + " …(생략, 전체 내용은 서버 로그)";
  const el = $("log");
  const t = new Date().toLocaleTimeString();
  el.textContent += `[${t}] ${line}\n`;
  if (el.textContent.length > 40000) el.textContent = el.textContent.slice(-30000);
  el.scrollTop = el.scrollHeight;
}

function renderLayouts(layouts) {
  const btn = (k) => `<button data-l="${k}" class="${k === S.layout ? "on" : ""}" title="${layouts[k]}">${layouts[k].startsWith("[3주차]") ? k : "배치 " + k}</button>`;
  const w2 = Object.keys(layouts).filter((k) => !layouts[k].startsWith("[3주차]"));
  const w3 = Object.keys(layouts).filter((k) => layouts[k].startsWith("[3주차]"));
  $("layouts").innerHTML = `<span class="grp">2주차</span>${w2.map(btn).join("")}<span class="grp">3주차</span>${w3.map(btn).join("")}`;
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
    case "relocation": log(`  · 다단계: 가로막는 ${KO[d.color] || d.color} ${SHAPE_KO[d.shape] || ""}을(를) ${d.to_cell}로 먼저 옮깁니다`); break;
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
    case "error":
      log("‼ " + d.message);
      renderUser({ kind: "system_error", icon: "⚠", title: "시스템 오류",
                   message: "작업 중 예상하지 못한 오류가 발생했습니다. 작업 초기화 후 다시 시도해 주세요." }, {});
      break;
  }
  renderStates(); renderBusy(); renderBoard(); renderPerception();
}

function showFinal(d) {
  const ko = OUTCOME_KO[d.outcome] || d.outcome;
  const u = d.user || { kind: d.success ? "success" : "failed", icon: d.success ? "✔" : "✖",
                        title: ko, message: d.success ? "작업을 완료했습니다." : "작업을 완료하지 못했습니다." };
  renderUser(u, d);
  log(`■ 결과: ${ko}${d.error_type ? " [" + d.error_type + "]" : ""} — ${u.message}`);
}

// ------------------------------------------------------------------ actions
async function post(url, body) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      const det = j.detail;
      const msg = det && typeof det === "object" ? det.message : (r.status === 409 ? "현재 로봇이 작업 중입니다. 작업이 끝난 후 다시 요청해 주세요." : (det || r.statusText));
      $("cmdMsg").textContent = msg;
      log(`요청 거부 ${url} (${r.status}): ${typeof det === "object" ? JSON.stringify(det) : det}`);
    }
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

function runCommand(instruction) {
  if (S.busy || !instruction) return;
  S.busy = true; renderBusy();                      // optimistic lock; the server re-checks (409)
  post("/api/command", { instruction, backend: S.backend, mode: $("mode").value, perception: $("perception").value,
                         depth: $("optDepth").checked, multistep: $("optMulti").checked }).then((ok) => { if (!ok) { S.busy = false; renderBusy(); } });
}
$("cmdForm").onsubmit = (e) => { e.preventDefault(); runCommand($("instruction").value.trim()); };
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
