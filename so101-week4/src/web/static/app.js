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
const OUTCOME_KO = { completed: "성공", rejected: "실행 거부", clarification_needed: "재질문", failed: "실패", error: "오류",
                     dry_run: "모의 실행" };

let S = { busy: false, state: "IDLE", stage: null, layout: "A", outlet: "C3", placements: {}, perception: null,
          decision: null, backend: "gemini", geminiOk: true, stagesSeen: new Set(), statesSeen: new Set(),
          ctl: null, stopLatched: null, hw: null };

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
                     recognition_error: "warn", system_error: "warn", dry_run: "info" };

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
      S.ctl = d.controller_info; S.stopLatched = d.stop_latched;
      break;
    case "busy": S.busy = d.busy; break;
    case "command":
      S.perception = null; S.decision = null; S.stagesSeen = new Set(); S.statesSeen = new Set();
      setResult("run", `실행 중: "${d.instruction}"`, { backend: d.backend, mode: d.mode, 인식: d.perception,
                                                      컨트롤러: d.controller || "mujoco" });
      log(`▶ 명령 수신: ${d.instruction} (${d.backend}, ${d.mode}, ${d.controller || "mujoco"})`);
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
    case "controller":
      S.ctl = d;
      if (d.phase === "done" && d.response) {
        const r = d.response, bad = (d.checks || []).filter((c) => !c.ok).length;
        log(`  · 컨트롤러(${ctlName(d)}): ${r.dry_run ? "Dry-run, 동작 없음" : r.success ? "성공" : "실패 @" + r.failed_stage}` +
            `${d.plan ? ` · 웨이포인트 ${d.plan.waypoints}, 안전 문제 ${(d.plan.safety_problems || []).length}건` : ""}` +
            ` · 실행 중 검사 ${(d.checks || []).length}건${bad ? ` (실패 ${bad})` : ""}`);
      }
      break;
    case "stop":
      S.stopLatched = d.latched;
      log(d.latched ? `■ 비상 정지 요청 (${d.latched.controller}, 단계 ${d.latched.stage || "-"})` : "■ 정지 해제");
      break;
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
  renderStates(); renderBusy(); renderBoard(); renderPerception(); renderCtl();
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
  if (S.stopLatched) { $("cmdMsg").textContent = "비상 정지 상태입니다. 로봇 상태를 확인한 뒤 '정지 해제'를 눌러 주세요."; return; }
  if (S.busy || !instruction) return;
  S.busy = true; renderBusy();                      // optimistic lock; the server re-checks (409)
  post("/api/command", { instruction, backend: S.backend, mode: $("mode").value, perception: $("perception").value,
                         depth: $("optDepth").checked, multistep: $("optMulti").checked,
                         controller: $("controller").value }).then((ok) => { if (!ok) { S.busy = false; renderBusy(); } });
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

// ------------------------------------------------------------------ week 4: controller + safety card
const PF_KO = { robot_configured: "로봇/버스 구성", connected: "버스 연결", calibrated: "캘리브레이션 (LeRobot)",
                joint_map_verified: "관절 맵 검증 (sim↔real)", stop_clear: "정지 플래그 해제", joints_within_limits: "현재 자세가 관절 한계 안",
                gripper_reading_valid: "그리퍼 읽기값 정상", home_path_feasible: "HOME 복귀 경로 충돌 없음", feedback_readable: "피드백 읽기" };
const BUS_KO = { SimSO101Bus: "MuJoCo 버스 (시뮬레이션 물리)", FakeSO101Bus: "가짜 버스 (테스트)", LeRobotSO101Bus: "LeRobot (실물)" };
const yn = (v, y = "예", n = "아니오") => v === null || v === undefined ? "–" : v ? `<span class="ok-t">${y}</span>` : `<span class="bad-t">${n}</span>`;
const num = (v, k = 3) => (typeof v === "number" ? v.toFixed(k) : "–");
function ctlName(c) {
  if (!c) return "–";
  if (c.controller === "real_so101") return c.mode === "dry_run" ? "실물 SO-101 · Dry-run" : `실물 SO-101 · ${BUS_KO[c.bus] || c.bus}`;
  return c.controller === "mujoco" ? "MuJoCo" : c.controller;
}
function kvHtml(o) { return Object.entries(o).map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join(""); }

function renderCtl() {
  const c = S.ctl;
  const stopOk = S.busy && c && c.stop_supported && !S.stopLatched;
  $("stopBtn").disabled = !stopOk;
  $("stopBtn").title = c && !c.stop_supported ? "MuJoCo 컨트롤러는 비상 정지를 지원하지 않습니다" : "실물 컨트롤러 실행 중에만: 다음 제어 주기에 멈추고 자세 유지";
  $("clearStopBtn").classList.toggle("hidden", !S.stopLatched);
  $("clearStopBtn").disabled = S.busy;
  $("stopNote").classList.toggle("hidden", !S.stopLatched);
  if (S.stopLatched) $("stopNote").textContent = `비상 정지됨 (${S.stopLatched.t}, 단계 ${S.stopLatched.stage || "-"}). 로봇은 멈춘 자세를 유지합니다. ` +
    "상태를 확인한 뒤 '정지 해제'를 눌러야 다음 명령·배치 변경·초기화를 할 수 있습니다.";
  if (!c) return;
  $("ctlBadge").textContent = ctlName(c);
  $("ctlBadge").className = "pill " + (c.controller === "real_so101" ? "busy" : "ok");
  const st = c.state || {};
  const stKv = { "컨트롤러": esc(ctlName(c)),
                 "버스": c.controller === "real_so101" ? esc(BUS_KO[c.bus] || "없음 (Dry-run: 하드웨어 없이 계획만)") : "MuJoCo 직접 제어",
                 "연결": yn(st.connected), "HOME 자세": yn(st.at_home) };
  if (c.controller === "real_so101") Object.assign(stKv, { "캘리브레이션": yn(st.calibrated), "관절 맵 검증": yn(st.joint_map_verified),
                                                            "정지 플래그": st.stop_requested ? '<span class="bad-t">설정됨</span>' : "해제" });
  if (st.arm_joints_rad) stKv["관절 (rad)"] = st.arm_joints_rad.map((v) => num(v, 2)).join(", ");
  if (st.gripper_rad !== undefined && st.gripper_rad !== null) stKv["그리퍼 (rad)"] = num(st.gripper_rad);
  if (st.end_effector_xyz_m) stKv["툴 위치 (m)"] = st.end_effector_xyz_m.map((v) => num(v, 3)).join(", ");
  if (st.error) stKv["오류"] = `<span class="bad-t">${esc(st.error)}</span>`;
  $("ctlState").innerHTML = kvHtml(stKv);

  const pf = c.preflight;
  if (!pf) $("ctlPreflight").innerHTML = '<li class="muted">해당 없음 — MuJoCo 컨트롤러는 시뮬레이터를 직접 제어합니다.</li>';
  else $("ctlPreflight").innerHTML = Object.entries(pf.checks || {}).map(([k, v]) =>
      `<li class="${v ? "y" : "n"}">${v ? "✔" : "✖"} ${esc(PF_KO[k] || k)}</li>`).join("") +
    `<li class="${pf.ok ? "y" : "n"}"><b>${pf.ok ? "통과 — 실행 가능" : "미통과 — 하드웨어 실행 거부"}</b></li>` +
    (pf.problems || []).map((p) => `<li class="p">${esc(p)}</li>`).join("");

  const pl = {}, P = c.plan, L = c.limits, M = c.motion, R = c.response;
  if (R) pl["결과"] = R.dry_run ? '<span class="warn-t">Dry-run — 계획·안전 검사만, 동작 없음</span>'
    : R.success ? '<span class="ok-t">컨트롤러 검사 통과</span>' : `<span class="bad-t">실패 @${esc(R.failed_stage)}</span> ${esc(R.failure_reason || "")}`;
  if (R) pl["로봇 동작"] = R.moved ? "있음" : "없음";
  if (P) Object.assign(pl, { "웨이포인트": P.waypoints, "단계": (P.stages || []).join(" → "), "예상 시간": `${P.nominal_duration_s} s`,
                             "파지 / 놓기 방향": `${P.grasp_yaw_deg}° / ${P.place_yaw_deg}°`,
                             "정적 안전 검사": (P.safety_problems || []).length
                               ? `<span class="bad-t">${(P.safety_problems || []).map(esc).join("<br>")}</span>` : '<span class="ok-t">문제 없음</span>' });
  if (M) Object.assign(pl, { "보낸 명령 수": M.commands_sent, "명령당 최대 변화": `${M.max_step_rad} rad`, "최대 추종 오차": `${M.max_tracking_error_deg}°` });
  if (L) Object.assign(pl, { "속도 한계": `${L.max_joint_speed_rad_s} rad/s × speed_scale`, "명령당 한계": `${L.max_step_rad} rad`,
                             "관절 여유": `${L.joint_margin_rad} rad`, "최저 툴 높이": `${L.min_tool_z_mm} mm`,
                             "추종 오차 한계": `${L.max_tracking_error_deg}°`, "자세 허용 오차": `${L.pose_tolerance_mm} mm` });
  if (!Object.keys(pl).length) pl["-"] = c.controller === "mujoco" ? "MuJoCo 컨트롤러: 시뮬레이터 상태로 충돌·접촉을 검사합니다" : "실행 후 표시됩니다";
  $("ctlPlan").innerHTML = kvHtml(pl);

  const rows = c.checks || [];
  $("ctlChecks").innerHTML = rows.length
    ? rows.map((r) => `<tr><td>${esc(r.stage || "-")}</td><td>${esc(r.check)}</td><td>${esc(r.value)}</td>` +
        `<td>${esc(r.limit || "-")}</td><td>${r.ok ? '<span class="ok-t">✔ 통과</span>' : '<span class="bad-t">✖ 실패</span>'}</td></tr>`).join("")
    : `<tr><td colspan="5" class="muted">${R && R.dry_run ? "Dry-run: 로봇이 움직이지 않아 실행 중 검사가 없습니다." : "아직 실행 기록이 없습니다."}</td></tr>`;
}

function renderHw() {
  const h = S.hw;
  if (!h) return;
  const ports = h.serial_ports === null ? "확인 불가 (pyserial 없음)"
    : (h.serial_ports.length ? h.serial_ports.map((p) => `${esc(p.device)} ${esc(p.description)}`).join("<br>") : "없음");
  $("hw").innerHTML = `<span class="pill off">${esc(h.status)}</span> <span class="small">웹 화면은 실물 로봇을 움직이지 않습니다 — 실물은 <code>${esc(h.how_to_run_hardware)}</code></span>` +
    `<dl class="hwgrid"><dt>막힌 이유</dt><dd>${(h.blockers || []).map(esc).join("<br>")}</dd>` +
    `<dt>LeRobot</dt><dd>${yn(h.lerobot_installed, "설치됨", "미설치")}</dd>` +
    `<dt>직렬 포트</dt><dd>${ports}</dd>` +
    `<dt>관절 맵</dt><dd>${yn(h.joint_map && h.joint_map.verified, "검증됨", "미검증")} <span class="muted">${esc((h.joint_map || {}).path || "")}</span></dd>` +
    `<dt>카메라 캘리브레이션</dt><dd>${yn(h.camera_calibration && h.camera_calibration.verified, "검증됨", "없음/미검증")} <span class="muted">${esc((h.camera_calibration || {}).path || "")}</span></dd>` +
    `<dt>확인 시각</dt><dd>${esc(h.checked_at)}</dd></dl>`;
}
async function loadHw(refresh) {
  try { S.hw = await (await fetch("/api/hardware" + (refresh ? "?refresh=true" : ""))).json(); renderHw(); }
  catch (e) { $("hw").textContent = "하드웨어 상태를 불러오지 못했습니다."; }
}
$("stopBtn").onclick = () => post("/api/stop").then(() => renderCtl());
$("clearStopBtn").onclick = () => post("/api/stop/clear").then(() => renderCtl());
$("hwRefresh").onclick = () => loadHw(true);
loadHw(false);
