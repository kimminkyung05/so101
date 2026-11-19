"""User-facing result messages (Korean) for the dashboard / CLI.

One function, `build_user_message`, turns a PickResult into a short message object:

    {"kind":  success | clarify | rejected | failed | api_error | recognition_error | system_error,
     "icon", "title", "message", "candidates", "failed_stage", "failed_stage_ko", "attempts",
     "retry_after_s", "hint"}

Developer details (raw model output, 429 JSON, stack traces, failure reasons) are NEVER put into
`message`/`hint`; they stay in the logs and in the result's `failures` / `error.detail`.
"""
from __future__ import annotations

from src.agent.dispense import COLOR_KO, sorted_cells

ICONS = {"success": "✔", "clarify": "?", "rejected": "ℹ", "failed": "✖", "api_error": "⚠",
         "recognition_error": "⚠", "system_error": "⚠", "dry_run": "◌"}

REJECT_TITLES = {"not_found": "대상을 찾을 수 없음", "out_of_workspace": "작업 범위 밖", "unsupported": "요청 확인 필요",
                 "already_in_outlet": "이미 배출구에 있음", "outlet_occupied": "배출구 사용 중", "unreachable": "도달 불가",
                 "too_large": "집기에 너무 큼"}

STAGE_KO = {"validation": "요청 검증", "planning": "경로 계획", "pre_grasp": "접근", "approach": "접근",
            "grasp": "집기", "lift": "들어 올리기", "transport": "이동", "place": "내려놓기", "release": "놓기",
            "retreat": "복귀", "home": "복귀", "verification": "도착 확인",
            "aborted": "비상 정지", "hardware": "하드웨어", "safety": "안전 검사", "dry_run": "모의 실행"}

MSG_RATE_LIMIT = "AI 요청 한도에 도달했습니다. 잠시 후 다시 시도하거나 오프라인 모드를 이용해 주세요."
MSG_API_DOWN = "AI 서버에 연결하지 못했습니다. 잠시 후 다시 시도하거나 오프라인 모드를 이용해 주세요."
MSG_RECOGNITION = "굿즈를 정확하게 인식하지 못했습니다. 다시 시도해 주세요."
MSG_GRASP = "굿즈를 집는 데 실패했습니다. 로봇을 안전 위치로 복귀시켰습니다."
MSG_BUSY = "현재 로봇이 작업 중입니다. 작업이 끝난 후 다시 요청해 주세요."
MSG_SYSTEM = "작업 중 예상하지 못한 오류가 발생했습니다. 작업 초기화 후 다시 시도해 주세요."


def format_wait(seconds: float) -> str:
    s = int(round(seconds))
    if s < 90:
        return f"약 {max(1, s)}초"
    m = round(s / 60)
    if m < 60:
        return f"약 {m}분"
    h, mm = divmod(m, 60)
    return f"약 {h}시간 {mm}분" if mm else f"약 {h}시간"


def _msg(kind, title, message, **extra):
    out = {"kind": kind, "icon": ICONS[kind], "title": title, "message": message, "candidates": [],
           "failed_stage": None, "failed_stage_ko": None, "attempts": None, "retry_after_s": None, "hint": None}
    out.update(extra)
    return out


def classify_exception(exc) -> dict:
    """Exception during perception -> {"type": api_rate_limit | api_unavailable | recognition, ...}.
    `detail` keeps the raw text for developers only."""
    from src.agent.gemini_client import GeminiUnavailable
    if isinstance(exc, GeminiUnavailable):
        if exc.kind == "rate_limit":
            return {"type": "api_rate_limit", "scope": exc.scope, "retry_after_s": exc.retry_after_s,
                    "detail": str(exc)[:2000]}
        return {"type": "api_unavailable", "detail": str(exc)[:2000]}
    return {"type": "recognition", "detail": f"{type(exc).__name__}: {exc}"[:2000]}


def build_user_message(result) -> dict:
    r = result if isinstance(result, dict) else result.to_dict()
    outcome = r.get("outcome")
    decision = r.get("decision") or {}
    error = r.get("error")

    if outcome == "completed":
        req = decision.get("request") or {}
        ko = COLOR_KO.get(req.get("object_color"), "요청하신")
        moved = [m for m in r.get("relocations") or [] if m.get("success")]
        if moved:
            m = moved[-1]
            return _msg("success", "작업 완료",
                        f"{ko} 굿즈를 배출구로 옮겼습니다. (가로막던 {COLOR_KO.get(m['color'], '')} 굿즈를 "
                        f"{m['to_cell']}로 먼저 옮겼습니다)", attempts=r.get("attempts"))
        return _msg("success", "작업 완료", f"{ko} 굿즈를 배출구로 옮겼습니다.", attempts=r.get("attempts"))

    if outcome == "clarification_needed":
        cands = [c for c in decision.get("candidates") or [] if "object_id" in c]
        cells = sorted_cells([c.get("grid_cell") for c in cands])
        color = cands[0]["object_id"].rsplit("_", 1)[0] if cands else None
        ko = COLOR_KO.get(color, "")
        pickable = [c for c in cells if c != "격자 밖"]
        hint = (f"아래 후보를 누르거나 '{pickable[0]}의 {ko} 굿즈 뽑아줘'처럼 위치를 함께 말씀해 주세요."
                if pickable else None)
        return _msg("clarify", "어떤 굿즈인가요?", decision.get("message", ""), candidates=cells, hint=hint,
                    color=color, color_ko=ko)

    if outcome == "rejected":
        code = decision.get("code")
        return _msg("rejected", REJECT_TITLES.get(code, "실행하지 않음"), decision.get("message", ""))

    if outcome == "dry_run":
        return _msg("dry_run", "모의 실행 (Dry-run)",
                    "계획과 안전 검사만 수행했습니다. 로봇은 움직이지 않았습니다.")

    if outcome == "error":
        return _msg("system_error", "시스템 오류", MSG_SYSTEM)

    # failed ---------------------------------------------------------------
    if error and not r.get("executed"):
        t = error.get("type")
        if t == "api_rate_limit":
            wait = error.get("retry_after_s")
            hint = f"서버 안내 기준 {format_wait(wait)} 후 다시 사용할 수 있습니다." if wait else None
            return _msg("api_error", "AI 요청 한도 도달", MSG_RATE_LIMIT, retry_after_s=wait, hint=hint)
        if t == "api_unavailable":
            return _msg("api_error", "AI 서버 연결 실패", MSG_API_DOWN)
        return _msg("recognition_error", "인식 실패", MSG_RECOGNITION)

    responses_ = r.get("task_responses") or []
    if responses_ and responses_[-1].get("failed_stage") == "planning" and not r.get("executed"):
        return _msg("rejected", "안전한 파지 불가",
                    "주변 물체와 부딪히지 않고 집을 수 있는 방법을 찾지 못해 로봇을 움직이지 않았습니다. "
                    "주변 굿즈를 치운 뒤 다시 요청해 주세요.", failed_stage="planning", failed_stage_ko="경로 계획")
    failures = [f for f in r.get("failures") or [] if f.get("stage") not in ("perception",)]
    responses = r.get("task_responses") or []
    stage = next((resp.get("failed_stage") for resp in reversed(responses) if resp.get("failed_stage")), None)
    if stage is None and failures:
        stage = failures[-1].get("stage")
    attempts = r.get("attempts")
    if stage in ("grasp", "approach", "pre_grasp"):
        msg = MSG_GRASP
    elif stage == "verification":
        msg = "배출구 도착을 확인하지 못해 작업을 실패로 처리했습니다. 로봇을 안전 위치로 복귀시켰습니다."
    elif stage:
        msg = f"{STAGE_KO.get(stage, stage)} 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다."
    else:
        msg = "작업을 완료하지 못했습니다. 로봇을 안전 위치로 복귀시켰습니다."
    return _msg("failed", "작업 실패", msg, failed_stage=stage, failed_stage_ko=STAGE_KO.get(stage, stage),
                attempts=attempts)
