# 웹 대시보드 구현 보고서 — PickAgent

작성일: 2026-11-12 · 대상: `so101-week2/src/web/` · 저장소: https://github.com/kimminkyung05/so101/tree/main/so101-week2

## 구조

```
브라우저 (HTML/CSS/JS)
  ├─ <img src=/stream.mjpg>      실시간 MJPEG
  ├─ WebSocket /ws               상태·단계·인식·결과 이벤트
  └─ POST /api/command|layout|reset|camera
        │
FastAPI (asyncio) ── FrameBuffer / EventBus / snapshot (읽기 전용, 잠금으로 보호)
        │
SimWorker 스레드 (MuJoCo 전담: 환경 · 물리 · 렌더러 · PickAgent 실행)
  ├─ env.step_callbacks → 실제 시간 기준 물리 진행 + 1/fps마다 렌더링·JPEG 발행
  ├─ PickAgent.on_event → state / perception / decision / execution / verification / result
  ├─ PickPlaceController.on_stage → Approaching … Returning Home
  └─ PumpingPerceiver → Gemini 응답을 기다리는 동안에도 물리·영상 계속 진행
```

- **실행 경로:** 기존 PickAgent, MuJoCoTaskController, IK, 충돌 검사, 검증기를 그대로 호출합니다. Mock은 쓰지 않습니다.
- **MuJoCo 인스턴스:** 서버가 켜져 있는 동안 하나를 계속 유지합니다. 명령마다 재시작하지 않고, 배치 변경과 초기화는 같은 인스턴스를 리셋합니다.
- **기존 코드 변경:** 선택적 hook 3개만 추가했습니다. 지정하지 않으면 동작이 기존과 같습니다.
  - `env.step_callbacks`
  - `env.render(fast=)`
  - `PickPlaceController.on_stage`
  - `PickAgent(on_event=)`

## 검증 결과 (2026-11-12, Windows 11, Intel Arc 내장 GPU, 배터리 전원)

| # | 항목 | 방법 | 결과 |
|---|---|---|---|
| 1 | 웹 페이지 로딩 | HTTP GET `/`, `/static/*` | PASS |
| 2 | 실시간 영상 | MJPEG 수신 (대기 상태) | PASS — 14.8 FPS |
| 3 | 자연어 → 실제 Agent | POST `/api/command` (Offline, Gemini 각각) | PASS |
| 4 | 이동 중 프레임 변화 | 실행 중 수신 프레임 해시 비교 | PASS — 23.7초 동안 276프레임(11.6 FPS), 서로 다른 프레임 236장 |
| 5 | 탐지·상태 표시 | WebSocket 이벤트 | PASS — PERCEPTION→PLANNING→EXECUTING→VERIFYING→COMPLETED, 6개 동작 단계 모두 수신 |
| 6 | 배출구 도착 판정 | 검증기 결과 | PASS — C3, 중심 오차 0.6 mm, 이미지 재확인 포함 |
| 7 | 예외 요청 시 정지 | "노란 굿즈 뽑아줘" | PASS — rejected, 동작 단계 이벤트 0건 |
| 8 | 초기화 후 다음 명령 | 배치 B → reset → "빨간 굿즈 하나 줘" | PASS — C3, 0.7 mm |
| 9 | 회귀 테스트 | `pytest tests` | PASS — 153개 (웹 10개 포함) |
| – | 중복 명령 방지 | 실행 중 command/layout/reset | PASS — 모두 HTTP 409 |
| – | **Gemini 웹 실행** | 배치 A "파란 굿즈 뽑아줘." | PASS — Gemini 인식 3.2초, B1→C3, 오차 0.6 mm, 26.4초 동안 343프레임 |

- **오프라인 점검 근거:** `tests/web_e2e_check.py` (12/12 통과)
- **증빙 파일:** `outputs/web_check_offline_run/`
  - `idle.jpg`: 대기 화면
  - `run_*pct.jpg`: 동작 중 프레임
  - `refusal.jpg`: 거부 시 화면
  - `after_second.jpg`: 두 번째 명령 후 화면
  - `report.json`: 점검 결과

## 개발 중 문제와 해결

| 문제 | 원인 | 해결 |
|---|---|---|
| 렌더링이 크게 느려지면(약 235 ms/프레임) 매 물리 스텝마다 렌더링되어 시뮬레이션이 실제의 약 2% 속도로 멈춘 듯 보임 | 프레임 일정만 보고 물리 진행 여부를 보지 않음 | 물리가 실제 시간보다 늦으면 프레임 생략 (0.5초마다 1장은 유지). 렌더 0.2초를 가정한 회귀 테스트 추가 → 물리 속도 0.8배 이상 유지 확인 |
| 첫 실행 6~7 FPS, 로봇 동작이 실제보다 느림 (35.9초) | ① 바닥 반사 렌더링 비용 ② 스트림용·인식용 렌더러 2개 → 프레임마다 OpenGL 컨텍스트 전환 ③ 시뮬레이션 시간 기준으로 프레임을 찍어 렌더링이 느리면 물리도 느려짐 | 스트림만 반사·그림자 끔, 렌더러 1개 공유, 실제 시간 기준 프레임 일정 → 13.5~14.7 FPS, 동작 21.5초 (실제 속도) |
| 렌더링 시간이 측정할 때마다 크게 다름 (19~800 ms) | 배터리 전원 + 균형 조정 전원 설정에서 내장 GPU 클럭 변동 | 프레임 속도만 떨어지고 로봇 속도는 유지되는 구조로 변경. 시연 시 전원 연결을 권장 |
| 대기 큐브(주차)가 user_cam에 보임 | 주차 위치가 작업대 위 로봇 뒤편 | 작업대 아래 바닥, 카메라 뒤쪽으로 이동 |
| user_cam에서 가운데 열(B1 등)이 팔에 가려짐 | 카메라가 로봇 바로 뒤에 있어 직립한 팔이 시선을 막음 | 2주차 scene의 user_cam을 오른쪽 뒤 높은 위치로 이동 (A열 왼쪽, 1행 먼 쪽 방향 유지) |

## 남은 문제 · 제약

- **브라우저 화면 확인:** 실제 브라우저에서 눈으로 확인하지는 않았습니다. HTTP, MJPEG, WebSocket 수준의 자동 점검으로 검증했습니다. 처음 접속할 때 화면 배치를 한번 확인해 주세요.
- **Function Calling 모드:** 모델 응답을 기다리는 동안 영상이 정지합니다(마지막 프레임 유지). 로봇은 정지 상태라 동작 장면을 놓치지는 않습니다. 파이프라인 모드의 인식 대기 중에는 영상이 계속 갱신됩니다.
- **FPS:** 전원 상태에 따라 달라집니다. 측정값은 배터리 전원 기준 대기 14.8 FPS, 동작 중 11.6~13.5 FPS이고, 서버 상태 API의 `stats.fps`로 실시간 확인할 수 있습니다.
- **인식 방식 선택:** 명령 패널에서 Gemini 인식을 JSON 출력 또는 함수 호출(`report_scene`) 중에서 고를 수 있습니다. 함수 호출 방식은 일일 한도 때문에 실제 Gemini로는 아직 실행하지 못했습니다.
- **동시 접속:** 여러 브라우저가 같은 시뮬레이터를 봅니다. 명령은 한 번에 하나만 처리합니다.
- **외부 접속:** 기본 주소는 로컬 전용(127.0.0.1)입니다. 다른 기기에서 접속하려면 `--host 0.0.0.0`이 필요합니다. 인증 기능이 없으므로 공개 네트워크에서는 쓰지 마세요.
