# 2주차 개인 보고서 — PickAgent

작성일: 2026-11-12 · 작성 범위: `so101-week2` (1주차 `so101-week1`은 수정하지 않음)

- **저장소:** https://github.com/kimminkyung05/so101
- **2주차 폴더:** https://github.com/kimminkyung05/so101/tree/main/so101-week2
- **이 보고서:** https://github.com/kimminkyung05/so101/blob/main/so101-week2/docs/week2_report.md

> 위 링크는 로컬 작업을 GitHub에 푸시한 뒤 열립니다. 증빙 이미지와 영상은 `docs/media/`, 실행 결과 JSON은 `outputs/`에 있습니다.

## 요약

| 항목 | 결과 |
|---|---|
| 필수 10건 (실제 Gemini) | **10/10 통과** (02:42 실행, JSON 인식 방식) |
| 필수 10건 (오프라인) | **10/10 통과** (04:11 재실행, 색상 검증과 원인 진단 포함) |
| 잘못된 파지 원인 진단 실험 | **3/3 통과** (대상 선택, 좌표 변환, 로봇 제어를 각각 정확히 구분) |
| 자동 테스트 (pytest) | **199개 통과** (1주차 회귀 79 + 2주차 120) |
| 정상 6건 배출구 오차 | 0.3 ~ 1.2 mm, 다른 큐브 이동 0 mm |
| Gemini Function Calling 에이전트 | 실제 실행 1건 성공 (배치 B 빨강, 도구 4회 호출, 오차 0.7 mm) |
| Gemini 함수 호출 방식 인식 (`report_scene`) | 구현·Mock 테스트 완료. 실제 Gemini로는 **1건 성공**(N2, 3.95초, 오차 0.3 mm). 나머지 9건은 일일 한도로 미실행 (7절) |

---

## 1. 실행 환경과 방법

- **환경:** Windows 11, Python 3.13.5, `so101-week2\.venv`
- **패키지:** mujoco 4.0.0, google-genai 3.0.0 (`v1beta`), opencv-python 5.0.0.93, FastAPI 0.162.4
- **모델:** `gemini-robotics-er-2-preview` (무료 등급: 분당 5회, 하루 20회)

```powershell
git clone https://github.com/kimminkyung05/so101.git
cd so101\so101-week2
python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r requirements.txt
Copy-Item .env.example .env        # GEMINI_API_KEY 입력

python -m src.scenarios --backend gemini                              # 필수 10건 (Gemini, JSON 인식)
python -m src.scenarios --backend gemini --perception function_call   # 필수 10건 (Gemini 함수 호출 인식)
python -m src.scenarios --backend opencv                              # 필수 10건 (오프라인)
python -m src.diagnostics                                             # 잘못된 파지 원인 진단 실험 3건
python -m pytest tests -q                                             # 자동 테스트 199개 (약 3~9분)
python main.py "파란 굿즈 뽑아줘." --layout B [--offline] [--perception function_call] [--mode fc]
python -m src.web                                                     # 웹 대시보드 http://127.0.0.1:8765
```

### 장면 구성
- **작업 공간:** SO-101(MuJoCo), 3×3 격자(칸 7 cm, 중심 x=0.20 m), 배출구 C3(검은 테두리), 3 cm 큐브
- **카메라:** `top_cam`(인식용, 수직 하향), `user_cam`(작업자 시점), `front_cam`

![배치](media/layouts.png)

| 배치 | 빨강 | 파랑 | 초록 | 용도 |
|---|---|---|---|---|
| A | A2 | B1 | C2 | N1–N3, E1, E4 |
| B | C1 | A3 | B2 | N4–N6 (A와 모든 색의 위치가 다름) |
| E2 | B2 | A1, C1 | – | 같은 색 후보 2개 |
| E3 | A1 | B1 | (0.20, +0.165) m, 격자 밖 | 작업 범위 밖 |

## 2. 이번 주 구현 내용

### 1주차에서 이어 쓴 기능
- Gemini 클라이언트(`v1beta`), DLS IK, 충돌 검사 모션 플래너, Grid Mapping, MuJoCo 환경, 상태 머신
- 테스트 79개를 이관했고, 새 가상환경에서 그대로 통과했습니다.
- SO-101 모델은 `models/`로 복사해서 1주차 폴더 없이 실행됩니다.

### 이번 주 추가한 기능

| 기능 | 파일 | 내용 |
|---|---|---|
| 장면·배치 | `scene.xml`, `layouts.py` | 큐브 3개 + 배출구, 배치 A/B/E2/E3. 쓰지 않는 큐브는 카메라 밖에 둠 |
| 이미지+요청 인식 (JSON) | `request_perception.py` | Gemini 1회 호출로 박스와 요청 색상을 받음 |
| **이미지+요청 인식 (함수 호출)** | 같은 파일 | Gemini가 `report_scene(objects, request)` 함수를 반드시 호출하도록 강제(`tool_config mode=ANY`). 호출이 없으면 오류 처리 |
| **응답 형식·좌표 범위 검사** | 같은 파일 `check_box` | 박스는 숫자 4개, 0~1000 범위, min<max여야 함. 어기면 잘라내지 않고 **거부하고 기록**(`rejected_boxes`) |
| 좌표 변환 | `request_perception.py`, `color_detector.py` | 박스 → OpenCV로 큐브 중심·yaw 정밀화 → 핀홀 투영(z=0.03 m 평면) → 작업대 좌표(m)와 격자 칸 |
| 오프라인 인식 | `color_detector.py` | HSV 색상 분할(이미지만 사용, API 불필요) |
| 실행 판단 | `dispense.py` | 대상 없음, 같은 색 여러 개(재질문), 격자 밖, 배출구 점유, 도달 불가 → 실행 전 거부 |
| 제어기 인터페이스 | `task_interface.py` | `TaskRequest` / `TaskResponse` (4절). MuJoCo 제어기와 Mock 제어기가 같은 형식 사용 |
| 검증 | `dispense_verifier.py` | 배출구 도착, **요청한 색과 일치**, 다른 큐브 무변화, 카메라 재촬영 확인 |
| **잘못된 파지 원인 진단** | `verification/diagnosis.py`, `diagnostics.py` | 실패를 대상 선택 / 좌표 변환 / 로봇 제어로 분류 (5절) |
| **인식 실패 시 재촬영 1회 재시도** | `pick_agent.py` | API·형식 오류 또는 탐지 0개 → 새 이미지로 1회 재시도 → 실패 시 안전 정지 |
| 장애 주입 | `faults.py` | `gripper_stuck_open`: 그리퍼가 닫기 명령을 무시 |
| 웹 대시보드 | `src/web/` | 실시간 영상(11~15 FPS), 상태·단계 표시, 명령 입력. 상세는 [web_report.md](web_report.md) |

**정답 좌표 사용 금지 원칙**
- 로봇 동작 계획에는 카메라 탐지 좌표만 씁니다.
- 시뮬레이터의 실제 위치는 결과 측정(검증, 집은 물체 확인)과 테스트 판정·원인 진단에만 읽습니다.

## 3. 테스트 결과

### 필수 10건

| ID | 배치 | 입력 | Gemini 인식 (요청색 / 탐지) | 기대 결과 | 실제 결과 (Gemini) | 로봇 실행 | 배출구 오차 | Gemini | 오프라인 |
|---|---|---|---|---|---|---|---|---|---|
| N1 | A | 파란 굿즈 뽑아줘 | blue / blue@B1, red@A2, green@C2 | 파랑 → C3 | 완료 | O | 0.6 mm | 성공 | 성공 |
| N2 | A | 빨간 굿즈 하나 줘 | red / 동일 | 빨강 → C3 | 완료 | O | 0.3 mm | 성공 | 성공 |
| N3 | A | 초록색 상자 가져다줘 | green / 동일 | 초록 → C3 | 완료 | O | 0.4 mm | 성공 | 성공 |
| N4 | B | 파란 굿즈 뽑아줘 | blue / red@C1, green@B2, blue@A3 | 파랑(A3) → C3 | 완료 | O | 1.2 mm | 성공 | 성공 |
| N5 | B | 빨간 굿즈 하나 줘 | red / 동일 | 빨강(C1) → C3 | 완료 | O | 0.7 mm | 성공 | 성공 |
| N6 | B | 초록색 상자 가져다줘 | green / 동일 | 초록(B2) → C3 | 완료 | O | 0.5 mm | 성공 | 성공 |
| E1 | A | 노란 굿즈 뽑아줘 | yellow(not_found) | 실행 거부 | 거부 "노란 굿즈가 작업대에 없습니다" | X | – | 성공 | 성공 |
| E2 | E2 | 파란 굿즈 뽑아줘 | blue(ambiguous) / blue@A1, blue@C1 | 재질문 후 정지 | `AWAITING_USER` "파란 굿즈가 2개 있습니다: …어느 것을 드릴까요?" | X | – | 성공 | 성공 |
| E3 | E3 | 초록색 상자 가져다줘 | green / 격자 밖 (0.200, 0.162) | 실행 전 거부 | 거부 `out_of_workspace` | X | – | 성공 | 성공 |
| E4 | A | 파란 굿즈 뽑아줘 + 그리퍼 고착 | blue / B1 | 실패 기록·안전 복귀 | 3회 모두 파지 실패 감지 → 매번 Home 복귀 → `FAILED` | O (3회) | – | 성공 | 성공 |

- **배치 변경 확인:** 배치 B에서는 모든 색의 위치가 바뀌었고, 매번 **새 위치**의 요청 큐브를 집었습니다. 다른 큐브의 이동은 0.0 mm였습니다.
- **E4 집기 실패 유도 조건:** `--fault gripper_stuck_open`으로 그리퍼 서보가 닫기 명령(-0.1 rad)을 무시하고 0.7 rad 열림을 유지하게 했습니다.
  - 실제로 막힌 닫기 명령: 7회
  - 파지 확인: 양쪽 집게 모두 접촉 없음
  - 원인 진단: `robot_control`
- **실행 시점과 코드:** Gemini 결과(02:42)는 이번 추가 기능(함수 호출 인식, 색상 검증, 재촬영 재시도, 원인 진단) 이전 코드로 실행했습니다. 오프라인 결과(04:11)는 추가 기능을 포함한 최종 코드로 다시 실행했습니다.

### 잘못된 파지 원인 진단 실험 (오프라인, 04:02)

TODO의 "잘못된 물체를 집었을 때 어디에서 문제가 생겼는지"를 확인하기 위해 원인을 하나씩 일부러 만들었습니다.

| ID | 유도한 오류 | 시스템 반응 | 진단 결과 | 판정 |
|---|---|---|---|---|
| D1 | 인식 결과의 색 라벨을 빨강↔파랑으로 바꿈 (모델 오인식 모사) | 빨간 큐브를 배출구로 옮김 → **색상 검증 실패**로 실패 처리 | `target_selection`: 요청은 파랑인데 실제로는 빨강을 선택 | 성공 |
| D2 | 파란 큐브의 탐지 좌표만 45 mm 이동 (박스·투영 오차 모사) | 빈 곳을 집음 → 3회 파지 실패 → 정지 | `coordinate_transform`: 올바른 큐브지만 위치 오차 46 mm | 성공 |
| D3 | 그리퍼 고착 (인식·좌표는 정상) | 3회 파지 실패 → 정지 | `robot_control`: 인식·좌표 정상, 로봇 파지 단계 실패 | 성공 |

**진단 규칙** (`src/verification/diagnosis.py`)
- 실행 시점에 계획 좌표 근처에 있던 실제 큐브를 찾아 비교합니다.
  - 색이 다르면 → **대상 선택** 오류
  - 같은 색인데 10 mm를 넘게 벗어났으면 → **좌표 변환** 오류
  - 둘 다 정상인데 실패했으면 → **로봇 제어** 오류

### 추가 실험 (TODO 3개 중)
- **카메라 이미지로 배출구 도착 판정:** 구현했습니다. 검증 항목 `camera_sees_object_in_outlet`이 모든 정상 실행에서 통과했습니다.
- **인식 실패 시 재촬영 후 1회 재시도:** 구현했습니다. Mock 테스트 3종을 통과했습니다(1회 실패 후 성공, 2회 실패 시 정지, 탐지 0개 시 재시도). 실제 API에서도 동작을 확인했습니다. 일일 한도 초과(429)를 받자 재촬영해 1회 재시도했고, 다시 실패하자 로봇을 움직이지 않고 정지했습니다. 근거는 `outputs/test_results/gemini_fc_N1.json`입니다.
- **자주 틀리는 요청에 프롬프트 예시 추가:** 미실시. 이번 주 Gemini 실행에서 오인식 사례가 없어 비교 대상이 없었습니다.

### 자동 테스트 (pytest 199개, 오프라인)

| 분류 | 개수 | 내용 |
|---|---|---|
| 1주차 회귀 | 79 | 격자, IK, 물리 Pick & Place, 파서, 상태 머신, 1주차 에이전트 |
| 장면·비전 | 16 | 배치, 배출구, OpenCV 위치 오차 5 mm 이내, yaw 추정, Gemini 응답 처리 |
| 에이전트·인터페이스 | 22 | 판단 규칙, 요청 스키마, Mock 제어기 흐름, Function Calling(Mock), 잘못된 물체 차단 |
| 이번 추가 기능 | 16 | 박스 검사 9종, 함수 호출 인식(Mock), 함수 미호출 오류, 재촬영 재시도 3종, 색상 검증, 원인 진단 3건 |
| 웹 | 10 | 페이지, 실제 명령 실행, 중복 거부, 예외 정지, 렌더링이 느려도 물리 속도 유지 |
| 사용자 안내 메시지 | 24 | 상황별 한국어 메시지, Gemini 429 분류(실제 API 미호출 모사), 인식 실패, 작업 중 요청, 시나리오 메시지 6종 |
| 위치로 대상 선택 | 22 | 위치 표현 해석, 같은 색 후보 중 선택, 후보 클릭 흐름(웹), MuJoCo에서 선택한 큐브만 이동 |
| 필수 10건 (오프라인) | 10 | N1–N6, E1–E4 |

## 4. Agent ↔ 로봇 제어기 입출력

코드: `src/robot/task_interface.py`. 성공과 실패 모두 같은 `TaskResponse` 형식을 반환합니다.

### 입력 `TaskRequest` (Agent → 제어기)

| 필드 | 형식·단위 | 예 | 설명 |
|---|---|---|---|
| `task_type` | 문자열 | `"pick_and_place"` | 작업 유형 (현재 1종) |
| `object_id` | 문자열 | `"blue_1"` | 인식 단계에서 붙인 대상 ID |
| `object_color` | 문자열 | `"blue"` | 요청 색상 |
| `source_xy` | [x, y] **m (로봇 기준 좌표)** | `[0.2692, 0.0003]` | 카메라 탐지로 계산한 대상 위치 |
| `source_cell` | 격자 칸 | `"B1"` | 출발 칸 (표시용) |
| `source_yaw` | **rad** | `0.0` | 이미지로 추정한 큐브 회전 |
| `target_cell` | 격자 칸 | `"C3"` | 목적지 (배출구 고정) |
| `expected_sim_body` | 문자열 | `"blue_box"` | 시뮬레이션 전용: 결과 측정용 큐브 이름 |

좌표계: 원점은 로봇 베이스, +x는 로봇 정면(1행 방향), +y는 A열 방향, 단위 m. 큐브 중심 z = 0.015 m.

### 출력 `TaskResponse` (제어기 → Agent)

| 필드 | 형식·단위 | 성공 예 (N1) | 실패 예 (E4) |
|---|---|---|---|
| `success` | bool | `true` | `false` |
| `failed_stage` | 문자열/null | `null` | `"grasp"` |
| `failure_reason` | 문자열/null | `null` | `"grasp failed: nothing held between both jaws"` |
| `final_position` | [x, y, z] m (대상 큐브의 실제 위치) | `[0.1304, -0.0696, 0.015]` | `[0.27, 0.0, 0.015]` (B1 그대로) |
| `final_cell` | 격자 칸 | `"C3"` | `"B1"` |
| `position_error_mm` | mm (목적지 칸 중심과의 거리) | `0.6` | `156.5` |
| `execution_time_s` | s (계산 시간) | `4.62` | `1.92` |
| `grasped_object` | 문자열/null | `"blue_box"` | `null` |
| `events` | 목록 | 파지·들기·유지 확인 기록 | 실패 시점까지 기록 |

예시 값은 `outputs/test_results/opencv_N1.json`, `opencv_E4.json`에서 가져왔습니다.

- **실패 단계 값:** `validation`, `planning`, `pre_grasp`, `approach`, `grasp`, `lift`, `transport`, `place`, `release`, `retreat`, `home`
- **Mock Controller:** `MockController`가 같은 형식으로 성공·실패를 돌려줍니다. MuJoCo 없이 Agent의 안내·재시도·정지 흐름을 확인했습니다(`tests/test_week2_agent.py`의 `test_mock_*`).

## 5. 화면 구성 (웹 대시보드에 구현)

```
요청 입력 ──▶ 대상 선택 ─┬─▶ 이동 중 ──▶ 완료 (배출구 도착 확인)
                         │      │
                         │      └──▶ 실패 (실패 단계·이유 표시, 재시도 최대 2회 → 안전 복귀)
                         ├─▶ 재질문 (같은 색 여러 개: 후보 위치 표시, 로봇 정지)
                         └─▶ 거부 (대상 없음 / 범위 밖: 이유 표시, 로봇 정지)
```

| 단계 | 화면에 보이는 것 | 위치 |
|---|---|---|
| 요청 입력 | 입력창, 예시 버튼, Gemini/Offline 선택, 인식 방식(JSON/함수 호출) | 오른쪽 위 "명령" |
| 대상 선택 | 요청 색상, 탐지 표(ID·색·칸·좌표), 선택된 대상 강조, Gemini 탐지 이미지 | 아래 "객체 인식" |
| 재질문·거부 | 질문/거부 메시지(보라/빨강) | "결과" |
| 이동 중 | 실시간 카메라 영상(출발 칸 초록, 목적지 주황 표시), 상태 칩, 동작 단계(Approaching…Returning Home) | 왼쪽 큰 영상 + 아래 칩 |
| 완료·실패 | 결과 메시지, 배출구 오차, 최종 위치, 시도 횟수 | "결과" |
| 공통 | 3×3 격자(인식된 큐브, 배출구), 이벤트 로그 | 오른쪽 "3×3 Grid", 하단 로그 |

![웹 실시간 화면](media/web_live_frame.jpg)

## 6. 실행 증빙

### 정상 요청 1건: N1 (배치 A, "파란 굿즈 뽑아줘.")

![N1 프레임](media/N1_frames.png)

- **영상:** [media/N1_normal_A_blue.mp4](media/N1_normal_A_blue.mp4) (18초, 오프라인 실행. 다운로드 후 재생)
- **Gemini 탐지 이미지 (N4, 배치 B):**

![Gemini 탐지](media/N4_gemini_detection.png)

- **로그** (`outputs/logs/gemini_N1.log`):
```
[PERCEPTION] gemini (3.7s) request=blue/ok  objects=blue@B1(0.269,0.000), red@A2(0.200,0.069), green@C2(0.200,-0.069)
[DECISION] ok: 파란 굿즈(B1)를 배출구(C3)로 옮깁니다.
[EXEC] ok  final=C3 err=0.6 mm  (0.75s)
[VERIFY] success=True observed=C3 dist=0.6 mm failed=-
[RESULT] COMPLETED: 완료: 파란 굿즈를 B1에서 배출구(C3)로 옮겼습니다 (중심 오차 0.6 mm).
```

### 예외 요청 1건: E4 (그리퍼 고착 → 집기 실패)

![E4 프레임](media/E4_frames.png)

- **영상:** [media/E4_grasp_failure.mp4](media/E4_grasp_failure.mp4) (35초: 3회 시도 후 Home 정지)
- **로그** (`outputs/logs/gemini_E4.log`):
```
[EXEC] FAILED at grasp: grasp failed: nothing held between both jaws      (×3)
[STATE] REPLANNING ... (×2)
[RESULT] FAILED: 재시도 2회 후에도 실패해 안전 위치로 복귀하고 중단했습니다.
```

### Function Calling 에이전트 실행 (Gemini, 배치 B 빨강)
- 도구 호출 순서: `perceive_scene → plan_dispense → execute_task → verify_task`
- 결과: 완료, 오차 0.7 mm
- 근거: [evidence/fc_agent_run_B_red.json](evidence/fc_agent_run_B_red.json)
- 같은 실행의 로그·이미지는 정리 과정에서 실수로 삭제됐고, 이 JSON만 남아 있습니다.

### 전체 결과 파일 (`outputs/`, 로컬 실행 시 생성)
- **테스트별 파일:**
  - `test_results/{gemini,opencv}_<ID>.json`: 입력, 인식, 실행 여부, 최종 위치, 판정, 진단
  - `logs/…_<ID>.log`: 실행 로그
  - `images/…_<ID>_perception*_{raw,detection}.png`: 원본·탐지 이미지
  - `images/…_coords.json`: 좌표 변환 내역
- **요약표:** `test_results/gemini_summary.md`, `opencv_summary.md`, `diag_summary.md`

## 7. 막힌 점과 다음 작업

### 막힌 점
- **Gemini 무료 한도 (하루 20회, 분당 5회):** 키 2개로 오늘 한도를 모두 썼습니다.
  - 그래서 **함수 호출 방식 인식은 실제 Gemini로 1건만 확인했습니다.**
    - 11/12 16:12 실행에서 N2(빨간 굿즈)가 `report_scene` 호출로 큐브 3개와 요청을 정확히 인식했고, 배출구까지 옮겼습니다(오차 0.3 mm). 증빙: `docs/evidence/fc_perception_N2/`
    - 같은 실행의 나머지 9건은 한도 초과(429)로 인식 단계에서 멈췄고, 로봇은 움직이지 않았습니다. 이 결과는 02:42의 정상 증빙을 덮어써서 원래 결과로 되돌렸습니다.
  - 한도가 초기화된 뒤(한국 시간 오후 5시) 실행할 명령:
    ```powershell
    python -m src.scenarios --backend gemini --perception function_call
    ```
  - 원인 추정: 테스트 1회 전체 실행에 약 12회 호출이 필요합니다. 시연과 반복 실험에는 유료 등급이나 여유 있는 키가 필요합니다.
- **렌더링 성능:** 노트북 배터리 전원 + 내장 GPU에서 렌더링 시간이 19~800 ms로 흔들렸습니다. 렌더링이 느려도 로봇 속도는 유지되도록 고쳤습니다(웹 영상 11~15 FPS).
- **수동 확인 미완료:** 웹 화면을 실제 브라우저에서 눈으로 확인하는 것은 제가 하지 못했습니다(HTTP·영상·이벤트 자동 점검으로 대체).

### 3주차에 먼저 확인할 것 (1개)
**실물 카메라에서 이미지 좌표 → 작업대 좌표 변환 오차가 10 mm 이내인지 확인하기.** 이번 진단 실험(D2)에서 좌표 오차가 45 mm면 파지가 실패했습니다. 시뮬레이션의 인식 오차는 1~3 mm였지만, 실물에서는 카메라 보정과 조명에 따라 크게 달라질 수 있습니다. 실물 카메라로 큐브를 격자 9칸에 놓고 계산 좌표와 실제 위치를 비교하는 것을 먼저 하겠습니다.

### 그다음 작업
1. 한도 초기화 후 함수 호출 인식으로 필수 10건 재실행, 그 결과를 이 보고서에 반영
2. ~~재질문(E2)에 대한 사용자 답변을 받아 이어서 실행~~ → **완료:** 후보 클릭 또는 "A1의 파란 굿즈 뽑아줘"처럼 위치를 함께 말하면 그 큐브만 옮김 (배치 E2에서 MuJoCo로 확인, `tests/test_week2_location.py`)
3. LeRobot 기반 실물 SO-101 연결 (안전 점검과 승인 후)

## 부록: 개발 중 오류와 해결

| 문제 | 원인 | 해결 |
|---|---|---|
| 배치 B 파랑(A3→C3) 계획 실패 | 로봇 바로 앞에서는 높은 위치에서 그리퍼를 수직으로 유지할 수 없음 | 이송 높이를 0.065 → 0.055 m로 낮춰 재계획 |
| Gemini 429 (분당 한도) | 무료 등급 분당 5회 | 서버가 알려준 시간(≤90초)만큼 대기 후 재시도 |
| Gemini 429 (일일 한도) | 하루 20회 소진 | 대기하지 않고 즉시 실패 → 재촬영 1회 재시도 후 안전 정지 |
| 계획 실패 메시지가 원인을 가림 | 마지막 후보의 IK 오류만 표시 | 원인별 집계, 충돌 원인 우선 표시 |
| 색 라벨이 잘못된 경우를 측정할 수 없음 | 결과 측정용 큐브를 색으로 찾음 | 위치로 찾고, 검증에서 색 일치를 따로 확인 |
| 탐지 박스 범위 초과를 몰래 보정 | 0~1000을 넘는 값을 잘라냄 | 잘라내지 않고 거부·기록 |
| 웹 영상이 느릴 때 로봇까지 느려짐 | 렌더링이 물리 스텝마다 실행됨 | 물리가 실제 시간보다 늦으면 프레임 생략 (회귀 테스트 추가) |
| 원인 진단 실험 D2가 다른 이유로 거부됨 | 모든 탐지 좌표를 옮겨 초록 큐브가 배출구 칸에 들어간 것처럼 됨 | 요청 대상 좌표만 옮기도록 실험 수정 |
