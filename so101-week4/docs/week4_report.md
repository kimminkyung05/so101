# 4주차 결과 보고서 — Agent–Robot Controller API 확정과 실물 SO-101 연동 기반

대상 독자: 팀원과 지도 담당자.
작성일: 2026-11-19 (3주차 재기준 반영). 실행 환경: Windows 11, Python 3.13.5, MuJoCo 4.0.0, google-genai 3.0.0 (`so101-week2/.venv`의 인터프리터 사용; `requirements.txt` 동일).

## 요약

| 상태 | 항목 |
|---|---|
| **완료** | 3주차 기능 위에 병합(3주차 테스트 21건, 집기 실험 7/9 재현) · 공통 Controller API v1.1 문서화·계약 테스트(5종 컨트롤러) · 좌표계·단위 정의 · `RealSO101Controller` 설계·구현(dry-run 기본, 안전 장치) · 실물 카메라 입력 인터페이스 · 카메라 단독 검증기 · MuJoCo/실물 컨트롤러 선택(CLI·웹) · 기존 회귀(1–3주차 220건 + 시나리오 10건) 유지 |
| **검증 중** | 실물 컨트롤러 스택 → MuJoCo 물리(격자 8/8 칸 통과, 3주차 밀집 장면 **7/9 — 실패 분석·수정 후, 이전 2/9**, 실물 아님) · 실제 Gemini 함수 호출(2건 통과, 표본 적음) · MVP 범위(제안만, 팀 합의 전) · 안전 한계값(시뮬레이션 기준, 실측 필요) |
| **BLOCKED** | 실물 SO-101 관절 제어 테스트 · 실물 preflight · 관절 맵(sim↔real) 측정 · 실물 카메라 캘리브레이션 · 그리퍼 임계값 실측 — 원인: 장비 미연결, LeRobot 미설치 |
| **미착수** | 20개 굿즈 자동 파지 · 6D Grasp Planning · 2단계 이상 다단계 계획 · 학습 기반 파지 최적화 |

## 1. 시작 상태와 범위

- **처음 작업 시점:** `so101-week3/`이 없었습니다(git 기록에도 Week 1, Week 2 커밋뿐). 그래서 `so101-week2/`의 작업 트리를 복사해 4주차 기능을 만들었습니다. 복사 직후 기준선은 `pytest` 199 passed였습니다.
- **3주차 재기준(같은 날):** 이후 `so101-week3/`이 생긴 것을 확인했습니다. **17:01 시점 스냅샷**을 기준으로 다시 맞췄습니다(3주차 보고서는 그때 Gemini 실측 3건을 "실행 대기"로 표시하고 있었으므로, 그 이후의 3주차 변경은 포함되지 않습니다).
  - **병합 방법:** 기준 2주차, 한쪽 4주차, 다른 쪽 3주차로 3-way 병합했습니다(`git merge-file`). 실제 충돌은 5곳이었습니다.
  - `task_interface.py`: 3주차 필드(형태·높이·파지 높이·대칭)와 4주차 필드(frame·speed_scale·request_id)를 모두 유지했습니다.
  - `pick_agent.py`: 3주차의 "실제로 움직였을 때만 실행함", 계획 실패 무재시도, 다단계 이동을 4주차의 dry-run, 재시도 불가 단계와 합쳤습니다.
  - `factory.py`: `use_depth`와 `controller` 인자를 모두 받습니다.
  - **실물 컨트롤러:** 3주차 요청 필드를 MuJoCo 컨트롤러와 같은 규칙으로 플래너에 넘기도록 고쳤습니다. 첫 동작 직전에 `motion_started` 이벤트를 남겨, 움직이기 전 거부는 "실행 안 함"으로 집계되게 했습니다.
- **복사한 항목(3주차 기준):** `src/`, `tests/`, `models/`(SO-101 + 3주차 굿즈 메시), `requirements.txt`, `.env.example`. 4주차 파일은 그 위에 얹었습니다.
- **제외한 항목:** `.venv/`, `.env`, `outputs/`, `docs/`, `__pycache__`.
- **수정하지 않은 폴더:** `so101-week1/`, `so101-week2/`, `so101-week3/`는 읽기만 했습니다. 실제 Gemini 시험에서는 Week 2의 `.env`에서 키를 읽어 해당 명령의 환경 변수로만 넘겼고, 파일은 복사하지 않았습니다.

## 2. Gemini Agent + Mock Controller 통합

`factory.py`와 `task_interface.py`를 분석해 흐름을 확인했습니다. 자연어 → `perceive_scene`(이미지 + 요청 해석, 탐지) → `plan_dispense`(`dispense.decide`가 TaskRequest 생성 또는 거부) → `execute_task`(Controller → TaskResponse) → `verify_task`(Verifier) → 상태 전이 → 실패 시 `request_replan`(최대 2회) 또는 안전 중단.

보완한 내용:
- 실행 결과 `dry_run` 추가: 아무것도 움직이지 않았으므로 성공으로 보고하지 않고 재시도하지 않습니다.
- 재시도하지 않는 실패 단계 `aborted`, `hardware`, `safety` 추가: 작업자 정지나 하드웨어 오류 뒤에 Agent가 자동으로 다시 움직이지 않습니다(결정론 루프와 함수 호출 모두).
- 사용자 메시지에 dry-run과 새 단계 이름을 추가했습니다.

자동 테스트([tests/test_week4_agent_flow.py](../tests/test_week4_agent_flow.py), 14건). Gemini 응답 대신 스크립트 클라이언트를 쓰고, 도구는 실제 코드가 실행됩니다.

| 경우 | 결과 |
|---|---|
| 정상 성공 (도구 순서, 인식 좌표가 TaskRequest로 전달, robot_base 좌표계) | PASS |
| 파지 실패 → `request_replan` → 재인식 → 성공 | PASS |
| 재시도 한도(모델이 계속 재시도해도 Python이 3회에서 중단) | PASS |
| 실행 불가: 없는 색, 작업 범위 밖 / 지원하지 않는 요청 | PASS (Controller 호출 0회) |
| 모호한 요청 → AWAITING_USER | PASS (Controller 호출 0회) |
| 모델이 검증 없이 성공을 주장 | PASS (실패 처리) |
| 정의되지 않은 도구 호출 | PASS (거부) |
| 실물 컨트롤러 dry-run에서 함수 호출 → `dry_run`, 재계획 거부 | PASS |
| 작업자 정지 후 재시도하지 않음 | PASS |
| Agent → 실물 컨트롤러 스택 → MuJoCo, 시뮬레이션 검증 | PASS |
| 실물 Agent 구성(`build_real_agent`) + 카메라 단독 검증 | PASS |

## 3. 공통 Robot Controller API (v1.1)

전체 명세: [docs/controller_api.md](controller_api.md). 핵심 결정:

- 모든 위치는 `robot_base`(m), 회전은 rad입니다. MuJoCo `world` = `robot_base`(항등 변환, 테스트로 확인).
- 카메라 외부 파라미터는 OpenCV 규약의 `T_base_camera`로 저장합니다. MuJoCo 카메라 규약과의 변환을 함수로 두었습니다.
- API 관절 단위는 rad(MJCF 규약)입니다. LeRobot 단위(팔은 도, 그리퍼는 0..100)로의 변환은 `JointMap` 한 곳에서만 합니다.
- `expected_sim_body`는 시뮬레이션 전용 측정 필드로 문서화했습니다. 실물 컨트롤러는 이 필드를 무시하고, 계획에는 어떤 컨트롤러도 쓰지 않습니다.
- 하위 호환 확장: TaskRequest에 `frame`, `speed_scale`, `request_id`를, TaskResponse에 `controller`, `dry_run`을 추가했습니다. 모두 기본값이 있습니다. `robot_state()`의 최소 키를 정했습니다(Mock과 MuJoCo의 응답 형식도 맞춤).
- 계약 테스트 51건([tests/test_week4_contract.py](../tests/test_week4_contract.py)): Mock, MuJoCo, Real dry-run, Real(가짜 버스), Real(MuJoCo 버스)에 같은 테스트를 적용해 모두 PASS했습니다.

## 4. 실물 SO-101 Controller

설계와 절차: [docs/hardware_integration.md](hardware_integration.md). LeRobot 0.7.0의 `SO101Follower` API를 공식 소스에서 확인했습니다(`so_follower` 모듈로 통합, `connect(calibrate=False)`, 키 `"<motor>.pos"`, `max_relative_target`은 float).

구조: `RealSO101Controller` → `SO101HardwareRobot` → `JointMap` → `SO101Bus`(`LeRobotSO101Bus` / `FakeSO101Bus` / `SimSO101Bus`).
- 같은 TaskRequest를 받아 MuJoCo와 같은 IK와 플래너로 계획합니다. 계획은 관절 한계보다 0.035 rad 안쪽에서 합니다.
- 실물 카메라: `RealCamera` + `CameraCalibration`(왜곡 보정, 주점 반영). 기존 인식 파이프라인을 그대로 씁니다.
- 실물에서는 시뮬레이터가 없으므로, 파지 확인은 그리퍼 피드백으로, 결과 검증은 카메라로 합니다.

## 5. 안전 검증 (하드웨어 없이 실행한 테스트)

[tests/test_week4_real_controller.py](../tests/test_week4_real_controller.py), 18건 PASS.

| 요구 | 테스트 결과 |
|---|---|
| 명시적 하드웨어 실행 옵션 | `hardware_enabled` 없이 생성하면 거부. CLI에서 두 플래그가 없으면 거부(exit 4) |
| 연결·캘리브레이션·관절 맵 검사 | 각각 실패하면 실행 거부, 버스 명령 0개 |
| 관절 한계 | 한계 밖 목표·현재 자세는 거부, 전송 안 함 |
| 충돌 위험 | 테이블 아래 5 mm 미만 명령은 거부, 전송 안 함 |
| 저속·소규모 | 명령당 ≤ 0.05 rad, 최고 속도 ≤ 0.5 rad/s × speed_scale (시뮬레이션 시계로 측정) |
| 실행 중단 | 정지 후 명령은 유지 명령 1개뿐, 이후 작업 거부, `clear_stop` 뒤 복귀 가능. MuJoCo 물리에서도 정지 후 1초간 관절 변화 < 0.02 rad |
| 오류 복구 | 버스 끊김 → `hardware`, 관절 고착 → 추종 오차 `hardware`, 빈 파지 → `grasp` 후 HOME 복귀 |
| dry-run | 버스 명령 0개, 결과 `dry_run` |

시험 중 발견해 고친 문제(모두 테스트가 잡음):
1. **관절 한계에 붙은 계획:** MuJoCo 플래너는 B1→C3 운반 중 `wrist_flex`를 하드 한계(1.658 rad)까지 씁니다. 시뮬레이션에서는 문제가 없지만 실물에서는 안전 여유를 위반합니다. 안전 검사를 완화하지 않고, 실물용 플래너가 한계 안쪽에서 계획하도록 고쳤습니다. 결과는 8/8 칸 모두 여유 안에서 계획됩니다.
2. **속도 한계 초과:** smoothstep 보간의 최고 속도는 평균의 1.5배입니다. 처음에는 평균 기준으로 시간을 잡아 한계 0.25 rad/s에서 최고 0.375 rad/s가 나왔습니다. 이제 최고 속도 기준으로 시간을 잡습니다.
3. **자세 검사 여유 부족:** B2 접근에서 접촉 없이 중력 처짐만으로 `shoulder_lift`가 −0.054 rad 처집니다. 그 결과 10–11 mm 오차가 납니다. Week 2 MuJoCo 컨트롤러도 이 지점에서 9.9 mm로 한계(10 mm)에 붙어 있습니다(Week 2 코드는 회귀 유지를 위해 그대로 둠). 실물 컨트롤러는 허용 오차를 `SafetyLimits.pose_tolerance`(15 mm, 실측 필요)로 분리했고, 검사 전에 0.3 s 안정화 시간을 둡니다.

## 6. 시뮬레이션 안정화

| 항목 | 결과 | 증빙 |
|---|---|---|
| 3개 큐브 Pick & Place 회귀 | 필수 시나리오 10/10 PASS(배출구 오차 0.3–1.2 mm). 3색 개별 테스트 PASS | `outputs/test_results/opencv_summary.md`, `outputs/logs/week4_scenarios_opencv.log`, `test_three_cubes_layout_a` |
| Week 3 환경 | 3주차 테스트 21건 PASS(장면 6개 물리 안정성 포함). 3주차 집기 실험(깊이 + 다단계, MuJoCo 컨트롤러) **7/9** — 3주차 보고서와 같음. 실패 2건은 오프라인 탐지 한계(회색 인형, 쌓인 아래 큐브) | `outputs/week3/pick/opencv_depth_ms_summary.md`, `outputs/logs/week4_pick_bench_mujoco.log` |
| Week 3 환경 + 실물 컨트롤러 스택 | 같은 9건을 실물 스택(MuJoCo 버스)으로 실행: 처음 **2/9** → 실패 분석·수정 후 **7/9**(MuJoCo 컨트롤러와 같음). 9건 모두 다른 물체 무변화, 배출구 오차 0.3–2.5 mm. 남은 2건은 오프라인 탐지 한계(회색 인형, 가려진 아래 큐브). 원인과 수정은 §6a | `outputs/week3/pick/scenemodel_realsim_summary.md`, `outputs/logs/week4_pick_bench_realsim_scenemodel.log`, 수정 전: `opencv_depth_ms_realsim_summary.md` |
| 객체 위치 변환·좌표 오차 | 배치 4종 × 2개 경로(SimCamera, 실물 카메라 경로) 24/24 탐지, 최대 3.17 mm, 평균 1.31 mm, 칸 판정 전부 일치. MuJoCo↔OpenCV 카메라 모델 재투영 일치(< 1e-6 px) | `outputs/test_results/week4_coordinate_errors.json`, `test_week4_frames.py` 22건 |
| 실물 컨트롤러 스택 → MuJoCo 물리 | C3를 뺀 8칸 모두 8/8 배출구 도착(오차 0.7–1.1 mm, 수정 전 0.4–8.8 mm) | `outputs/test_results/week4_real_stack_on_mujoco.json`, `outputs/logs/week4_validation.log` |
| 파지 실패 감지와 복귀 | 그리퍼 고장 주입 → 3회 시도 모두 `grasp` 실패, HOME 복귀, 큐브 제자리. 실물 스택: 빈 칸 파지 → `grasp` 실패, HOME 복귀 | `test_grasp_fault_detected_and_recovered`, `test_real_stack_detects_empty_grasp_in_physics`, 시나리오 E4 |
| 초기화 후 다음 요청 | 같은 환경에서 성공 → 배출구 점유로 거부 → 초기화 → 성공 → 배치 B → 성공 | `test_reset_then_next_requests` |
| API 정상·오류 응답 구조 | 성공·실패·거부·모호 응답의 키 확인. 잘못된 요청 5종 × 컨트롤러 5종 | `test_api_error_response_shapes`, 계약 테스트 |

## 6a. 실패 분석과 수정 — 밀집 장면의 실물 스택 2/9 → 7/9

같은 9건, 같은 오프라인 인식(OpenCV + 깊이 + 다단계). 원인 3개를 차례로 찾아 고쳤습니다.

| 단계 | 결과 | 다른 물체 |
|---|---|---|
| 수정 전 | 2/9 | 4건에서 이웃 물체를 밀거나 걸림 |
| ① 장면 모델 추가 | 3/9 | **9건 모두 무변화** |
| ② 명령 주기 30 → 100 Hz | 6/9 | 무변화 |
| ③ 미끄럼 방지 접촉(no-slip) | **7/9** | 무변화 |
| (비교) MuJoCo 컨트롤러, 같은 물리 | 7/9 | 무변화 |

**① 실물 플래너가 다른 물체를 몰랐음**
- **증상:** 집게가 옆 물체에 걸려 미끄러지거나 옆 물체를 밀었습니다. 추종 오차로 충돌을 감지해 정지하기도 했습니다.
- **원인:** `KinematicModel`이 시뮬레이션 물체를 모두 멀리 치워 두고 테이블·자기 충돌만 예측했습니다. MuJoCo 컨트롤러는 시뮬레이터 상태로 충돌을 예측하므로 이 차이가 그대로 성공률 차이가 됐습니다.
- **수정:** `src/robot/scene_model.py`(새 파일).
  - 인식된 물체 중 대상이 아닌 것을 정적 충돌 도형으로 만듭니다(상자 또는 원통, 2 mm 여유).
  - 쓰는 정보는 위치·높이·방향·형태 분류와 카탈로그 크기뿐입니다. 시뮬레이터 정답은 쓰지 않습니다(AGENTS.md 규칙 1).
  - 쌓인 물체 아래에는 지지 기둥(보이지 않는 아래 물체)을 넣습니다.
  - `TaskRequest.obstacles`(선택 필드, 기본 None)로 전달하고, `RealSO101Controller`가 계획 직전에 `KinematicModel.set_obstacles()`로 반영합니다.
  - 충돌 원인에 `obs_<탐지 ID>`가 나오면 다단계 이동이 그 물체를 방해물로 인식합니다.
- **효과:** 계획 단계에서 막힌 경우를 미리 거부하고, 방해물(빨간 큐브, 분홍 캡슐)을 MuJoCo 컨트롤러와 똑같이 지목합니다. 이웃 물체를 건드린 사례가 0건이 됐습니다.

**② 운반 중 물체를 떨어뜨림 ("object dropped during transport")**
- **증상:** 주황 공과 다단계 이동(빨간 큐브, 분홍 캡슐)에서 들어 올린 뒤 그리퍼 각도가 0.166 → 0.012 rad로 서서히 줄다가 물체가 빠졌습니다.
- **분석:** 같은 운반을 두 컨트롤러로 기록해 비교했습니다. 그리퍼 명령(-0.1 rad), 팔 자세, 도구 기울기는 같았습니다. 다른 점은 목표 갱신 방식이었습니다. MuJoCo 컨트롤러는 물리 스텝마다 목표를 부드럽게 바꾸고, 실물 스택은 30 Hz 계단식으로 보냅니다.
- **확인 실험:** 공 운반만 바꿔 가며 실행했습니다.
  - 30 Hz: 실패
  - 30 Hz + 웨이포인트 사이 대기 제거: 실패
  - 100 Hz: 성공
  - 즉 대기 시간이 아니라 명령 주기가 원인입니다. 강한 위치 서보(kp ≈ 1000)에 30 Hz 계단 목표가 들어가면 팔이 초당 30번 흔들리고, 둥근 물체가 한쪽만 움직이는 집게 사이에서 빠져나옵니다.
- **수정:** `SafetyLimits.control_hz` 30 → 100. 속도 한계(0.5 rad/s), 명령당 최대 변화(0.05 rad) 등 안전 한계는 그대로이고, 명령 하나의 변화량만 작아집니다. 6모터 동기 쓰기는 100 Hz에 충분하지만, 실물 루프 주기는 장비에서 다시 재야 합니다.
- **부수 효과:** 배출구 오차도 줄었습니다(보라 원통 13.1 → 1.3 mm, 격자 최대 8.8 → 1.1 mm).

**③ 캡슐을 긴 운반 중 놓침**
- **증상:** occluded 장면에서 위에 얹힌 분홍 캡슐을 옮기다 그리퍼 각도가 0.07 → 0 rad로 줄었습니다.
- **분석:** MuJoCo 컨트롤러에서도 같은 미끄럼(0.071 → 0.047 rad)이 있었습니다. 다만 운반이 빨라(약 3 s) 빠지기 전에 도착했습니다. 실물 스택은 속도 한계 때문에 운반이 길어 끝까지 미끄러졌습니다.
  - 손목 회전이 원인인지도 확인했습니다. 놓는 방향을 바꿔 손목 회전 방향을 반대로 해도 똑같이 미끄러져서, 그 변경은 되돌렸습니다.
  - MuJoCo의 no-slip 반복을 켜자 그리퍼 각도가 0.070으로 일정하게 유지되고 작업이 끝까지 성공했습니다.
  - 정리하면 원인은 컨트롤러가 아니라, 정지 마찰에서도 물체가 조금씩 미끄러지는 MuJoCo 부드러운 접촉의 특성입니다.
- **수정:** `config.NOSLIP_ITERATIONS = 10`을 `MujocoEnv`에 적용했습니다(`models/` 파일은 수정하지 않음). MuJoCo 컨트롤러 결과는 그대로 7/9이고 필수 시나리오도 10/10입니다.
- **한계:** 실물 집게의 미끄럼은 패드 재질과 힘에 달려 있으므로 실물에서 따로 재야 합니다.

**3주차 수정 반영:** 3주차에서 Gemini 실측 중 고친 두 가지를 4주차에도 넣었습니다.
- 인형 충돌 형상을 볼록 껍질로 변경
- 색 범위가 없는 물체는 배출 검증의 이미지 검사를 '건너뜀'으로 처리

3주차 Gemini 실측 다단계 3건은 3/3 PASS였습니다(3주차 보고서 §2.5).

**테스트:** `tests/test_week4_scene_model.py` 7건.
- 장애물 생성과 이름 규칙, 지지 기둥
- 장애물 충돌 예측
- 선택 필드 하위 호환, 명령 주기·no-slip 기본값
- 실물 스택 crowded5 주황 공(이웃 무변화)
- occluded 캡슐 먼저 이동 후 성공

## 7. 실제 Gemini 검증 (오프라인 테스트와 구분)

| 실행 | 명령 | 결과 | 증빙 |
|---|---|---|---|
| G1 | `main.py "파란 굿즈 뽑아줘." --layout A --mode fc --controller real-sim` | **PASS.** Gemini ER 2 인식(blue@B1) → Gemini가 perceive → plan → execute → verify 순서로 호출 → 실물 컨트롤러 스택이 MuJoCo에서 실행 → 검증 성공(C3, 중심 2.0 mm). 총 12.1 s | `outputs/test_results/week4_gemini_fc_realstack_A_blue.json`, `outputs/logs/week4_gemini_fc_realstack_A_blue.log`, `outputs/images/week4_gemini_A_blue_*` |
| G2 | `main.py "파란 굿즈 뽑아줘." --layout E2 --mode fc --controller real-sim` | **PASS.** 파란 큐브 2개(A1, C1) → `ambiguous` → AWAITING_USER, Controller 호출 0회. 분당 한도(429)에 걸렸으나 서버가 알려 준 47 s를 기다린 뒤 진행 | `outputs/test_results/week4_gemini_fc_realstack_E2_ambiguous.json`, `outputs/logs/week4_gemini_fc_realstack_E2_ambiguous.log` |

무료 키의 하루 한도 때문에 실제 Gemini 시험은 2건(호출 약 10회)만 했습니다. 나머지 Gemini 경로는 스크립트 클라이언트로 검증했고, 이는 실제 모델의 판단을 검증한 것이 아닙니다.

## 8. 최종 검증 목록

| # | 테스트 | 판정 | 근거 |
|---|---|---|---|
| 1 | Gemini Tool Calling 경로 | PASS (스크립트 14건 + 실제 Gemini 2건) | §2, §7 |
| 2 | Mock Controller 정상·오류 | PASS | `test_week4_agent_flow.py`, `test_week2_agent.py`, 계약 테스트 |
| 3 | MuJoCo Pick & Place 회귀 | PASS (시나리오 10/10, 1–3주차 회귀 220건, 3주차 집기 실험 7/9 재현) | `opencv_summary.md`, `week4_pytest.xml`, `outputs/week3/pick/` |
| 4 | 좌표 변환 | PASS (22건 + 24/24 측정) | `test_week4_frames.py`, `week4_coordinate_errors.json` |
| 5 | 공통 Controller 인터페이스 계약 | PASS (51건) | `test_week4_contract.py` |
| 6 | 실물 Controller Dry-run | PASS (테스트 + CLI `real_main.py dry-run`: 35 웨이포인트, 안전 문제 0, 명령 0) | `week4_real_dry_run_cli_A_blue.json` |
| 7 | 실물 관절 제어 | **BLOCKED** (장비 없음, 실행 안 함) | `week4_hardware_status.json`, `week4_real_preflight_cli.json` |

전체 테스트: `python -m pytest tests -q` → **351 passed, 0 failed, 0 skipped** (실패 분석·수정 후, 약 6분 24초). 증빙: `outputs/test_results/week4_pytest.xml`, `outputs/logs/week4_pytest.log`.

실제 Gemini 2건(§7)은 3주차 병합 전에 실행했습니다. 병합 후에는 Gemini를 다시 호출하지 않았습니다(같은 코드 경로를 스크립트 테스트로 확인).

## 8a. 웹 대시보드 (localhost)

- 실행: `python -m src.web --port 8766` → http://127.0.0.1:8766 (3주차 서버가 8765를 사용 중이라 다른 포트).
3주차 화면(장면 선택, 깊이·다단계 옵션)에 4주차 내용을 추가했습니다. 모든 값은 컨트롤러가 실제로 보고한 데이터(`robot_state()`, `preflight()`, `TaskResponse.events`)이며 화면이 만들어 내는 값은 없습니다.

| 화면 요소 | 내용 |
|---|---|
| 컨트롤러 선택 | MuJoCo / 실물 스택 → MuJoCo / 실물 Dry-run |
| **로봇 컨트롤러 · 안전** 카드 — 상태 | 컨트롤러·버스 종류, 연결, 캘리브레이션, 관절 맵 검증, 정지 플래그, HOME 여부, 관절·그리퍼·툴 위치 |
| 실행 전 점검 (preflight) | 8개 항목 ✔/✖와 미통과 이유 (실물 컨트롤러만. MuJoCo는 "해당 없음") |
| 계획 · 안전 한계 | 결과(성공/실패 단계/Dry-run), 실제 동작 여부, 웨이포인트·단계·예상 시간·파지 방향, 정적 안전 검사 결과, 보낸 명령 수·명령당 최대 변화·최대 추종 오차, 적용 한계값 |
| 실행 중 안전 검사 표 | 단계별 측정값·기준·통과 여부. 실물: 그리퍼 피드백, 도착 자세 오차, 정지·하드웨어 오류. MuJoCo: 자세 오차, 집은 물체 확인, 들어 올린 높이, 운반 중 유지 |
| 비상 정지 버튼 | 실물 컨트롤러 실행 중에만 활성. 누르면 다음 제어 주기에 멈추고 자세 유지. 정지 상태는 **잠금**되어 '정지 해제' 전까지 명령·배치 변경·초기화를 거부(HTTP 409 `stopped`) |
| 실물 하드웨어 | BLOCKED와 막힌 이유(LeRobot 미설치, 직렬 포트 확인 불가, 관절 맵 미검증, 카메라 캘리브레이션 없음, 연결 미확인). **웹은 실물 로봇을 움직이지 않습니다**(실물은 `real_main.py`). 읽기 전용 확인이며 포트를 열지 않음 |

새 API: `POST /api/stop`, `POST /api/stop/clear`, `GET /api/hardware`. 상태 스냅샷과 WebSocket에 `controller_info`, `stop_latched`, `controller`·`stop` 이벤트가 추가되었습니다. 정지 요청은 HTTP 스레드에서 플래그만 세우고, MuJoCo는 계속 시뮬레이션 스레드만 다룹니다.

검증:
- 실행 중인 서버: `tests.web_e2e_check` 12/12 PASS(약 13.5 fps).
- 웹에서 `real-sim` 실행 시 preflight 통과, 웨이포인트 36, 실행 중 검사 5건 모두 통과로 표시됩니다.
- 하드웨어 패널은 BLOCKED와 막힌 이유 5가지를 표시합니다.
- 자동 테스트 `tests/test_week4_web.py` 11건: 선택 항목, 잘못된 컨트롤러 400, real-sim 완료와 컨트롤러 보고, dry-run 무동작, MuJoCo 검사 5종, 하드웨어 패널, 정지 규칙(대기 중·MuJoCo에서는 거부), **웹 비상 정지**(실행 중 정지 → `aborted`, 잠금, 해제 후 재개), 검사 표 단위 테스트.
- 브라우저 화면은 자동 검사(HTML 요소, JS 문법, API 응답)로만 확인했습니다. 실제 브라우저에서 눈으로 본 확인은 하지 않았습니다.

## 9. 다음 단계

에이전트 층과 로봇 구현 층의 구분, 설계 원리, 에이전트 확장 방향(FC 기본화, 다단계 요청, 실패 전략 선택, 대화형 확인)은 [agent_architecture.md](agent_architecture.md)에 정리했습니다.

1. 장비 연결 → [hardware_integration.md §4](hardware_integration.md)의 12단계 진행(관절 맵 측정이 첫 관문).
2. ~~인식 결과로 실물 계획의 충돌 장면 만들기~~ → **완료(§6a, 2/9 → 7/9).** 남은 일: 실물 카메라·조명에서 장면 모델 정확도 확인, 탐지 안 된 물체 대비(3주차 장면에서 실물 스택 2/9 → MuJoCo 컨트롤러 수준 7/9가 목표). 탐지된 물체의 위치·형태·높이를 플래너 모델에 넣습니다.
3. 형태별 그리퍼 임계값과 실물 조명에서의 인식 정확도 측정.
4. MVP 범위 팀 합의([mvp_proposal.md](mvp_proposal.md)).
5. 3주차 Gemini 실측 3건: 3/3 PASS (§6a에 반영). 실물 명령 루프 주기(100 Hz)와 집게 미끄럼은 장비에서 측정.
