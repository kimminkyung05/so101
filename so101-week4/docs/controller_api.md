# 공통 Agent–Robot Controller API (v1.1)

대상 독자: Agent 또는 Controller를 구현·교체하는 팀원.
코드 기준: [src/robot/task_interface.py](../src/robot/task_interface.py), [src/robot/frames.py](../src/robot/frames.py), [src/robot/real_so101.py](../src/robot/real_so101.py)

v1.1은 2주차 v1.0과 3주차 확장(물체 형태·높이 필드)을 모두 포함하며 하위 호환됩니다. 새 필드는 모두 기본값이 있어 2·3주차 호출 코드가 그대로 동작합니다(`test_week2_request_construction_still_works`, 3주차 테스트 21건).

## 1. 구성

```
PickAgent ──TaskRequest──▶ ControllerInterface ──▶ MujocoTaskController   (MuJoCo 물리)
          ◀─TaskResponse──                     ──▶ MockController         (물리 없음, 스크립트 결과)
                                               ──▶ RealSO101Controller    (실물 SO-101, 기본 dry-run)
                                                       └ SO101HardwareRobot → JointMap → SO101Bus
                                                                                         ├ LeRobotSO101Bus (실물)
                                                                                         ├ FakeSO101Bus    (테스트)
                                                                                         └ SimSO101Bus     (MuJoCo 물리)
```

컨트롤러는 `src/agent/factory.py`에서 고릅니다. Agent 코드는 바뀌지 않습니다.

| 선택 | 생성 | 용도 |
|---|---|---|
| `mujoco` | `build_sim_agent(env, controller="mujoco")` | 2주차 시뮬레이션 (기본값) |
| `real-sim` | `build_sim_agent(env, controller="real-sim")` | 실물 컨트롤러 스택 전체를 MuJoCo 물리에 연결해 검증 |
| `real-dry-run` | `build_sim_agent(env, controller="real-dry-run")` | 계획과 안전 검사만 수행, 동작 없음 |
| 실물 | `build_real_agent(build_real_controller(bus=LeRobotSO101Bus(...), mode="hardware", hardware_enabled=True), RealCamera(...), perceiver, grid)` | `real_main.py run` |
| mock | `build_mock_agent(perceiver, world, grid)` | Agent 흐름 테스트 |

## 2. 좌표계와 단위

| 항목 | 정의 |
|---|---|
| 위치 | **m** |
| 회전 | **rad** (`to_dict()`의 `source_yaw_deg`만 사람이 읽기 위한 도 단위) |
| `robot_base` 좌표계 | SO-101 베이스 중심, 테이블 윗면 z = 0, +x = 로봇 정면, +y = 로봇 왼쪽, +z = 위. **TaskRequest·TaskResponse의 모든 위치는 이 좌표계** |
| 시뮬레이션 `world` | scene.xml에서 베이스가 원점·동일 축 → `T_world_base = I` (`test_robot_base_matches_mujoco_base_body`로 확인) |
| `camera` 좌표계 | OpenCV 규약: +x 오른쪽, +y 아래, +z 광축 방향. 외부 파라미터는 `T_base_camera`(카메라 → robot_base)로 저장. MuJoCo 카메라(−z를 봄, +y 위)와의 변환은 `frames.mujoco_cam_to_opencv` |
| 격자 | 중심 (0.20, 0) m, 칸 7 cm. A = +y(왼쪽), 1행 = +x(먼 쪽). 칸 이름은 편의용이며 좌표가 기준 |
| 팔 관절 (API) | rad, `models/robotstudio_so101/so101.xml` 관절 규약 |
| 그리퍼 (API) | `gripper` 관절 각도 rad: −0.17 = 완전히 닫힘, 0.7 = `GRIPPER_OPEN`, 1.75 = 최대 개방 |
| 팔 관절 (LeRobot 버스) | 도(°), `use_degrees=True`, 0° = 캘리브레이션 범위의 중앙 |
| 그리퍼 (LeRobot 버스) | 0..100 (`RANGE_0_100`) |

API(rad)와 버스(도, 0..100) 사이의 변환은 `JointMap` 한 곳에서만 합니다.
`deg = sign·degrees(q) + offset_deg`, `pct = (g − g_lo)/(g_hi − g_lo)·100`.
기본 맵(`config/so101_joint_map.json`)은 항등식이고 `verified: false`입니다. 실물에서 측정하기 전에는 하드웨어 실행이 거부됩니다.

## 3. TaskRequest

| 필드 | 타입 | 필수 | 의미 |
|---|---|---|---|
| `task_type` | str | ✓ | `"pick_and_place"`만 지원 |
| `object_id` | str | ✓ | 인식 단계에서 부여한 id (`blue_1`) |
| `object_color` | str | ✓ | 요청 색상 |
| `source_xy` | (float, float) | ✓ | 물체 중심, robot_base, m. **카메라 인식 결과** |
| `source_cell` | str \| None | ✓ | 참고용 칸 이름 |
| `target_cell` | str | ✓ | 목적지 칸 (배출구 `C3`) |
| `source_yaw` | float | | 물체 yaw, rad (기본 0) |
| `expected_sim_body` | str \| None | | **시뮬레이션 전용.** 결과 측정에만 쓰는 MuJoCo body 이름 |
| `shape` | str \| None | | 3주차. cube / sphere / cylinder / capsule / toy |
| `source_z` | float \| None | | 3주차. 물체 중심 높이, m (깊이 카메라). None = 테이블 위 3 cm 큐브 |
| `object_half_height` | float \| None | | 3주차. 물체 높이의 절반, m |
| `grasp_height` | float \| None | | 3주차. 물체 바닥에서 파지점까지, m |
| `symmetry` | str \| None | | 3주차. box / round / elongated → 허용되는 집게 방향 |
| `frame` | str | | v1.1. `"robot_base"`만 허용 (다른 좌표계는 호출자가 먼저 변환) |
| `speed_scale` | float | | v1.1. (0, 1]. 실물 컨트롤러가 속도 한계에 곱함 (CLI 기본 0.3) |
| `request_id` | str \| None | | v1.1. 로그 추적용 |
| `obstacles` | list[dict] \| None | | v1.1. **인식 기반 장면 모델.** 대상이 아닌 탐지 물체와 쌓인 물체 아래의 지지 기둥. 항목: `name`(`obs_<탐지 ID>`), `kind`(box/cylinder), `pos`(m, robot_base), `yaw`(rad), `half`(반 크기, m, 2 mm 여유 포함). 실물 컨트롤러가 충돌 검사에 사용, MuJoCo 컨트롤러는 시뮬레이터 상태를 쓰므로 무시. 만드는 곳: `src/robot/scene_model.py` |

`validate()`는 형식이 맞지 않으면 예외를 던지고, 컨트롤러는 이를 `failed_stage="validation"` 응답으로 바꿉니다.

**시뮬레이터 전용 필드 처리:** `expected_sim_body`는 MuJoCo 컨트롤러가 결과 위치·접촉을 측정할 때만 씁니다. `RealSO101Controller`는 이 필드를 무시합니다. 실물 Agent(`build_real_agent`)는 이 자리에 색상 이름을 넣고, 검증은 카메라로만 합니다(`CameraDispenseVerifier`). 계획에는 어느 컨트롤러도 이 필드를 쓰지 않습니다.

## 4. TaskResponse (성공·실패 공통)

| 필드 | 의미 |
|---|---|
| `success` | 컨트롤러 자체 검사 통과 여부. **최종 성공은 Agent의 Verifier가 판정** |
| `object_id`, `target_cell` | 요청 그대로 |
| `failed_stage` | 실패 단계 (아래 표). 성공이면 `None` |
| `failure_reason` | 사람이 읽는 원인 |
| `final_position`, `final_cell`, `position_error_mm` | 측정 가능한 경우만. 실물은 `None` (카메라 검증이 대신 측정) |
| `execution_time_s` | 실행 시간 |
| `grasped_object` | 파지가 확인된 물체 |
| `events` | 단계별 이벤트 (계획 요약, 그리퍼 검사, 자세 검사, 중단, 결함) |
| `controller` | v1.1. `"mujoco"` / `"mock"` / `"real_so101"` |
| `dry_run` | v1.1. `true`면 아무것도 움직이지 않았고 `success`는 항상 `false` |

`failed_stage` 값과 Agent의 처리:

| 단계 | 의미 | Agent |
|---|---|---|
| `validation`, `planning` | 요청 형식 오류 / IK·충돌 계획 실패 (로봇은 움직이지 않음) | 같은 장면이면 같은 결과이므로 **재시도 안 함**(3주차). 다단계 모드면 가로막는 물체 1개를 먼저 옮긴 뒤 다시 계획 |
| `pre_grasp`, `approach`, `grasp`, `lift`, `transport`, `place`, `release`, `retreat`, `home` | 실행 중 검사 실패 (컨트롤러가 이미 safe_home 시도) | 재인식 후 재시도 (최대 2회) |
| `verification` | Agent 검증 실패 | 재시도 |
| `dry_run` | 계획·안전 검사 통과, 동작 없음 | 결과 `dry_run`으로 종료, 재시도 안 함 |
| `aborted` | 작업자 정지 | **재시도 안 함**, 자세 유지 |
| `hardware` | 사전 점검 실패, 버스 오류, 추종 오차 | **재시도 안 함** |
| `safety` | 관절 한계·테이블 높이 위반 예측 | **재시도 안 함** |

## 5. 메서드 계약 (`ControllerInterface`)

| 메서드 | 계약 |
|---|---|
| `execute(request) -> TaskResponse` | 작업 수준 문제로는 예외를 던지지 않습니다. 모든 결과를 TaskResponse로 돌려줍니다. 동작 중 실패하면 반환 전에 safe_home을 시도합니다. 단, `aborted`·`hardware`·`safety`일 때는 자세를 유지하고 사람의 확인을 기다립니다. |
| `check_reachable(cell) -> (bool, str)` | 칸 중심에서 수직 파지가 가능한지 판단합니다. 순수 계산이며 동작하지 않습니다(테스트: 버스로 명령이 0개 전송됨). |
| `safe_home() -> None` | 그리퍼를 열고, 수직으로 상승한 뒤, 관절 공간에서 HOME으로 이동합니다. 여러 번 호출해도 같은 결과입니다. dry-run에서는 동작하지 않습니다. 실물에서 복귀 경로에 충돌이 예측되면 `SafetyViolation`을 던지고 움직이지 않습니다. |
| `robot_state() -> dict` | 최소 키: `controller`, `connected`, `at_home`, `arm_joints_rad`, `gripper_rad`. 실물은 `mode`, `calibrated`, `joint_map_verified`, `stop_requested`, `end_effector_xyz_m`를 추가합니다. 값을 알 수 없으면 `None`입니다. |

**"실행함"(`PickResult.executed`) 판정:** 로봇이 실제로 움직였을 때만 참입니다. `validation`·`planning`·`dry_run`은 움직이지 않은 것으로 봅니다. 실물 컨트롤러는 첫 동작 명령 직전에 `motion_started` 이벤트를 남깁니다. 그래서 사전 점검 실패(`hardware`)나 정적 안전 검사 거부(`safety`)처럼 움직이기 전에 끝난 경우도 "실행 안 함"으로 집계됩니다.

**시뮬레이터 상태와 충돌 검사:** MuJoCo 컨트롤러는 다른 물체와의 충돌을 시뮬레이터 상태로 예측합니다. 실물 컨트롤러는 그 상태가 없으므로 테이블·자기 충돌만 예측합니다. 이 차이의 측정 결과는 [week4_report.md](week4_report.md) §6에 있습니다.

`RealSO101Controller` 추가 메서드: `preflight()`(읽기 전용 사전 점검), `request_stop()`(스레드 안전), `clear_stop()`, `home_path_check()`, `validate_plan()`.

## 6. 계약 테스트

[tests/test_week4_contract.py](../tests/test_week4_contract.py)는 Mock, MuJoCo, Real dry-run, Real(가짜 버스), Real(MuJoCo 버스) 5종에 같은 테스트를 적용합니다. 항목은 프로토콜 구현, robot_state 스키마, check_reachable의 무동작, 잘못된 요청 5종에 대한 validation 응답, 실행 응답 스키마, safe_home 반복 호출입니다.
