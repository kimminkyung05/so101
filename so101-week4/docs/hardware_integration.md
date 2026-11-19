# 실물 SO-101 연동 설계와 절차

대상 독자: 실물 SO-101을 처음 연결해 시험하는 팀원.
현재 상태: **하드웨어 테스트 BLOCKED.** 이 PC에는 SO-101 버스 어댑터가 연결되어 있지 않습니다(COM3·COM4는 블루투스 직렬 포트). LeRobot도 설치되어 있지 않습니다. 실물 모터 명령은 한 번도 보내지 않았습니다. 증빙: [outputs/test_results/week4_hardware_status.json](../outputs/test_results/week4_hardware_status.json)

## 1. LeRobot 조사 결과 (2026-11-19 기준, 공식 소스 확인)

| 항목 | 내용 |
|---|---|
| 버전 | PyPI `lerobot` 0.7.0 (2026-11-05), Python ≥ 3.12 |
| 설치 | `pip install "lerobot[feetech]"` (버스는 rustypot + pyserial 기반) |
| 클래스 | `from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig` (SO-100·SO-101 통합 `SOFollower`) |
| 설정 | `port`(필수), `id`, `calibration_dir`, `use_degrees=True`(기본), `max_relative_target=None`, `disable_torque_on_disconnect=True`, `cameras={}` |
| 모터 | STS3215, id 1–6: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| 관측·명령 키 | `"<motor>.pos"`. 팔은 도(0° = 캘리브레이션 범위 중앙), 그리퍼는 0..100 |
| 연결 | `connect(calibrate=True)`는 캘리브레이션 파일이 있으면 `input()`으로 멈춤 → 우리 어댑터는 `connect(calibrate=False)`를 쓰고 `is_calibrated`를 확인 |
| 안전 클리핑 | `max_relative_target`을 설정하면 현재 위치에서 목표까지의 변화를 관절별로 잘라냄. **float이어야 함** (정수 `5`는 TypeError) |
| 연결 해제 | 기본값으로 토크가 꺼짐 → 팔이 처질 수 있으므로 해제 전에 HOME에서 지지 |
| 캘리브레이션 파일 | `<HF_HOME>/lerobot/calibration/robots/so_follower/<id>.json` (모터별 `id, drive_mode, homing_offset, range_min, range_max`) |
| 카메라 | `from lerobot.cameras.opencv import OpenCVCameraConfig`, `read_latest()` → RGB HxWx3 |
| CLI | `lerobot-find-port`, `lerobot-setup-motors --robot.type=so101_follower --robot.port=<PORT>`, `lerobot-calibrate --robot.type=so101_follower --robot.port=<PORT> --robot.id=<ID>` |

출처: huggingface.co/docs/lerobot/so101, github.com/huggingface/lerobot `src/lerobot/robots/so_follower/`, `src/lerobot/motors/motors_bus.py`, pypi.org/project/lerobot. STS3215 분해능(4096 step)은 소스 예시에서 추론한 값입니다.

## 2. 구조

| 층 | 파일 | 책임 |
|---|---|---|
| `RealSO101Controller` | [src/robot/real_so101.py](../src/robot/real_so101.py) | TaskRequest 처리. MuJoCo와 같은 IK·플래너로 계획 → 궤적 전체 안전 검사 → dry-run 또는 실행. 실행 중 그리퍼 피드백 검사·자세 검사·정지·복구 |
| `SO101HardwareRobot` | 같은 파일 | `RobotInterface`(rad). 속도·스텝 제한 보간, 명령마다 한계 검사, 정지 플래그, 추종 오차 검사, `hold()` |
| `JointMap` | 같은 파일, [config/so101_joint_map.json](../config/so101_joint_map.json) | rad ↔ 도 / 0..100 변환 |
| `KinematicModel` | 같은 파일 | 실물용 운동학 모델(MuJoCo 모델을 물리 없이 사용). 계획 시 관절 한계 안쪽 0.035 rad 여유 |
| `SO101Bus` | 같은 파일 | `LeRobotSO101Bus`(실물), `FakeSO101Bus`(테스트·결함 주입), [SimSO101Bus](../src/robot/sim_bus.py)(MuJoCo 물리) |
| 실물 카메라 | [src/vision/real_camera.py](../src/vision/real_camera.py) | `RealCamera(source, CameraCalibration)`: 왜곡 보정 후 `SimCamera`와 같은 `capture()` / `pinhole()` 제공 |
| 카메라 검증 | [src/verification/camera_verifier.py](../src/verification/camera_verifier.py) | 시뮬레이터 없이 전후 영상만으로 배출구 도착·원위치 비움·다른 물체 불변을 확인 |
| CLI | [real_main.py](../real_main.py) | `ports`, `preflight`, `jog`, `home`, `dry-run`, `run` |
| 웹 표시 | [src/web/controller_report.py](../src/web/controller_report.py) | 컨트롤러 상태·preflight·계획·실행 중 검사·하드웨어 상태를 대시보드에 표시. 비상 정지(잠금) 버튼. **웹은 실물 버스를 열거나 움직이지 않음** |

실물 컨트롤러는 3주차 요청 필드(형태, 높이, 파지 높이, 대칭)를 MuJoCo 컨트롤러와 같은 규칙으로 플래너에 넘깁니다.

**주의 — 장면 모델이 없습니다.** 실물에서는 계획 단계가 다른 물체의 위치를 모릅니다(MuJoCo 모델의 큐브는 멀리 치워 둠). 그래서 테이블 충돌과 자기 충돌만 예측합니다. 3주차 집기 실험 9건을 실물 스택(MuJoCo 버스)으로 돌린 결과는 **2/9**입니다. MuJoCo 컨트롤러는 같은 조건에서 7/9입니다.
- 밀집 장면에서 집게가 옆 물체에 걸려 미끄러지거나, 옆 물체를 밀었습니다.
- 그중 2건은 추종 오차(8.6°, 11.2°)로 충돌을 감지해 정지했고, 재시도하지 않았습니다.

즉, **안전 장치는 동작했지만 밀집 환경에서 실물 파지는 아직 쓸 수 없습니다.** 인식 결과(위치·형태·높이)로 플래너의 충돌 장면을 만드는 일이 실물 밀집 환경의 선행 과제입니다. 증빙: `outputs/week3/pick/opencv_depth_ms_realsim_summary.md`.

## 3. 안전 장치

| 장치 | 구현 | 테스트 |
|---|---|---|
| 명시적 실행 옵션 | `mode="hardware"`는 `hardware_enabled=True`가 필요합니다. CLI는 `--execute-hardware`와 `--confirm-workspace-clear`를 **둘 다** 요구합니다. 기본 모드는 dry-run입니다. | `test_hardware_mode_requires_explicit_enable`, CLI 거부 (exit 4) |
| dry-run 무동작 | dry-run에서는 버스로 명령을 0개 보냅니다. | `test_dry_run_never_sends_commands` |
| 연결 상태 | `preflight.connected` | `test_preflight_blocks_motion[connected]` |
| 캘리브레이션 | LeRobot `is_calibrated`가 거짓이면 연결을 거부하고, preflight에서도 확인합니다. | `[calibrated]` |
| 관절 맵 검증 | `joint_map_verified`가 거짓이면 실행을 거부합니다. 배포된 맵은 거짓입니다. | `[joint_map_verified]`, `test_shipped_joint_map_is_not_marked_verified` |
| 관절 한계 | 모델 한계에서 0.03 rad 안쪽. 계획 웨이포인트, 보간된 모든 명령, 현재 자세에 적용합니다. 위반하면 **전송하지 않습니다**. | `test_joint_limit_violation_is_never_sent`, `test_preflight_rejects_pose_outside_limits` |
| 테이블 충돌 | 그리퍼 기준점이 테이블 위 5 mm 미만이 되는 명령은 거부합니다. | `test_tool_below_table_is_never_sent` |
| 저속·소규모 | 관절 최고 속도 0.5 rad/s × `speed_scale`(CLI 기본 0.3 → 0.15 rad/s). 명령당 변화 ≤ 0.05 rad. 버스에서 LeRobot `max_relative_target` 5°로 한 번 더 제한합니다. 첫 동작 시험(`jog`)은 관절 하나를 ±0.1 rad 이하로 움직인 뒤 되돌아옵니다. | `test_steps_and_speed_are_bounded` |
| 실행 중단 | `request_stop()`(Ctrl+C) → 다음 제어 주기에 멈추고 **현재 자세를 유지**합니다(토크를 끄면 팔이 떨어지므로 유지). 이후 작업은 `clear_stop()` 전까지 거부합니다. 자동 재시도나 자동 복귀는 하지 않습니다. | `test_emergency_stop_holds_and_blocks_further_tasks`, `test_real_stack_stop_in_physics`, `test_operator_stop_is_not_retried` |
| 오류 복구 | 버스 오류·추종 오차(> 0.12 rad)가 나면 자세를 유지하고 `failed_stage="hardware"`로 응답합니다. 파지 실패·물체 낙하가 나면 safe_home합니다. | `test_bus_disconnect_mid_task_is_a_hardware_failure`, `test_stalled_joint_is_detected_by_tracking_error`, `test_grasp_failure_detected_from_gripper_feedback_and_homes` |
| 안전 복귀 가능 여부 | `home_path_check()`: 현재 자세 → 수직 상승 → HOME 경로에 충돌이 예측되면 safe_home을 거부하고 수동 조치를 요청합니다. preflight 항목에 포함됩니다. | preflight 테스트 |

## 4. 실물 첫 연결 절차 (장비가 생겼을 때)

각 단계가 통과해야 다음 단계로 넘어갑니다. 결과 JSON은 `outputs/test_results/real_*.json`에 저장됩니다.

1. **환경:** Python ≥ 3.12 가상환경에서 `pip install -r requirements.txt "lerobot[feetech]"`.
2. **포트:** `lerobot-find-port`(USB를 뺐다 꽂아 확인). `python real_main.py ports`.
3. **모터 ID**(새 모터일 때만): `lerobot-setup-motors --robot.type=so101_follower --robot.port=COMx`.
4. **캘리브레이션:** `lerobot-calibrate --robot.type=so101_follower --robot.port=COMx --robot.id=so101_a`.
5. **사전 점검(동작 없음):** `python real_main.py preflight --port COMx --robot-id so101_a`. 이 단계에서 연결 시 토크가 켜지고 현재 자세를 유지합니다. `joint_map_verified`만 실패해야 정상입니다.
6. **관절 맵 측정:** 로봇을 MuJoCo HOME 자세 `(0, −0.2, −1.4, 0, 1.57)` rad 및 두 개 이상의 기준 자세에 손으로 맞춥니다(토크 해제 상태). 각 관절의 LeRobot 도 값을 읽어 `sign`·`offset_deg`를 구합니다. 그리퍼는 완전히 닫힘·열림 값을 읽어 `gripper_sim_range`를 맞춥니다. 오차가 2° 이내로 재현되면 `verified: true`로 바꾸고, 측정값과 날짜를 `notes`에 기록합니다.
7. **그리퍼 임계값:** 3 cm 큐브를 쥐었을 때와 빈 상태에서 닫았을 때의 `gripper_rad`를 측정합니다. `EMPTY_GRIPPER_RAD`(시뮬레이션 기준 0.05; 쥐었을 때 0.168, 비었을 때 −0.1)를 두 값 사이로 조정합니다.
8. **첫 동작:** 작업 공간을 비우고 비상 정지(전원 차단)를 손에 둔 상태에서 `python real_main.py jog --port COMx --robot-id so101_a --joint wrist_roll --delta 0.05 --execute-hardware --confirm-workspace-clear`를 실행합니다. 이어서 각 관절을 ±0.05 rad씩 시험합니다. 부호가 반대이면 6단계로 돌아갑니다.
9. **HOME:** `python real_main.py home ... --execute-hardware --confirm-workspace-clear`.
10. **카메라:** `cv2.calibrateCamera`로 K·dist를 구합니다. 격자 모서리에서 `solvePnP`로 `T_base_camera`를 구합니다. `CameraCalibration(...).save("config/camera_calibration.json")`로 저장하고, 격자 칸 중심 재투영 오차 ≤ 3 mm를 확인한 뒤 `verified: true`로 바꿉니다.
11. **dry-run:** `python real_main.py dry-run "파란 굿즈 뽑아줘" --camera 0 --camera-calib config/camera_calibration.json --offline`. 계획 요약을 확인합니다.
12. **실행(저속):** `python real_main.py run "파란 굿즈 뽑아줘" --port COMx --robot-id so101_a --camera 0 --camera-calib config/camera_calibration.json --offline --speed-scale 0.3 --execute-hardware --confirm-workspace-clear`.

## 5. 남은 위험

- STS3215의 위치 제어 특성(백래시, 처짐)은 실측하지 않았습니다. 추종 오차 0.12 rad와 자세 허용 오차 15 mm는 시뮬레이션 기준입니다. MuJoCo에서도 B2 접근 시 중력 처짐만으로 10–11 mm가 나옵니다.
- OpenCV HSV 색 범위는 시뮬레이션 색상에 맞춰져 있습니다. 실물 조명에서는 다시 조정하거나 Gemini 인식을 써야 합니다.
- 실물 계획은 다른 물체를 모릅니다(2절 참고, 밀집 장면 2/9).
- 빈 그리퍼 판정 임계값(0.05 rad)은 3 cm 큐브 기준입니다. 공·캡슐처럼 집었을 때 집게가 더 닫히는 물체는 형태별로 임계값을 따로 측정해야 합니다.
- LeRobot `connect()`가 모터 설정(PID 등)을 씁니다. 이 동작은 LeRobot 소스 기준이며 실측하지 않았습니다.
