# PickAgent — SO-101 자연어 굿즈 뽑기 (4주차)

"파란 굿즈 뽑아줘"라고 요청하면 Gemini Robotics ER 2가 카메라 이미지에서 해당 굿즈를 찾습니다. 로봇 컨트롤러가 그 굿즈를 배출구(**C3**)로 옮기고, 결과는 측정으로 검증합니다. 4주차에는 Agent–Controller API를 확정하고, 같은 요청으로 MuJoCo와 실물 SO-101 컨트롤러를 바꿔 끼울 수 있는 구조를 만들었습니다.

```
자연어 + 카메라(RGB-D) → Gemini (탐지 + 요청 해석) → Python 검증 → TaskRequest (robot_base, m, rad)
  → ControllerInterface ─┬ MujocoTaskController   (MuJoCo 물리, 2·3주차)
                         ├ RealSO101Controller     (실물 SO-101 / LeRobot, 기본 dry-run)
                         └ MockController          (테스트)
  → TaskResponse → Verifier (시뮬레이션 상태 또는 카메라만) → COMPLETED / REPLANNING / FAILED / AWAITING_USER
```

- **기반:** `so101-week3/`(2026-11-19 17:01 스냅샷)입니다. 3주차의 3D 굿즈, 밀집·가림·쌓임 장면, RGB-D 자세 추정, 형태별 파지, 다단계 계획, 웹 확장을 모두 포함합니다. 처음에는 3주차 폴더가 없어 2주차로 시작했다가, 3주차 위에 다시 병합했습니다([docs/week4_report.md](docs/week4_report.md) §1).
- **문서:**
  - 결과 보고서: [docs/week4_report.md](docs/week4_report.md)
  - API: [docs/controller_api.md](docs/controller_api.md)
  - 에이전트 구조와 확장 방향: [docs/agent_architecture.md](docs/agent_architecture.md)
  - 실물 연동: [docs/hardware_integration.md](docs/hardware_integration.md)
  - MVP 제안: [docs/mvp_proposal.md](docs/mvp_proposal.md)
  - 이전 주차: [../so101-week3/docs/](../so101-week3/docs/), [../so101-week2/docs/](../so101-week2/docs/)

## 설정 (Windows PowerShell, `so101-week4` 폴더)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env          # GEMINI_API_KEY 입력 (Git에 올라가지 않음)
# 실물 SO-101을 쓸 때만 (Python >= 3.12): pip install "lerobot[feetech]"
```

## 실행

```powershell
# 웹 대시보드 (3주차 서버가 8765를 쓰고 있으면 다른 포트) — http://127.0.0.1:8766
#   장면·깊이·다단계·컨트롤러 선택 + "로봇 컨트롤러 · 안전" 카드:
#   컨트롤러 상태, preflight, 계획·안전 한계, 실행 중 안전 검사, 비상 정지(잠금), 실물 하드웨어 상태(BLOCKED)
#   웹은 실물 로봇을 움직이지 않습니다 (실물은 real_main.py)
python -m src.web --port 8766

# 명령줄
python main.py "파란 굿즈 뽑아줘." --layout A                                       # Gemini, MuJoCo 컨트롤러
python main.py "파란 굿즈 뽑아줘." --layout A --offline --controller real-sim       # 실물 컨트롤러 스택 → MuJoCo 물리
python main.py "파란 굿즈 뽑아줘." --layout A --offline --controller real-dry-run   # 계획 + 안전 검사만
python main.py "파란 굿즈 뽑아줘." --layout A --mode fc --controller real-sim       # Gemini 함수 호출

# 3주차 실험 (컨트롤러 선택 추가)
python -m src.experiments.pick_bench --backend opencv --multistep                       # MuJoCo 컨트롤러
python -m src.experiments.pick_bench --backend opencv --multistep --controller real-sim # 실물 스택

# 실물 도구 (동작 명령은 --execute-hardware 와 --confirm-workspace-clear 가 모두 있어야 함)
python real_main.py dry-run "파란 굿즈 뽑아줘" --sim-layout A --offline
python real_main.py preflight --port COM5 --robot-id so101_a
python real_main.py jog --port COM5 --robot-id so101_a --joint wrist_roll --delta 0.05 --execute-hardware --confirm-workspace-clear

# 검증
python -m pytest tests -q                    # 전체 343건 (오프라인, 약 5.5분)
python -m src.scenarios --backend opencv     # 2주차 필수 시나리오 10건
python -m src.week4_validation               # 좌표 오차, 실물 스택 8칸, 하드웨어 상태
```

실물 컨트롤러 실행 중 Ctrl+C를 누르면 정지하고 자세를 유지합니다. 그다음 작업은 확인 후 `home` 명령으로 진행합니다.

## 4주차에서 추가·변경한 파일

| 경로 | 역할 |
|---|---|
| `src/robot/frames.py` | 좌표계(robot_base, world, camera)와 단위, 변환 |
| `src/robot/real_so101.py` | `RealSO101Controller`, `SO101HardwareRobot`, `JointMap`, `SafetyLimits`, `KinematicModel`, `LeRobotSO101Bus`, `FakeSO101Bus` |
| `src/robot/sim_bus.py` | `SimSO101Bus`: 실물 컨트롤러 스택을 MuJoCo 물리에 연결 |
| `src/vision/real_camera.py` | `RealCamera`, `CameraCalibration` (OpenCV K·dist + `T_base_camera`) |
| `src/verification/camera_verifier.py` | 카메라만으로 하는 배출구 검증 |
| `src/week4_validation.py`, `real_main.py` | 증빙 생성 / 실물 CLI |
| `config/so101_joint_map.json` | rad ↔ LeRobot 도/0..100 변환 (`verified: false` — 실측 전) |
| `tests/test_week4_*.py` | 4주차 테스트 123건 |
| 변경 | `task_interface.py`(API v1.1), `controller.py`, `camera.py`(주점), `pick_agent.py`(dry-run, 재시도 불가 단계, 실제 동작 판정), `user_messages.py`, `factory.py`(컨트롤러 선택), `main.py`, `src/web/*`(컨트롤러 선택·안전 카드·비상 정지, `controller_report.py` 추가), `src/experiments/pick_bench.py`(`--controller`) |
