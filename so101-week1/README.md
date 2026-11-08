# SO-101 자연어 Pick & Place Agent (Gemini Robotics ER 2 + MuJoCo)

자연어 명령 → Gemini Robotics ER 2 (비전 탐지 + 명령 해석) → Python 검증 → IK 모션 계획 → MuJoCo SO-101 물리 Pick & Place → 관측 기반 검증 → 재계획.

## 처음 설정 (새 PC / 새 클론)

`.env`, `.venv/`, `mujoco_menagerie/`, `outputs/`는 Git에 포함되지 않습니다.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env          # GEMINI_API_KEY 입력
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
```

## 실행 (Windows PowerShell, `so101-week1` 폴더에서)

```powershell
.venv\Scripts\Activate.ps1

# 기본 데모: Gemini 비전 + Gemini 해석 + 결정론적 closed-loop
python main.py "맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘."

# Gemini Function Calling 에이전트 + MuJoCo 뷰어(실시간)
python main.py "A2의 빨간 상자를 C1으로 옮겨줘." --mode fc --viewer --hold

# 실행 후 Gemini로 재탐지해 이중 검증, 영상 저장
python main.py "파란 상자를 C3으로 이동시켜줘." --vision-verify --video outputs\demo.mp4

# API 없이 (규칙 기반 파서 + 시뮬레이터 관측)
python main.py --offline

# 장면만 보기
python -m mujoco.viewer --mjcf src\simulation\scene.xml

# 테스트 (네트워크 불필요, 약 50초)
python -m pytest tests -q
# 실제 Gemini 자연어 평가 (API 사용)
python -m tests.nl_eval
```

결과 이미지(before/after, 격자 라벨 오버레이)와 JSON은 `outputs/`에 저장됩니다.

## 작업 공간

```
A1 | B1 | C1    row 1 = 로봇에서 먼 쪽 (x = 0.27 m)
A2 | B2 | C2    row 2                  (x = 0.20 m)
A3 | B3 | C3    row 3 = 로봇 가까운 쪽 (x = 0.13 m)
A = 왼쪽 (y = +0.07), B = 가운데 (0), C = 오른쪽 (y = -0.07)   셀 7 cm, 로봇 베이스 원점, +x 방향을 바라봄
```
초기 배치: 빨간 상자(3 cm) A2, 파란 상자 B3. `배출구`는 데모용으로 C3에 매핑 (`command_parser.NAMED_LOCATIONS`).

## 구조

| 경로 | 역할 |
|---|---|
| `src/simulation/scene.xml` | 작업대, 3×3 격자, 상자, 카메라. Menagerie 원본은 include만 함 |
| `src/simulation/mujoco_env.py` | MuJoCo 래퍼 (스텝, 물체 상태, 접촉, 렌더, 녹화, 뷰어) |
| `src/simulation/grid_mapping.py` | Grid ↔ World XYZ |
| `src/robot/inverse_kinematics.py` | Jacobian DLS 6D IK (수직 그리퍼 + yaw) |
| `src/robot/motion_planner.py` | 10단계 웨이포인트, 직교 보간, 충돌 검사, 파지 방향 탐색 |
| `src/robot/controller.py` | `RobotInterface`(시뮬/실물 공통), 실행 + 런타임 감시, 안전 복귀 |
| `src/robot/gripper.py` | 양쪽 조 접촉 기반 파지 판정 |
| `src/vision/camera.py`, `object_detector.py` | 핀홀 투영, Gemini 탐지 / 시뮬레이터 정답 탐지 |
| `src/agent/command_parser.py` | Gemini·규칙 파서, 스키마 + 의미 검증 (실행 권한은 Python) |
| `src/agent/state_manager.py` | IDLE→PERCEPTION→PLANNING→EXECUTING→VERIFYING→COMPLETED / REPLANNING / FAILED |
| `src/agent/agent.py` | 도구 6+1개, 결정론 파이프라인, Gemini Function Calling 루프 |
| `src/verification/task_verifier.py` | 시뮬레이터 + (선택) 카메라 재탐지 검증 |

## 안전 원칙
- LLM 출력은 JSON 스키마 + 장면 관측과 대조 검증 후에만 계획 단계로 전달. LLM은 관절값을 보낼 수 없음.
- 모든 웨이포인트: IK 정밀도, 관절/액추에이터 범위, 연속성, 자기충돌·물체·작업대 충돌 사전 검사.
- 실행 중: 파지(양쪽 조 접촉), 들어올림, 이송 중 유지, 자세 추종 오차 감시 → 실패 시 안전 복귀.
- 성공 판정은 시뮬레이터/카메라 관측으로만. 재시도는 `MAX_RETRIES`(2)회로 제한.
- `SO101HardwareRobot`는 명시적 승인 플래그 없이는 생성 불가 (실물 단계 미구현).
