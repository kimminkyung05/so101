# 개발 보고서: 자연어 기반 SO-101 Pick & Place Agent (1차)

작성일: 2026-11-08
범위: 우선순위 1~6 (MuJoCo 환경 → 자연어 해석 → Grid Mapping → 물리 Pick & Place → Agent 통합 → 검증·복구)

## 1. 결과 요약

**1차 성공 기준 달성.**
"맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘"를 Gemini Robotics ER 2가 `A2 → C1`로 해석했고, MuJoCo의 SO-101이 빨간 상자를 마찰로 집어 C1에 내려놓았습니다.

| 항목 | 결과 |
|---|---|
| 최종 위치 오차 (C1 중심 기준) | 1.1 mm |
| 성공 판정 근거 | 시뮬레이터 물체 위치 + Gemini 카메라 재탐지 (모델의 "성공" 응답이 아님) |
| 실행 모드 | 결정론적 Closed-loop, Gemini Function Calling 둘 다 성공 |
| 자동 테스트 | pytest 79개 전부 통과 |
| 실제 Gemini 자연어 평가 | 7/7 통과 (건당 약 2초) |

순간이동이나 그리퍼에 물체를 고정하는 방식은 쓰지 않았습니다.

## 2. 전체 흐름

```
자연어 명령
  → [PERCEPTION] 상단 카메라 렌더링 → Gemini 객체 탐지 (box_2d) → 핀홀 투영 → 격자 칸
  → [PLANNING]   Gemini 명령 해석 (JSON) → Python 스키마·의미 검증 → IK 모션 계획 + 충돌 검사
  → [EXECUTING]  MuJoCo 위치 제어, 실행 중 파지·들어올림·자세 감시
  → [VERIFYING]  시뮬레이터 물체 상태 (+ 선택: Gemini 재탐지)
  → COMPLETED / REPLANNING (최대 2회) / FAILED
```

Gemini는 의도 해석과 물체 탐지만 맡습니다. 실행 여부, 좌표, 관절값은 모두 Python이 검증한 뒤 결정합니다.

## 3. 단계별 구현 내용

### Phase 1. MuJoCo 작업 환경
- Menagerie 원본(`robotstudio_so101/so101.xml`)은 include만 하고 별도 `src/simulation/scene.xml`을 만들었습니다.
- 구성: 작업대(상판 z=0), 3×3 격자선, 방향 표시 띠(A열·1행), 목표 칸 강조 표시, 3cm 큐브(빨강 A2, 파랑 B3), 카메라 3대(`top_cam`, `front_cam`, `user_cam`).
- FK로 확인한 사실:
  - 로봇은 +x 방향을 바라보고, `shoulder_pan` 양수는 -y(로봇 기준 오른쪽)로 회전합니다.
  - `gripperframe` 사이트의 x축은 접근 방향, z축은 집게가 닫히는 축입니다.
  - 액추에이터 6개: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`.
- Home 자세는 `[0, -0.2, -1.4, 0, 1.57]`입니다. 팔을 세워 두어 상단 카메라 시야를 가리지 않습니다.

### Phase 2. 자연어 명령 해석
- `GeminiCommandParser`: 관측된 물체 목록과 격자 정의를 프롬프트에 넣고 JSON(`action`, `object`, `source_grid`, `target_grid`, `status`)을 받습니다.
- `validate_command`가 실행 권한을 가집니다. 아래 경우는 실행하지 않고 사용자에게 되묻습니다:
  - 없는 물체, 모호한 대상(같은 색 2개 이상)
  - 존재하지 않는 칸(D4 등), 이미 다른 물체가 있는 칸, 이미 목표 칸에 있는 경우
  - 관측 위치와 다른 출발 칸, 도달 불가능한 칸
- API 없이도 동작하는 `RuleBasedCommandParser`를 함께 두었습니다(오프라인 데모, 테스트용).
- Gemini 호출은 기존에 성공한 `v1beta` 설정을 그대로 씁니다.

### Phase 3. Grid Mapping
- 중심 (0.20, 0) m, 칸 크기 7cm. A=+y(왼쪽), C=-y(오른쪽), 1행=+x(먼 쪽), 3행=로봇 쪽.
- A2 = (0.20, +0.07), C1 = (0.27, -0.07).
- Grid ↔ World 양방향 변환, 카메라 픽셀 ↔ 작업대 평면 투영을 구현했습니다. 투영은 MuJoCo 카메라 파라미터로 계산하며 실물에서는 캘리브레이션 값으로 대체합니다.
- 9칸 모두 수직 파지 자세로 도달 가능함을 확인했습니다.

### Phase 4. 물리 기반 Pick & Place
- **IK:** MuJoCo Jacobian 기반 감쇠 최소제곱(DLS)으로 위치 + 자세(그리퍼 수직 + 회전각)를 풉니다.
- **동작 순서:** Home → 파지 전 → 접근 → 파지 → 들어올림 → 이송 → 놓기 → 놓아주기 → 후퇴 → Home. 직선 구간은 1.5cm 간격으로 나눠 IK를 풉니다.
- **사전 검사:** 모든 웨이포인트에서 관절 범위, 해의 연속성, 충돌(자기 충돌·다른 물체·작업대)을 확인합니다. 충돌이 있으면 다른 파지 방향(4가지 중)을 시도합니다.
- **실행 중 감시:** 양쪽 집게가 모두 닿았는지, 2cm 이상 들어올렸는지, 이송 중 놓치지 않았는지, 목표 자세에 1cm 이내로 도달했는지 확인합니다. 실패하면 안전하게 Home으로 복귀합니다.

### Phase 5·6. Agent 통합과 Closed-loop
- 상태 머신: `IDLE → PERCEPTION → PLANNING → EXECUTING → VERIFYING → COMPLETED`, 오류 시 `REPLANNING` 또는 `FAILED`. 허용되지 않는 전환은 차단합니다.
- Gemini에 제공하는 도구: `detect_objects`, `get_grid_position`, `get_robot_state`, `plan_pick_and_place`, `execute_robot_action`, `verify_task`, `request_replan`.
- 도구는 오류를 예외로 던지지 않고 모델에게 결과로 돌려줍니다. 계획 없이 실행하거나 관측 없이 계획하는 호출은 거부합니다.
- 실패하면 다시 관측해 물체의 현재 위치에서 재계획합니다(최대 2회).

## 4. 개발 중 발견하고 해결한 문제

| 문제 | 원인 | 해결 |
|---|---|---|
| 놓은 위치가 y로 3.9mm 치우침 | 집게 한쪽만 움직여 큐브가 고정 집게 쪽으로 밀림 | 닫힘 축 방향으로 파지점을 4mm 보정 → 1.1mm |
| 관절 범위 초과 오류 | `wrist_flex` 관절 범위(1.658063)와 액추에이터 범위(1.65806)가 미세하게 다름 | IK 한계를 두 범위의 교집합으로 설정 |
| B3(로봇 바로 앞) 도달 실패 | 높은 위치에서 수직 그리퍼를 유지하려면 `wrist_flex` 한계를 넘음 | 칸별로 이송 높이를 0.075 → 0.065 → 0.055m 순으로 선택 |
| C3에서 파지 실패 | 9cm로 벌린 집게가 옆 칸 파란 상자 위에 걸림 | 열림 폭 축소(1.0 → 0.7rad), 파지 자세 충돌 사전 검사 |
| A3에 놓을 때 하강 실패 | 손목 카메라 마운트가 상완(upper_arm)과 자기 충돌해 토크 포화 | 충돌 없는 파지 방향 자동 선택 + 런타임 자세 오차 감시 |
| 뷰어 종료 시 비정상 종료(Windows) | 뷰어 스레드가 GL 컨텍스트를 놓기 전에 모델이 해제됨 | 뷰어 종료 후 1초 대기 |

## 5. 테스트 결과

### 자동 테스트 (pytest, 79개 통과, 네트워크 불필요)
- **Grid:** A2·C1 좌표, 방향 일치, 9칸 왕복 변환, 잘못된 칸 거부, 카메라 투영 일치
- **로봇:** 모델 로딩, 액추에이터 이름·범위, 범위 밖 명령 거부, 관절 목표 추종, 그리퍼 개폐, IK 왕복, 도달 불가 판정, 9칸 도달성
- **물리 Pick & Place:** A2→C1에서 양쪽 집게 접촉, 3cm 이상 들어올림, C1 1cm 이내 안착, 놓은 뒤 비접촉, 이웃 상자 영향 없음. B3→C3 실행·검증
- **명령 해석:** JSON 추출, 스키마 오류 5종, 의미 검증 9종, 규칙 파서 11문장, Gemini 응답 Mock 3종
- **상태 머신:** 정상 경로, 잘못된 전환 차단, 재시도 한도
- **Agent:** 오프라인 성공, 거부 시 로봇이 움직이지 않음, 장애 주입 후 2번째 시도에서 복구, 재시도 한도 초과 시 안전 정지, Function Calling 정상 흐름, 모델이 행동 없이 "성공" 주장 시 실패 처리, 도구 오류 처리

### 실제 Gemini 자연어 평가 (`tests/nl_eval.py`, 7/7)

| 명령 | 결과 |
|---|---|
| 맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘. | A2 → C1 |
| A2의 빨간 상자를 C1으로 옮겨줘. | A2 → C1 |
| 왼쪽 가운데 상자를 오른쪽 위로 옮겨줘. | A2 → C1 |
| 파란 상자를 C3으로 이동시켜줘. | B3 → C3 |
| 초록색 상자를 C1으로 옮겨줘. (없는 물체) | 거부 (not_found) |
| 빨간 상자를 C1으로 옮겨줘. (빨간 상자 2개) | 거부 (ambiguous) |
| 빨간 상자를 D4로 옮겨줘. | 거부 (invalid_target) |

### 칸 조합별 실행 (10개 경로 모두 성공)
A2→A1·B1·C1·B2·C2·A3·C3, C3→A1, A1→C3, B1→A3. 안착 오차 0.3~1.1mm.

### End-to-End (실제 Gemini)
- **파이프라인:** Gemini 탐지 red_box@A2·blue_box@B3 → `A2→C1` 해석 → 실행 → 시뮬레이터 검증 + Gemini 재탐지로 C1 확인. 탐지 2.8초, 해석 2.4초.
- **Function Calling:** Gemini가 `detect_objects → plan_pick_and_place → execute_robot_action → verify_task` 순서로 직접 호출. 총 10.7초.
- **뷰어 모드:** 실시간 MuJoCo 창에서 동작 확인.

## 6. 미완료 항목과 제약
- 웹 UI, 실시간 카메라 연동, 실제 SO-101 하드웨어(우선순위 7~8)는 아직 구현하지 않았습니다. `SO101HardwareRobot`은 명시적 승인 없이는 생성되지 않는 자리만 있습니다.
- "배출구"는 데모용으로 C3에 연결했습니다. 실제 배치에 맞게 `command_parser.NAMED_LOCATIONS`를 수정해야 합니다.
- 3cm 큐브 한 종류만 검증했습니다. 다른 크기·모양은 파지 높이와 열림 폭 조정이 필요합니다.
- 실물에서는 카메라 캘리브레이션과 로봇-카메라 좌표 정합이 필요합니다.
- Gemini 응답 시간: 탐지는 보통 3초 정도지만 첫 호출에 38초가 걸린 적이 있습니다.
- 테스트를 반복하다 Gemini API 무료 할당량을 초과(429)했습니다. 이때 에이전트는 실행하지 않고 안전하게 중단했습니다. 시연용 키는 할당량 여유를 확인해야 합니다.

## 7. 다음 단계
1. **웹 UI:** FastAPI + React로 카메라 화면, 3×3 격자 클릭, 자연어 입력, 상태 표시. 기존 에이전트 도구를 API로 그대로 노출합니다.
2. **실시간 카메라:** USB 카메라 캘리브레이션 후 `PinholeCamera`에 내·외부 파라미터를 넣습니다.
3. **실물 SO-101:** LeRobot/Feetech 버스로 `RobotInterface`를 구현합니다. 저속 모드, 비상 정지, 작업 공간 제한을 확인하고 사용자 승인 후 진행합니다.
4. **비교 실험:** Zero-shot / Few-shot 프롬프트, 다른 비전 모델을 같은 `Detection` 인터페이스로 교체해 비교합니다.

## 8. 실행 명령 (PowerShell, `so101-week1` 폴더)

```powershell
.venv\Scripts\Activate.ps1
python main.py "맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘." --viewer --hold   # Gemini + 뷰어
python main.py "A2의 빨간 상자를 C1으로 옮겨줘." --mode fc --viewer --hold          # Function Calling
python main.py --offline --viewer --hold                                              # API 없이
python -m pytest tests -q                                                             # 자동 테스트
python -m tests.nl_eval                                                               # 실제 Gemini 평가
```
