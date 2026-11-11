# PickAgent — SO-101 자연어 굿즈 뽑기 (2주차)

"파란 굿즈 뽑아줘"라고 요청하면 Gemini Robotics ER 2가 카메라 이미지에서 해당 큐브를 찾고, MuJoCo의 SO-101 로봇팔이 큐브를 고정 배출구(**C3**)로 옮긴 뒤 실제 상태로 성공을 검증합니다.

```
자연어 + 카메라 이미지 → Gemini Robotics ER 2 (탐지 + 요청 해석) → Python 검증 (dispense.decide)
→ TaskRequest → Robot Controller (IK + 충돌 검사) → MuJoCo SO-101 → Verification
→ COMPLETED / REPLANNING(최대 2회) / FAILED / AWAITING_USER
```

1주차(`../so101-week1`)와 독립적으로 실행됩니다. 1주차 결과는 [docs/week1_report.md](docs/week1_report.md)에, 2주차 결과는 [docs/week2_report.md](docs/week2_report.md)에, 웹 대시보드는 [docs/web_report.md](docs/web_report.md)에 있습니다.

저장소: https://github.com/kimminkyung05/so101 (이 폴더: `so101-week2/`)

## 설정 (Windows PowerShell, `so101-week2` 폴더)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env          # GEMINI_API_KEY 입력 (Git에 올라가지 않음)
```

SO-101 모델은 `models/robotstudio_so101/`에 포함되어 있습니다(Menagerie 원본 그대로, Apache-2.0). 별도로 내려받을 필요가 없습니다.

## 실행

```powershell
python main.py "파란 굿즈 뽑아줘." --layout A                      # Gemini 파이프라인
python main.py "빨간 굿즈 하나 줘." --layout B --viewer --hold     # MuJoCo 뷰어
python main.py "초록색 상자 가져다줘." --layout B --mode fc         # Gemini Function Calling
python main.py "파란 굿즈 뽑아줘." --layout A --offline             # API 없이 (OpenCV + 규칙)
python main.py "파란 굿즈 뽑아줘." --layout A --fault gripper_stuck_open   # 파지 실패 복구

python -m src.scenarios --backend gemini     # 필수 테스트 10건 (Gemini, API 약 12회)
python -m src.scenarios --backend opencv     # 같은 10건 (오프라인)
python -m src.scenarios --backend gemini --perception function_call   # Gemini 함수 호출(report_scene) 인식
python -m src.diagnostics                    # 잘못된 파지 원인 진단 실험 3건 (대상 선택/좌표 변환/로봇 제어)
python -m pytest tests -q                    # 전체 테스트 (오프라인, 약 2~3분)
python week1_main.py --offline               # 1주차 데모 (회귀 확인용)
```

무료 Gemini 키는 분당 5회 제한이 있습니다. 429 응답이 오면 서버가 알려준 시간(최대 90초)만큼 기다린 뒤 재시도합니다.

## 웹 대시보드 (실시간 MuJoCo + Agent)

```powershell
python -m src.web                  # http://127.0.0.1:8765 를 브라우저로 열기
python -m src.web --port 8765 --fps 15 --speed 1.0   # 옵션 (8000번은 다른 프로젝트가 사용 중)
```

- **영상:** `user_cam`(또는 top_cam, front_cam) 실시간 MJPEG 스트림에 격자, 출발 칸(초록), 목적지(주황)가 표시됩니다.
- **명령:** 자연어를 입력하고 Gemini/Offline, 파이프라인/Function Calling을 고른 뒤 실행합니다.
- **상태 표시:** Agent 상태(IDLE → … → COMPLETED / REPLANNING / AWAITING_USER / FAILED)와 동작 단계(Approaching … Returning Home)가 실제 이벤트로 갱신됩니다(WebSocket).
- **패널:** 3×3 격자 인식 결과, 탐지 표(좌표), Gemini 탐지 이미지, 성공·실패 결과, 이벤트 로그를 보여 줍니다.
- **안전 장치:** 작업 중에는 새 명령, 배치 변경, 초기화를 거부합니다(HTTP 409).
- **API 키:** 서버에서만 읽으며 브라우저로 보내지 않습니다.

실행 중인 서버를 점검하려면 다른 터미널에서 `python -m tests.web_e2e_check --port 8765`을 실행하세요(오프라인 백엔드로 12개 항목 점검).

## 배치

| 배치 | 빨강 | 파랑 | 초록 | 용도 |
|---|---|---|---|---|
| A | A2 | B1 | C2 | 정상 N1–N3, E1, E4 |
| B | C1 | A3 | B2 | 정상 N4–N6 (모든 색의 위치가 A와 다름) |
| E2 | B2 | A1, C1 (2개) | – | 같은 색 후보 2개 |
| E3 | A1 | B1 | (0.20, +0.165) 격자 밖 | 작업 범위 밖 |

격자: 중심 (0.20, 0) m, 칸 크기 7cm. A=왼쪽(+y), 1행=로봇에서 먼 쪽(+x). 배출구는 C3(검은 테두리)입니다.

## 결과물

- `outputs/images/<run>_perception1_raw.png`: 원본 카메라 이미지
- `outputs/images/<run>_perception1_detection.png`: 탐지 결과 이미지
- `outputs/images/<run>_perception1_coords.json`: 좌표 변환 내역
- `outputs/images/<run>_final.png`: 실행 후 이미지
- `outputs/test_results/<run>.json`: 테스트별 기록 (명령, 인식 결과, 실행 여부, 최종 위치, 판정)
- `outputs/test_results/{gemini,opencv}_summary.md`: 요약표
- `outputs/logs/<run>.log`: 실행 로그

## 구조

| 경로 | 역할 |
|---|---|
| `src/agent/pick_agent.py` | 2주차 에이전트 (결정론 루프 + Function Calling) |
| `src/agent/dispense.py` | 실행 여부 판단 (없는 물체, 모호, 범위 밖, 배출구 막힘, 도달 불가) |
| `src/robot/task_interface.py` | `TaskRequest` / `TaskResponse`, MuJoCo·Mock 컨트롤러 |
| `src/vision/request_perception.py` | Gemini 이미지+요청 인식, 오프라인 인식 |
| `src/vision/color_detector.py` | OpenCV 큐브 검출 (Gemini 박스 정밀화 / 오프라인) |
| `src/verification/dispense_verifier.py` | 배출구 도착 + 다른 큐브 무변화 + 이미지 재확인 |
| `src/simulation/layouts.py` | 배치 A, B, E2, E3 |
| `src/robot/faults.py` | 장애 주입 (그리퍼 열림 고착) |
| `src/scenarios.py` | 필수 10건 실행·판정 |
| 그 외 | 1주차에서 이관 (IK, 플래너, 격자, 환경, 1주차 에이전트) |
