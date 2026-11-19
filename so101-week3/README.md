# PickAgent 3주차 — 3D 굿즈 · 밀집·가림 환경 · RGB-D 자세 · 파지 가능성

2주차 PickAgent("파란 굿즈 뽑아줘" → 카메라 인식 → SO-101이 배출구 C3로 이동 → 검증)를 확장했습니다.
- **굿즈:** 큐브 외에 공·원통·캡슐, 스캔한 인형 메시(GSO 상어, CC BY 4.0)
- **장면:** 물체가 붙어 있거나, 가려지거나, 쌓인 환경
- **인식·계획:** 깊이 카메라로 높이·자세 추정, 형태별 파지 방향과 충돌 검사, 방해 물체 1개를 먼저 옮기는 다단계 계획

1주차·2주차 폴더와 독립적으로 실행됩니다. 결과 보고서: [docs/week3_report.md](docs/week3_report.md)

## 설치 (Windows PowerShell, `so101-week3` 폴더)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # Gemini를 쓸 때만: GEMINI_API_KEY 입력 (Git에 올라가지 않음)
```

## 실행
```powershell
# 장면 생성 + 물리 안정성 검사 + 이미지 (baseline, crowded3, crowded5, occluded, stacked5, crowded20)
python -m src.experiments.scene_check

# 인식 벤치마크: 누락·중복·오탐, 색·형태 오류, 평면 투영 vs 깊이 오차
python -m src.experiments.vision_bench --backend opencv
python -m src.experiments.vision_bench --backend gemini            # 장면당 Gemini 1회
python -m src.experiments.vision_bench --backend gemini --replay   # 저장된 Gemini 응답 재사용 (API 호출 없음)

# 집기 실험 (장면별 요청 → 실제 MuJoCo 물리 → 판정)
python -m src.experiments.pick_bench --backend opencv               # 깊이 자세
python -m src.experiments.pick_bench --backend opencv --no-depth    # 2주차 평면 투영 (비교)
python -m src.experiments.pick_bench --backend opencv --multistep   # 방해 물체 1개 먼저 이동
python -m src.experiments.pick_bench --backend gemini --multistep --tasks crowded5:3,stacked5:1,occluded:0

python -m src.experiments.reachability     # SO-101 수직 파지 도달 범위 지도
python -m pytest tests -q                  # 전체 테스트 (오프라인)

# 2주차 기능 (그대로 동작)
python -m src.scenarios --backend opencv   # 필수 10건
python -m src.web                          # 웹 대시보드 http://127.0.0.1:8765
python main.py "파란 굿즈 뽑아줘." --layout A --offline
```

## 새로 추가된 코드
| 경로 | 내용 |
|---|---|
| `src/simulation/goods.py` | 굿즈 카탈로그와 장면 생성기(MjSpec). 충돌 형상·시각 형상 분리. 물체마다 ID·색·크기·자세 기록. 안정성 검사 |
| `src/simulation/goods_scenes.py` | 장면 6개와 장면별 집기 요청 |
| `models/goods/gso_weisshai_shark/` | 스캔 인형 메시(OBJ)와 텍스처, 라이선스 |
| `src/vision/color_detector.py` | 색 6종, 2D 형태 판별(사각·원·길쭉) |
| `src/vision/pose3d.py` | RGB-D 역투영: 윗면 높이, 중심, 공/원통 구분, 쌓임 판정, 기울기, 인형 주축 |
| `src/robot/motion_planner.py` | 형태 대칭에 따른 파지 방향, 파지 높이, 후보별 거부 사유 기록, 운반 물체 높이 여유 검사 |
| `src/agent/pick_agent.py` | 깊이 자세 연동, 다단계 계획(`multistep`), 경로 계획 실패 시 재시도하지 않음 |
| `src/experiments/` | `scene_check`, `vision_bench`, `pick_bench`, `reachability` |
| `tests/test_week3_goods.py` | 3주차 테스트 |

## 문서
- [docs/week3_report.md](docs/week3_report.md): 실험과 결과
- [docs/offline_vs_gemini.md](docs/offline_vs_gemini.md): 오프라인과 Gemini 인식 모드 차이, 언제 무엇을 쓰나
- [docs/vision_and_kinematics.md](docs/vision_and_kinematics.md): 좌표 변환, FK·IK, 6D 자세
- [docs/asset_research.md](docs/asset_research.md): 굿즈 3D 에셋 후보와 라이선스
- [docs/next_steps.md](docs/next_steps.md): 20개 굿즈와 다단계 계획 확장 설계

## 결과 파일
`outputs/week3/`
- `scenes/`: 장면 이미지, `scene_check.json`
- `vision/`: 탐지 이미지·깊이·JSON, `*_summary.md`
- `pick/`: 집기 실험 JSON·로그, `*_summary.md`
- `kinematics/`: 도달 범위

집기 실험 중 카메라 이미지는 `outputs/images/<실험ID>_*`에 저장됩니다.
