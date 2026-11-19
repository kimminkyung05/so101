# 3주차 보고서 — 3D 굿즈 · 밀집 환경 · 객체 인식 · 파지 가능성

작성일: 2026-11-19 · 프로젝트: `so101-week3` (`so101-week1`은 수정하지 않음, `so101-week2`는 정리만 함)
저장소: https://github.com/kimminkyung05/so101/tree/main/so101-week3 (푸시 후 열림)

> 판정 기준
> - **PASS:** 요청한 물체가 실제로 배출구(C3) 중심 10 mm 안에 놓이고, 다른 물체가 10 mm 넘게 움직이지 않음(시뮬레이터 측정)
> - **실행하지 않은 항목:** PASS로 표시하지 않음
> - **BLOCKED:** Gemini 한도 때문에 못 한 항목

## 1. 구현 완료 기능

| 기능 | 내용 | 코드 |
|---|---|---|
| 3D 굿즈 | 상자·공·원통·캡슐 + 스캔 인형 메시 1개(GSO 상어, CC BY 4.0). 충돌 형상(숨김, 인형은 메시 볼록 껍질)과 시각 형상 분리. 물체마다 ID·형태·색·크기·초기 자세·높이·파지 높이·대칭 기록 | `src/simulation/goods.py` |
| 장면 | baseline, crowded3, crowded5, occluded, stacked5, crowded20(확장). MjSpec으로 실행 중 생성(2주차 장면 파일은 그대로) | `src/simulation/goods_scenes.py` |
| 물리 안정성 검사 | 저작한 초기 자세 기준으로 2초 정착 후 이동·기울기·속도·관통 측정 | `stability_report()` |
| 오프라인 탐지 확장 | 색 6종(빨강·주황·초록·파랑·보라·분홍), 2D 형태(사각·원·길쭉) | `src/vision/color_detector.py` |
| Gemini 탐지 확장 | 여러 형태·가림·쌓임을 설명하는 프롬프트, `shape` 필드(JSON·함수 호출 모두) | `src/vision/request_perception.py` |
| RGB-D 자세 추정 | 깊이 역투영 → 윗면 높이, 중심, 공/원통 구분, 쌓임 판정(support_z), 윗면 기울기, 인형 주축·폭 | `src/vision/pose3d.py` |
| 파지 계획 | 형태 대칭별 집게 방향, 파지 높이, 후보별 거부 사유 기록, 운반 물체 높이 여유 검사, 집게보다 넓은 물체 거부 | `src/robot/motion_planner.py`, `task_interface.py` |
| 다단계 계획 | 목표가 막히면 원인 물체 1개를 안전한 빈 칸으로 옮기고(경로가 막힌 칸은 건너뜀) 다시 인식해서 목표 파지 | `PickAgent._try_relocate` |
| 실행 정책 | 경로 계획 실패는 재시도하지 않음(같은 결과), 로봇이 실제로 움직였을 때만 "실행함" | `src/agent/pick_agent.py` |
| 원인 진단 | 대상 선택 / 좌표 변환 / **파지 차단(밀집·가림)** / 로봇 제어 | `src/verification/diagnosis.py` |
| 실험 도구 | 장면 검사, 인식 벤치마크(Gemini 응답 재사용 포함), 집기 실험, 도달 범위 지도 | `src/experiments/` |
| 웹 대시보드 | 3주차 장면 선택, 깊이·다단계 옵션, 형태별 격자 표시 | `src/web/` |

## 2. 실제 실행한 테스트와 PASS/FAIL

### 2.1 자동 테스트 (pytest)
**221개 PASS**, 실패 0 (3분 12초, `outputs/logs/pytest_full.log`)
- **1·2주차 회귀:** 199개
- **3주차 신규:** 22개(`tests/test_week3_goods.py`)
  - 장면 6개의 물리 안정성
  - 레지스트리, 시각/충돌 분리, 메시 라이선스
  - 색·형태 탐지, 깊이 자세(공/원통 구분, 쌓임)
  - 파지 방향 대칭, 운반 높이 여유 검사
  - 실제 집기: 밀집 가운데, 원통·공, 쌓인 위쪽 물체
  - 막힌 경우 로봇 정지, 다단계 성공
  - 색 범위가 없는 회색 인형의 배출 검증(이미지 검사는 실패가 아니라 '건너뜀'으로 기록)

### 2.2 장면 생성과 물리 안정성 (`python -m src.experiments.scene_check`)
| 장면 | 물체 | 안정 | 최대 이동 | 최대 관통 |
|---|---|---|---|---|
| baseline | 3 | PASS | 0.03 mm | 0.25 mm |
| crowded3 | 3 | PASS | 0.03 mm | 0.25 mm |
| crowded5 | 5 | PASS | 1.10 mm | 0.81 mm |
| occluded | 4 | PASS | 0.26 mm | 1.01 mm |
| stacked5 | 5 | PASS | 0.22 mm | 0.77 mm |
| crowded20 | 20 | PASS | 0.11 mm | 0.25 mm |

### 2.3 인식 벤치마크 (`python -m src.experiments.vision_bench`)
**오프라인 OpenCV + 깊이**
| 장면 | 실제/탐지 | 누락 | 중복·오탐 | 형태 오류 | xy 오차 평면 → 깊이 (최대) | z 최대 오차 |
|---|---|---|---|---|---|---|
| baseline | 3/3 | 0 | 0 | 0 | 1.5 → 0.2 mm | 0.0 mm |
| crowded3 | 3/3 | 0 | 0 | 0 | 1.2 → 0.1 mm | 0.0 mm |
| crowded5 | 5/4 | **회색 인형** (색 없음) | 0 | 0 | 1.5 → 0.3 mm | 0.1 mm |
| occluded | 4/4 | 0 | 0 | 1 (가려진 초록을 캡슐로) | 10.2 → 10.5 mm | 3.0 mm |
| stacked5 | 5/3 | **아래 빨강·초록** (22~28 %만 보임) | 0 | 0 | 5.2 → 0.2 mm | 0.1 mm |
| crowded20 | 20/20 | 0 | 0 | 0 | 2.6 → 0.5 mm | 0.1 mm |

**Gemini Robotics ER 2 (실제 호출, 장면당 1회)** — 응답 시간 3.7~5.8초, 20개 장면은 10.3초
| 장면 | 실제/탐지 | 누락 | 중복·오탐 | 색/형태 오류 | xy 오차 평면 → 깊이 (최대) | z 최대 오차 |
|---|---|---|---|---|---|---|
| baseline | 3/3 | 0 | 0 | 0/0 | 1.5 → 0.2 mm | 0.0 mm |
| crowded3 | 3/3 | 0 | 0 | 0/0 | 1.2 → 0.1 mm | 0.0 mm |
| crowded5 | 5/5 | 0 (인형 탐지) | 0 | 0/0 | 1.5 → 4.9 mm (인형) | 4.3 mm |
| occluded | 4/4 | 0 | 0 | 1/1 (분홍→보라, 초록 큐브→원통) | 10.2 → 10.5 mm | 5.0 mm |
| stacked5 | 5/5 | 0 (가려진 아래 큐브까지 탐지) | 0 | 0/0 | 5.2 → 12.2 mm | 0.1 mm |
| crowded20 | 20/20 | 0 | 0 | 0/0 | 2.6 → 0.5 mm | 0.1 mm |

- **실행 방식:** Gemini 표는 오늘 실제 호출로 받은 응답을 개선된 자세 추정 코드로 다시 처리한 결과입니다(`--replay`, 같은 응답으로 API 추가 호출 없음). 처음 처리 결과는 `outputs/week3/vision_run1_backup/`에 있습니다. 처음에는 가려진 아래 큐브의 z 오차가 최대 40 mm였는데, 물체 영역 선택을 고쳐 0.1 mm가 됐습니다.
- **해석:**
  - **물체 수와 인식:** 물체 수가 늘어도(20개) 누락·중복·오탐이 없었습니다.
  - **오류가 나는 곳:** 가림(보이는 비율 22~31 %)과 색이 없는 물체에서 생깁니다.
  - **깊이의 효과:** 보이는 물체의 xy를 0.1~0.5 mm로 만들고, 쌓임과 높이를 정확히 알려 줍니다.
  - **가려진 물체:** 보이는 조각 쪽으로 중심이 치우칩니다(최대 12 mm).

### 2.4 집기 실험 (`python -m src.experiments.pick_bench`, 9개 요청, 실제 MuJoCo 물리)
| 장면 · 요청 | 평면 투영(2주차) | 깊이 | 깊이 + 다단계 | Gemini 탐지 재생 + 다단계 |
|---|---|---|---|---|
| baseline 파란 굿즈 | PASS | PASS | PASS | PASS |
| crowded3 가운데 파란 큐브 | PASS | PASS | PASS | PASS |
| crowded5 보라 원통 | PASS | PASS | PASS | PASS |
| crowded5 주황 공 | PASS | PASS | PASS | PASS |
| crowded5 분홍 캡슐 | FAIL (안전한 파지 없음, 정지) | FAIL (같음) | **PASS** (빨간 큐브 먼저 이동) | PASS |
| crowded5 회색 인형 | FAIL (탐지 불가) | FAIL (탐지 불가) | FAIL (탐지 불가) | FAIL (원통 이동 후 재인식이 OpenCV라 인형을 못 찾음) |
| occluded 초록 큐브 | FAIL (캡슐에 막힘, 정지) | FAIL (같음) | **PASS** (캡슐 → A3) | PASS |
| stacked5 위 파란 큐브 | **FAIL** (높이를 몰라 실패) | **PASS** | PASS | PASS |
| stacked5 아래 빨간 큐브 | FAIL (탐지 불가) | FAIL (탐지 불가) | FAIL (탐지 불가) | **PASS** (파란 큐브: C1 경로 거부 → B3 이동) |
| **합계** | **4/9** | **5/9** | **7/9** | **8/9** |

- **배출구 오차(성공 건):** 0.1~2.7 mm. 모든 성공 건에서 다른 물체는 움직이지 않았습니다(다단계로 옮긴 물체 제외).
- **안전한 정지:** 막힌 경우 로봇을 움직이지 않고, "주변 물체와 부딪히지 않고 집을 수 있는 방법을 찾지 못해 로봇을 움직이지 않았습니다…"를 안내합니다.
- **"Gemini 탐지 재생" 모드:** 첫 인식은 실제 Gemini 응답(저장본), 다단계 뒤 재인식은 OpenCV입니다. 실제 Gemini 실측과 구분해서 표시했습니다.

### 2.5 Gemini 실측 집기 (다단계)
17:00 한도 초기화 후 실제 Gemini Robotics ER 2 호출로 실행했습니다. 첫 인식과 다단계 뒤 재인식 모두 실제 Gemini 호출입니다(요청당 2~3회).

| 요청 | 결과 | 과정 | 배출구 오차 |
|---|---|---|---|
| stacked5 아래 빨간 큐브 | **PASS** | 위의 파란 큐브: C1 경로 거부 → B3로 이동 → 빨간 큐브 배출 | 0.4 mm |
| occluded 초록 큐브 | **PASS** | 위의 분홍 캡슐을 A3로 이동 → 초록 큐브 배출 | 0.8 mm |
| crowded5 회색 인형 | **PASS** (3차 실행) | 보라 원통을 A3로 이동 → 인형을 짧은 쪽으로 잡아 배출, 검증 통과 | 3.0 mm |
| **합계** | **3/3** | 다른 물체 무변화(옮긴 방해물 제외) | |

**회색 인형이 PASS가 되기까지 (같은 날 실측, 실패를 원인별로 고침):**
1. **1차 (수정 전 코드), FAIL:** 큐브처럼 다뤄 긴 쪽을 잡으려다 내려가는 중 막혔습니다(19 mm 앞에서 정지). → 깊이로 인형 주축·폭을 추정하고 짧은 쪽으로 잡게 했습니다.
2. **2차, FAIL:** 원통을 옮긴 뒤에도 접근 중 20 mm 앞에서 막혔습니다(2회). 원인은 제가 만든 **모델 불일치**였습니다. 숨은 충돌 형상이 인형 전체를 감싸는 상자(4.3 × 5.0 cm)라서, 보이는 몸통(약 4.8 × 2.0 cm)을 기준으로 계획한 집게가 보이지 않는 상자에 닿았습니다. → 충돌 형상을 **메시의 볼록 껍질**로 바꿨습니다(안정성 재확인: 이동 1.1 mm).
3. **3차, 집기는 성공·판정은 FAIL:** 인형을 배출구에 넣었는데(3.0 mm) 에이전트가 실패로 보고했습니다. 배출 검증의 이미지 재확인이 OpenCV 색 범위로 찾는데, 회색 범위가 없어서 항상 "안 보임"이 됐습니다. → 색 범위가 없는 물체는 이미지 검사를 **실패가 아니라 '건너뜀'으로 기록**하고 시뮬레이터 상태 검사(위치·중심·정지·놓음·다른 물체)로 판정합니다. 회귀 테스트를 추가했습니다.
4. **4차: PASS.** "완료: 회색 굿즈를 B2에서 배출구(C3)로 옮겼습니다 (중심 오차 3.0 mm)."

**확인된 한계:** occluded 실행의 안내 문구는 "가로막던 **보라** 굿즈를 A3로…"였지만 실제로 옮긴 것은 분홍 캡슐입니다. Gemini가 이 캡슐 색을 보라로 읽었고(2.3절 표의 색 오류 1건), 안내 문구는 인식된 색을 씁니다. 동작은 맞고 문구만 틀렸습니다.

API 사용: 오늘 17:00 이후 약 12회(일일 한도 20회).

### 2.6 웹 대시보드에서 직접 확인 (localhost:8765, 오프라인)
| 장면 · 요청 | 결과 | 영상 |
|---|---|---|
| occluded "초록 굿즈 뽑아줘" + 다단계 | 성공: "초록 굿즈를 배출구로 옮겼습니다. (가로막던 분홍 굿즈를 A3로 먼저 옮겼습니다)" | 531프레임, 13.6 FPS |
| crowded5 "보라색 원통 뽑아줘" | 성공 | 274프레임, 14.3 FPS |

## 3. 생성된 파일과 실행 명령
### 생성·수정한 파일
- **새 파일:**
  - `src/simulation/goods.py`, `src/simulation/goods_scenes.py`, `src/vision/pose3d.py`
  - `src/experiments/{scene_check,vision_bench,pick_bench,reachability}.py`
  - `models/goods/gso_weisshai_shark/{model.obj,texture.png,model.config,LICENSE.txt}`
  - `tests/test_week3_goods.py`, `README.md`, `docs/*.md`
- **2주차에서 복사 후 수정:**
  - `mujoco_env.py`: 물체 레지스트리, 깊이·분할 렌더
  - `color_detector.py`, `object_detector.py`, `request_perception.py`, `camera.py`
  - `motion_planner.py`, `task_interface.py`
  - `pick_agent.py`, `dispense.py`, `factory.py`, `user_messages.py`, `diagnosis.py`, `diagnostics.py`
  - `src/web/*`

### 실행 명령 (PowerShell, `so101-week3`)
```powershell
.venv\Scripts\Activate.ps1
python -m src.experiments.scene_check
python -m src.experiments.vision_bench --backend opencv
python -m src.experiments.vision_bench --backend gemini            # 장면당 1회 호출
python -m src.experiments.pick_bench --backend opencv [--no-depth] [--multistep]
python -m src.experiments.pick_bench --backend gemini --multistep --tasks crowded5:3,stacked5:1,occluded:0
python -m src.experiments.reachability
python -m pytest tests -q
python -m src.web                                                  # http://localhost:8765
```

## 4. 이미지·로그·JSON 경로
| 내용 | 경로 |
|---|---|
| 장면 이미지(상단·작업자·정면), 레지스트리·안정성 | `outputs/week3/scenes/`, `scene_check.json`, `overview.png` |
| 인식: 원본·탐지 표시·깊이 이미지, 장면별 JSON, 요약 | `outputs/week3/vision/{opencv,gemini}_<장면>_{rgb,overlay,depth}.png`, `*_summary.md` |
| 집기: 요청별 JSON(인식, 파지 후보와 거부 사유, 다단계 기록, 진단, 판정), 로그, 요약 | `outputs/week3/pick/<설정>_<장면>_<번호>.{json,log}`, `*_summary.md` |
| 집기 중 카메라 이미지 | `outputs/images/<설정>_<장면>_<번호>_perception*_{raw,detection}.png`, `_final.png` |
| 도달 범위 | `outputs/week3/kinematics/reachability.{json,png}` |
| 테스트 로그 | `outputs/logs/pytest_full.log` |
| Gemini 실측 집기 로그·JSON | `outputs/logs/pick_gemini_ms.log`, `pick_gemini_ms_hull.log`, `outputs/week3/pick/gemini_depth_ms_*.json`, `gemini_depth_ms_hull_crowded5_3.json` |
| 인형 에셋 | `models/goods/gso_weisshai_shark/` |

## 5. 미완료 및 BLOCKED 항목
| 항목 | 상태 | 이유 |
|---|---|---|
| 다단계 안내 문구의 색 | 한계 | 옮긴 방해물 색을 인식 결과로 말해서, Gemini가 색을 잘못 읽으면 문구도 틀림(occluded: 분홍 캡슐 → "보라") |
| "Gemini 탐지 재생" 모드의 회색 인형 | FAIL(도구 한계) | 재생 모드는 다단계 뒤 재인식이 OpenCV라 인형을 못 찾음. 실제 Gemini 실측은 PASS(2.5절) |
| crowded20 자동 파지 | 미실행 | 이번 주 필수 범위 밖. 장면·안정성·인식만 실행 |
| 회색 인형 오프라인 탐지 | 불가(한계) | 색이 없어 HSV로 분리 불가. Gemini는 탐지 |
| 대부분 가려진 물체 오프라인 탐지 | 불가(한계) | 22~28 %만 보여 크기 조건 미달. Gemini는 탐지 |
| 다단계 2단계 이상 | 미구현 | 방해 물체 1개까지 (설계는 `docs/next_steps.md`) |
| 실물 깊이 카메라 노이즈 | 미검증 | 시뮬레이션 깊이는 노이즈 없음 |
| 충돌 검사의 장면 모델 | 시뮬레이터 상태 사용 | 실물에서는 인식 결과로 장면 모델을 만들어야 함 |
| 고급 6D 파지 AI 학습 | 범위 밖 | 요청서에서 제외 |

## 6. 4주차에서 재사용할 기능
1. **`goods.py`의 장면 생성기·레지스트리·안정성 검사:** 새 굿즈나 실물 스캔 메시를 그대로 추가할 수 있습니다.
2. **`pose3d.py`의 RGB-D 자세 추정:** 실물 RGB-D 카메라에 캘리브레이션 값만 넣으면 됩니다.
3. **형태별 파지 매개변수와 대칭 기반 파지 후보, 거부 사유 기록:** 실물 파지 시험에 그대로 씁니다.
4. **다단계 계획(방해물 이동):** 4주차에 여러 단계로 확장합니다.
5. **실험 도구:** `vision_bench`·`pick_bench`의 판정·요약 구조를 실물 실험 기록 형식으로 씁니다.
6. **웹 대시보드:** 장면 선택과 깊이·다단계 옵션을 실물 시연 화면으로 씁니다.

## 관련 문서
- [offline_vs_gemini.md](offline_vs_gemini.md): 오프라인과 Gemini 인식 모드 비교(인식·집기 결과, 장단점, 사용 기준)
- [vision_and_kinematics.md](vision_and_kinematics.md): 좌표 변환, FK·IK, 6D 자세, 파지 방향
- [asset_research.md](asset_research.md): 3D 에셋 후보와 라이선스
- [next_steps.md](next_steps.md): 20개 굿즈와 다단계 계획 확장 설계
