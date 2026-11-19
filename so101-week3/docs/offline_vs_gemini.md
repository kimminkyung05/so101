# 오프라인 vs Gemini — 인식 모드 비교

웹 대시보드의 **Offline / Gemini** 버튼과 실험 도구의 `--backend opencv | gemini` 옵션이 바꾸는 것은 **카메라 이미지를 누가 보고, 사용자 문장을 누가 해석하느냐**뿐입니다.
그 뒤의 처리는 두 모드가 똑같습니다:
- 깊이 기반 자세 추정
- 파지 후보 생성과 충돌 검사
- IK와 동작 실행
- 다단계(방해물 이동)
- 배출 검증

## 1. 한눈에 비교

| 항목 | 오프라인 (Offline / `opencv`) | Gemini (`gemini`) |
|---|---|---|
| 물체 인식 | OpenCV HSV 색 필터. 정해진 6색(빨강·주황·초록·파랑·보라·분홍) 덩어리를 찾고 윤곽으로 형태 분류 | Gemini Robotics ER 2(`gemini-robotics-er-2-preview`)가 이미지를 보고 물체·색·형태·위치를 답함 |
| 문장 해석 | 규칙 기반. 정해진 색 단어(빨간, 파란, 분홍…)·형태 단어(공, 원통, 캡슐, 상자, 인형)·칸 이름(A1…)만 인식 | 자연어 그대로 이해 |
| 응답 시간 | 약 0.0초 | 호출당 약 4~6초 (20개 장면은 10.3초) |
| 비용·한도 | 없음, 무제한 | 무료 등급: 분당 5회, 하루 20회 (매일 17:00 KST 초기화) |
| 필요한 것 | 없음 (인터넷·키 불필요) | 인터넷, `GEMINI_API_KEY` |
| 재현성 | 같은 입력 → 항상 같은 결과 | 실행마다 조금씩 다를 수 있음 |
| 웹 추가 옵션 | 없음 | 에이전트 모드(Closed-loop 파이프라인 / Function Calling), 인식 방식(JSON 출력 / 함수 호출) |

## 2. 실측 결과 비교 (3주차)

### 2.1 인식 (`vision_bench`, 탐지 수 / 실제 수)

| 장면 | 오프라인 | Gemini | 차이가 난 이유 |
|---|---|---|---|
| baseline | 3/3 | 3/3 | - |
| crowded3 | 3/3 | 3/3 | - |
| crowded5 | 4/5 | **5/5** | 회색 인형: 색 범위가 없어 OpenCV는 분리 불가 |
| occluded | 4/4 (형태 오류 1) | 4/4 (색·형태 오류 각 1) | Gemini가 분홍 캡슐을 보라로 읽음 |
| stacked5 | 3/5 | **5/5** | 아래 큐브가 22~28 %만 보여 OpenCV 크기 조건 미달 |
| crowded20 | 20/20 | 20/20 | - |

깊이를 쓰면 위치 정확도는 두 모드가 비슷합니다:
- **잘 보이는 물체:** xy 오차 0.1~0.5 mm
- **가려진 물체:** Gemini도 보이는 조각 쪽으로 중심이 치우침(최대 12 mm)

### 2.2 집기 (`pick_bench`, 9개 요청, 깊이 + 다단계)

| 설정 | 성공 | 실패한 요청 |
|---|---|---|
| 오프라인 | 7/9 | 회색 인형, stacked5 아래 빨간 큐브 (둘 다 탐지 불가) |
| Gemini 탐지 재생 (첫 인식만 저장된 Gemini 응답) | 8/9 | 회색 인형 (다단계 뒤 재인식이 OpenCV라 놓침, 도구 한계) |
| **Gemini 실측** (어려운 3건) | **3/3** | 없음 |

## 3. 각 모드의 장단점

**오프라인**
- **장점**
  - 빠르고 무료입니다.
  - 결과가 항상 같아서 pytest 221개와 반복 실험에 씁니다.
  - 실패 원인을 디버깅하기 쉽습니다.
- **단점**
  - 색이 없는 물체(회색 인형)는 찾지 못합니다.
  - 많이 가려진 물체도 찾지 못합니다.
  - 정해진 단어 밖의 표현은 이해하지 못합니다.

**Gemini**
- **장점**
  - 색 없는 물체와 가려진 물체까지 찾습니다.
  - 자연어 요청을 그대로 이해합니다.
- **단점**
  - 하루 20회 한도가 있습니다.
  - 호출마다 수 초가 걸립니다.
  - 가끔 색을 틀립니다. 다단계 안내 문구는 인식된 색을 쓰기 때문에 문구도 같이 틀립니다(예: 분홍 캡슐 → "보라 굿즈를 옮겼습니다").
- **한도 초과 시:** 429 오류를 분당/일일 한도로 구분해 안내합니다.

## 4. 언제 무엇을 쓰나

| 상황 | 권장 |
|---|---|
| 코드 수정 후 회귀 확인, 반복 실험 | 오프라인 |
| 색이 분명한 물체만 있는 장면 (baseline, crowded3, crowded20) | 오프라인으로 충분 |
| 회색 인형, 쌓이거나 가려진 물체 (crowded5 인형, stacked5 아래, occluded) | Gemini |
| 시연, 자유로운 문장 요청 | Gemini |
| 한도 소진 | 오프라인 또는 저장된 응답 재생 (`--backend gemini_replay`, `vision_bench --replay`) |

## 5. 실행 방법

```powershell
# 실험 도구
python -m src.experiments.pick_bench --backend opencv --multistep
python -m src.experiments.pick_bench --backend gemini --multistep --tasks crowded5:3
python -m src.experiments.pick_bench --backend gemini_replay --multistep   # API 호출 없음

# 웹 대시보드: Gemini 버튼을 쓰려면 키를 환경변수로 넣고 실행
$env:GEMINI_API_KEY = "<키>"        # .env 값을 넣되 코드·저장소에 커밋하지 않음
python -m src.web                   # http://localhost:8765
```

서버가 키 없이 실행되면 Gemini 버튼이 잠기고 "서버에 GEMINI_API_KEY가 없어 Offline만 사용할 수 있습니다."가 표시됩니다. 키를 넣고 서버를 다시 실행한 뒤 페이지를 새로고침하세요.

## 관련 문서
- [week3_report.md](week3_report.md): 2.3절 인식 벤치마크, 2.4~2.5절 집기 실험
- [vision_and_kinematics.md](vision_and_kinematics.md): 깊이 기반 자세 추정
