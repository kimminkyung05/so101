# 평가 메트릭 정의와 로그 형식

대상 독자: 모델을 평가하거나 결과를 인용하는 팀원.

모든 모델은 같은 장면 목록, 종료 예산, 판정 코드를 씁니다. 메트릭은 저장된 로그에서 다시 계산할 수 있습니다.

## 1. 한눈에 보기

| 메트릭 | 구분 | 출처 | 상태 |
|---|---|---|---|
| **Task Success Rate (Task SR)** | 주 메트릭 | CLARO 4.2절 | 구현 |
| Grasping SR (전체 인형 / 목표 인형) | 보조 | CLARO 4.2절 | 계산 코드 있음, 이벤트 판정 검증 전이라 **`null`** |
| Action Steps | 보조 | CLARO 4.2절 | 밀기 판정이 없어 **`null`** |
| Retrieval Action Steps (성공 에피소드의 평균 행동 수) | 보조 | Mechanical Search VI-C절 | 밀기 판정이 없어 **`null`** |
| 목표 가시성 | 장면 메타데이터 | CLARO 4.2절 | 구현 |
| 가림 난도 | 장면 메타데이터 | LIBERO-Occ 2.2절, 부록 A | 구현 |
| 선택·들기·운반 단계 성공, 실패 유형 | 진단 | **자체 추가** | 구현 |
| 다른 인형 배출, 목표 낙하, 시간 초과, 모델 오류 | 진단 | **자체 추가** | 구현 |
| 시뮬레이션 시간, 벽시계 시간, 추론 지연 | 진단 | **자체 추가** | 구현 |
| 접근성 | 미정 | 조사 필요 | 정의 전 (7절) |

CLARO의 Grounding SR은 목표를 분할 마스크로 찾은 비율입니다. VLA는 마스크를 출력하지 않아 쓰지 않습니다.

출처:

- **CLARO**: Section 4.2 Evaluation Metrics, Supp. 7.4. <https://arxiv.org/html/2610.24016v3>
- **LIBERO-Occ**: Section 2.2 Benchmark Characterization, Appendix A.1. <https://arxiv.org/html/2606.10862v2>
- **Mechanical Search**: Section VI-C Evaluation Metrics. <https://goldberg.berkeley.edu/pubs/2019-ICRA-Mechanical-Search-final.pdf>

## 2. 주 메트릭: Task Success Rate

| 항목 | 내용 |
|---|---|
| 원래 정의 (CLARO 4.2) | "fraction of episodes in which the target is grasped and placed in a receptacle basket" |
| 분자 | 지정한 목표 인형을 배출구에 정상적으로 놓은 에피소드 수 |
| 분모 | 평가 목록의 전체 에피소드 수. 시간 초과와 제어 실패도 포함 |
| 집계 | 에피소드마다 0 또는 1, 전체와 난도별 비율. 항상 성공 수/시행 수를 함께 표시 |
| 우리 태스크에 맞춘 수정 | 바구니 대신 배출구를 쓰고, "놓았다"를 아래 운영 정의로 구체화 |

### 성공률을 내는 조건

**유효한 평가 에피소드를 실행했는지**로만 정합니다. 체크포인트를 얼마나 학습했는지는 조건이 아닙니다.

유효한 평가 에피소드는 모든 모델에 공통인 예산(40초, 그리퍼 닫기 5회)을 그대로 두고 판정기가 끝낼 때까지 실행한 에피소드입니다. 다음 경우에만 `null`이고, `invalid_reason`에 이유를 적습니다.

| `null`인 경우 | 이유 |
|---|---|
| 연결 검증(`purpose: connection_check`), 예: 단계 D | 제한 시간을 3초로 줄여 성공할 기회가 없음 |
| 인프라 오류로 중단된 실행(`complete: false`) | 남은 에피소드의 결과를 알 수 없음 |
| 실행한 에피소드가 없음 | 값이 없음 |

목록의 일부만 실행하면(`--limit`) 값은 나오지만 "Partial list"로 표시합니다. 전체 평가와 비교하지 않습니다.

### 무엇을 평가했는지: 체크포인트 구분

모든 결과에 `policy_kind`와 학습 스텝 수(`trained_steps`)를 표시합니다. 같은 Task SR이라도 뜻이 다르므로 항상 함께 인용합니다.

| `policy_kind` | 뜻 | 인용할 때 |
|---|---|---|
| `pretrained_base` | 공식 사전학습 가중치. 우리 태스크로 미세조정하지 않음 | 현재 평가할 수 없음 (아래) |
| `finetuned_smoke` | 2스텝 smoke test 체크포인트 | 측정값은 유효하지만 **본 미세조정의 성능이 아님** |
| `finetuned` | 본 미세조정 체크포인트 | 모델 성능. 학습 도중의 체크포인트일 수 있으므로 스텝 수를 함께 적음 |
| `tiny_random` | 작은 무작위 신경망 | VLA 결과가 아님 |
| `dummy`, `oracle` | 정지 정책, 정답 좌표를 읽는 스크립트 | VLA 결과가 아님 |
| `unknown` | 학습 기록이 없는 체크포인트 | 출처를 확인하기 전에는 인용하지 않음 |

사전학습 가중치는 단계 C(관찰 하나 추론)까지만 실행합니다. 우리 로봇의 상태·행동 정규화 통계가 없어 출력을 관절 목표(rad)로 바꿀 근거가 없습니다. 임의로 변환해 구동하면 모델이 아니라 변환 방식을 재게 됩니다. 그래서 사전학습 모델의 Task SR은 "0%"가 아니라 "유효한 평가 에피소드 없음"입니다.

### 오류 처리

| 오류 | 예 | 처리 |
|---|---|---|
| 모델 오류 | 추론 중 예외, 잘못된 모양의 출력, NaN 행동 | 그 에피소드를 **실패로 채점**하고 계속 (`model_error`, `control_failure`). 분모에서 빼지 않음 |
| 인프라 오류 | 연결 끊김, 서버 종료 | 실행 전체를 중단하고 `complete: false`. 모델의 실패로 세지 않으며 성공률은 `null`. 끝난 에피소드의 로그는 보존 |

### 성공의 운영 정의 (자체 정의)

논문에는 아래와 같은 세부 수치가 없습니다. 모든 값은 [configs/env.real_setup.toml](../configs/env.real_setup.toml)에서 관리하는 **개발용 기본값이며, 팀에서 확정하지 않았습니다.**

아래 조건을 **모두 만족한 상태가 이어져야** 성공입니다.

| 조건 | 설정 | 현재 값 |
|---|---|---|
| 목표 중심의 수평 위치가 배출구 안쪽 경계 안 | `bin.center`, `bin.half` | 10 × 9 cm |
| 목표 중심이 배출구 벽보다 낮음 | `bin.wall_height` | 4 cm |
| 그리퍼 두 턱 모두 목표와 접촉 없음 | 설정값 없음 | 접촉 0 |
| 목표의 속도가 기준보다 느림 | `success.max_speed` | 0.05 m/s |
| 위 상태를 유지한 시간 | `success.place_hold` | 1.0초 |
| 다른 인형이 배출구 안에 없음 | 위 경계와 같음 | 0개 |

그래서 다음은 성공이 아닙니다.

- **다른 인형 배출:** `wrong_object_delivered`로 끝납니다. 목표와 다른 인형이 함께 떨어진 경우도 같습니다.
- **목표를 잡은 채 배출구 위에 머무르기**
- **목표가 배출 영역을 잠시 통과하기**

종료 예산도 모든 모델에 같습니다. 시뮬레이션 시간 40초(`time_limit`)와 그리퍼 닫기 5회(`max_grasp_attempts`)입니다. CLARO의 예산은 에피소드당 조작 행동 10회라서 서로 다릅니다.

## 3. 보조 메트릭

세 메트릭은 현재 모두 `supported: false`, `value: null`입니다. 추정한 숫자를 넣지 않습니다.

VLA는 관절 목표를 초당 20번 내보냅니다. "잡기"나 "밀기"를 하나씩 호출하는 CLARO, Mechanical Search와 달리 한 번의 행동이 어디까지인지 따로 정해야 합니다. 다음 값은 **grasp/push 횟수를 대신할 수 없습니다.**

- VLA 추론 횟수, action chunk 수, `env.step` 횟수

### Grasping SR

| 항목 | 내용 |
|---|---|
| 원래 정의 (CLARO 4.2) | "the ratio of successful to attempted grasps, averaged over all episodes" |
| 값 | 에피소드마다 (성공 파지 수 / 파지 시도 수)를 구한 뒤, 에피소드끼리 평균 |
| `all_dolls` | 어느 인형을 잡았든 모든 시도 |
| `target_doll` | 목표 인형을 잡은 시도만. 아무것도 잡지 못한 시도는 대상을 알 수 없어 여기에 넣지 않음. 그래서 허공을 잡은 실패는 `all_dolls`에만 나타남 |
| 시도가 0인 에피소드 | 비율이 `null`이며 평균에서 제외. `episodes_with_attempts`와 `episodes_without_attempts`를 함께 보고. CLARO에는 이 경우의 규칙이 없음 (자체 규칙) |
| `pooled` | 모든 에피소드의 성공 수 합 / 시도 수 합. CLARO 정의가 아니므로 **별도 이름**으로만 표시 |

**시도와 성공의 운영 정의 (자체 정의, 후보).** `configs/env.real_setup.toml`의 `[grasp_events]`에 있습니다.

- **시도 한 번 = 그리퍼 닫기 한 번.** 닫기 명령이 임계값을 넘을 때 시작하고 다시 열 때 끝납니다. 닫은 채 여러 번 접촉해도 한 번입니다. 허공에서 닫아도 실패한 시도로 남깁니다.
- **성공 = 두 턱이 잡은 인형이 처음 높이보다 4cm 넘게 올라간 상태를 0.5초 유지.** 4cm와 0.5초는 논문 값이 아닌 개발용 기본값입니다.
- **대상 = 그 시도에서 두 턱이 처음 함께 잡은 인형.**

### Action Steps

| 항목 | 내용 |
|---|---|
| 원래 정의 (CLARO 4.2) | "average manipulation actions (grasp + push) per episode" |
| 값 | (파지 시도 + 밀기) 수의 에피소드 평균. 실패한 시도도 포함 |
| 현재 상태 | **밀기 판정이 없어 `null`.** 로그의 `pushes`도 0이 아니라 `null`입니다. 밀기를 관찰해서 0번이었다는 뜻이 아닙니다 |
| 중복 방지 (밀기를 구현할 때 적용) | 그리퍼가 닫힌 동안 생긴 이웃 인형의 이동은 그 파지 시도에 포함하고 밀기로 다시 세지 않음 |

### Retrieval Action Steps

| 항목 | 내용 |
|---|---|
| 원래 정의 (Mechanical Search VI-C) | "the mean number of actions taken to successfully extract the target object" |
| 값 | **성공 에피소드만**의 행동 수 평균. 원 논문의 흡착 파지는 우리 로봇에 없어 grasp와 push만 셈 |
| 보고 방법 | 반드시 Task SR, 성공 에피소드 수와 함께. 성공이 0건이면 `null` |
| 실패 에피소드 | 평균에는 넣지 않지만 시도 기록은 원시 로그에 그대로 남음 |

### 활성화 조건 (다음 단계)

1. 밀기의 시작과 끝을 물리 신호로 정의합니다.
2. 영상을 보고 사람이 센 파지·밀기 횟수와 비교합니다. 정책 종류가 달라도 맞는지 확인합니다.
3. 필요한 일치 수준은 비교 전에 팀이 정합니다. **현재 미정입니다.**
4. 통과하면 `grasp_events.validated`를 `true`로 바꿉니다. Grasping SR은 파지 검증만으로, 나머지 둘은 밀기까지 검증한 뒤 켭니다.

## 4. 가시성 (장면 메타데이터, 성능 지표 아님)

| 항목 | 내용 |
|---|---|
| 원래 정의 (CLARO 4.2) | "the ratio of the target's visible pixel area in the scene to its area in isolation" |
| 분자 | 현재 장면에서 목표로 보이는 픽셀 수 |
| 분모 | 같은 카메라, 같은 목표 자세에서 **목표만** 그렸을 때의 픽셀 수. 로봇, 트레이, 다른 인형은 모두 제외 |
| 측정 시점 | 에피소드 초기 상태 |
| 우리 태스크에 맞춘 수정 | 카메라 두 대(`external`, `wrist`)를 따로 저장하고, 화면 밖인 경우를 상태로 구분 |

| `status` | 의미 | `visibility` |
|---|---|---|
| `ok` | 목표만 그렸을 때 전체가 화면 안에 있음 | 0–1. 완전히 가려지면 0 |
| `cut_by_image_border` | 목표만 그려도 화면 가장자리에 닿음 | 화면 안에 들어온 부분만의 비율 |
| `not_in_view` | 분모가 0. 화면 밖이거나 1픽셀보다 작음 | `null` (0으로 바꾸지 않음) |
| `render_failed` | 렌더링 자체가 실패함 | `null` |

- 현재 장면 목록에서는 손목 카메라가 시작 자세에서 목표를 보지 못해 `wrist`가 모두 `not_in_view`입니다. 팔이 다가가면 보입니다.
- 물리 상태의 복사본에서 측정하므로 시뮬레이션 결과가 바뀌지 않습니다.
- 정답 마스크, 가시성, 물체 좌표는 평가기만 씁니다. 정책이 받는 것은 카메라 영상, 관절 상태, 지시문뿐입니다. `oracle`만 예외이며 결과에 `privileged_input: true`로 표시됩니다.

**CLARO의 40% 기준은 쓰지 않습니다.** 그 값은 CLARO 환경에서 GraspGen만 쓴 200개 장면으로 맞춘 것입니다(Supp. 7.4). 우리 환경의 난도 경계나, 직접 잡을지 방해물을 치울지 정하는 임계값으로 바로 쓸 수 없습니다.

## 5. 가림 난도

> 이전 대화에서 나온 70%·40% 경계, 인형 3·6·9개, 40·120회 시행은 **논문의 기준이 아닙니다.** 이 문서와 설정에서 쓰지 않습니다. 장면 수준별 인형 수(1, 3, 6, 11개, 4~10개)도 자체 선택입니다.

가림 점수는 `S = 1 − 가시성(external)`입니다. LIBERO-Occ의 `S_occ = (A_full − A_visible) / A_full`과 식은 같지만 재는 방식이 다릅니다.

| | LIBERO-Occ | 우리 |
|---|---|---|
| `A_full` | 가림 물체를 넣기 전 **원래 장면**에서의 목표 면적 | **목표만** 그린 면적 (CLARO 방식) |
| 가림의 원인 | 추가로 배치한 가림 물체 | 쌓인 인형, 트레이 벽, 로봇 등 모든 물체 |
| 대상 | 조작 물체, 놓을 곳, 둘 다 | 목표 인형만 |
| 가리지 않은 장면 | 없음 (모두 가려진 태스크) | 있음. `none`으로 따로 분류 |
| 경계 | 스위트별 사분위수 | train의 가려진 에피소드에서 구한 사분위수 하나 |

| 난도 | 조건 |
|---|---|
| `none` | S = 0 (자체 추가) |
| `light` | 0 < S ≤ Q1 (하위 25%) |
| `medium` | Q1 < S ≤ Q3 (중간 50%) |
| `heavy` | S > Q3 (상위 25%) |
| `unmeasured` | external의 상태가 `ok`가 아님 (자체 추가) |

현재 경계는 **Q1 = 0.0806, Q3 = 0.4423**입니다(v1은 0.0162, 0.2287, 옛 환경은 0.0215, 0.2236). 처음의 train 100개 중 가려진 66개에서 구했고, 장면을 늘린 뒤에도 그대로 씁니다. 값과 분류 결과는 `configs/scenes/pdf_real_setup_v2/*.json`에 저장되어 있습니다.

| 분할 | none | light | medium | heavy | unmeasured |
|---|---|---|---|---|---|
| train | 34 | 17 | 32 | 17 | 0 |
| val | 7 | 10 | 8 | 5 | 0 |
| test | 19 | 8 | 14 | 9 | 0 |

**우리 `heavy`는 상대적인 이름입니다.** 목표가 약 44%만 넘게 가려져도 `heavy`입니다. LIBERO-Occ의 Q3는 스위트에 따라 0.80–0.89라서, 두 연구의 난도별 성공률을 직접 비교할 수 없습니다.

경계는 모델 성공률과 무관하게 정했고 모든 모델에 똑같이 적용합니다. 결과를 본 뒤 바꾸지 않습니다. val과 test의 비율은 경계를 train에서 구했으므로 정확히 25/50/25가 아닙니다. 장면을 다시 만들 때만 `scripts/make_scenes.py`가 새로 계산합니다.

## 6. 로그 형식 (`schema_version` 3)

실행 하나, 모델 하나가 폴더 하나입니다(`results/<실행ID>/<모델명>/`). 이전 schema의 결과는 `metrics.py`가 거부하므로 다시 평가해야 합니다.

**`results.json`: 실행 정보**

| 필드 | 내용 |
|---|---|
| `complete`, `error`, `episodes_planned`, `episodes_in_split` | 끝까지 실행했는지, 중단 사유, 계획한 수와 분할 전체의 수 |
| `purpose` | `evaluation` 또는 `connection_check`(제한 시간을 줄인 실행) |
| `episode_list_sha256` | 평가한 장면, 초기 자세, 목표 목록의 해시. 같아야 비교 가능 |
| `config` | 종료 예산과 판정 수치 |
| `occlusion_bounds` | 난도 경계 |
| `runtime`, `note`, `split` | 패키지 버전, OS, GPU, Git 커밋, 메모, 분할 |

**`results.json`의 `results[]`: 에피소드별**

| 필드 | 내용 |
|---|---|
| `policy`, `checkpoint`, `settings` | 모델, 체크포인트, 추론 설정(정책 seed 포함) |
| `policy_kind` | 체크포인트 구분. 2절의 표 |
| `scene_id`, `level`, `seed`, `target`, `instruction` | 장면, 장면 seed, 목표, 지시문 |
| `success`, `termination`, `failure_type`, `stages`, `first_picked` | 결과와 진단 |
| `target_dropped` | 들었던 목표를 배출구 밖에서 놓쳤는지 |
| `manipulation` | `grasp_attempts`: 시도마다 `{step, object, success}`. 후보 정의에 따른 기록이며 검증 전. `pushes`: `null` |
| `gripper_closings` | 종료 예산용 횟수 |
| `events` | `{step, type, object}` 목록. 그리퍼 열기·닫기 명령과 두 턱 접촉의 시작·끝. **원시 신호이며 grasp/push가 아님** |
| `visibility`, `occlusion` | 카메라별 가시성과 가림 난도 |
| `sim_time` | 시뮬레이션 시간(초) |
| `wall_time` | 실제 걸린 시간(초). 추론, 렌더링, 영상 저장 포함 |
| `inference` | 모델에 요청할 때마다 `{step, round_trip_s, model_s}`. `model_s`는 모델 서버 안의 시간이고, 차이는 통신 시간 |

**`<장면>_<목표>.npz`: 스텝별 원시 로그**

| 배열 | 행 수 | 내용 |
|---|---|---|
| `state`, `action`, `qpos` | T | 스텝 k에서 정책이 본 관절 상태, 정책이 낸 행동, 전체 시뮬레이션 자세. `qpos[0]`이 초기 상태 |
| `object_pos`, `object_speed`, `jaw_contact`, `gripper_command` | T + 1 | 판정에 쓴 신호. 0행은 리셋 직후 |
| `object_names` | 물체 수 | 물체 축의 순서 |

oracle 버전 2의 결과에는 `segments`(집어 놓기 구간별 이유, 전후 배치, 결과)와 `give_up_reason`이 더 있습니다. 정답 정보가 들어 있으므로 분석에만 씁니다. 포기한 에피소드(`gave_up`)는 실패로 셉니다. 자세한 내용은 [oracle.md](oracle.md)에 있습니다.

`model_error`로 끝나면 오류 문장을 `model_error`에 저장합니다. `control_failure`로 끝나면 마지막 행동을 실행하지 않으므로 판정 신호도 T행입니다.

### 다시 계산하기

```powershell
.venv\Scripts\python scripts/metrics.py results/<실행ID>/<모델명> [비교할 폴더 ...]
```

npz의 신호를 실행 때와 같은 판정 코드로 다시 채점하고, `results.json`과 다르면 멈춥니다. 여러 실행을 주면 장면 목록, 설정, 난도 경계가 같은지 먼저 확인합니다. 결과는 `metrics.json`에 저장합니다.

## 7. 접근성 (정의 전)

아직 측정하지 않으며, 결과에 접근성 라벨을 넣지 않습니다. 정의할 때 지킬 원칙은 다음과 같습니다.

- **모델이 실패했다는 이유로 접근 불가라고 하지 않습니다.** 접근성은 모델과 무관한 장면의 성질이어야 합니다.
- **경로 탐색 실패와 경로가 없는 것을 구분합니다.** 탐색기가 못 찾은 경우는 "불가능"이 아니라 "찾지 못함(탐색기, 예산)"으로 기록합니다. `oracle`이 파지 계획을 찾지 못한 것도 마찬가지입니다.
- **기하학적 도달 가능성과 물리적 파지 성공을 구분합니다.** 충돌 없이 닿을 수 있어도 미끄러질 수 있고, 이웃을 밀면서 잡을 수도 있습니다.

조사할 것: 선행 연구의 정의, 후보 파지 집합을 만드는 방법, 이웃 인형을 미는 것을 허용할지 여부.
