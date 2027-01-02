# 밀집 봉제인형 목표 회수: 공통 시뮬레이션과 VLA 비교

자연어로 지정한 인형을 SO-101 로봇팔이 트레이에서 집어 배출구에 놓는 MuJoCo 환경입니다. 여러 VLA 모델을 같은 장면과 조건에서 비교하려고 만들었습니다. 배경과 계획은 [proposal.md](proposal.md)에 있습니다.

인형은 **강체 근사**입니다. 실제 봉제인형의 눌림·변형·얽힘은 재현하지 않으므로, 이 환경의 결과로 그런 성질을 결론지을 수 없습니다.

## 현재 상태

2027-01-02 기준입니다. 설명과 해석은 [주간 보고](docs/meeting-2027-01-02.md)에 있습니다.

| 항목 | 상태 |
|---|---|
| 환경 | `pdf_real_setup_v2`. 실물 작업대 도면의 치수, 3D 봉제인형 모델 12종 (강체) |
| 장면 | train 300, val 46, test 170 에피소드. **test는 아직 쓰지 않음** |
| 시범 | oracle 시범 287개 (싱글 60, 클러스터 227) |
| SmolVLA | 30,000스텝 학습, val **9/46** (싱글 7/10, 클러스터 2/36). [기록](docs/experiments/2027-01-02-smolvla.md). 최종 체크포인트가 남지 않아 재학습 필요 |
| π0.5 | 같은 시범으로 Colab A100에서 학습 중. 성공률 없음 |
| OpenVLA, OpenVLA-OFT | 연결 코드만 있음. 이번 비교에서 제외 |

같은 val에서 oracle은 44/46입니다. 정답 좌표를 쓰므로 VLA와 경쟁하는 점수가 아닙니다.

## 폴더와 문서

| 폴더 | 내용 | Git |
|---|---|---|
| `src/plushbench/` | 공통 환경, oracle, 평가 | 포함 |
| `models/<모델>/` | 모델별 변환, 학습, 추론 서버 | 포함 |
| `scripts/` | 실행 명령 | 포함 |
| `configs/` | 환경, 장면 목록, 저장 경로 | 포함 |
| `tests/`, `assets/` | 자동 테스트, 로봇과 인형 모델 | 포함 |
| `data/`, `runs/`, `weights/` | 시범, 체크포인트, 사전학습 가중치 | 제외 |
| `results/` | 평가 결과. 옛 환경은 `results/old_env/`, 실행 로그는 `results/logs/` | 제외 |

| 알고 싶은 것 | 문서 |
|---|---|
| 환경과 장면 | [real_setup.md](docs/real_setup.md) |
| 성공 판정과 지표 | [metrics.md](docs/metrics.md) |
| oracle | [oracle.md](docs/oracle.md), [실패 분석](docs/oracle_failures.md) (옛 환경) |
| 시범 형식과 선별 | [demonstrations.md](docs/demonstrations.md) |
| 모델별 버전과 GPU | [models/README.md](models/README.md) |
| 실험 기록 | [2027-01-02](docs/experiments/2027-01-02-smolvla.md), [2026-12-26](docs/experiments/2026-12-26-smolvla.md) |
| 회의 보고 | [2027-01-02](docs/meeting-2027-01-02.md), [2026-12-26](docs/meeting-2026-12-26.md) |
| 이전 검증 상태 | [status-2026-12-26.md](docs/status-2026-12-26.md) |

## 공통 환경: PDF 실물 배치

모든 모델의 추론·시범·학습·평가는 기본으로 실물 작업대 도면에 맞춘 `configs/env.real_setup.toml`을 씁니다. 배치, 카메라, 한계는 [docs/real_setup.md](docs/real_setup.md)에 있습니다.

- 2026-12-26 결과는 모두 **옛 환경**(`configs/env.toml`)에서 나왔습니다. 새 결과와 비교하지 마세요.
- 옛 실험을 재현하려면 명령 앞에 `PLUSHBENCH_ENV_CONFIG=configs/env.toml`을 붙입니다 (PowerShell: `$env:PLUSHBENCH_ENV_CONFIG = "configs/env.toml"`).
- 새 환경의 시범·데이터셋·체크포인트는 `<data|runs|backup>/pdf_real_setup_v2/`에 따로 저장됩니다. 다른 환경의 결과 폴더를 `--out`으로 주면 오류로 멈춥니다.

## 설치와 실행

로컬과 Colab은 같은 코드와 명령을 씁니다. 저장 경로만 `configs/paths/`의 설정 파일로 다릅니다.

### 로컬 (Windows PowerShell, 저장소 루트)

[uv](https://docs.astral.sh/uv/)가 필요합니다. Linux에서는 `.venv\Scripts\python` 대신 `.venv/bin/python`을 쓰세요.

```powershell
# 1. 시뮬레이터 (GPU 불필요)
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python scripts/check.py                   # 장면·제어·렌더링·저장 점검 + 가능한 VLA 작업 안내
.venv\Scripts\python scripts/view.py                    # 대화형 뷰어: 슬라이더로 관절 조작
.venv\Scripts\python scripts/view.py --policy oracle_v2 # 대화형 뷰어: 자동 집기 보기
.venv\Scripts\python scripts/evaluate.py --policy hold --split val    # 더미 정책으로 평가 경로만 확인
.venv\Scripts\python -m pytest -q

# 2. 모델 연결 단계 검증 (<모델>: smolvla, pi05, openvla, openvla_oft)
.venv\Scripts\python scripts/stages.py --run-id <실행ID> --models <모델> --device cuda          # 실제 가중치. NVIDIA GPU 필요
.venv\Scripts\python scripts/stages.py --run-id <실행ID> --stages AB --device cpu              # 설치와 데이터 변환만. GPU 불필요
.venv\Scripts\python scripts/stages.py --run-id <실행ID> --device cpu --tiny                   # 작은 무작위 신경망으로 E·D의 코드 경로만 확인

# 3. 본 학습과 val 평가 (NVIDIA GPU 필요): 설치 → 시범 수집 → 변환 → 미세조정 → 평가
.venv\Scripts\python scripts/pipeline.py --model <모델>
```

| 단계 | 내용 |
|---|---|
| A | 모델 전용 가상환경 설치와 import |
| B | 공통 시범을 모델 형식으로 바꾸고 공식 로더로 읽기 |
| C | 공식 가중치를 열고 관찰 하나로 추론. 시뮬레이터에서 구동하지 않음 |
| E | 공식 학습 스크립트로 2스텝 미세조정 |
| D | **연결 검증.** E의 체크포인트로 공통 MuJoCo 환경에서 3초만 폐루프 구동. 제한 시간을 줄인 실행이라 태스크 성능과 무관 |
| R | 요청할 때만(`--stages R`), OpenVLA와 OFT. 학습 중 강제 종료 → 실행 폴더 삭제 → 백업에서 재개 → 중단 없는 학습과 비교 |

로그는 `results/<실행ID>/<모델>/real/`에, 무작위 신경망의 로그는 `dummy/`에 따로 저장됩니다. 전체 상태는 `results/<실행ID>/status.md`에 모입니다. **어느 단계의 성공도 태스크 성공을 뜻하지 않습니다.**

단계마다 `<단계>.json`에 다음을 기록합니다.

| 항목 | 내용 |
|---|---|
| 실행 설정 | 명령, `model.toml` 전체, 공식 학습 스크립트가 실제로 쓴 설정 원본(`E_official_config.*`, `E_train_config.json`) |
| 코드 | 이 저장소의 commit SHA와 커밋하지 않은 변경 여부, 공식 저장소의 커밋 |
| 장치 | GPU 이름, VRAM, 드라이버, OS |
| 패키지 | 모델 환경에 설치된 전체 패키지와 버전(`packages_<sha>.txt`) |
| 가중치 | 출처와 revision. π0.5의 저장소에는 버전이 없어 파일 목록과 체크섬의 해시로 대신함 |
| 추론 시간 | C: 첫 추론과 이후 반복, D: 요청별 시간 |
| GPU 메모리 | `nvidia-smi`의 최댓값(전체 사용량)과, C·E에서는 프레임워크가 직접 잰 최댓값. SmolVLA의 E는 전체 사용량만 |

모델마다 가상환경, 가중치 폴더, 공식 저장소 사본이 따로 있습니다. 설치할 때마다 다른 환경의 패키지 목록을 앞뒤로 비교하고, 달라지면 실패로 처리합니다.

`pipeline.py`는 `--stage setup|data|train|eval`로 한 단계만 실행할 수 있습니다. 경로를 바꾸려면 `configs/paths/local.toml`을 `<이름>.local.toml`로 복사해 `--paths`로 넘기세요. Windows에서 SmolVLA를 학습하려면 LeRobot이 심볼릭 링크를 만들 수 있도록 개발자 모드를 켜야 할 수 있습니다. π0.5의 공식 지원 OS는 Ubuntu 22.04뿐입니다.

### Colab

1. [노트북을 Colab에서 엽니다](https://colab.research.google.com/github/kimminkyung05/so101/blob/main/colab.ipynb). **런타임 → 런타임 유형 변경**에서 GPU를 고릅니다. SmolVLA는 검증과 소규모 학습이면 T4로 되고 본 학습은 L4 이상, 나머지 세 모델은 A100을 권합니다.
2. 첫 셀에서 `REPO_URL`과 `REF`(브랜치 또는 commit SHA)를 정합니다. 기본값은 이 저장소의 `main`입니다. 모델끼리 비교하는 실험은 같은 commit SHA로 고정하세요.
3. 다음 셀에서 `MODEL`을 고르고(SmolVLA부터) 위에서부터 차례로 실행합니다. 결과는 Drive의 `plushbench/`에 저장되고, 단계별 json과 `status.md`에 실제로 실행한 commit SHA가 남습니다.

**시범 10건으로 전체 연결 검증 (성능 평가 아님, [2000스텝 실험](docs/experiments/2026-12-26-smolvla.md)의 재현 명령도 아님):** `python scripts/pipeline.py --model smolvla --paths configs/paths/colab.toml --demo-limit 10`은 시범 생성 → 재생 검증 → 변환 → 실제 가중치 2스텝 학습 → 3초 폐루프까지만 실행합니다. 본 학습용 시범(`demos/train`)에 완료된 에피소드가 있으면 검사한 뒤 복사해 쓰고, 부족한 만큼만 만듭니다. 시범·데이터셋·체크포인트는 `connection_10` 폴더에 따로 저장됩니다. 시범 생성은 중단해도 같은 명령으로 이어집니다. 단, Colab 런타임이 삭제되면 그 안의 시범도 사라집니다.

**시범 10건으로 소규모 학습 (SmolVLA):** 위 명령에 `--fit --out <폴더>`를 더하면 10,000스텝을 실제로 학습하고(`model.toml`의 `[fit]`), 학습에 쓴 장면 10건과 `val` 30건을 원래 종료 조건까지 평가합니다.

**중단된 평가 이어가기:** 같은 `--out` 폴더로 다시 실행하면, 같은 체크포인트와 설정으로 끝낸 에피소드는 그대로 쓰고 나머지만 실행합니다. 이 기능이 생기기 전의 결과 폴더에는 적용되지 않습니다.

로컬에서 고친 코드는 푸시해야 Colab에 반영됩니다. 같은 런타임에서 첫 셀을 다시 실행하면 새 커밋을 받고, 설치한 환경은 그대로 씁니다.

네 모델의 가중치는 모두 공개되어 있어 토큰이 필요 없습니다. 토큰이 필요해지면 Colab의 보안 비밀이나 환경 변수를 쓰고, 코드와 노트북에는 적지 않습니다.

모델별 OS·GPU 요구량은 [models/README.md](models/README.md)에 있습니다.

## 이전 작업

1–4주차 실험(자연어 PickAgent, Gemini 인식, 웹 대시보드, 실물 SO-101 컨트롤러, 주차별 보고서)은 이 프로젝트로 통합하면서 폴더를 제거했습니다. 로봇 모델과 IK만 가져왔고, 나머지는 Git 커밋 `15deaad`에 있습니다. 예를 들어 실물 컨트롤러는 다음 명령으로 꺼낼 수 있습니다.

```powershell
git show 15deaad:so101-week4/src/robot/real_so101.py
```

## 선택 사항 (M0)

| 항목 | 현재 선택 | 확정 여부 |
|---|---|---|
| 로봇 | SO-101 (관절 5개 + 그리퍼), `assets/robotstudio_so101` | **임시.** 실물 로봇 종류는 팀 확인 필요 |
| 시뮬레이터 | MuJoCo 4.0.0, Python 3.12 | **임시.** 팀 공통 시뮬레이터는 미정 |
| 행동 | 절대 관절 목표 6개(rad), 20 Hz, 최대 3 rad/s | 임시. LeRobot의 SO-101과 같은 관절 위치 방식(단위 변환은 모델 서버가 담당) |
| 관찰 | 외부 카메라 + 손목 카메라 RGB 640×480, 관절 상태 6개 | 임시. 실물 카메라는 미정 |
| 그림자·반사 | 끔 | 내장 GPU에서 렌더링이 약 3.4배 빠름. 모든 모델에 동일 |
| GPU | 이 PC에는 NVIDIA GPU가 없음 (Intel Arc 내장) | 학습·추론용 GPU는 미정 |
| 데모 날짜, 실물 포함 여부, 예산 | - | 미정 |

## 평가 조건

모든 수치는 [configs/env.real_setup.toml](configs/env.real_setup.toml)에 있습니다.

- **장면:** 수준 1(1개), 2(떨어진 3개), 3(밀집 6개), 4(쌓인 11개), 5(4~10개, 그중 3~6개를 집게가 놓친 것처럼 한곳에 함께 떨어뜨림). 한 장면에서 목표만 바꾼 지시를 최대 3개 씁니다.
- **분할:** train 300, val 46, test 170 에피소드(2027-01-01에 늘림, 그 전은 100·30·50). 여기에 oracle 버전 비교용 fresh 30건이 따로 있습니다. test는 최종 평가 전까지 쓰지 않습니다. seed와 배치가 겹치지 않으며, 안정화된 물체 자세를 그대로 저장해 복원합니다.
- **주 메트릭:** Task Success Rate. 목표만 배출구 안에 있고, 그리퍼에서 떨어진 상태로 1초 동안 멈춰 있어야 성공입니다. 판정 수치는 확정 전 개발용 기본값입니다.
- **메트릭 정의와 출처:** [docs/metrics.md](docs/metrics.md). Grasping SR, Action Steps, Retrieval Action Steps는 이벤트 판정을 검증할 때까지 `null`입니다.
- **종료 사유:** `success`, `timeout`(40초), `attempt_limit`(그리퍼 닫기 5회 초과), `wrong_object_delivered`, `target_out_of_workspace`, `control_failure`, `model_error`, `gave_up`(oracle만).
- **제한:** 다른 인형을 옆으로 치우는 것은 허용합니다. 바구니 왼쪽의 청록색 표시 구역이 치울 자리입니다(도면에는 없는 추가 항목, 색칠만 한 것이라 물리에는 영향이 없음). 다른 인형을 배출구에 넣으면 실패입니다.

`oracle`과 `oracle_v2`는 시뮬레이터의 정답 좌표를 읽는 디버깅·시범용 스크립트입니다. 센서만 쓰는 정책과 성공률을 비교하면 안 됩니다.

## 저장 형식

`results/<실행ID>/<모델명>/`과 `data/demos/<분할>/`은 형식이 같습니다.

| 파일 | 내용 |
|---|---|
| `results.json` | 설정, 분할, 패키지 버전, GPU, Git 커밋, 에피소드별 결과·이벤트·가시성·시간·체크포인트 |
| `summary.md` | 전체와 난도별 Task SR, 진단 표 |
| `<장면>_<목표>.npz` | 스텝별 `state`, `action`(정책이 낸 원래 값), `qpos`(전체 시뮬레이션 상태), 판정에 쓴 신호 |
| `<장면>_<목표>_<카메라>.mp4` | 스텝 k의 상태에 해당하는 영상이 k번째 프레임 |

전체 필드는 [docs/metrics.md](docs/metrics.md)에 있습니다. 로그에서 메트릭을 다시 계산하거나 모델끼리 비교하려면 `scripts/metrics.py <실행 폴더> ...`를 씁니다.

mp4는 손실 압축이라 색이 평균 약 4/255 다릅니다. 원본 화질이 필요하면 저장된 `qpos`로 다시 렌더링하세요.
