# 모델별 환경

대상 독자: VLA 모델을 공통 환경에 연결하는 팀원.

아래 내용은 2026-12-26에 각 공식 저장소의 문서와 의존성 파일에서 확인했습니다. 어디까지 실제로 실행했는지는 [저장소 README의 현재 상태](../README.md#현재-상태)에 있습니다.

## 버전과 가중치

| 모델 | 상태 | 저장소 @ 커밋 | Python | 핵심 버전 | 공식 가중치 |
|---|---|---|---|---|---|
| [SmolVLA](smolvla/README.md) | 구현 완료 | huggingface/lerobot v0.7.1 @ `059f344f98de` | ≥ 3.12 | torch 2.7–2.15, transformers 5.22.x, numpy 2.x | HF `lerobot/smolvla_base` |
| [π0.5](pi05/README.md) | 구현 완료 | Physical-Intelligence/openpi @ `215abfb217db` | ≥ 3.11 | jax 0.5.3 (CUDA 12), torch 2.7.1, transformers 4.53.2, numpy < 2 | `gs://openpi-assets/checkpoints/pi05_base` (12.4 GB) |
| [OpenVLA](openvla/README.md) | 구현 완료 | openvla/openvla @ `c8f03f48af69` | 3.10 | torch 2.2.0, transformers 4.40.1, flash-attn 2.5.5 (선택, 설치하지 않음) | HF `openvla/openvla-7b` (15.1 GB) |
| [OpenVLA-OFT](openvla_oft/README.md) | 구현 완료 | moojink/openvla-oft @ `e4287e94541f` | 3.10 | torch 2.2.0, transformers 전용 포크, flash-attn 2.5.5 (선택, 설치하지 않음) | HF `openvla/openvla-7b` (15.1 GB) |

transformers 버전이 모두 다르고 numpy도 1.x와 2.x로 갈려서, 한 가상환경에 함께 설치할 수 없습니다.

## OS와 GPU: 실행 가능 여부

"공식" 열은 문서에 적힌 값이고, "판단" 열은 그 값으로 추정한 것입니다. 실제로 돌려 확인한 것은 아닙니다. 예외로 SmolVLA는 2026-12-26에 Colab T4에서 배치 4로 2000스텝을 학습했습니다([기록](../docs/experiments/2026-12-26-smolvla.md)). 배치 8은 확인하지 않았습니다. 기계가 읽는 값은 [hardware.toml](hardware.toml)에 있습니다.

| 모델 | 공식: OS | 공식: 추론 VRAM | 공식: 미세조정 VRAM | 판단: Colab T4 (16 GB) | 판단: Colab L4 (24 GB급) | 판단: Colab A100 (40 GB 이상) |
|---|---|---|---|---|---|---|
| SmolVLA | Linux, Windows, macOS 설치 안내 있음 | 수치 없음 | 약 10–16 GB (배치 8) | 빠듯함. 공식 가이드는 T4를 권장하지 않음 | 가능 | 가능 |
| π0.5 | Ubuntu 22.04만 시험, 다른 OS 미지원 | > 8 GB | LoRA > 22.5 GB, 전체 > 70 GB | 추론만 | 추론 가능, LoRA는 빠듯함 | 추론·LoRA 가능 |
| OpenVLA | 명시 없음 | 수치 없음 | LoRA 최소 약 27 GB, 배치 16은 약 72 GB | 확인 필요 | 미세조정 불가 | LoRA 가능 |
| OpenVLA-OFT | 명시 없음 | 약 16 GB (LIBERO), 18 GB (ALOHA) | 배치 1 약 25 GB, 배치 8 약 62 GB | 추론도 빠듯함 | 추론 가능, 미세조정은 부족 | 배치 1 가능 |

- LeRobot 문서는 `pi05` 미세조정을 약 24–40 GB로 안내합니다. LeRobot 구현 기준이라 openpi 수치와 다릅니다.
- PyPI의 기본 PyTorch(Linux)는 NVIDIA 드라이버 580.65 이상이 필요합니다. 파이프라인은 `uv --torch-backend auto`로 드라이버에 맞는 빌드를 고릅니다.
- 이 개발 PC(Windows 11, Intel Arc 내장 그래픽)에서는 시뮬레이터만 쓸 수 있습니다.

## 본 학습 설정

네 모델 모두 **30,000스텝, 배치 32**로 학습합니다. [RoboTwin 2.0](https://arxiv.org/html/2506.18088)의 Pi0 미세조정 설정입니다. 스텝은 가중치를 갱신한 횟수입니다. SmolVLA는 이 설정으로 학습을 마쳤고 π0.5는 학습 중입니다(2027-01-02). 나머지 둘은 GPU에서 시험하지 않았습니다.

| 모델 | 배치 32를 만드는 방법 |
|---|---|
| SmolVLA, π0.5 | 한 번에 32 |
| OpenVLA | 4 × 8번 누적 |
| OpenVLA-OFT | 2 × 16번 누적 |

학습률과 데이터 증강은 각 모델의 공식 방식을 따르므로 서로 다릅니다. 메모리 때문에 배치를 줄이면 결과에 함께 적으세요.

## 모델 하나를 추가하는 방법

`models/<모델>/`에 아래 파일을 두면 `scripts/pipeline.py`가 로컬과 Colab에서 똑같이 실행합니다. 공통 환경은 고치거나 복사하지 않습니다.

| 파일 | 내용 |
|---|---|
| `model.toml` | Python 버전, 공식 가중치와 revision, 학습·스모크·서버 설정 |
| `requirements.txt`, `overrides.txt` | 고정한 버전. 공식 저장소의 커밋은 `model.toml`에 있음 |
| `convert.py <시범> <출력>` | 공통 시범 → 모델 데이터 형식. `--check <데이터>`는 공식 로더로 읽어 형식 확인 |
| `train.py --data --run [--backup] [--smoke] [--fit] [--tiny] --device` | 미세조정과 이어서 학습. 완성된 체크포인트에 `complete` 파일을 남김. `--fit`은 `model.toml`에 `[fit]`이 있는 모델만(현재 SmolVLA) |
| `server.py --checkpoint --port --execute --device` | 전처리, 추론, 행동 변환. 명령줄은 `plushbench.modelside`가 공통으로 처리. `--once`는 관찰 하나만 추론 |
| `README.md` | 입력·행동 변환 설명 |

`plushbench.protocol`은 표준 라이브러리와 numpy만 씁니다. Python 3.10 이상에서 동작합니다.
