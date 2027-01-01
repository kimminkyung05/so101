# π0.5

대상 독자: π0.5를 학습·평가하는 팀원. 설치·실행 명령은 [저장소 README](../../README.md)에 있습니다.

## 공식 코드 사용

공식 openpi를 `model.toml`의 커밋으로 `.repo/`에 내려받고 **수정하지 않습니다.** 정규화 통계와 학습은 공식 `scripts/compute_norm_stats.py`와 `scripts/train.py`(JAX), 추론은 공식 `create_trained_policy()`를 씁니다. 우리 로봇 설정은 [plush_config.py](plush_config.py)에 있습니다. `requirements.txt`는 openpi의 `uv.lock`을 그대로 내보낸 것입니다.

## 입력과 행동 변환

| 항목 | 공통 환경 | π0.5 |
|---|---|---|
| 외부 카메라 | 640×480 | `base_0_rgb`, 여백을 채워 224×224 |
| 손목 카메라 | 640×480 | `left_wrist_0_rgb`, 같은 방식 |
| 세 번째 카메라 | 없음 | `right_wrist_0_rgb`는 0으로 채우고 마스크 처리 |
| 관절 상태 | 6개 (rad) | 분위수 정규화 후 문장 토큰으로 입력 |
| 행동 | 절대 관절 목표 6개, 20 Hz | 관절 5개는 현재 상태 기준 변화량, 그리퍼는 절댓값 |
| 실행 | n개 실행 후 재관찰 | 50개 예측, 앞 25개(1.25초) 실행 |

## 주의

- LoRA 설정은 openpi의 `pi0_libero_low_mem_finetune` 방식을 π0.5에 적용한 것입니다. openpi가 π0.5용으로 배포한 설정은 아닙니다.
- 공식 문서는 LoRA에 22.5GB 초과를 안내하고 Ubuntu 22.04만 지원합니다. 학습 설정(30,000스텝, 배치 32)은 GPU에서 시험하지 않은 시작값입니다.
- 원본 가중치에는 우리 로봇의 통계가 없어, C단계의 출력은 정규화된 값이며 로봇에 쓸 수 없습니다.
- `--tiny`는 openpi가 디버깅용으로 제공하는 `dummy` 신경망입니다.
