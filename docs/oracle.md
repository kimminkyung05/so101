# oracle: 정답 정보를 쓰는 기준 제어기

대상 독자: 장면, 시범 수집, 학습을 다루는 팀원.

**oracle은 시뮬레이터의 정답 좌표로 움직이는 스크립트입니다. 아래 수치는 VLA 성능이 아니며, VLA 결과와 같은 표에 넣지 않습니다.**

## 결과

같은 장면, 같은 판정, 같은 예산(40초, 그리퍼 닫기 5회)으로 비교했습니다. 장면과 판정 기준은 바꾸지 않았습니다.

| 정책 이름 | 내용 | train 100건 | val 30건 | fresh 30건 |
|---|---|---|---|---|
| `oracle` | 버전 1, 변경 전 기준점 | - | 21/30 | 24/30 |
| `oracle_v2_no_lookahead` | 새 파지 후보와 방해 인형 제거. 모의 실행 없음 | 95/100 | 29/30 | 29/30 |
| `oracle_v2` | 위와 같고, 실행하기 전에 상태의 복사본에서 모의 실행 | 100/100 | 30/30 | 30/30 |

- **train**은 버전 2를 조정한 장면입니다. **val**은 버전 1의 실패 원인을 분석한 장면입니다. 둘 다 처음 보는 장면이 아닙니다.
- **fresh**는 조정을 끝내고 코드를 고정한 뒤 새 seed로 만든 장면에서 실행했습니다. 그 뒤 동점인 인형의 순서가 실행마다 달라지는 버그를 고치고 다시 실행했는데, 30건의 결과가 모두 같았습니다. 셋 중 유일하게 치우치지 않은 비교입니다. 이제 사용했으므로 다음 조정의 검증에는 쓸 수 없습니다.
- **test 50건**은 어떤 정책으로도 실행하지 않았습니다. 최종 평가용이며, 파일이 바뀌면 테스트가 실패하고 oracle 실행은 `--final` 없이는 거부됩니다.
- 100%는 이 시뮬레이터의 강체 인형에 대한 값입니다. `oracle_v2`는 실행할 동작의 결과를 같은 물리 엔진으로 미리 봅니다. 실물에서는 불가능하므로 실제 로봇의 상한으로 해석하지 않습니다.
- `oracle_v2`가 train에서 고른 전략은 바로 회수 76건, 하나를 치운 뒤 회수 19건, 둘을 치운 뒤 회수 5건입니다.

장면별 전후 비교는 [부록](#부록-장면별-비교)에 있습니다. 버전 1은 Git 태그 `oracle-v1`과 `src/plushbench/oracle.py`에 그대로 있고, 실패 분석은 [oracle_failures.md](oracle_failures.md)입니다.

## 동작 순서

1. 팔을 접고 관찰합니다. 팔이 화면을 가리지 않는 자세입니다.
2. 목표를 바로 잡을 수 있는지 확인합니다.
3. 다른 인형이 목표 위에 얹혀 있거나 통과하는 파지가 없으면, 방해하는 인형 하나를 고릅니다.
4. 그 인형을 집어 트레이 오른쪽의 **표시 구역**(청록색)에 놓고, 팔을 접은 뒤 멈춰서 다시 관찰합니다.
5. 2번으로 돌아갑니다. 목표를 배출구에 놓으면 끝납니다.

치울 인형은 목표 위에 얹힌 것이 먼저이고, 그다음은 시험한 파지를 많이 방해한 순서입니다. 표시 구역에서는 다른 인형과 가장 먼 자리에 놓습니다. 파지는 매번 새로 계산하므로, 옮긴 인형이 새 접근을 막는지도 그때 확인됩니다. 밀기는 필요하지 않아 넣지 않았습니다.

| 제한 | 값 |
|---|---|
| 치우는 인형 | 에피소드당 3개, 같은 인형은 한 번만 |
| 같은 인형을 다시 집는 횟수 | 2번. 두 번째에는 다른 파지를 씀 |
| 시간과 닫기 횟수 | 환경의 40초와 5회. 남은 시간이 모자라면 시작하지 않음 |
| 포기 사유(`give_up_reason`) | `no_working_grasp_of_target`, `nothing_in_the_way_can_be_moved`, `clearing_budget_used_up`, `budget_used_up` |

포기는 `gave_up`으로 기록하고 실패로 셉니다.

## 버전 1의 실패 원인별 변경

| 원인 (val 9건) | 변경 |
|---|---|
| 맞닿은 이웃을 함께 잡음 (5) | 다른 인형이 1.5cm 넘게 함께 들리면 옮기지 않고 도로 내려놓음. 이웃과 닿는 파지는 뒤로 미룸 |
| 이웃에 걸려 놓침 (2) | 12개 방향, 위치 4개, 벌림 2개로 후보를 넓히고, 안 되면 이웃을 치움 |
| 위에 다른 인형이 있음 (1) | 위의 인형을 먼저 치움 |
| 벽 옆 인형의 파지 방향이 없음 (1) | 인형의 긴 축을 기준으로 모든 방향을 시도 |

모든 후보는 관절 제한, 도달 가능성, 충돌을 확인합니다. 인형은 마찰로만 들리며, 순간 이동이나 강제 부착은 없습니다.

`oracle_v2`의 모의 실행은 관절에 작은 오차(가로와 높이 약 3mm, 손목 약 3도)를 준 다섯 경우를 모두 통과해야 실행합니다. 오차가 없으면 인형 밑에서 우연히 빠져나오는 파지까지 통과했기 때문입니다. 이 값들은 우리가 정한 것이며 논문의 기준이 아닙니다.

## 사용하는 정답 정보

| 정보 | oracle | VLA에 전달 |
|---|---|---|
| 모든 인형의 정확한 위치, 자세, 이름 | 사용 | 안 함 |
| 접촉과 충돌 | 사용 | 안 함 |
| 물리 모의 실행 | `oracle_v2`만 사용 | 안 함 |
| 카메라 영상, 관절 상태, 지시문 | 지시문의 목표만 사용 | **전달** |

## 남은 실패와 한계

- `oracle_v2`는 160건에서 실패가 없었습니다. 이것이 모든 장면에서 성공한다는 뜻은 아닙니다. 모의 실행이 없는 버전은 train 5건, val 1건, fresh 1건에서 실패했습니다.
- **놓은 인형이 손에 걸림:** L4_s4006 red_bear에서 그리퍼를 열었는데도 인형이 손가락에 얹힌 채 따라왔습니다. 이 버전은 이 상황에서 회복하지 못합니다.
- **시간 부족:** L4_s4008 pink_rabbit은 인형 셋을 치운 뒤 한 번 놓치면 40초 안에 다시 시도할 수 없습니다.
- **강체 근사:** 실제 봉제인형은 눌리고 얽힙니다. 함께 들리는 빈도, 놓을 때 걸리는 빈도, 필요한 치움 횟수는 실물과 다를 수 있습니다.
- **조건의 범위:** 인형은 12종, 최대 11개이고 조명과 카메라는 고정입니다.

## 다시 실행하기

```powershell
.venv\Scripts\python scripts/evaluate.py --policy oracle_v2 --split val --workers 6 --out results/<실행ID>/val/oracle_v2
.venv\Scripts\python scripts/compare_oracles.py results/<실행ID>/val/oracle results/<실행ID>/val/oracle_v2 --out table.md
```

원본 로그는 `results/old_env/20261226_oracle_v2/`(Git 제외)에 있습니다.

## 부록: 장면별 비교

### val

- oracle_scripted: 21/30, 수준 1 3/3, 수준 2 9/9, 수준 3 6/9, 수준 4 3/9
- oracle_v2_no_lookahead: 29/30, 수준 1 3/3, 수준 2 9/9, 수준 3 9/9, 수준 4 8/9
- oracle_v2: 30/30, 수준 1 3/3, 수준 2 9/9, 수준 3 9/9, 수준 4 9/9

| 에피소드 | 가림 | oracle_scripted | oracle_v2_no_lookahead | oracle_v2 |
|---|---|---|---|---|
| L1_s11000 green_frog | none | 성공 10.1초 | 성공 8.0초: 회수 green_frog | 성공 8.0초: 회수 green_frog |
| L1_s11001 orange_duck | none | 성공 9.9초 | 성공 8.0초: 회수 orange_duck | 성공 8.0초: 회수 orange_duck |
| L1_s11002 green_frog | none | 성공 9.9초 | 성공 8.0초: 회수 green_frog | 성공 8.0초: 회수 green_frog |
| L2_s12000 orange_duck | none | 성공 10.1초 | 성공 8.0초: 회수 orange_duck | 성공 8.0초: 회수 orange_duck |
| L2_s12000 blue_bear | none | 성공 10.1초 | 성공 7.9초: 회수 blue_bear | 성공 7.9초: 회수 blue_bear |
| L2_s12000 purple_rabbit | light | 성공 9.9초 | 성공 7.9초: 회수 purple_rabbit | 성공 7.9초: 회수 purple_rabbit |
| L2_s12001 green_frog | none | 성공 9.9초 | 성공 8.0초: 회수 green_frog | 성공 8.0초: 회수 green_frog |
| L2_s12001 orange_frog | none | 성공 10.0초 | 성공 7.9초: 회수 orange_frog | 성공 7.9초: 회수 orange_frog |
| L2_s12001 pink_rabbit | none | 성공 10.1초 | 성공 7.9초: 회수 pink_rabbit | 성공 7.9초: 회수 pink_rabbit |
| L2_s12002 green_frog | none | 성공 9.9초 | 성공 7.9초: 회수 green_frog | 성공 7.9초: 회수 green_frog |
| L2_s12002 white_rabbit | none | 성공 9.9초 | 성공 7.9초: 회수 white_rabbit | 성공 7.9초: 회수 white_rabbit |
| L2_s12002 brown_bear | none | 성공 9.9초 | 성공 7.9초: 회수 brown_bear | 성공 7.9초: 회수 brown_bear |
| L3_s13000 blue_bear | heavy | **실패** timeout 40.0초 | 성공 17.4초: 치움 orange_duck → 회수 blue_bear | 성공 17.4초: 치움 orange_duck → 회수 blue_bear |
| L3_s13000 purple_frog | light | 성공 10.0초 | 성공 7.9초: 회수 purple_frog | 성공 7.9초: 회수 purple_frog |
| L3_s13000 orange_frog | light | 성공 9.9초 | 성공 8.0초: 회수 orange_frog | 성공 8.0초: 회수 orange_frog |
| L3_s13001 brown_bear | medium | **실패** wrong_object_delivered 10.1초 | 성공 17.5초: 치움 white_rabbit → 회수 brown_bear | 성공 17.5초: 치움 white_rabbit → 회수 brown_bear |
| L3_s13001 red_bear | medium | 성공 10.1초 | 성공 17.4초: 치움 white_rabbit → 회수 red_bear | 성공 17.4초: 치움 white_rabbit → 회수 red_bear |
| L3_s13001 green_frog | light | 성공 10.1초 | 성공 8.0초: 회수 green_frog | 성공 8.0초: 회수 green_frog |
| L3_s13002 green_frog | light | 성공 10.0초 | 성공 7.8초: 회수 green_frog | 성공 7.8초: 회수 green_frog |
| L3_s13002 blue_duck | light | 성공 9.8초 | 성공 17.6초: 치움 purple_rabbit → 회수 blue_duck | 성공 8.2초: 회수 blue_duck |
| L3_s13002 purple_rabbit | medium | **실패** timeout 40.0초 | 성공 8.1초: 회수 purple_rabbit | 성공 8.1초: 회수 purple_rabbit |
| L4_s14000 blue_duck | heavy | **실패** wrong_object_delivered 10.1초 | 성공 26.9초: 치움 green_frog → 치움 brown_bear → 회수 blue_duck | 성공 27.0초: 치움 green_frog → 치움 brown_bear → 회수 blue_duck |
| L4_s14000 purple_rabbit | heavy | 성공 9.9초 | 성공 8.0초: 회수 purple_rabbit | 성공 8.0초: 회수 purple_rabbit |
| L4_s14000 orange_duck | medium | **실패** timeout 40.0초 | **실패** clearing_budget_used_up 21.9초: 회수 orange_duck (missed_or_slipped) → 치움 white_rabbit → 회수 orange_duck (missed_or_slipped) | 성공 8.0초: 회수 orange_duck |
| L4_s14001 white_rabbit | heavy | **실패** wrong_object_delivered 15.8초 | 성공 17.4초: 치움 red_bear → 회수 white_rabbit | 성공 17.4초: 치움 red_bear → 회수 white_rabbit |
| L4_s14001 pink_rabbit | heavy | 성공 9.9초 | 성공 17.4초: 치움 orange_frog → 회수 pink_rabbit | 성공 17.4초: 치움 orange_frog → 회수 pink_rabbit |
| L4_s14001 red_bear | light | 성공 9.9초 | 성공 8.0초: 회수 red_bear | 성공 8.0초: 회수 red_bear |
| L4_s14002 blue_duck | heavy | **실패** timeout 40.0초 | 성공 27.0초: 치움 blue_bear → 치움 purple_frog → 회수 blue_duck | 성공 27.0초: 치움 blue_bear → 치움 purple_frog → 회수 blue_duck |
| L4_s14002 red_bear | heavy | **실패** wrong_object_delivered 10.0초 | 성공 36.4초: 치움 white_rabbit → 치움 blue_bear → 치움 purple_frog → 회수 red_bear | 성공 36.4초: 치움 white_rabbit → 치움 blue_bear → 치움 purple_frog → 회수 red_bear |
| L4_s14002 purple_rabbit | heavy | **실패** wrong_object_delivered 10.0초 | 성공 26.9초: 치움 white_duck → 치움 white_rabbit → 회수 purple_rabbit | 성공 27.1초: 치움 white_rabbit → 치움 white_duck → 회수 purple_rabbit |

### fresh

- oracle_scripted: 24/30, 수준 1 3/3, 수준 2 9/9, 수준 3 8/9, 수준 4 4/9
- oracle_v2_no_lookahead: 29/30, 수준 1 3/3, 수준 2 9/9, 수준 3 9/9, 수준 4 8/9
- oracle_v2: 30/30, 수준 1 3/3, 수준 2 9/9, 수준 3 9/9, 수준 4 9/9

| 에피소드 | 가림 | oracle_scripted | oracle_v2_no_lookahead | oracle_v2 |
|---|---|---|---|---|
| L1_s31000 white_duck | none | 성공 9.9초 | 성공 7.9초: 회수 white_duck | 성공 7.9초: 회수 white_duck |
| L1_s31001 pink_rabbit | none | 성공 10.0초 | 성공 8.0초: 회수 pink_rabbit | 성공 8.0초: 회수 pink_rabbit |
| L1_s31002 white_duck | none | 성공 9.9초 | 성공 7.9초: 회수 white_duck | 성공 7.9초: 회수 white_duck |
| L2_s32000 white_rabbit | none | 성공 9.9초 | 성공 7.9초: 회수 white_rabbit | 성공 7.9초: 회수 white_rabbit |
| L2_s32000 red_bear | none | 성공 10.1초 | 성공 7.9초: 회수 red_bear | 성공 7.9초: 회수 red_bear |
| L2_s32000 orange_frog | none | 성공 10.0초 | 성공 8.0초: 회수 orange_frog | 성공 8.0초: 회수 orange_frog |
| L2_s32001 orange_frog | none | 성공 10.0초 | 성공 7.9초: 회수 orange_frog | 성공 7.9초: 회수 orange_frog |
| L2_s32001 green_frog | none | 성공 10.1초 | 성공 7.9초: 회수 green_frog | 성공 7.9초: 회수 green_frog |
| L2_s32001 white_duck | none | 성공 9.9초 | 성공 8.0초: 회수 white_duck | 성공 8.0초: 회수 white_duck |
| L2_s32002 blue_bear | none | 성공 10.0초 | 성공 7.8초: 회수 blue_bear | 성공 7.8초: 회수 blue_bear |
| L2_s32002 orange_frog | none | 성공 10.1초 | 성공 8.0초: 회수 orange_frog | 성공 8.0초: 회수 orange_frog |
| L2_s32002 red_bear | none | 성공 9.9초 | 성공 8.0초: 회수 red_bear | 성공 8.0초: 회수 red_bear |
| L3_s33000 pink_rabbit | light | 성공 9.9초 | 성공 8.0초: 회수 pink_rabbit | 성공 8.0초: 회수 pink_rabbit |
| L3_s33000 white_rabbit | medium | 성공 10.0초 | 성공 8.0초: 회수 white_rabbit | 성공 8.0초: 회수 white_rabbit |
| L3_s33000 blue_bear | medium | 성공 10.0초 | 성공 8.0초: 회수 blue_bear | 성공 8.0초: 회수 blue_bear |
| L3_s33001 pink_rabbit | medium | 성공 10.0초 | 성공 8.0초: 회수 pink_rabbit | 성공 8.0초: 회수 pink_rabbit |
| L3_s33001 red_bear | none | 성공 9.9초 | 성공 8.1초: 회수 red_bear | 성공 8.1초: 회수 red_bear |
| L3_s33001 blue_bear | light | 성공 10.1초 | 성공 8.1초: 회수 blue_bear | 성공 8.1초: 회수 blue_bear |
| L3_s33002 white_rabbit | heavy | **실패** wrong_object_delivered 10.1초 | 성공 17.5초: 치움 purple_frog → 회수 white_rabbit | 성공 17.5초: 치움 purple_frog → 회수 white_rabbit |
| L3_s33002 pink_rabbit | heavy | 성공 10.0초 | 성공 17.4초: 치움 purple_frog → 회수 pink_rabbit | 성공 17.4초: 치움 purple_frog → 회수 pink_rabbit |
| L3_s33002 blue_duck | light | 성공 9.9초 | 성공 8.0초: 회수 blue_duck | 성공 8.0초: 회수 blue_duck |
| L4_s34000 orange_frog | medium | **실패** timeout 40.0초 | **실패** no_working_grasp_of_target 21.9초: 치움 green_frog → 회수 orange_frog (missed_or_slipped) → 회수 orange_frog (missed_or_slipped) | 성공 17.5초: 치움 green_frog → 회수 orange_frog |
| L4_s34000 brown_bear | heavy | **실패** wrong_object_delivered 15.9초 | 성공 17.7초: 치움 purple_frog (placed_outside) → 회수 brown_bear | 성공 26.9초: 치움 white_duck → 치움 purple_frog → 회수 brown_bear |
| L4_s34000 blue_duck | heavy | **실패** timeout 40.0초 | 성공 17.4초: 치움 orange_duck → 회수 blue_duck | 성공 17.6초: 치움 orange_duck → 회수 blue_duck |
| L4_s34001 green_frog | heavy | **실패** timeout 40.0초 | 성공 17.4초: 치움 white_duck → 회수 green_frog | 성공 17.5초: 치움 white_duck → 회수 green_frog |
| L4_s34001 purple_rabbit | heavy | **실패** wrong_object_delivered 10.1초 | 성공 17.5초: 치움 white_rabbit → 회수 purple_rabbit | 성공 17.6초: 치움 white_rabbit → 회수 purple_rabbit |
| L4_s34001 brown_bear | light | 성공 9.9초 | 성공 17.4초: 치움 orange_duck → 회수 brown_bear | 성공 8.0초: 회수 brown_bear |
| L4_s34002 blue_duck | heavy | 성공 10.0초 | 성공 17.4초: 치움 blue_bear → 회수 blue_duck | 성공 17.4초: 치움 blue_bear → 회수 blue_duck |
| L4_s34002 purple_rabbit | medium | 성공 10.0초 | 성공 7.9초: 회수 purple_rabbit | 성공 7.9초: 회수 purple_rabbit |
| L4_s34002 green_frog | medium | 성공 9.9초 | 성공 17.5초: 치움 red_bear → 회수 green_frog | 성공 17.5초: 치움 red_bear → 회수 green_frog |
