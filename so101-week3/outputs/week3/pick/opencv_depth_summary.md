# pick experiments [opencv_depth] 2026-11-19 16:46

| 장면 | 요청 | 대상 | 결과 | 판정 | 배출구 오차 | 다른 물체 | 진단 | 옮긴 방해물 | 안내 메시지 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.5 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| crowded3 | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.1 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 보라색 원통 뽑아줘. | purple_cyl | completed (시도 1) | PASS | 2.3 mm | 무변화 | - | - | 보라 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 주황 공 줘. | orange_ball | completed (시도 1) | PASS | 1.9 mm | 무변화 | - | - | 주황 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 분홍 캡슐 가져다줘. | pink_capsule | failed (시도 1) | FAIL | 110.7 mm | 무변화 | - | - | 주변 물체와 부딪히지 않고 집을 수 있는 방법을 찾지 못해 로봇을 움직이지 않았습니다. 주변 굿즈를 치운 뒤 다시 요청해 주세요. |
| crowded5 | 회색 인형 뽑아줘. | gray_shark | rejected (시도 0) | FAIL | 90.1 mm | 무변화 | - | - | 요청하신 회색 인형 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요. |
| occluded | 초록 굿즈 뽑아줘. | green_cube | failed (시도 1) | FAIL | 99.0 mm | 무변화 | - | - | 주변 물체와 부딪히지 않고 집을 수 있는 방법을 찾지 못해 로봇을 움직이지 않았습니다. 주변 굿즈를 치운 뒤 다시 요청해 주세요. |
| stacked5 | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.2 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| stacked5 | 빨간 굿즈 뽑아줘. | red_cube | rejected (시도 0) | FAIL | 156.5 mm | 무변화 | - | - | 요청하신 빨간 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요. |
