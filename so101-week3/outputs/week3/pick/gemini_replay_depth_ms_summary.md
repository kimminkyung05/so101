# pick experiments [gemini_replay_depth_ms] 2026-11-19 16:48

| 장면 | 요청 | 대상 | 결과 | 판정 | 배출구 오차 | 다른 물체 | 진단 | 옮긴 방해물 | 안내 메시지 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.5 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| crowded3 | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.1 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 보라색 원통 뽑아줘. | purple_cyl | completed (시도 1) | PASS | 2.3 mm | 무변화 | - | - | 보라 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 주황 공 줘. | orange_ball | completed (시도 1) | PASS | 1.9 mm | 무변화 | - | - | 주황 굿즈를 배출구로 옮겼습니다. |
| crowded5 | 분홍 캡슐 가져다줘. | pink_capsule | completed (시도 3) | PASS | 2.7 mm | 무변화 | - | red_cube | 분홍 굿즈를 배출구로 옮겼습니다. (가로막던 빨간 굿즈를 C1로 먼저 옮겼습니다) |
| crowded5 | 회색 인형 뽑아줘. | gray_shark | failed (시도 2) | FAIL | 90.1 mm | 무변화 | grasp_blocked | purple_cyl | 경로 계획 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| occluded | 초록 굿즈 뽑아줘. | green_cube | completed (시도 3) | PASS | 0.8 mm | 무변화 | - | pink_capsule | 초록 굿즈를 배출구로 옮겼습니다. (가로막던 보라 굿즈를 A3로 먼저 옮겼습니다) |
| stacked5 | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 0.2 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| stacked5 | 빨간 굿즈 뽑아줘. | red_cube | completed (시도 3) | PASS | 0.4 mm | 무변화 | - | blue_cube | 빨간 굿즈를 배출구로 옮겼습니다. (가로막던 파란 굿즈를 B3로 먼저 옮겼습니다) |
