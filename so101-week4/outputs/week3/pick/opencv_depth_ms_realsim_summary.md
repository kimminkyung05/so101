# pick experiments [opencv_depth_ms_realsim] 2026-11-19 17:08

| 장면 | 요청 | 대상 | 결과 | 판정 | 배출구 오차 | 다른 물체 | 진단 | 옮긴 방해물 | 안내 메시지 |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 3.3 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| crowded3 | 파란 굿즈 뽑아줘. | blue_cube | failed (시도 3) | FAIL | 51.0 mm | 이동함 | robot_control | - | 하드웨어 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| crowded5 | 보라색 원통 뽑아줘. | purple_cyl | failed (시도 1) | FAIL | 25.3 mm | 이동함 | robot_control | - | 이동 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| crowded5 | 주황 공 줘. | orange_ball | failed (시도 3) | FAIL | 114.0 mm | 무변화 | robot_control | - | 이동 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| crowded5 | 분홍 캡슐 가져다줘. | pink_capsule | failed (시도 1) | FAIL | 118.2 mm | 이동함 | robot_control | - | 하드웨어 단계에서 문제가 발생했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| crowded5 | 회색 인형 뽑아줘. | gray_shark | rejected (시도 0) | FAIL | 90.1 mm | 무변화 | - | - | 요청하신 회색 인형 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요. |
| occluded | 초록 굿즈 뽑아줘. | green_cube | failed (시도 1) | FAIL | 1.5 mm | 이동함 | coordinate_transform | - | 배출구 도착을 확인하지 못해 작업을 실패로 처리했습니다. 로봇을 안전 위치로 복귀시켰습니다. |
| stacked5 | 파란 굿즈 뽑아줘. | blue_cube | completed (시도 1) | PASS | 2.5 mm | 무변화 | - | - | 파란 굿즈를 배출구로 옮겼습니다. |
| stacked5 | 빨간 굿즈 뽑아줘. | red_cube | rejected (시도 0) | FAIL | 156.5 mm | 무변화 | - | - | 요청하신 빨간 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요. |
