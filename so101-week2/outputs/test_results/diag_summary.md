# 잘못된 파지 원인 진단 (opencv) - 2026-11-12 04:02

| ID | 유도한 오류 | 기대 진단 | 진단 결과 | 근거 | 결과 | 판정 |
|---|---|---|---|---|---|---|
| D1 | 인식 결과의 색 라벨을 빨강↔파랑으로 뒤바꿈 (모델 오인식 모사) | target_selection | target_selection | 요청 blue인데 실제로는 red 큐브를 선택함 (대상 선택 오류) | failed (시도 1) | PASS |
| D2 | 요청 대상(파랑)의 탐지 좌표만 로봇 쪽(-x)으로 45 mm 이동 (박스/투영 오차 모사) | coordinate_transform | coordinate_transform | 올바른 큐브지만 위치 오차 46 mm (좌표 변환 오류) | failed (시도 3) | PASS |
| D3 | 그리퍼 서보 고착 (닫기 명령 무시, 0.7 rad 유지) | robot_control | robot_control | 인식·좌표는 정상, 로봇 grasp 단계 실패 | failed (시도 3) | PASS |
