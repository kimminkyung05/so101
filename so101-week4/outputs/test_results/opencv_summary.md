# opencv (opencv) - 2026-11-19 17:51

| ID | 배치 | 요청 | 인식(요청색 / 탐지) | 기대 | 결과 | 실행 | 시도 | 배출구 오차 | 판정 |
|---|---|---|---|---|---|---|---|---|---|
| N1 | A | 파란 굿즈 뽑아줘. | blue / red@A2, green@C2, blue@B1 | completed | completed | O | 1 | 0.9 mm | PASS |
| N2 | A | 빨간 굿즈 하나 줘. | red / red@A2, green@C2, blue@B1 | completed | completed | O | 1 | 0.6 mm | PASS |
| N3 | A | 초록색 상자 가져다줘. | green / red@A2, green@C2, blue@B1 | completed | completed | O | 1 | 0.7 mm | PASS |
| N4 | B | 파란 굿즈 뽑아줘. | blue / red@C1, green@B2, blue@A3 | completed | completed | O | 1 | 0.9 mm | PASS |
| N5 | B | 빨간 굿즈 하나 줘. | red / red@C1, green@B2, blue@A3 | completed | completed | O | 1 | 1.0 mm | PASS |
| N6 | B | 초록색 상자 가져다줘. | green / red@C1, green@B2, blue@A3 | completed | completed | O | 1 | 0.8 mm | PASS |
| E1 | A | 노란 굿즈 뽑아줘. | yellow / red@A2, green@C2, blue@B1 | rejected | rejected (not_found) | X | 0 | - | PASS |
| E2 | E2 | 파란 굿즈 뽑아줘. | blue / red@B2, blue@C1, blue@A1 | clarification_needed | clarification_needed (ambiguous) | X | 0 | - | PASS |
| E3 | E3 | 초록색 상자 가져다줘. | green / red@A1, green@outside, blue@B1 | rejected | rejected (out_of_workspace) | X | 0 | - | PASS |
| E4 | A | 파란 굿즈 뽑아줘. | blue / red@A2, green@C2, blue@B1 | failed | failed | O | 3 | - | PASS |
