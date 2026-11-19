# 굿즈·인형 3D 에셋 조사

작성일: 2026-11-19 · 대상: SO-101 MuJoCo 시뮬레이션에 넣을 굿즈·인형 모델

## 결론
- **실제로 불러온 에셋:** Google Scanned Objects(GSO)의 상어 피규어 1개(`Weisshai_Great_White_Shark`). 라이선스는 CC BY 4.0이고, 원본 OBJ 메시와 텍스처를 프로젝트에 포함했습니다(`models/goods/gso_weisshai_shark/`, 출처 표기 파일 포함).
- **외부 에셋이 없어도 동작:** 기본 도형 굿즈(상자·공·원통·캡슐)만으로 모든 실험이 실행됩니다.

## 후보 비교

| 후보 | 라이선스 | 형식 | 내용 | 확인 수준 | 비고 |
|---|---|---|---|---|---|
| **Google Scanned Objects (GSO)** | CC BY 4.0 (출처 표기) | OBJ + MTL + PNG 텍스처, SDF (Gazebo Fuel zip) | 실제 스캔한 생활용품 1,030개(신발, 장난감, 포장 상품 등) | **확인함**: 다운로드한 파일의 헤더·`model.config`에 CC BY 4.0 명시 | 실물 스캔이라 사실적. 일부 상품에 상표가 보일 수 있음(스캔 자체만 CC BY). 원본은 실물 크기라 축소 필요 |
| Meshy 커뮤니티 모델 | 서비스 약관상 CC0라고 소개됨 | OBJ, STL(무료 계정) | AI로 생성한 인형·봉제인형 다수 | **미확인**: 검색 결과 요약만 봄, 약관 원문 확인 필요 | 제3자 캐릭터·상표 권리는 포함되지 않는다고 명시 |
| Sloyd | 모델별 표기(예: CC BY 4.0) | GLB, FBX, OBJ, STL | 장난감 캐릭터 | 검색 결과 기준 | 출처 표기 필요 |
| CGTrader | 대부분 Royalty Free License(상업 라이선스), 일부 무료 | 다양 | 봉제인형·인형 다수 | 검색 결과 기준 | 오픈 라이선스 아님. 목록마다 조건 확인 필요 |
| Sketchfab | 모델별 CC 라이선스 | glTF/OBJ 등 | 테디베어 등 | **미확인** | 모델마다 라이선스가 다름 |
| Objaverse | 객체별 원 저작자 라이선스(혼재) | GLB | 80만 개 이상 | **미확인** (이번 조사에서 확인 못 함) | 라이선스 필터링 필요 |
| YCB Object Set | 확인 필요 | OBJ/PLY 등 | 로봇 파지 벤치마크용 생활용품 | **미확인** | 로봇 연구 표준 세트라 다음 단계 후보 |
| Kenney / Poly Haven | CC0로 알려져 있음 | OBJ/GLB/FBX | 게임·장면 에셋 | **미확인** (이번 검색에서 확인 못 함) | 인형류는 적을 수 있음 |

## 불러온 에셋 상세 (GSO 상어 피규어)

| 항목 | 값 |
|---|---|
| 출처 | https://fuel.gazebosim.org/1.0/GoogleResearch/models/Weisshai_Great_White_Shark |
| 라이선스 | CC BY 4.0, Copyright 2020 Google LLC |
| 원본 | OBJ 2,958개 정점·5,912개 면, 크기 14.4 × 16.7 × 7.5 cm, 텍스처 4096² PNG |
| 프로젝트 반영 | OBJ 원본 그대로 사용, 텍스처는 512²로 축소(8 MB → 130 KB), 불러올 때 0.3배 축소(약 4.3 × 5.0 × 2.2 cm) |
| 물리 | **시각 메시와 충돌 형상 분리.** 보이는 것은 메시(충돌 없음), 물리는 같은 메시의 **볼록 껍질**(숨김, 질량 30 g). 상자 방식도 `MESH_ASSETS[...]["collision"]="box"`로 선택 가능 |
| 코드 | `src/simulation/goods.py`의 `MESH_ASSETS`, `build_scene()` |
| 다운로드 처리 | 별도 임시 폴더에 받아 내용(라이선스 헤더, 파일 구성, 크기)을 확인한 뒤 필요한 파일만 복사 |

## MuJoCo에서 메시를 쓸 때 주의점
- **충돌 형상:** MuJoCo는 메시 충돌에 볼록 껍질을 씁니다. 처음에는 인형 전체를 감싸는 상자를 썼는데, 상자(4.3 × 5.0 cm)가 보이는 몸통(약 4.8 × 2.0 cm)보다 훨씬 넓어서 집게가 보이지 않는 상자에 부딪혔습니다(Gemini 실측에서 확인). 그래서 **볼록 껍질**로 바꿨고, 이후 실측에서 성공했습니다. 오목한 부분(지느러미 사이 등)은 껍질이 채우므로, 그 안쪽을 잡는 파지는 여전히 계획되지 않습니다. 더 정밀하게 하려면 볼록 분해(V-HACD/CoACD)가 필요합니다.
- **크기와 원점:** 스캔 에셋은 실물 크기·임의 원점이라 축소 비율과 원점 보정이 필요합니다(`MESH_ASSETS`의 bbox 값으로 보정).
- **오프라인 탐지 불가:** 회색처럼 채도가 낮은 굿즈는 OpenCV 색상 탐지로 찾을 수 없습니다. 이번 실험에서도 오프라인은 상어를 찾지 못했고, Gemini는 찾았습니다.
- **용량:** 큰 텍스처는 저장소 용량을 늘리므로 축소해서 넣었습니다.

## 다음 단계
1. YCB 세트와 GSO에서 봉제인형·피규어 3~5개를 더 골라 라이선스를 확인한 뒤 추가
2. 실물 SO-101로 실제 굿즈를 스캔(사진 측량)해 시뮬레이션과 실물을 같은 모델로 맞추기

## 참고한 출처
- [Scanned Objects by Google Research (Google Research 블로그)](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
- [Google Scanned Objects 논문 (arXiv 2204.11918)](https://arxiv.org/abs/2204.11918v1)
- [GSO Hugging Face 미러 (라이선스·내용 설명)](https://huggingface.co/datasets/cfahlgren1/objects)
- [Meshy 인형 모델 태그 페이지](https://www.meshy.ai/tags/doll)
- [Sloyd 무료 장난감 캐릭터 예](https://www.sloyd.ai/free-3d-models/model/toycharacter-tl1lpa54)
- [CGTrader 무료 인형 모델 예](https://www.cgtrader.com/free-3d-models/character/other/doll-girl-toy)
- [Sketchfab 테디베어 모델 예](https://sketchfab.com/3d-models/3d-model-of-a-teddy-bear-plush-bear-e2968943247e4e7384e1497460d4b363)
