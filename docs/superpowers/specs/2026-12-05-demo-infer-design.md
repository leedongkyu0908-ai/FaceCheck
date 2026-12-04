# 데모 앱 추론 화면 설계

- 날짜: 2026-12-05 · 이슈: #19 · 크기: 작은 기능 (사용자와 대화로 확정)

## 목적
교수님 즉석 데모와 동생 리허설에서 실시간 웹캠·업로드 영상으로 Real/Spoof를 판정해 보여 준다.

## 결정 사항 (사용자 승인)
- 데모 페이지에 모드 2개: **실시간 웹캠**(먼저), **영상 업로드**
- **가로 막대**: 기준점(데모 모델의 threshold, 현재 0.123)을 가운데에 두고 왼쪽 REAL(초록)·오른쪽 SPOOF(빨강). 기준점 양쪽을 각각 늘려 표시(p<thr → 0~50%, p≥thr → 50~100%), 원래 점수는 숫자로 함께 표시
- 판정: 실시간은 최근 10프레임 평균, 영상은 2.5fps 샘플 전체 평균 (p ≥ 기준점이면 SPOOF)
- 모델: `models/demo_mobilenet_v3.pt` (`scripts/train_final.py` 출력, 기준점·입력 크기·크롭 범위 포함). 없으면 학습 명령 안내
- 범위 밖: Grad-CAM

## 제약 (학습과 같은 입력)
- YuNet 검출 → 가장 큰 얼굴 → `crop_face(scale=crop_scale, size=256)` → **JPEG 품질 95로 한 번 인코딩·디코딩**(학습 크롭이 jpg 95) → RGB → Resize(input_size) → ImageNet 정규화
- 앱은 localhost 전용, 영상·프레임은 저장하지 않는다

## 접근 (내 판단)
- 순수 로직은 `src/facecheck/infer.py`(테스트), 화면은 `app/views/demo.py`. 막대는 HTML/CSS(라이트·다크 모두 읽히는 Carbon 색)
