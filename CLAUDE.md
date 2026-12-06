# CLAUDE.md

코딩 에이전트(Claude Code 등)가 이 저장소에서 작업할 때 따르는 가이드. 사람 팀원도 같은 규칙을 따른다.

## 프로젝트 개요

- **FaceCheck**: 일반 노트북 웹캠(RGB)만으로 진짜 얼굴(Real) vs 사진·화면 속 얼굴(Spoof)을 구분하는 이진 분류기 + 로컬 데모 앱
- 대학 딥러닝 수업 팀 프로젝트 (팀원: 이동규 @leedongkyu0908-ai, 정민수 @MindoolGi)
- 일정: 12/7 최종발표·데모 (12/14에서 앞당겨짐, 즉석 촬영 영상 입력 → 분류 결과)
- 상세 배경·실험 설계는 [README.md](README.md) 참고

## 폴더 구조

```
app/            # Streamlit 데모 앱 (영상 업로드 탭 / 실시간 웹캠 탭)
data/           # 원본 영상·크롭 이미지 — git 제외, 커밋 금지
docs/           # devlog.md(진행 기록), 발표 자료
experiments/    # 실험 1개 = 폴더 1개 (config.yaml, metrics.json, curves.png, notes.md)
notebooks/      # 탐색·시각화용 노트북
scripts/        # 전처리 등 단발성 스크립트
src/facecheck/  # 공용 코드 (데이터셋, 모델, 학습, 평가)
```

## 기술 스택

- Python 3.10+, PyTorch / torchvision
- 얼굴 검출: OpenCV 내장 YuNet (`src/facecheck/face.py`, 전처리·데모 앱 공용)
- 해석: grad-cam
- 데모 UI: Streamlit (로컬 실행, 웹캠은 `cv2.VideoCapture`로 직접 읽음)
- 학습: Colab 또는 로컬 / 추론: 로컬 CPU 실시간 목표 (MobileNetV3 우선)

## 명령어

```bash
pip install -r requirements.txt
python scripts/extract_faces.py   # data/raw 영상 → data/crops 얼굴 크롭 + index.csv
python scripts/train.py --config experiments/configs/<이름>.yaml          # LOPO 학습·평가
python scripts/rescore.py experiments/<폴더>                              # 교차 검증 기준점 재채점
python scripts/gradcam.py experiments/<폴더>                              # Grad-CAM 평균 히트맵
python scripts/train_final.py --config <yaml> --threshold-from experiments/<폴더>   # 데모 모델
streamlit run app/main.py         # 수집 / 데모 앱
pytest                            # 단위 테스트
```

## 협업 규칙 (반드시 준수)

1. **이슈**: 작업 시작 전 GitHub 이슈 생성 (목적, 할 일 체크리스트, 담당자, 라벨, 마일스톤)
   - 라벨: `data` / `model` / `experiment` / `app` / `docs` / `chore`
   - 템플릿: `.github/ISSUE_TEMPLATE/` (작업 / 실험)
2. **브랜치**: `main` 직접 커밋 금지. `종류/이슈번호-설명` (예: `feat/12-face-crop`, `exp/15-resnet-finetune`, `docs/20-readme`)
3. **커밋**: 작은 단위, Conventional Commits 형식의 **한국어** 메시지 (예: `feat: 영상에서 얼굴 크롭 후 프레임 추출 스크립트 추가`)
4. **PR**: `.github/PULL_REQUEST_TEMPLATE.md` 양식 사용 (Closes #번호, 변경 내용, 실행 방법, 실험 결과, 리뷰 요청 사항). 리뷰어로 다른 팀원 지정
5. **머지 시**: `docs/devlog.md`에 `| 날짜 | 작업 내용 | 담당자 | PR 링크 |` 한 줄 추가 (머지 전에 PR 브랜치에 포함시켜 main 직접 커밋을 피함)
6. **확인 필수**: push, PR 생성, 머지, 저장소 설정 변경 등 되돌리기 어려운 작업은 실행 전에 사용자에게 확인받는다

## 코드 규칙

- 코드 주석·docstring은 **한국어**로 작성 (과제 필수 요건)
- 경로·하이퍼파라미터는 하드코딩하지 말고 config(yaml) 또는 CLI 인자로 받는다
- 재현성: seed 고정, 사용한 config를 결과와 함께 저장

## 데이터 규칙 (개인정보)

- 얼굴 이미지·영상·인물 매핑표는 **절대 커밋하지 않는다** (`data/`, `*.mp4` 등은 `.gitignore`)
- 인물은 실명 대신 익명 ID(`p01`, `p02` …) 사용
- **지름길 학습 차단**: Real·Spoof 모두 동일한 방식으로 얼굴 크롭, 화면 테두리 등 배경 단서 제거
- **분할**: 사람 단위로 train/val/test 분리 (누수 방지), 위조 기기 1종(예: tablet)은 테스트 전용

## 실험 규칙

- 모든 실험은 `experiments/<날짜>_<이슈번호>_<이름>/`에 config와 결과를 기록 ([experiments/README.md](experiments/README.md))
- 평가 지표: Accuracy, F1, ROC-AUC + 미학습 인물 / 미학습 위조 기기 일반화 성능
- 가중치(`*.pt`, `*.pth`, `*.onnx`)는 커밋하지 않는다
- 결과 요약 표(`experiments/README.md`)에 한 줄씩 추가

## 응답 스타일

- 답변은 한국어로, 간결하고 바로 실행 가능하게
