# FaceCheck — 일반 웹캠 기반 얼굴 위조 탐지

> 노트북 웹캠(RGB) 한 대만으로 **진짜 얼굴(Real)** 과 **사진·화면 속 얼굴(Spoof)** 을 구분하는 딥러닝 이진 분류기와 로컬 데모 앱

## 한눈에 보기

| 항목 | 결과 |
|---|---|
| 데이터 | 직접 만든 수집 앱으로 **7명**, 얼굴 크롭 **4,583장** (Real 2,625 · 폰 화면 1,007 · 인쇄 사진 951) |
| 평가 | 사람 단위 **LOPO**(한 명씩 빼고 7번) — 매번 학습에 없던 사람으로 테스트 |
| 최고 모델 | MobileNetV3-Small + 얼굴 크기 증강: **AUC 0.947, ACER 0.175** (교차 검증 기준점) |
| 데모 | 노트북 CPU 실시간 웹캠 판정 + 즉석 영상 업로드 판정 + **Grad-CAM 판단 근거** (서버 없음) |
| 저장소 구성 | 파일별 역할과 데이터 흐름 순서는 [Composition.md](Composition.md) |

## 1. 동기

Face ID는 3D 적외선 센서로 위조를 막지만, 대부분의 노트북 웹캠은 RGB 이미지만 제공합니다.
**"RGB만으로도 사진·화면을 들이대는 위조 시도를 막을 수 있을까?"** 를 직접 수집한 데이터와 체계적인 실험으로 검증합니다.

- 시나리오: 노트북 웹캠 로그인 시 폰 화면·인쇄 사진을 들이대는 공격을 차단하는 로컬 앱
- 클래스
  - **Real**: 웹캠 앞 실제 얼굴
  - **Spoof**: 폰 화면, 컬러 인쇄 사진, (선택) 폰 영상 재생
  - 모니터·태블릿은 뺐습니다 (2026-12-02). 화면 계열은 폰, 다른 계열은 인쇄 사진으로 대표합니다.

## 2. 데이터

| 항목 | 내용 |
|---|---|
| 참여자 | 팀원 + 지인 **7명** (촬영 동의 완료, 익명 ID) — 기획 목표 8~10명보다 적음 |
| 기기 | 노트북 웹캠 위주 + 스마트폰 전면 카메라 일부 |
| 분량 | 1인당 Real 약 1분 + 위조 종류별 약 30초 영상 → 초당 2.5프레임 추출 → 크롭 4,583장 |
| 다양화 | 각도·거리·안경/모자, 조명(형광등/어두움), 장소 2~3곳, 화면 밝기 |

**지름길(shortcut) 학습 차단**
- 얼굴 검출 후 Real·Spoof 모두 **동일한 방식으로 크롭** → 화면 테두리 같은 배경 단서 제거
- Real/Spoof를 **같은 장소·조명에서 번갈아 촬영**
- **사람 단위 분할**(train/val/test 간 동일 인물 없음)
- **공격 종류 일반화**: 폰 화면만으로 학습한 모델이 인쇄 사진을 막는지 실험 (학습에 없던 공격 종류)

> ⚠️ 얼굴 데이터는 개인정보이므로 GitHub에 올리지 않습니다 (`data/`는 `.gitignore`). 데이터 배치 방법은 [data/README.md](data/README.md) 참고.

## 3. 실험 설계

| 구분 | 내용 |
|---|---|
| 기준 모델 | 직접 설계한 CNN |
| 비교 모델 | 사전학습 ResNet18, MobileNetV3 (전이학습 vs 파인튜닝 범위) |
| 변인 | 입력 해상도, 얼굴 크롭 범위, 데이터 증강 (blur/압축이 모아레·질감 단서를 지우는지) |
| 평가 | Accuracy, F1, ROC-AUC + 미학습 인물 / 미학습 공격 종류(폰만 학습 → 인쇄 사진) 일반화 성능 |
| 해석 | Grad-CAM으로 화면 테두리가 아닌 얼굴 질감을 보는지 확인 (`scripts/gradcam.py`, 데모 화면) |
| 외부 비교 | 공개 모델(CelebA-Spoof 학습)을 우리 데이터에 적용 — **시간 관계상 진행하지 못함** (향후 과제) |

모든 실험의 설정과 결과는 [experiments/](experiments/)에 기록합니다.

### 결과

처음 보는 사람 7명에 대한 fold 평균, 기준점은 테스트 인물의 정답을 쓰지 않는 **교차 검증 EER 기준점**.
ACER = (가장 나쁜 위조 통과율 APCER + 진짜 거부율 BPCER) / 2, 낮을수록 좋음. 전체 표는 [experiments/README.md](experiments/README.md).

| 모델 | ACER | APCER 폰 / 인쇄 | BPCER | AUC | 비고 |
|---|---|---|---|---|---|
| 자체 CNN (기준) | 0.338 | 0.253 / 0.450 | 0.315 | 0.879 | 사전학습 없음 |
| ResNet18 | 0.256 | 0.330 / 0.051 | 0.137 | 0.927 | MobileNetV3보다 약 3배 느림 |
| MobileNetV3-Small | 0.210 | 0.256 / 0.095 | 0.125 | 0.947 | |
| **MobileNetV3-Small + 크기 증강** | **0.175** | 0.197 / 0.113 | 0.116 | 0.947 | 데모 모델 후보 |
| MobileNetV3 폰만 학습 | 0.247 | 0.337 / **0.361** | 0.134 | 0.967 | 인쇄 사진 = 처음 보는 공격 |

**주요 발견**
1. **사전학습이 크게 도움**: 자체 CNN 대비 ACER 0.338 → 0.210. MobileNetV3가 정확도와 CPU 속도 모두 가장 좋음.
2. **AUC가 높아도 기준점이 틀리면 뚫린다**: 기준점 0.5에서는 폰 위조 44% 통과 → 교차 검증 기준점으로 26%.
3. **처음 보는 폰·공격에 약하다**: a2의 폰 화면은 91% 통과, 폰만 학습하면 인쇄 사진 통과율이 0.10 → 0.36. 위조 기기 다양성이 핵심.
4. **"얼굴이 크면 위조" 지름길 발견**: 위조는 가까이 대야 검출돼 크게 찍혔다. 크기 증강으로 작은 얼굴 오판은 0.16 → 0.06으로 줄었지만 큰 얼굴은 그대로 → 데모의 '너무 가까움' 안내와 '가까이 진짜만' 보강 촬영 모드로 대응.

## 4. 폴더 구조

```
FaceCheck/
├─ app/            # 데모 앱 (웹캠 → 얼굴 크롭 → 추론 → 판정)
├─ data/           # 원본 영상·크롭 이미지 (git 제외)
├─ docs/           # 개발 일지(devlog), 발표 자료
├─ experiments/    # 실험별 config + 결과 기록
├─ notebooks/      # 탐색·시각화용 노트북
├─ scripts/        # 데이터 전처리 등 단발성 스크립트
└─ src/facecheck/  # 공용 코드 (데이터셋, 모델, 학습, 평가)
```

## 5. 설치 및 실행

```bash
# Python 3.10+ 권장
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 데이터 수집 (웹)

```bash
streamlit run app/main.py        # 브라우저에서 http://localhost:8501 이 열림 (이 노트북에서만 접속 가능)
```

화면 규칙(색·글꼴·배치)은 [DESIGN.md](DESIGN.md). 라이트·다크 전환은 오른쪽 위 ⋮ → Settings.


0. **한 사람은 한 노트북에서만 촬영** (다시 찍을 때도 같은 노트북에서 그 사람의 ID로 → 세션 `s2`). 두 노트북에서 찍으면 같은 사람이 `a3`/`b2`로 갈려 사람 단위 분할에 누수가 생깁니다
1. **처음 한 번 촬영자 선택**: 이동규 노트북은 **a**(인물 ID `a1`~`a100`), 정민수 노트북은 **b**(`b1`~`b100`). `data/collector.yaml`에 저장되어 다시 묻지 않고, 두 노트북의 인물 ID가 겹치지 않습니다 (잘못 골랐으면 이 파일을 지우고 다시 실행)
2. **세션 시작**: 인물 ID(자동: `a1`, `a2` …) 확인 후 촬영 동의 체크 → 수집 시작. 같은 사람을 한 번 더 찍으면 세션 번호가 `s2`, `s3`로 자동 증가
3. **촬영 화면** (왼쪽 목록 · 가운데 미리보기 · 오른쪽 다음 촬영): Real 60초 → 폰 화면·인쇄 사진 각 30초. 녹화가 끝나면 다음 항목으로 자동 이동, 왼쪽 목록에서 골라 다시 찍기
   - 녹화 후 "얼굴 1개인 프레임" 비율이 80% 미만이면 다시 찍기를 권합니다
4. **내보내기**: `exports/facecheck_raw_<코드>_<날짜>.zip` 생성 → **Google Drive 비공개 폴더**에 올리고 링크 공유 (메일 첨부는 용량 초과)
5. **받는 쪽**: zip을 저장소의 `data/` 폴더에 풀면 `data/raw/<인물ID>/`로 들어가고, 바로 아래 전처리를 돌리면 됩니다

### 전처리: 영상 → 얼굴 크롭 프레임

```bash
# data/raw/<인물ID>/<real|spoof>_....mp4 를 넣은 뒤 (명명 규칙: data/README.md)
python scripts/extract_faces.py                       # 기본: 초당 2.5장, 크롭 범위 1.0/1.5/2.0, 256px
python scripts/extract_faces.py --fps 3 --ext png     # 옵션 예시 (python scripts/extract_faces.py -h)
```

- 얼굴 검출: OpenCV 내장 **YuNet** (모델은 첫 실행 시 `models/`에 자동 다운로드)
- 출력: `data/crops/s<크롭범위>/<인물ID>/<영상>/f000123.jpg` + 프레임별 메타데이터 `data/crops/index.csv`
- Real·Spoof 모두 같은 규칙으로 크롭하고, 화면 밖으로 나가는 영역은 검은 여백 대신 박스를 안쪽으로 밀어 넣음 (여백이 지름길 단서가 되지 않도록)

### 학습·평가 (사람 단위 LOPO)

```bash
# PyTorch는 CPU 휠로 설치 (GPU 없는 노트북 기준, 처음 한 번)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

python scripts/train.py --config experiments/configs/mobilenet_v3.yaml                       # 전체 학습
python scripts/train.py --config experiments/configs/cnn_baseline.yaml --epochs 1 --max-folds 1   # 시험 실행 (속도 확인)
```

- **평가 방식: 한 명씩 빼고(LOPO)** — 사람 수만큼 반복하며, 매번 한 명을 "처음 보는 사람"으로 테스트하고 나머지로 학습
  - 같은 사람의 여러 ID는 config `merge_people`로 합침 (예: `[[a1, a4], [b1, ..., b8]]`)
  - 얼굴 2개 프레임(`n_faces > 1`)은 제외, 검증(val)은 학습 인물 각 영상의 뒤 20% (epoch 선택에만 사용)
- config 4종 (`experiments/configs/`): `cnn_baseline`(자체 CNN), `mobilenet_v3`, `resnet18`, `mobilenet_v3_phone_only`(폰만 학습 → 인쇄 사진은 학습에 없던 공격으로 테스트)
- 지표: Accuracy, F1, AUC + **APCER**(위조 통과율, 공격 종류별) · **BPCER**(진짜 거부율) · **ACER**(둘의 평균), fold별 값과 평균 ± 표준편차
- **기준점**: 임계값 0.5 결과와 함께, 다른 사람들의 테스트 점수로 정한 EER 기준점(교차 검증 기준점)으로 다시 채점한 결과를 `metrics.json`의 `threshold_oof`에 저장. 이미 끝난 실험은 `python scripts/rescore.py experiments/<폴더>` (출력의 "데모용 기준점"을 데모 앱에 사용)
- 결과: `experiments/<YYYYMMDD_HHMM>_<config이름>/` — 끝나면 [experiments/README.md](experiments/README.md) 표에 붙일 한 줄을 출력
- **Grad-CAM 분석**: `python scripts/gradcam.py experiments/<폴더>` — fold 가중치로 학습에 없던 사람의 크롭을 보고, 종류별 평균 히트맵(`gradcam/mean_cam.png`)과 얼굴 박스 안 비율(`gradcam/gradcam.json`)을 저장 (얼굴이 드러나지 않는 평균만 저장, `--examples N`은 `data/gradcam/`에 예시 저장 → 커밋 금지)
- 속도 (Core Ultra 5 125H, CPU): MobileNetV3 224px 약 80초/epoch → 7명 × 10 epoch 약 1시간 반

### 데모 모델 학습 · 데모 실행

```bash
# 모든 사람 데이터로 데모용 모델 학습 (LOPO 실험의 데모용 기준점을 함께 저장) → models/demo_mobilenet_v3.pt
python scripts/rescore.py experiments/<LOPO 실험 폴더>          # 기준점 계산 (이미 했으면 생략)
python scripts/train_final.py --config experiments/configs/mobilenet_v3.yaml --threshold-from experiments/<LOPO 실험 폴더>

streamlit run app/main.py        # 상단 '데모' 탭
```

- **실시간 웹캠**: '웹캠 켜기' → 얼굴 박스(초록 REAL / 빨강 SPOOF) + 최근 10프레임 평균 판정
- **영상 업로드**: 즉석 촬영 영상 → 초당 2.5장 판정, 프레임별 점수 그래프, 평균 점수로 최종 판정 (영상은 저장하지 않음)
- **판단 근거(Grad-CAM)**: 웹캠 탭의 토글을 켜면 얼굴 크롭 위에 히트맵(빨강 = 판정에 크게 작용), 업로드 탭은 점수가 가장 높은·중간·낮은 프레임의 히트맵
- **가로 막대**: 가운데 점선이 기준점. 왼쪽으로 갈수록 REAL, 오른쪽으로 갈수록 SPOOF (기준점 양쪽을 각각 늘려 표시)
- 입력 처리는 학습과 같음: YuNet 검출 → 크롭 1.5배 256px → JPEG 95 → 224px

### 테스트

```bash
pytest
```


## 6. 데모 앱

**Streamlit** 기반 로컬 웹앱 (서버 불필요, `streamlit run`으로 localhost에서 실행)

| 탭 | 용도 | 동작 |
|---|---|---|
| 실시간 웹캠 | 라이브 시연 | `cv2.VideoCapture`로 로컬 웹캠 직접 읽기 → 얼굴 박스(초록 REAL / 빨강 SPOOF) → 최근 10프레임 평균으로 판정 안정화 → (토글) Grad-CAM |
| 영상 업로드 | 즉석 촬영 영상 | 초당 2.5장 얼굴 크롭·추론 → 시간별 점수 그래프 → 평균으로 최종 판정 → 대표 프레임 Grad-CAM |
| 데이터 수집 | 학습 데이터 촬영 | 촬영 목록(Real 60초 · 폰 30초 · 인쇄 30초) 녹화, 익명 ID, 얼굴 검출 경고, zip 내보내기 |

- 공통 파이프라인: YuNet 얼굴 검출 → 학습과 같은 크롭 → MobileNetV3 추론 → 기준점과 비교해 REAL/SPOOF
- 노트북 CPU에서 실시간 동작, localhost 전용, 업로드 영상은 분석 후 바로 삭제

## 7. 협업 방식

- 작업마다 **이슈 → 브랜치 → PR → 머지** 흐름을 따릅니다. `main` 직접 커밋 금지.
- 브랜치: `feat/12-face-crop`, `exp/15-resnet-finetune`, `docs/20-readme` 처럼 `종류/이슈번호-설명`
- 커밋: [Conventional Commits](https://www.conventionalcommits.org/ko/) 형식의 한국어 메시지 (예: `feat: 영상에서 얼굴 크롭 후 프레임 추출 스크립트 추가`)
- 라벨: `data` / `model` / `experiment` / `app` / `docs` / `chore`
- 진행 기록: [docs/devlog.md](docs/devlog.md)

## 8. 일정

| 날짜 | 마일스톤 |
|---|---|
| 11/30 | 저장소 세팅, 전처리 스크립트 |
| 12/2 | 웹 데이터 수집 앱, 데이터 수집 |
| 12/3~4 | 학습 파이프라인, 모델 3종 LOPO 실험 |
| 12/5~6 | 데모 앱, 얼굴 크기 지름길 대응 |
| 12/7 | Grad-CAM, **최종발표 · 데모** (일정 변경: 12/14 → 12/7) |

## 9. 팀원

| 이름 | GitHub | 역할 |
|---|---|---|
| 이동규 | [@leedongkyu0908-ai](https://github.com/leedongkyu0908-ai) | 저장소·협업 규칙 세팅, 데이터 수집 앱, 학습·평가 파이프라인, 데모 앱 개발, 데이터 수집(a 노트북) |
| 정민수 | [@MindoolGi](https://github.com/MindoolGi) | 데이터 수집(b 노트북), 데모 페이지 초안(#18), Grad-CAM·최종 정리(README·Composition), 기획서·발표 자료 |

## 10. 한계와 향후 과제

- **데이터 규모·다양성**: 7명, 폰 기종 소수 → 처음 보는 폰에 약함. 인물·위조 기기를 늘려 재학습
- **얼굴 크기 지름길**: 가까이 찍은 진짜 보강 영상(수집 앱 보강 모드)으로 재학습
- **공개 모델 비교**: CelebA-Spoof로 학습된 공개 모델(Silent-Face-Anti-Spoofing 등)을 우리 데이터에 적용해 비교
- **영상 재생·마스크 공격**: 이번 범위에서 제외 (폰·인쇄 사진만)
