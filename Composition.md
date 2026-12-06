# FaceCheck 구성 (Composition)

> 이 저장소가 **어떤 순서로, 어떤 파일들로** 이루어져 있는지 정리한 문서.
> 1장은 전체 지도, 2장은 데이터가 흘러가는 순서(수집 → 전처리 → 학습 → 평가 → 데모), 3장은 폴더별 파일 설명, 4장은 개발 순서.

---

## 1. 한눈에 보기

```
FaceCheck/
├─ README.md / CLAUDE.md / DESIGN.md   # 프로젝트 소개 · 협업/코드 규칙 · 화면 디자인 규칙
├─ requirements.txt / pyproject.toml   # 의존성 · pytest 설정
├─ .streamlit/config.toml              # 앱 테마(Carbon) · localhost 전용 설정
├─ .github/                            # 이슈 템플릿(작업/실험) · PR 템플릿
│
├─ app/            # ① 수집 앱 + ⑥ 데모 앱 (Streamlit)
├─ scripts/        # ② 전처리 · ③ 학습 · ④ 재채점/분석 · ⑤ 최종 모델 학습 (실행 진입점)
├─ src/facecheck/  # 위 스크립트·앱이 함께 쓰는 공용 로직
├─ experiments/    # 실험 config + 결과 기록 (실험 1개 = 폴더 1개)
├─ tests/          # 단위 테스트 (pytest)
├─ docs/           # devlog(진행 기록) · 설계 문서(specs/plans)
├─ ppt/            # 기획서 (pptx / pdf) · 최종 발표 자료
├─ data/           # 얼굴 영상·크롭 (git 제외, README만 커밋)
└─ models/         # YuNet 검출기 · 데모 모델 .pt (git 제외)
```

---

## 2. 데이터 흐름 순서 (파이프라인)

```
[① 수집]        streamlit run app/main.py → '데이터 수집' 탭
                 app/views/collect.py  ← src/facecheck/collect.py, recorder.py, face.py
                 출력: data/raw/<인물ID>/real_s1_a.mp4, spoof_phone_s1_a.mp4, spoof_print_s1_a.mp4, meta.json
                        ↓
[② 전처리]      python scripts/extract_faces.py
                 ← src/facecheck/face.py(YuNet 검출·정사각 크롭), preprocess.py(파일명 파싱·프레임 샘플링)
                 출력: data/crops/s1|s1.5|s2/<인물>/<영상>/f000123.jpg + data/crops/index.csv
                        ↓
[③ 학습·평가]   python scripts/train.py --config experiments/configs/<이름>.yaml
                 ← splits.py(사람 단위 LOPO 분할) → data.py(데이터셋·증강) → models.py(CNN/MobileNetV3/ResNet18)
                   → experiment.py(fold별 학습·검증·테스트) → metrics.py(APCER·BPCER·ACER·AUC)
                 출력: experiments/<날짜>_<이름>/ (config.yaml, metrics.json, predictions.csv, curves.png, history.csv)
                        ↓
[④ 기준점·분석] python scripts/rescore.py experiments/<폴더>     ← threshold.py (교차 검증 EER 기준점)
                 python scripts/analyze_size.py ...              ← analysis.py (얼굴 크기별 오류 = 지름길 점검)
                 python scripts/gradcam.py experiments/<폴더>    ← gradcam.py (판단 근거 평균 히트맵, 얼굴 박스 안 비율)
                        ↓
[⑤ 데모 모델]   python scripts/train_final.py --config ... --threshold-from experiments/<폴더>
                 전체 인물로 다시 학습 → models/demo_mobilenet_v3.pt (가중치 + 기준점 + 입력 설정)
                        ↓
[⑥ 데모]        streamlit run app/main.py → '데모' 탭
                 app/views/demo.py ← src/facecheck/infer.py (학습과 같은 크롭 → 점수 → 10프레임 평균 → REAL/SPOOF)
                                   ← src/facecheck/gradcam.py (판단 근거 히트맵 오버레이)
                 실시간 웹캠 탭 / 영상 업로드 탭
```

---

## 3. 폴더별 파일 설명

### 3-1. 루트 문서·설정

| 파일 | 역할 |
|---|---|
| `README.md` | 동기, 데이터, 실험 설계, 설치·실행법, 데모 사용법, 협업 방식, 일정, 팀원 |
| `CLAUDE.md` | 코딩 에이전트·팀원 공통 규칙 (이슈→브랜치→PR, 한국어 커밋·주석, 개인정보, 실험 기록) |
| `DESIGN.md` | 앱 디자인 시스템 (IBM Carbon 원칙, 라이트/다크 색 토큰, IBM Plex Sans KR, 4px 그리드) |
| `requirements.txt` | torch, torchvision, opencv-python, numpy, pandas, scikit-learn, pyyaml, matplotlib, grad-cam, streamlit, pytest |
| `pyproject.toml` | pytest 설정 |
| `.gitignore` | `data/*`, `*.mp4`, `*.pt`, `models/`, `exports/` 등 개인정보·가중치 제외 |
| `.streamlit/config.toml` | `server.address = localhost`(같은 와이파이에서도 접속 불가), Carbon 테마 |
| `.github/ISSUE_TEMPLATE/` | `task.yml`(작업), `experiment.yml`(실험), `config.yml` |
| `.github/PULL_REQUEST_TEMPLATE.md` | Closes #, 변경 내용, 실행 방법, 실험 결과, 리뷰 요청 |

### 3-2. `app/` — Streamlit 로컬 웹앱

| 파일 | 역할 |
|---|---|
| `main.py` | 진입점. localhost가 아니면 실행 중단, 상단 탭(데이터 수집 / 데모), 상태 칩 |
| `ui.py` | 공통 화면 요소: CSS 주입, 상태 칩, REAL/SPOOF 가로 막대(`bar_html`) |
| `style.css` | 카드 폭·자간·판정 글자 등 Carbon 스타일 |
| `assets/logo.svg` | 로고 |
| `collect_config.yaml` | 촬영 목록 (Real 60초 → 폰 30초 → 인쇄 30초, 선택: replay) + 보강 촬영(가까이 진짜) 목록 |
| `views/collect.py` | 데이터 수집 화면: 촬영자(a/b) 선택 → 인물 ID·동의 → 항목별 녹화(얼굴 수 경고) → zip 내보내기 |
| `views/demo.py` | 데모 화면: 실시간 웹캠(얼굴 박스 + 10프레임 평균 + Grad-CAM 토글) / 영상 업로드(점수 그래프 + 평균 판정 + 대표 프레임 Grad-CAM) |

### 3-3. `src/facecheck/` — 공용 로직 (파이프라인 순서)

| 순서 | 파일 | 역할 |
|---|---|---|
| ① | `collect.py` | 수집 앱 순수 로직: 촬영자 설정, 인물 ID·세션 번호 자동 부여, 파일명 규칙, 저장 현황 |
| ① | `recorder.py` | 웹캠 열기, 카운트다운(fps 측정), 정해진 시간 녹화, 얼굴 통계 |
| ①② ⑥ | `face.py` | **YuNet 얼굴 검출 + 정사각 크롭** (화면 밖은 박스를 안으로 밀어 검은 여백 없음) — 수집·전처리·데모 공용 |
| ② | `preprocess.py` | 영상 파일명 파싱(`real_` / `spoof_<기기>_`), 초당 N장 샘플링 |
| ③ | `splits.py` | 사람 단위 분할: 동일 인물 ID 합치기, 얼굴 2개 프레임 제외, **LOPO(한 명씩 빼고)** fold, 영상 뒤 20% = val |
| ③ | `data.py` | 크롭 이미지 데이터셋, 증강(색 흔들기, blur, JPEG, 크롭 확대, 해상도 흔들기) |
| ③ | `models.py` | 자체 CNN(Conv-BN-ReLU-Pool ×4), MobileNetV3-Small, ResNet18 + 파인튜닝 범위(full/head/last) |
| ③ | `experiment.py` | config 읽기 → seed 고정 → fold별 학습/검증/테스트 → 결과 폴더 기록, `train_final` |
| ③ | `metrics.py` | Accuracy, F1, AUC, **APCER(공격 종류별)·BPCER·ACER** (ISO/IEC 30107-3 방식) |
| ④ | `threshold.py` | 교차 검증 기준점: 테스트 인물을 뺀 나머지 점수로 정한 EER 지점으로 재채점 |
| ④ | `analysis.py` | 진짜 얼굴의 얼굴 크기별 거부율 — "가까우면 위조" 지름길 점검 |
| ④⑥ | `gradcam.py` | Grad-CAM: 모델 3종 대상 층, 판정 쪽 근거 히트맵, 얼굴 박스 안 비율, 오버레이 |
| ⑥ | `infer.py` | 데모 추론: 학습과 같은 크롭(1.5배·256px·JPEG95·224px), 점수 평활(10프레임), 너무 가까움 경고, 영상 분석 |

### 3-4. `scripts/` — 실행 진입점

| 순서 | 파일 | 하는 일 |
|---|---|---|
| ② | `extract_faces.py` | `data/raw` 영상 → `data/crops` 얼굴 크롭 3종(1.0/1.5/2.0) + `index.csv` |
| ③ | `train.py` | config 하나로 LOPO 학습·평가 전체 실행 (Windows 절전 방지 포함) |
| ④ | `rescore.py` | 끝난 실험을 교차 검증 기준점으로 다시 채점, 데모용 기준점 출력 |
| ④ | `analyze_size.py` | 얼굴 너비 구간별 BPCER 표 |
| ④ | `gradcam.py` | LOPO fold 가중치로 테스트 인물 크롭 분석 → 종류별 평균 히트맵·json (얼굴 미포함) |
| ⑤ | `train_final.py` | 전체 인물로 데모 모델 학습 → `models/demo_<config>.pt` |
| - | `setup_github.sh` | 라벨·마일스톤 등 GitHub 초기 설정 |

### 3-5. `experiments/` — 실험 기록

| 경로 | 내용 |
|---|---|
| `README.md` | 실행법, 결과 폴더 구조, **결과 요약 표** |
| `configs/` | `cnn_baseline`, `mobilenet_v3`, `resnet18`, `mobilenet_v3_phone_only`, `mobilenet_v3_sizeaug` |
| `20261204_0940_mobilenet_v3/` | 기본 MobileNetV3 (OOF ACER 0.210, AUC 0.947) + notes.md |
| `20261204_1537_mobilenet_v3_phone_only/` | 폰만 학습 → 인쇄 사진은 처음 보는 공격 (AUC 0.967, 인쇄 APCER 0.36) |
| `20261204_1649_resnet18/` | ResNet18 (OOF ACER 0.256, MobileNetV3보다 약 3배 느림) |
| `20261204_2136_cnn_baseline/` | 자체 CNN 기준선 (OOF ACER 0.338, AUC 0.879) |
| `20261205_0132_mobilenet_v3_sizeaug/` | 얼굴 크기 증강 (**OOF ACER 0.175, 최고**) + notes.md |

각 실험 폴더: `config.yaml` · `metrics.json` · `predictions.csv` · `curves.png` · `fold<k>_<인물>/history.csv`

### 3-6. `tests/` — 단위 테스트

`test_preprocess` · `test_collect` · `test_recorder` · `test_splits` · `test_data` · `test_models` · `test_metrics` · `test_threshold` · `test_experiment` · `test_analysis` · `test_infer` · `test_gradcam` · `test_app_smoke` (앱 화면 스모크 테스트) — 총 125개

### 3-7. `docs/`, `ppt/`, `data/`

| 경로 | 내용 |
|---|---|
| `docs/devlog.md` | PR 머지마다 한 줄 기록 (발표 근거 자료) |
| `docs/superpowers/specs/` | 설계 문서: 수집 앱(12/02) → 학습 파이프라인(12/03) → 데모 추론(12/05) |
| `docs/superpowers/plans/` | 위 설계별 구현 계획 |
| `ppt/` | 프로젝트 기획서 (pptx, pdf), 최종 발표 자료 `7조_FaceCheck_최종발표.pptx` |
| `data/README.md` | 데이터 배치 규칙, 익명 ID(a1… / b1…), 파일명 규칙, 개인정보 주의 |

---

## 4. 개발 순서 (커밋·이슈 기준)

| 날짜 | 단계 | 주요 산출물 |
|---|---|---|
| 11/30 | 저장소 세팅 | 폴더 구조, README 초안, 이슈·PR 템플릿, CLAUDE.md, Streamlit 확정 (#2, #5, #6) |
| 11/30 | 전처리 | `extract_faces.py` + YuNet 크롭 + `index.csv` (#8) |
| 12/02 | 수집 앱 | 웹 데이터 수집 화면, 인물 ID 자동 부여, zip 내보내기 (#13), Carbon UI (#14) |
| 12/02 | 범위 조정 | 모니터·태블릿 위조 제외 → 폰·인쇄 2종, "공격 종류 일반화" 실험으로 대체 |
| 12/03~04 | 학습 파이프라인 | LOPO 분할, 모델 3종, 지표, train 스크립트 (#16) |
| 12/04 | 실험 4종 | MobileNetV3 · ResNet18 · 자체 CNN · 폰만 학습 + 교차 검증 기준점 |
| 12/05 | 데모 | `train_final`, 데모 추론·화면(실시간 웹캠·영상 업로드) (#18, #19) |
| 12/05~06 | 지름길 대응 | 얼굴 크기 증강 실험, 너무 가까움 경고, 가까이 진짜 보강 촬영 모드 (#20) |
| 12/07 | 판단 근거 · 마무리 | Grad-CAM(데모 오버레이·평균 히트맵), README 결과·팀원·한계, 최종 발표 (일정 12/14 → 12/7) |
