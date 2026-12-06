# 학습 파이프라인 설계

- 날짜: 2026-12-03
- 이슈: #16 (분할 스크립트 #11 흡수)
- 크기: 프로젝트 (분할 · 데이터셋 · 모델 · 학습 · 평가)

## 목적과 이유

전처리 결과(`data/crops/index.csv` + 크롭 이미지)로 **명령 한 줄**이면 분할 → 학습 → 평가 → `experiments/` 기록까지 돌게 한다.
중간발표(12/7) 1차 결과는 **"처음 보는 사람" 성능**이다. 데모가 처음 보는 교수님 얼굴로 진행되기 때문이다.

현재 데이터(2026-12-04): 실제 인물 5명 — a1·a4 동규(같은 사람, 합침), a2·a3 동규 부모님, b1~b8 = 민수 한 사람의 8개 조건(합침), b9 민수 어머니. 이미지 수천 장, 앞으로 친구로 늘어난다.

**데모 리허설용 인물 (팀 결정):** 동규 동생은 **데이터 수집·학습에 절대 넣지 않고**, 교수님 데모 전에 "처음 보는 사람" 역할로 실시간 웹캠·즉석 영상 시험에만 쓴다. LOPO 점수와 동생 리허설 결과가 비슷하면 데모도 비슷할 것이라는 근거가 된다.

## 목표 / 비목표 / 실패 조건

- **목표:** 사람 단위 평가(한 명씩 빼고), 모델 3종 비교, 공격 종류별 결과(폰/인쇄), 재현 가능한 기록(config·seed·결과 파일), 이 노트북 CPU에서 수십 분 안에 끝남
- **비목표 (이번 범위 밖):** Grad-CAM, 데모 앱 추론, Colab 노트북, 하이퍼파라미터 탐색, 공개 모델 비교, 크롭 범위·해상도·증강 비교 실험(설정값만 열어 둠)
- **실패 조건 (돌아가도 실패):** 같은 사람이 학습과 테스트에 동시에 들어감, 테스트 결과를 보고 설정을 고름, `brightness`를 모델 입력으로 씀, 얼굴 2개 프레임(라벨 오염 가능)이 학습에 들어감

## 검토한 방식

| 항목 | 선택지 | 결정 |
| --- | --- | --- |
| 학습 장소 | **이 노트북 CPU** / Colab GPU | **CPU** (팀 결정). 데이터가 작아 충분하고 얼굴 데이터가 밖으로 안 나감. GPU가 있으면 자동 사용 |
| 평가 방식 | 고정 분할 / **한 명씩 빼고(LOPO)** / 세션 분할 | **LOPO 기본** (팀 결정). 4명이면 고정 분할은 테스트 1명이라 흔들림. 세션 분할은 같은 사람이 양쪽에 있어 누수 |
| 검증(val) 세트 | 사람 하나 더 빼기 / **학습 인물 영상의 뒤 20% 구간** | **시간 구간 홀드아웃** (내 판단). 4명에서 사람을 하나 더 빼면 학습 인물이 2명뿐. val은 학습 곡선 확인과 최적 epoch 선택에만 쓰고, 성능 보고는 테스트(처음 보는 사람)로만 |

## 동작

### 분할 (`src/facecheck/splits.py`, `scripts/make_splits.py` 없이 학습 스크립트가 직접 호출)

- 입력: `index.csv` 행 = 프레임 1장
- **제외:** `n_faces > 1` 프레임 (든 사람 얼굴이 찍혔을 수 있음)
- **인물 합치기:** config의 `merge_people: [[a1, a4], [b1, b2, b3, b4, b5, b6, b7, b8]]` → 각 묶음을 첫 ID(`a1`, `b1`)의 한 사람으로 본다. 실명은 쓰지 않는다.
- **LOPO:** 사람 수만큼 fold. fold k의 test = 사람 k의 모든 프레임, train = 나머지 사람
- **val:** train 인물의 각 영상에서 `frame_idx` 기준 **뒤 20%** 프레임. 앞 80%와 시간상 떨어져 있지만 같은 영상이라 val 점수는 낙관적이다 → 보고하지 않는다
- **공격 종류 일반화 실험:** config `train_attacks: [phone]`이면 train·val에서 `print`를 빼고, test에는 모든 공격을 남겨 인쇄 사진을 "학습에 없던 공격"으로 평가
- 테스트 인물에 Spoof가 없으면(예: a1이 Real만 있을 때) 그 fold의 AUC·APCER는 계산하지 않고 `null`로 기록, 경고 출력

### 데이터셋 (`src/facecheck/data.py`)

- 이미지: `data/crops/<scale_dir>/<rel_path>` (config `crop_scale: 1.5` → `s1.5`)
- 라벨: `y` (real 0, spoof 1)
- 학습 증강: RandomResizedCrop(224, scale 0.8~1.0) → 좌우 뒤집기 → **ColorJitter(밝기 0.4, 대비 0.3, 채도 0.2)** (Real 98 vs Spoof 140 밝기 차이 지름길 완화) → ImageNet 정규화
- 평가: Resize(224) → 정규화
- config로 열어 둠: `input_size`, `crop_scale`, `augment.blur`, `augment.jpeg` (기본 꺼짐, 실험 E3~E5용)

### 모델 (`src/facecheck/models.py`, `build_model(name, pretrained, finetune)`)

| 이름 | 구조 | 출력 |
| --- | --- | --- |
| `cnn` | 자체 설계: Conv-BN-ReLU-MaxPool 블록 4개(32·64·128·256) → GAP → Dropout 0.3 → Linear | 로짓 1개 |
| `mobilenet_v3_small` | torchvision, ImageNet 사전학습, 분류기 마지막 층 교체 | 로짓 1개 |
| `resnet18` | torchvision, ImageNet 사전학습, fc 교체 | 로짓 1개 |

- `finetune`: `full`(전체) / `head`(분류기만) / `last`(마지막 블록 + 분류기) — 실험 E2용
- 사전학습 가중치는 첫 실행 때 torchvision이 내려받는다 (인터넷 필요)

### 학습·평가 (`scripts/train.py --config experiments/configs/<이름>.yaml`)

- 손실: BCEWithLogits, `pos_weight = Real 수 / Spoof 수` (train 기준)
- 최적화: AdamW, lr `cnn` 1e-3 / 사전학습 3e-4, weight decay 1e-4, cosine, epoch 10, batch 32
- fold마다 **val 손실이 가장 낮은 epoch**의 가중치로 test 평가
- seed 고정 (Python·NumPy·torch), CPU 스레드 = 코어 수, 기기 자동(cuda → mps → cpu)
- **지표** (Spoof를 양성, 임계값 0.5):
  - Accuracy, F1, ROC-AUC
  - APCER(위조를 통과시킨 비율, 공격 종류별), BPCER(진짜를 막은 비율), ACER = 평균
  - fold별 값 + 평균 ± 표준편차
- **기록** `experiments/<YYYYMMDD_HHMM>_<config이름>/`:
  - `config.yaml`(사용한 설정 그대로), `metrics.json`(fold별·요약), `predictions.csv`(프레임별 확률), `fold<k>/history.csv`, `curves.png`, `weights/`(git 제외)
  - 끝나면 `experiments/README.md` 결과 표에 붙일 마크다운 한 줄을 출력

### 기본 config 3개 (`experiments/configs/`)

- `cnn_baseline.yaml`, `mobilenet_v3.yaml`, `resnet18.yaml` — 모두 LOPO, `merge_people: [[a1, a4], [b1..b8]]`, crop 1.5, 224
- `mobilenet_v3_phone_only.yaml` — `train_attacks: [phone]` (인쇄 사진 일반화 실험)

## 의존성

- `torch`, `torchvision` (CPU 휠), `scikit-learn`(AUC·F1), `matplotlib`(곡선) — `requirements.txt`에 이미 있음, `.venv`에 설치

## 테스트

- **TDD:** 분할(사람 누수 없음, 합치기, 얼굴 2개 제외, val이 영상 뒤 20%, `train_attacks` 필터, Spoof 없는 fold 처리), 지표(APCER/BPCER/ACER 손계산 값, 한 클래스뿐일 때 null), 모델(3종 forward 출력 shape `[N,1]`, `finetune=head`면 백본 고정)
- **스모크:** 가짜 크롭 이미지 몇십 장 + 가짜 index.csv로 `train.py` 1 epoch → 결과 폴더·파일 생성 확인
- **실제:** 지금 데이터로 `cnn_baseline` 1~2 epoch 시험 실행 (속도 확인)

## 구현자 재량

- 자체 CNN 세부(커널 크기 3, padding 1 등), 로그 출력 형식, 곡선 그림 모양, DataLoader worker 수(Windows는 0~2)
