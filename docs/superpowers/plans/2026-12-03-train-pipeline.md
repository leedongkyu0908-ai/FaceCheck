# 학습 파이프라인 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `python scripts/train.py --config experiments/configs/<이름>.yaml` 한 줄로 사람 단위 LOPO 학습·평가를 돌리고 `experiments/`에 결과를 남긴다.

**Architecture:** 분할(`splits.py`) · 지표(`metrics.py`) · 모델(`models.py`) · 데이터셋(`data.py`)을 서로 독립된 순수 모듈로 두고, `experiment.py`의 `run_experiment`가 이를 엮는다. `scripts/train.py`는 config를 읽어 `run_experiment`만 부르는 얇은 CLI다.

**Tech Stack:** Python 3.12, PyTorch / torchvision (CPU 휠), pandas, scikit-learn, matplotlib, PyYAML, pytest

**Spec:** [docs/superpowers/specs/2026-12-03-train-pipeline-design.md](../specs/2026-12-03-train-pipeline-design.md)

## Global Constraints

- 코드 주석·docstring 한국어, 경로는 `pathlib`, 설정값은 config(yaml) 또는 CLI 인자.
- 라벨: real 0, spoof 1. 모델 출력은 로짓 1개, 확률 = sigmoid = **spoof 확률**. 임계값 0.5.
- 같은 사람(합친 뒤 기준)이 한 fold의 train과 test에 동시에 있으면 안 된다.
- `n_faces > 1` 프레임은 기본 제외. `brightness`는 모델 입력으로 쓰지 않는다.
- val = train 인물 각 영상의 `frame_idx` 기준 **뒤 20%** (최소 1장, 영상 프레임이 2장 이상일 때). val은 epoch 선택에만 쓰고 보고하지 않는다.
- 이미지 경로: `<crops_root>/s<crop_scale:g>/<rel_path>` (예: `data/crops/s1.5/a1/real_s1_a/f000012.jpg`).
- 증강: RandomResizedCrop(input_size, scale=(0.8, 1.0)) · RandomHorizontalFlip · ColorJitter(0.4, 0.3, 0.2, 0.02) · ImageNet 정규화(mean 0.485/0.456/0.406, std 0.229/0.224/0.225). 평가: Resize((input_size, input_size)) · 정규화.
- 손실 BCEWithLogits(`pos_weight` = train real 수 / spoof 수), AdamW(weight_decay 1e-4), CosineAnnealingLR(T_max=epochs).
- 지표: accuracy, f1, auc, bpcer, apcer(공격 종류별 + max), acer = (apcer_max + bpcer) / 2. 계산 불가 시 `None`.
- seed 고정(random, numpy, torch), `torch.set_num_threads(os.cpu_count())`, 기기 cuda → mps → cpu.
- 가중치(`experiments/**/weights/`)는 git 제외 (이미 .gitignore에 있음).

## Review Focus

- 테스트 인물에 spoof가 하나도 없음(지금의 a1) → 그 fold의 auc/apcer/acer는 `None`, 학습은 계속. (Task 2 `test_metrics_no_spoof`, Task 5 스모크)
- `merge_people`에 데이터에 없는 ID가 있음 → 경고만 하고 무시. (Task 1 `test_merge_ignores_missing_ids`)
- 사람이 1명뿐 → LOPO 불가, 이유를 말하는 `ValueError`. (Task 1 `test_lopo_needs_two_people`)
- 프레임이 1장뿐인 영상 → val로 보내지 않고 train에 둔다. (Task 1 `test_val_tail_per_video`)
- index에는 있는데 크롭 파일이 없음 → 파일 경로를 담은 `FileNotFoundError`. (Task 4 `test_dataset_missing_file`)

---

### Task 1: 의존성 설치 + 분할 (`splits.py`)

**Files:**
- Create: `src/facecheck/splits.py`
- Test: `tests/test_splits.py`

**Interfaces:**
- Produces:
  - `prepare_frames(df: pd.DataFrame, merge_people: list[list[str]] | None = None, exclude_multi_face: bool = True) -> pd.DataFrame` — 원본 열 + `person` 열(합친 ID, 그룹의 첫 ID). `n_faces > 1` 행 제거.
  - `@dataclass Fold(name: str, test_person: str, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame)`
  - `lopo_folds(df: pd.DataFrame, val_ratio: float = 0.2, train_attacks: list[str] | None = None) -> list[Fold]` — `df`는 `prepare_frames` 결과. 사람 순서는 정렬된 `person`. `name = f"fold{k}_{person}"`.

- [ ] **Step 1: 의존성 설치** — `.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` 후 `.venv/Scripts/python -m pip install pandas scikit-learn matplotlib`. 확인: `python -c "import torch, torchvision, sklearn, pandas, matplotlib; print(torch.__version__)"`.

- [ ] **Step 2: 실패하는 테스트 작성** — 가짜 DataFrame 도우미 `_df(rows)`(열: rel_path, person_id, label, y, attack, video, frame_idx, n_faces):

```python
def test_merge_and_exclude_multi_face():
    df = prepare_frames(_toy(), merge_people=[["b1", "b2"]])
    assert set(df.person) == {"a1", "a2", "b1"}            # b2 → b1
    assert (df.n_faces <= 1).all()

def test_merge_ignores_missing_ids():
    df = prepare_frames(_toy(), merge_people=[["b1", "b9"]])  # b9 없음 → 경고만
    assert "b1" in set(df.person)

def test_lopo_no_person_leak():
    folds = lopo_folds(prepare_frames(_toy(), merge_people=[["b1", "b2"]]))
    assert [f.test_person for f in folds] == ["a1", "a2", "b1"]
    for f in folds:
        assert set(f.test.person) == {f.test_person}
        assert f.test_person not in set(f.train.person) | set(f.val.person)

def test_val_tail_per_video():
    # 영상 하나 프레임 10장 → 뒤 2장(frame_idx 큰 쪽)이 val, 1장짜리 영상은 전부 train
    f = lopo_folds(prepare_frames(_toy()))[0]
    v = f.val[f.val.video == "real_s1_a.mp4"]  # a2의 10장 영상
    assert sorted(v.frame_idx) == [8, 9]
    assert "single.mp4" not in set(f.val.video)

def test_train_attacks_filter_keeps_test():
    f = lopo_folds(prepare_frames(_toy()), train_attacks=["phone"])[0]
    assert "print" not in set(f.train.attack) | set(f.val.attack)
    assert "print" in set(f.test.attack)            # 테스트에는 학습에 없던 공격도 남김

def test_lopo_needs_two_people():
    with pytest.raises(ValueError, match="2명"):
        lopo_folds(prepare_frames(_toy()[lambda d: d.person_id == "a1"]))
```

`_toy()` 구성: a1(Real 10장 + phone 4장 + print 4장, print 영상 한 프레임은 n_faces=2), a2(Real 영상 `real_s1_a.mp4` frame_idx 0~9, `single.mp4` 1장, phone 4장), b1·b2(각 Real 4 + phone 4 + print 4).

- [ ] **Step 3: 실패 확인** — `.venv/Scripts/python -m pytest tests/test_splits.py -q` → `ModuleNotFoundError: facecheck.splits`
- [ ] **Step 4: 구현** — val은 `groupby(["person","video"])` 후 `frame_idx` 정렬, 영상 프레임 n≥2면 뒤 `max(1, ceil(n*val_ratio))`장. `merge_people` 경고는 `warnings.warn`.
- [ ] **Step 5: 통과 확인** — `pytest -q` → 전부 PASS
- [ ] **Step 6: Commit** — `feat: 사람 단위 LOPO 분할(인물 합치기·얼굴 2개 제외·영상 뒤 20% val) 추가`

---

### Task 2: 지표 (`metrics.py`)

**Files:** Create `src/facecheck/metrics.py`, Test `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `compute_metrics(y_true: Sequence[int], p_spoof: Sequence[float], attacks: Sequence[str], threshold: float = 0.5) -> dict` — 키: `n, accuracy, f1, auc, bpcer, apcer (dict: 공격→값), apcer_max, acer`
  - `summarize(per_fold: list[dict]) -> dict` — 스칼라 키마다 `{"mean", "std", "n"}` (None 제외), `apcer`는 공격별로 같은 형식

- [ ] **Step 1: 실패하는 테스트**

```python
def test_metrics_hand_computed():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.7, 0.3, 0.9, 0.4, 0.8, 0.95]          # real 1개 거부, phone 1개 통과
    a = ["none"] * 4 + ["phone", "phone", "print", "print"]
    m = compute_metrics(y, p, a)
    assert m["bpcer"] == 0.25 and m["apcer"] == {"phone": 0.5, "print": 0.0}
    assert m["apcer_max"] == 0.5 and m["acer"] == pytest.approx(0.375)
    assert m["accuracy"] == 0.75 and m["n"] == 8

def test_metrics_no_spoof():
    m = compute_metrics([0, 0, 0], [0.1, 0.6, 0.2], ["none"] * 3)
    assert m["auc"] is None and m["apcer"] == {} and m["apcer_max"] is None and m["acer"] is None
    assert m["bpcer"] == pytest.approx(1 / 3)

def test_summarize_skips_none():
    s = summarize([{"acer": 0.2, "auc": None, "apcer": {"phone": 0.1}},
                   {"acer": 0.4, "auc": 0.9, "apcer": {"phone": 0.3}}])
    assert s["acer"]["mean"] == pytest.approx(0.3) and s["auc"] == {"mean": 0.9, "std": 0.0, "n": 1}
    assert s["apcer"]["phone"]["mean"] == pytest.approx(0.2)
```

- [ ] **Step 2: 실패 확인** → `ModuleNotFoundError`
- [ ] **Step 3: 구현** — f1·auc는 `sklearn.metrics`(`f1_score(zero_division=0)`, `roc_auc_score`는 두 클래스 다 있을 때만). std는 `numpy.std(ddof=0)`.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: Commit** — `feat: 위조 탐지 지표(APCER·BPCER·ACER, 공격 종류별) 추가`

---

### Task 3: 모델 (`models.py`)

**Files:** Create `src/facecheck/models.py`, Test `tests/test_models.py`

**Interfaces:**
- Produces: `MODEL_NAMES = ("cnn", "mobilenet_v3_small", "resnet18")`, `build_model(name: str, pretrained: bool = True, finetune: str = "full") -> nn.Module` (출력 `[N, 1]`), `count_trainable(model) -> int`
  - `cnn`: 블록 4개 `Conv3x3(pad1)-BN-ReLU-MaxPool2` 채널 32·64·128·256 → AdaptiveAvgPool → Dropout(0.3) → Linear(256,1). `pretrained`/`finetune` 무시.
  - `mobilenet_v3_small`: `weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None`, `classifier[3] = Linear(in, 1)`. `head`: `features` 고정. `last`: `features[-3:]`만 학습.
  - `resnet18`: `ResNet18_Weights.DEFAULT`, `fc = Linear(512, 1)`. `head`: fc만. `last`: `layer4` + fc.
  - 알 수 없는 name/finetune → `ValueError`.

- [ ] **Step 1: 실패하는 테스트** (사전학습 다운로드 없이 `pretrained=False`)

```python
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape(name):
    m = build_model(name, pretrained=False).eval()
    assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 1)

def test_finetune_head_freezes_backbone():
    full = count_trainable(build_model("resnet18", pretrained=False, finetune="full"))
    head = count_trainable(build_model("resnet18", pretrained=False, finetune="head"))
    last = count_trainable(build_model("resnet18", pretrained=False, finetune="last"))
    assert head == 513 and head < last < full

def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vit", pretrained=False)
```

- [ ] **Step 2: 실패 확인** → `ModuleNotFoundError`
- [ ] **Step 3: 구현**
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: Commit** — `feat: 모델 3종(자체 CNN·MobileNetV3·ResNet18)과 파인튜닝 범위 추가`

---

### Task 4: 데이터셋 (`data.py`)

**Files:** Create `src/facecheck/data.py`, Test `tests/test_data.py`

**Interfaces:**
- Consumes: Task 1의 DataFrame 열(`rel_path`, `y`)
- Produces:
  - `build_transforms(train: bool, input_size: int, augment: dict | None = None) -> Callable` — `augment` 키 `color_jitter`(기본 True), `blur`(기본 False: GaussianBlur(5)), `jpeg`(기본 False: 품질 30~90 랜덤 재압축)
  - `class FaceCropDataset(Dataset)`: `__init__(df: pd.DataFrame, crops_root: Path, crop_scale: float, transform)`, `__getitem__(i) -> tuple[Tensor, Tensor(float32 스칼라), int(df 행 위치)]`, 파일 없으면 경로를 담은 `FileNotFoundError`

- [ ] **Step 1: 실패하는 테스트** — `tmp_path`에 `s1.5/a1/v/f000000.jpg` 64×64 이미지 2장 생성

```python
def test_dataset_item(tmp_path):
    ds = FaceCropDataset(_df(tmp_path), tmp_path, 1.5, build_transforms(False, 32))
    x, y, i = ds[1]
    assert x.shape == (3, 32, 32) and y.dtype == torch.float32 and float(y) == 1.0 and i == 1

def test_train_transform_shape():
    t = build_transforms(True, 32, {"blur": True, "jpeg": True})
    assert t(Image.new("RGB", (64, 64))).shape == (3, 32, 32)

def test_dataset_missing_file(tmp_path):
    ds = FaceCropDataset(_df(tmp_path, missing=True), tmp_path, 1.5, build_transforms(False, 32))
    with pytest.raises(FileNotFoundError, match="f000009"):
        ds[0]
```

- [ ] **Step 2: 실패 확인** → `ModuleNotFoundError`
- [ ] **Step 3: 구현** — 이미지는 PIL로 열어 RGB 변환.
- [ ] **Step 4: 통과 확인** → PASS
- [ ] **Step 5: Commit** — `feat: 크롭 이미지 데이터셋과 학습·평가 변환(밝기 증강) 추가`

---

### Task 5: 실험 실행 (`experiment.py`, `scripts/train.py`, configs)

**Files:**
- Create: `src/facecheck/experiment.py`, `scripts/train.py`, `experiments/configs/{cnn_baseline,mobilenet_v3,resnet18,mobilenet_v3_phone_only}.yaml`
- Test: `tests/test_experiment.py`

**Interfaces:**
- Consumes: Task 1~4 전부
- Produces:
  - `load_config(path: Path) -> dict` (아래 스키마, 빠진 키는 기본값으로 채움)
  - `run_experiment(cfg: dict, out_dir: Path, max_folds: int | None = None) -> dict` — `metrics.json` 내용(`{"folds": [{"name", "test_person", "best_epoch", "metrics"}], "summary": summarize(...)}`) 반환
  - CLI: `python scripts/train.py --config <yaml> [--epochs N] [--max-folds K] [--out-root experiments]` → `experiments/<YYYYMMDD_HHMM>_<cfg.name>/` 생성, 끝에 요약 표와 `experiments/README.md`용 마크다운 한 줄 출력

config 스키마(기본값):
```yaml
name: mobilenet_v3
data: {index: data/crops/index.csv, crops_root: data/crops, crop_scale: 1.5, input_size: 224,
       merge_people: [[a1, a4], [b1, b2, b3, b4, b5, b6, b7, b8]], exclude_multi_face: true, train_attacks: null, val_ratio: 0.2}
model: {name: mobilenet_v3_small, pretrained: true, finetune: full}
train: {epochs: 10, batch_size: 32, lr: 3.0e-4, weight_decay: 1.0e-4, seed: 42, num_workers: 0}
augment: {color_jitter: true, blur: false, jpeg: false}
```
`cnn_baseline`: model `cnn`, lr 1e-3. `resnet18`: model `resnet18`. `mobilenet_v3_phone_only`: `train_attacks: [phone]`.

출력 폴더: `config.yaml`, `metrics.json`, `predictions.csv`(fold, rel_path, person, label, attack, p_spoof), `fold<k>_<person>/history.csv`(epoch, train_loss, val_loss), `curves.png`(fold별 train/val 손실), `weights/fold<k>_<person>.pt`(best epoch state_dict).

- [ ] **Step 1: 실패하는 스모크 테스트** — `tmp_path`에 3명(p1·p2·p3) × (real 영상 6장 + phone 영상 6장)의 32×32 가짜 크롭과 `index.csv` 생성

```python
def test_run_experiment_smoke(tmp_path):
    cfg = load_config_dict({"name": "t", "data": {"index": str(idx), "crops_root": str(root),
                            "input_size": 32, "merge_people": None},
                            "model": {"name": "cnn"}, "train": {"epochs": 1, "batch_size": 8}})
    res = run_experiment(cfg, tmp_path / "out")
    assert [f["test_person"] for f in res["folds"]] == ["p1", "p2", "p3"]
    for name in ["config.yaml", "metrics.json", "predictions.csv", "curves.png"]:
        assert (tmp_path / "out" / name).exists()
    assert len(list((tmp_path / "out" / "weights").glob("*.pt"))) == 3
    assert "acer" in res["summary"]

def test_run_experiment_max_folds(tmp_path):  # 시험 실행용
    res = run_experiment(cfg, tmp_path / "o2", max_folds=1)
    assert len(res["folds"]) == 1
```
(`load_config_dict(d) -> dict`: 기본값 병합 — `load_config`가 yaml을 읽어 이것을 부름)

- [ ] **Step 2: 실패 확인** → `ModuleNotFoundError`
- [ ] **Step 3: `experiment.py` 구현** — fold마다 seed 재설정 → 모델 생성 → epoch마다 train/val 손실 기록 → val 손실 최소 epoch의 state_dict 보관(val 비면 마지막 epoch) → test 예측 → `compute_metrics`. `pos_weight`는 train의 real/spoof 수(spoof 0이면 1.0). 곡선은 matplotlib `Agg` 백엔드.
- [ ] **Step 4: `scripts/train.py` 와 config 4개 작성** — `sys.path`에 `src` 추가(기존 스크립트와 같은 방식).
- [ ] **Step 5: 통과 확인** — `pytest -q` → 전부 PASS
- [ ] **Step 6: 실제 데이터 시험 실행** — `python scripts/train.py --config experiments/configs/cnn_baseline.yaml --epochs 1 --max-folds 1` → 폴더 생성, epoch 1회 소요 시간 기록(계획 대비 확인용)
- [ ] **Step 7: Commit** — `feat: LOPO 학습·평가 실행 스크립트와 기본 config 4종 추가`

---

### Task 6: 문서

**Files:** Modify `README.md`(설치 및 실행 → "학습·평가" 소절), `experiments/README.md`(config 사용법, 결과 폴더 구조, 결과 표 열: 실험 · 모델 · 평가 방식 · ACER · APCER(폰/인쇄) · BPCER · AUC · 비고)

- [ ] **Step 1:** 문서 수정 (PyTorch CPU 설치 명령 포함: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`)
- [ ] **Step 2:** `pytest -q` → 전부 PASS
- [ ] **Step 3: Commit** — `docs: 학습·평가 실행 방법과 실험 기록 규칙 정리`
