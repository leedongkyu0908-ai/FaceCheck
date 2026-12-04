"""LOPO 학습·평가 실행: config → 분할 → fold별 학습/검증/테스트 → experiments/ 기록.

출력 폴더 (LOPO, run_experiment):
    config.yaml, metrics.json, predictions.csv, curves.png,
    fold<k>_<인물>/history.csv, weights/fold<k>_<인물>.pt (git 제외)

출력 폴더 (데모용 최종 모델, run_final — 모든 인물로 학습, 테스트 점수 없음):
    config.yaml, final.json, history.csv, curves.png, weights/final.pt (git 제외)
"""

from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from facecheck.data import FaceCropDataset, build_transforms
from facecheck.metrics import compute_metrics, summarize
from facecheck.models import build_model
from facecheck.splits import Fold, _split_val, lopo_folds, prepare_frames

DEFAULTS: dict = {
    "name": "experiment",
    # crop_size: 전처리(extract_faces --size)가 저장한 크롭 한 변. 데모 추론이 같은 크기로 잘라야 학습과 같아진다
    "data": {"index": "data/crops/index.csv", "crops_root": "data/crops", "crop_scale": 1.5,
             "crop_size": 256, "input_size": 224, "merge_people": None, "exclude_multi_face": True,
             "train_attacks": None, "val_ratio": 0.2},
    "model": {"name": "mobilenet_v3_small", "pretrained": True, "finetune": "full"},
    "train": {"epochs": 10, "batch_size": 32, "lr": 3.0e-4, "weight_decay": 1.0e-4,
              "seed": 42, "num_workers": 0, "num_threads": None},
    "augment": {"color_jitter": True, "blur": False, "jpeg": False},
}


def _merge(base: dict, over: dict) -> dict:
    """중첩 dict 병합 (over가 우선)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config_dict(d: dict) -> dict:
    """빠진 키를 기본값으로 채운 config를 돌려준다."""
    return _merge(DEFAULTS, d)


def load_config(path: Path) -> dict:
    """yaml config를 읽어 기본값과 병합한다."""
    with open(path, encoding="utf-8") as f:
        return load_config_dict(yaml.safe_load(f) or {})


def set_seed(seed: int) -> None:
    """재현성을 위해 Python·NumPy·torch 난수를 고정한다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_threads(num_threads: int | None, cpu_count: int | None = None) -> int:
    """CPU 학습 스레드 수. None이면 논리 코어의 2/3.

    하이브리드 CPU(P·E 코어)에서 논리 코어를 전부 쓰면 동기화 비용 때문에 오히려 느려진다
    (Core Ultra 5 125H 실측: 18스레드 44ms/장 vs 12스레드 14ms/장, MobileNetV3 학습).
    """
    if num_threads:
        return int(num_threads)
    n = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(1, round(n * 2 / 3))


def pick_device() -> torch.device:
    """cuda → mps → cpu 순으로 기기를 고른다."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _loader(df: pd.DataFrame, cfg: dict, train: bool) -> DataLoader:
    d, t = cfg["data"], cfg["train"]
    tf = build_transforms(train, d["input_size"], cfg["augment"])
    ds = FaceCropDataset(df, Path(d["crops_root"]), d["crop_scale"], tf)
    return DataLoader(ds, batch_size=t["batch_size"], shuffle=train,
                      num_workers=t["num_workers"], generator=torch.Generator().manual_seed(t["seed"]))


def _run_epoch(model, loader, loss_fn, device, optimizer=None) -> float:
    """한 epoch 학습(optimizer 있음) 또는 평가 손실 계산. 평균 손실을 돌려준다."""
    model.train(optimizer is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x).squeeze(1), y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
    return total / max(n, 1)


@torch.no_grad()
def _predict(model, loader, device) -> np.ndarray:
    """spoof 확률(sigmoid)을 데이터 순서대로 돌려준다."""
    model.eval()
    out = np.zeros(len(loader.dataset), dtype=float)
    for x, _, idx in loader:
        out[idx.numpy()] = torch.sigmoid(model(x.to(device)).squeeze(1)).cpu().numpy()
    return out


def _fit(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: dict, device: torch.device, tag: str,
         history_path: Path) -> tuple[nn.Module, dict, int]:
    """train_df로 학습하고 val 손실이 가장 낮은 epoch를 고른다. (모델, best state_dict, best epoch)."""
    t, m = cfg["train"], cfg["model"]
    set_seed(t["seed"])
    model = build_model(m["name"], m["pretrained"], m["finetune"]).to(device)
    n_real = int((train_df["y"] == 0).sum())
    n_spoof = int((train_df["y"] == 1).sum())
    pos_weight = torch.tensor(n_real / n_spoof if n_spoof else 1.0, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])

    train_dl = _loader(train_df, cfg, train=True)
    val_dl = _loader(val_df, cfg, train=False) if len(val_df) else None
    history, best_state, best_epoch, best_val = [], None, 0, float("inf")
    for epoch in range(1, t["epochs"] + 1):
        start = time.time()
        tr = _run_epoch(model, train_dl, loss_fn, device, opt)
        va = _run_epoch(model, val_dl, loss_fn, device) if val_dl else float("nan")
        sched.step()
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va, "sec": round(time.time() - start, 1)})
        print(f"  [{tag}] epoch {epoch}/{t['epochs']}  train {tr:.4f}  val {va:.4f}  "
              f"({time.time() - start:.0f}s)", flush=True)
        # val 손실 최소 epoch를 고른다. val이 비거나 손실이 계속 NaN이면 마지막 epoch.
        if val_dl is None or va < best_val or (best_state is None and epoch == t["epochs"]):
            best_val, best_epoch = va, epoch
            best_state = copy.deepcopy(model.state_dict())

    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)
    model.load_state_dict(best_state)
    return model, best_state, best_epoch


def _train_fold(fold: Fold, cfg: dict, device: torch.device, fold_dir: Path) -> tuple[dict, int, np.ndarray]:
    """fold 하나를 학습하고 (best state_dict, best epoch, test spoof 확률)을 돌려준다."""
    model, best_state, best_epoch = _fit(fold.train, fold.val, cfg, device, fold.name, fold_dir / "history.csv")
    p = _predict(model, _loader(fold.test, cfg, train=False), device)
    return best_state, best_epoch, p


def _plot_curves(histories: dict[str, pd.DataFrame], path: Path) -> None:
    """fold별 train/val 손실 곡선을 한 그림에 그린다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(histories)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax, (name, h) in zip(axes.flat, histories.items()):
        ax.plot(h["epoch"], h["train_loss"], label="train")
        ax.plot(h["epoch"], h["val_loss"], label="val")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_experiment(cfg: dict, out_dir: Path, max_folds: int | None = None) -> dict:
    """config대로 LOPO 학습·평가를 돌리고 결과(metrics.json 내용)를 돌려준다."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    torch.set_num_threads(resolve_threads(cfg["train"]["num_threads"]))
    device = pick_device()
    d = cfg["data"]

    df = prepare_frames(pd.read_csv(d["index"]), d["merge_people"], d["exclude_multi_face"])
    folds = lopo_folds(df, d["val_ratio"], d["train_attacks"])
    if max_folds:
        folds = folds[:max_folds]
    print(f"[{cfg['name']}] 기기 {device}, 인물 {df['person'].nunique()}명, 프레임 {len(df)}장, fold {len(folds)}개",
          flush=True)

    results, preds, histories = [], [], {}
    for fold in folds:
        if not (fold.test["y"] == 1).any():
            print(f"  ! {fold.name}: 테스트 인물에 위조 영상이 없어 APCER·ACER·AUC는 계산하지 않습니다", flush=True)
        state, best_epoch, p = _train_fold(fold, cfg, device, out_dir / fold.name)
        (out_dir / "weights").mkdir(exist_ok=True)
        torch.save(state, out_dir / "weights" / f"{fold.name}.pt")
        histories[fold.name] = pd.read_csv(out_dir / fold.name / "history.csv")
        metrics = compute_metrics(fold.test["y"].tolist(), p.tolist(), fold.test["attack"].tolist())
        results.append({"name": fold.name, "test_person": fold.test_person,
                        "best_epoch": best_epoch, "metrics": metrics})
        preds.append(pd.DataFrame({"fold": fold.name, "rel_path": fold.test["rel_path"],
                                   "person": fold.test["person"], "label": fold.test["label"],
                                   "attack": fold.test["attack"], "p_spoof": p}))
        show = {k: "-" if metrics[k] is None else f"{metrics[k]:.3f}" for k in ("accuracy", "acer", "bpcer")}
        print(f"  → {fold.name}: acc {show['accuracy']}  ACER {show['acer']}  BPCER {show['bpcer']}", flush=True)

    res = {"folds": results, "summary": summarize([r["metrics"] for r in results])}
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.concat(preds, ignore_index=True).to_csv(out_dir / "predictions.csv", index=False)
    _plot_curves(histories, out_dir / "curves.png")
    return res


def run_final(cfg: dict, out_dir: Path) -> dict:
    """데모용 최종 모델: **모든 인물**로 학습해 weights/final.pt를 저장하고 학습 정보(final.json 내용)를 돌려준다.

    - 테스트할 사람이 남지 않으므로 성능 점수는 없다. 성능은 같은 config의 LOPO 결과로 말한다.
    - epoch 선택은 LOPO와 같게 각 영상 뒤 val_ratio 구간의 val 손실로 한다 (그 구간은 학습에 쓰지 않음).
    - train_attacks를 주면 LOPO와 같게 그 공격 종류만 학습한다.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                         encoding="utf-8")
    torch.set_num_threads(resolve_threads(cfg["train"]["num_threads"]))
    device = pick_device()
    d = cfg["data"]

    df = prepare_frames(pd.read_csv(d["index"]), d["merge_people"], d["exclude_multi_face"])
    if d["train_attacks"] is not None:
        df = df[df["attack"].isin({"none", *d["train_attacks"]})]
    if df.empty:
        raise ValueError("학습할 프레임이 없습니다 (index.csv와 train_attacks를 확인하세요)")
    train, val = _split_val(df, d["val_ratio"])
    people = sorted(df["person"].unique())
    print(f"[{cfg['name']} 최종] 기기 {device}, 인물 {len(people)}명 {people}, "
          f"학습 {len(train)}장 / val {len(val)}장", flush=True)

    _, state, best_epoch = _fit(train, val, cfg, device, "final", out_dir / "history.csv")
    (out_dir / "weights").mkdir(exist_ok=True)
    torch.save(state, out_dir / "weights" / "final.pt")
    history = pd.read_csv(out_dir / "history.csv")
    _plot_curves({"final": history}, out_dir / "curves.png")

    best_val = history.loc[history["epoch"] == best_epoch, "val_loss"].iloc[0]
    info = {
        "people": people,
        "n_train": int(len(train)), "n_val": int(len(val)),
        "n_train_by_attack": {str(k): int(v) for k, v in train["attack"].value_counts().sort_index().items()},
        "best_epoch": int(best_epoch),
        "best_val_loss": None if pd.isna(best_val) else float(best_val),
    }
    (out_dir / "final.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


def _fmt(s: dict | None) -> str:
    """{"mean", "std"} → '0.123 ± 0.045' (값 없으면 '-')."""
    if not s or s.get("mean") is None:
        return "-"
    return f"{s['mean']:.3f} ± {s['std']:.3f}"


def markdown_row(cfg: dict, res: dict, exp_name: str) -> str:
    """experiments/README.md 결과 표에 붙일 한 줄."""
    s = res["summary"]
    ap = s.get("apcer", {})
    apcer = " / ".join(f"{a} {_fmt(ap[a])}" for a in sorted(ap)) or "-"
    note = f"train_attacks={cfg['data']['train_attacks']}" if cfg["data"]["train_attacks"] else ""
    return (f"| {exp_name} | {cfg['model']['name']} ({cfg['model']['finetune']}) | LOPO {len(res['folds'])} fold "
            f"| {_fmt(s.get('acer'))} | {apcer} | {_fmt(s.get('bpcer'))} | {_fmt(s.get('auc'))} | {note} |")
