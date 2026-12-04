"""LOPO 학습·평가 실행: config → 분할 → fold별 학습/검증/테스트 → experiments/ 기록.

출력 폴더:
    config.yaml, metrics.json, predictions.csv, curves.png,
    fold<k>_<인물>/history.csv, weights/fold<k>_<인물>.pt (git 제외)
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
from facecheck.splits import Fold, all_data_split, lopo_folds, prepare_frames
from facecheck.threshold import oof_rescore

DEFAULTS: dict = {
    "name": "experiment",
    "data": {"index": "data/crops/index.csv", "crops_root": "data/crops", "crop_scale": 1.5,
             "input_size": 224, "merge_people": None, "exclude_multi_face": True,
             "train_attacks": None, "val_ratio": 0.2},
    "model": {"name": "mobilenet_v3_small", "pretrained": True, "finetune": "full"},
    "train": {"epochs": 10, "batch_size": 32, "lr": 3.0e-4, "weight_decay": 1.0e-4,
              "seed": 42, "num_workers": 0, "num_threads": None},
    "augment": {"color_jitter": True, "blur": False, "jpeg": False, "scale_min": 0.8, "res_jitter": False},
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


def _train_fold(fold: Fold, cfg: dict, device: torch.device, fold_dir: Path) -> tuple[dict, int, np.ndarray]:
    """fold 하나를 학습하고 (best state_dict, best epoch, test spoof 확률)을 돌려준다."""
    t, m = cfg["train"], cfg["model"]
    set_seed(t["seed"])
    model = build_model(m["name"], m["pretrained"], m["finetune"]).to(device)
    n_real = int((fold.train["y"] == 0).sum())
    n_spoof = int((fold.train["y"] == 1).sum())
    pos_weight = torch.tensor(n_real / n_spoof if n_spoof else 1.0, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t["epochs"])

    train_dl = _loader(fold.train, cfg, train=True)
    val_dl = _loader(fold.val, cfg, train=False) if len(fold.val) else None
    history, best_state, best_epoch, best_val = [], None, 0, float("inf")
    for epoch in range(1, t["epochs"] + 1):
        start = time.time()
        tr = _run_epoch(model, train_dl, loss_fn, device, opt)
        va = _run_epoch(model, val_dl, loss_fn, device) if val_dl else float("nan")
        sched.step()
        history.append({"epoch": epoch, "train_loss": tr, "val_loss": va, "sec": round(time.time() - start, 1)})
        print(f"  [{fold.name}] epoch {epoch}/{t['epochs']}  train {tr:.4f}  val {va:.4f}  "
              f"({time.time() - start:.0f}s)", flush=True)
        # val 손실 최소 epoch를 고른다. val이 비거나 손실이 계속 NaN이면 마지막 epoch.
        if val_dl is None or va < best_val or (best_state is None and epoch == t["epochs"]):
            best_val, best_epoch = va, epoch
            best_state = copy.deepcopy(model.state_dict())

    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
    model.load_state_dict(best_state)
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

    pred = pd.concat(preds, ignore_index=True)
    res = {"folds": results, "summary": summarize([r["metrics"] for r in results]),
           "threshold_oof": oof_rescore(pred)}  # 임계값 0.5 대신 교차 검증 기준점으로 다시 채점
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    pred.to_csv(out_dir / "predictions.csv", index=False)
    _plot_curves(histories, out_dir / "curves.png")
    return res


def train_final(cfg: dict, out_path: Path, threshold: float) -> dict:
    """모든 사람 데이터로 데모용 최종 모델을 학습해 체크포인트 하나로 저장한다.

    저장 내용: state_dict, 모델 설정, 입력 크기, 크롭 범위, 기준점(LOPO에서 정한 데모용 값), 학습 인물 ID.
    threshold는 LOPO 모델들의 점수로 정한 값이라 이 모델에서는 리허설(처음 보는 사람)로 다시 확인해야 한다.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(resolve_threads(cfg["train"]["num_threads"]))
    device = pick_device()
    d = cfg["data"]
    df = prepare_frames(pd.read_csv(d["index"]), d["merge_people"], d["exclude_multi_face"])
    fold = all_data_split(df, d["val_ratio"], d["train_attacks"])
    people = sorted(df["person"].unique())
    print(f"[{cfg['name']} 최종] 기기 {device}, 인물 {len(people)}명, 학습 {len(fold.train)}장, val {len(fold.val)}장",
          flush=True)
    state, best_epoch, _ = _train_fold(fold, cfg, device, out_path.parent / f"{out_path.stem}_history")
    info = {"best_epoch": best_epoch, "people": people, "threshold": float(threshold)}
    torch.save({"state_dict": state, "model": cfg["model"], "input_size": d["input_size"],
                "crop_scale": d["crop_scale"], "threshold": float(threshold), "people": people,
                "best_epoch": best_epoch, "config": cfg}, out_path)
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
