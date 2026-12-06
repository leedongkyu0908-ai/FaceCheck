"""Grad-CAM 분석: 모델이 화면 테두리·배경이 아니라 얼굴을 보고 판정하는지 확인한다.

사용 예:
    python scripts/gradcam.py experiments/20261205_0132_mobilenet_v3_sizeaug
    python scripts/gradcam.py experiments/<폴더> --per-group 60 --examples 4

- LOPO fold 가중치(experiments/<폴더>/weights/<fold>.pt)로 그 fold의 **테스트 인물**(학습에 없던 사람) 크롭을 본다.
- 근거 방향: 정답 쪽 (Real은 real 근거, 위조는 spoof 근거).
- 저장 (얼굴이 드러나지 않아 커밋 가능): experiments/<폴더>/gradcam/
    mean_cam.png   종류별(Real / 폰 / 인쇄) 평균 히트맵 + 얼굴 박스 점선
    gradcam.json   종류별·fold별 face_ratio(히트맵 중 얼굴 박스 안 비율)와 기준선(얼굴 박스 면적 비율)
- --examples N: 종류별 예시 오버레이 N장을 data/gradcam/<폴더>/ 에 저장 (얼굴 이미지 → git 제외 폴더, 커밋 금지)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.data import build_transforms  # noqa: E402
from facecheck.gradcam import face_area, face_ratio, grad_cam, overlay  # noqa: E402
from facecheck.models import build_model  # noqa: E402

GROUPS = {"real": "Real", "phone": "Phone screen", "print": "Printed photo"}


def group_of(row) -> str:
    """predictions.csv 행 → real / phone / print (위조 종류는 attack 열)."""
    return "real" if row["label"] == "real" else str(row["attack"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LOPO 실험의 Grad-CAM 분석 (평균 히트맵 + 얼굴 박스 안 비율)")
    p.add_argument("exp", type=Path, help="실험 폴더 (config.yaml, predictions.csv, weights/ 필요)")
    p.add_argument("--per-group", type=int, default=40, help="fold·종류마다 볼 프레임 수 (기본 40)")
    p.add_argument("--examples", type=int, default=0, help="종류별 예시 오버레이 저장 수 (data/gradcam/, 커밋 금지)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def plot_mean(means: dict[str, np.ndarray], ratios: dict[str, float], base: float, crop_scale: float,
              path: Path) -> None:
    """종류별 평균 히트맵 한 줄 + 가운데 얼굴 박스 점선."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, len(means), figsize=(3.6 * len(means), 3.9), squeeze=False)
    for ax, (g, cam) in zip(axes[0], means.items()):
        h, w = cam.shape
        ax.imshow(cam, cmap="jet", vmin=0, vmax=1)
        fw, fh = w / crop_scale, h / crop_scale
        ax.add_patch(Rectangle(((w - fw) / 2, (h - fh) / 2), fw, fh, fill=False, ec="white", ls="--", lw=1.5))
        ax.set_title(f"{GROUPS.get(g, g)}\ninside face box {ratios[g]:.0%} (uniform {base:.0%})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    args = parse_args()
    cfg = yaml.safe_load((args.exp / "config.yaml").read_text(encoding="utf-8"))
    d, m = cfg["data"], cfg["model"]
    root = Path(d["crops_root"]) / f"s{d['crop_scale']:g}"
    transform = build_transforms(False, d["input_size"])
    pred = pd.read_csv(args.exp / "predictions.csv")
    pred["group"] = pred.apply(group_of, axis=1)
    out_dir = args.exp / "gradcam"
    out_dir.mkdir(exist_ok=True)
    ex_dir = Path("data") / "gradcam" / args.exp.name
    rng = np.random.default_rng(args.seed)

    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    ratio_rows = []
    n_saved: dict[str, int] = {}
    for fold, fdf in pred.groupby("fold", sort=True):
        wpath = args.exp / "weights" / f"{fold}.pt"
        if not wpath.exists():
            print(f"  ! {fold}: 가중치가 없어 건너뜀 ({wpath})")
            continue
        model = build_model(m["name"], pretrained=False, finetune="full")
        model.load_state_dict(torch.load(wpath, map_location="cpu"))
        model.eval()
        for g, gdf in fdf.groupby("group"):
            pick = gdf.iloc[rng.permutation(len(gdf))[:args.per_group]]
            imgs = [Image.open(root / r).convert("RGB") for r in pick["rel_path"]]
            for i in range(0, len(imgs), args.batch):
                batch = imgs[i:i + args.batch]
                x = torch.stack([transform(im) for im in batch])
                cams = grad_cam(model, x, -1.0 if g == "real" else 1.0)
                sums[g] = sums.get(g, 0) + cams.sum(axis=0)
                counts[g] = counts.get(g, 0) + len(cams)
                for cam, im in zip(cams, batch):
                    ratio_rows.append({"fold": fold, "group": g, "face_ratio": face_ratio(cam, d["crop_scale"])})
                    if n_saved.get(g, 0) < args.examples:
                        ex_dir.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(overlay(im.resize(cam.shape[::-1]), cam)).save(
                            ex_dir / f"{g}_{n_saved.get(g, 0):02d}_{fold}.jpg", quality=92)
                        n_saved[g] = n_saved.get(g, 0) + 1
        print(f"  {fold}: 완료", flush=True)

    if not counts:
        sys.exit("분석한 프레임이 없습니다. weights/ 폴더와 data/crops 가 있는지 확인하세요.")
    order = [g for g in GROUPS if g in sums] + [g for g in sums if g not in GROUPS]
    means = {g: sums[g] / counts[g] for g in order}
    means = {g: c / c.max() if c.max() > 0 else c for g, c in means.items()}
    rdf = pd.DataFrame(ratio_rows)
    ratios = rdf.groupby("group")["face_ratio"].mean().to_dict()
    base = face_area(d["crop_scale"])
    plot_mean(means, ratios, base, d["crop_scale"], out_dir / "mean_cam.png")
    result = {
        "experiment": args.exp.name,
        "direction": "정답 쪽 근거 (real은 -로짓, 위조는 +로짓)",
        "face_area_baseline": base,
        "face_ratio": {g: {"mean": float(ratios[g]), "n": int(counts[g])} for g in order},
        "face_ratio_by_fold": rdf.groupby(["fold", "group"])["face_ratio"].mean().round(4).unstack().to_dict(),
    }
    (out_dir / "gradcam.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n저장: {out_dir / 'mean_cam.png'}, {out_dir / 'gradcam.json'}")
    print(f"얼굴 박스 안 히트맵 비율 (고르게 퍼지면 {base:.0%}):")
    for g in order:
        print(f"  {GROUPS.get(g, g):>14}: {ratios[g]:.1%}  (n={counts[g]})")
    if n_saved:
        print(f"예시 오버레이: {ex_dir} (얼굴 이미지 — 커밋하지 마세요)")


if __name__ == "__main__":
    main()
