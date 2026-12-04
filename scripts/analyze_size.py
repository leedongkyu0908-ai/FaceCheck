"""얼굴 크기별 진짜 얼굴 거부율(BPCER) — '가까우면 SPOOF' 지름길 점검 (이슈 #20).

사용 예:
    python scripts/analyze_size.py experiments/20261204_0940_mobilenet_v3 [다른 실험 ...]

기준점은 metrics.json의 threshold_oof.global_threshold (없으면 0.5). 처음 보는 사람(LOPO) 예측만 쓴다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.analysis import size_bias  # noqa: E402


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    p = argparse.ArgumentParser(description="얼굴 크기별 진짜 얼굴 거부율")
    p.add_argument("exp_dirs", type=Path, nargs="+")
    p.add_argument("--index", type=Path, default=Path("data/crops/index.csv"))
    args = p.parse_args()
    index = pd.read_csv(args.index)
    for d in args.exp_dirs:
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        thr = metrics.get("threshold_oof", {}).get("global_threshold", 0.5)
        t = size_bias(pd.read_csv(d / "predictions.csv"), index, thr)
        print(f"\n== {d.name} (기준점 {thr:.3f}) — 진짜 얼굴의 얼굴 너비(px)별")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
