"""얼굴 크기별 진짜 얼굴 거부율(BPCER) — '가까우면 SPOOF' 지름길 점검 (이슈 #20).

사용 예:
    python scripts/analyze_size.py experiments/20261204_0940_mobilenet_v3 [다른 실험 ...]
    python scripts/analyze_size.py <실험> --by px     # 얼굴 너비(px) 기준

기준점은 metrics.json의 threshold_oof.global_threshold (없으면 0.5). 처음 보는 사람(LOPO) 예측만 쓴다.
기본은 얼굴 너비 / 화면 너비 비율 기준이다 (노트북마다 해상도가 달라 px 비교는 섞인다: a 1920px, b 1280px).
화면 너비는 data/raw의 원본 영상에서 읽는다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

# src/ 를 import 경로에 추가 (설치 없이 실행 가능하도록)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from facecheck.analysis import size_bias  # noqa: E402


def add_frame_width(index: pd.DataFrame, raw: Path) -> pd.DataFrame:
    """index에 원본 영상의 화면 너비(frame_w) 열을 붙인다."""
    widths = {}
    for pid, video in index[["person_id", "video"]].drop_duplicates().itertuples(index=False):
        path = raw / pid / (video if str(video).endswith(".mp4") else f"{video}.mp4")
        cap = cv2.VideoCapture(str(path))
        widths[(pid, video)] = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or float("nan")
        cap.release()
    return index.assign(frame_w=[widths[k] for k in zip(index["person_id"], index["video"])])


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 콘솔 한글 깨짐 방지
    p = argparse.ArgumentParser(description="얼굴 크기별 진짜 얼굴 거부율")
    p.add_argument("exp_dirs", type=Path, nargs="+")
    p.add_argument("--index", type=Path, default=Path("data/crops/index.csv"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"), help="원본 영상 루트 (화면 너비 읽기용)")
    p.add_argument("--by", choices=["ratio", "px"], default="ratio")
    args = p.parse_args()
    index = pd.read_csv(args.index)
    if args.by == "ratio":
        index = add_frame_width(index, args.raw)
    unit = "얼굴 너비 / 화면 너비" if args.by == "ratio" else "얼굴 너비(px)"
    for d in args.exp_dirs:
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        thr = metrics.get("threshold_oof", {}).get("global_threshold", 0.5)
        t = size_bias(pd.read_csv(d / "predictions.csv"), index, thr, by=args.by)
        print(f"\n== {d.name} (기준점 {thr:.3f}) — 진짜 얼굴의 {unit}별")
        print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
