"""오류 분석: 진짜 얼굴의 얼굴 크기별 거부율(BPCER) — '얼굴이 크면 위조' 지름길 점검용."""

from __future__ import annotations

import pandas as pd

SIZE_BINS = (0, 150, 250, 350, 450, 10_000)  # 얼굴 박스 너비(px) 구간


def size_bias(pred: pd.DataFrame, index: pd.DataFrame, threshold: float,
              bins: tuple[int, ...] = SIZE_BINS) -> pd.DataFrame:
    """predictions.csv(진짜 프레임만)와 index.csv의 얼굴 너비 w를 합쳐 크기 구간별 n·평균 점수·BPCER를 낸다."""
    real = pred[pred["label"] == "real"].merge(index[["rel_path", "w"]], on="rel_path")
    labels = [f"{a}~{b}" if b < 10_000 else f"{a}~" for a, b in zip(bins[:-1], bins[1:])]
    real = real.assign(size=pd.cut(real["w"], list(bins), labels=labels, right=False))
    g = real.groupby("size", observed=True)["p_spoof"]
    return pd.DataFrame({"n": g.size(), "mean_p_spoof": g.mean(),
                         "bpcer": g.apply(lambda s: float((s >= threshold).mean()))}).reset_index()
