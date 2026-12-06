"""오류 분석: 진짜 얼굴의 얼굴 크기별 거부율(BPCER) — '얼굴이 크면 위조' 지름길 점검용."""

from __future__ import annotations

import pandas as pd

SIZE_BINS = (0, 150, 250, 350, 450, 10_000)  # 얼굴 박스 너비(px) 구간
# 얼굴 너비 / 화면 너비 구간. 노트북마다 해상도가 달라(a 1920px, b 1280px) 비교는 이쪽이 맞다
RATIO_BINS = (0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 1.0)


def _labels(bins, pct: bool) -> list[str]:
    f = (lambda v: f"{round(v * 100)}") if pct else (lambda v: f"{v}")
    unit = "%" if pct else ""
    last = 1.0 if pct else 10_000
    return [f"{f(a)}~{f(b)}{unit}" if b < last else f"{f(a)}{unit}~" for a, b in zip(bins[:-1], bins[1:])]


def size_bias(pred: pd.DataFrame, index: pd.DataFrame, threshold: float,
              bins: tuple | None = None, by: str = "px") -> pd.DataFrame:
    """predictions.csv(진짜 프레임만)와 index.csv를 합쳐 얼굴 크기 구간별 n·평균 점수·BPCER를 낸다.

    by="px": 얼굴 너비 w(px) 기준 / by="ratio": w / frame_w (index에 frame_w 열 필요)
    """
    cols = ["rel_path", "w"] + (["frame_w"] if by == "ratio" else [])
    real = pred[pred["label"] == "real"].merge(index[cols], on="rel_path")
    if by == "ratio":
        bins = bins or RATIO_BINS
        value = real["w"] / real["frame_w"]
    else:
        bins = bins or SIZE_BINS
        value = real["w"]
    real = real.assign(size=pd.cut(value, list(bins), labels=_labels(bins, by == "ratio"), right=False))
    g = real.groupby("size", observed=True)["p_spoof"]
    return pd.DataFrame({"n": g.size(), "mean_p_spoof": g.mean(),
                         "bpcer": g.apply(lambda s: float((s >= threshold).mean()))}).reset_index()
