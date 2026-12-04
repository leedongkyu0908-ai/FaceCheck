"""교차 검증 기준점: 다른 사람들의 테스트 점수로 정한 EER 기준점으로 다시 채점한다.

- fold k(테스트 인물 k)의 기준점은 k를 뺀 나머지 fold들의 테스트 예측(각자 자기를 안 본 모델의 점수)으로 정한다.
  → 테스트 인물 k의 정답은 기준점 결정에 쓰이지 않는다.
- val(같은 영상의 뒤 구간)은 너무 쉬워서 기준점이 0.5 근처에서 움직이지 않으므로 쓰지 않는다.
- global_threshold: 모든 사람의 점수로 정한 기준점 → 데모 앱(전체 데이터로 학습한 모델)에 쓸 값.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from facecheck.metrics import compute_metrics, eer_threshold, summarize


def _y(df: pd.DataFrame) -> list[int]:
    return (df["label"] == "spoof").astype(int).tolist()


def _safe_eer(df: pd.DataFrame, default: float = 0.5) -> tuple[float, bool]:
    """EER 기준점. real·spoof가 모두 있어야 하며, 없으면 (default, True)."""
    y = _y(df)
    if len(set(y)) < 2:
        return default, True
    return eer_threshold(y, df["p_spoof"].tolist()), False


def oof_rescore(pred: pd.DataFrame) -> dict:
    """predictions.csv(fold, person, label, attack, p_spoof)를 fold별 교차 검증 기준점으로 다시 채점."""
    folds = []
    for name in pred["fold"].drop_duplicates():
        test = pred[pred["fold"] == name]
        others = pred[pred["fold"] != name]
        thr, fallback = _safe_eer(others)
        m = compute_metrics(_y(test), test["p_spoof"].tolist(), test["attack"].tolist(), threshold=thr)
        folds.append({"name": name, "test_person": str(test["person"].iloc[0]),
                      "threshold": thr, "threshold_fallback": fallback, "metrics": m})
    return {
        "method": "oof_eer (다른 사람들의 테스트 점수로 정한 EER 기준점)",
        "global_threshold": _safe_eer(pred)[0],
        "folds": folds,
        "summary": summarize([f["metrics"] for f in folds]),
    }


def rescore_dir(exp_dir: Path) -> dict:
    """이미 끝난 실험 폴더의 predictions.csv로 교차 검증 기준점을 계산해 metrics.json에 추가한다."""
    exp_dir = Path(exp_dir)
    res = oof_rescore(pd.read_csv(exp_dir / "predictions.csv"))
    path = exp_dir / "metrics.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["threshold_oof"] = res
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return res
