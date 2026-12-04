"""위조 탐지 지표 (ISO/IEC 30107-3 방식, Spoof를 양성으로 본다).

- APCER: 위조를 진짜로 통과시킨 비율 (공격 종류별, 최악값 = apcer_max)
- BPCER: 진짜를 위조로 막은 비율
- ACER : (apcer_max + bpcer) / 2
계산할 수 없는 값(예: 테스트 인물에 위조가 없음)은 None으로 둔다.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def compute_metrics(y_true: Sequence[int], p_spoof: Sequence[float], attacks: Sequence[str],
                    threshold: float = 0.5) -> dict:
    """프레임별 정답·spoof 확률·공격 종류로 지표 dict를 만든다."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_spoof, dtype=float)
    att = np.asarray(attacks, dtype=object)
    pred = (p >= threshold).astype(int)

    real = y == 0
    bpcer = float(pred[real].mean()) if real.any() else None
    apcer: dict[str, float] = {}
    for a in sorted(set(att[y == 1])):
        mask = (y == 1) & (att == a)
        apcer[str(a)] = float((pred[mask] == 0).mean())
    apcer_max = max(apcer.values()) if apcer else None
    acer = (apcer_max + bpcer) / 2 if apcer_max is not None and bpcer is not None else None
    both = len(set(y.tolist())) == 2

    return {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else None,
        # 위조가 없으면 F1은 정의되지 않음 (0.0으로 두면 fold 평균을 깎는다)
        "f1": float(f1_score(y, pred, zero_division=0)) if (y == 1).any() else None,
        "auc": float(roc_auc_score(y, p)) if both else None,
        "bpcer": bpcer,
        "apcer": apcer,
        "apcer_max": apcer_max,
        "acer": acer,
    }


def eer_threshold(y_true: Sequence[int], p_spoof: Sequence[float]) -> float:
    """BPCER(진짜 거부율)와 전체 APCER(위조 통과율)가 가장 가까워지는 기준점(EER 지점).

    후보는 정렬된 고유 점수들의 중간값이다 (점수 바로 위·아래가 아니라 가운데에 두어 안정적).
    판정은 p >= 기준점이면 spoof. 같은 차이가 여러 개면 그 후보들의 중앙값을 쓴다.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p_spoof, dtype=float)
    if len(set(y.tolist())) < 2:
        raise ValueError("기준점을 정하려면 real과 spoof가 모두 있어야 합니다")
    u = np.unique(p)
    cands = np.concatenate([[u[0] - 1e-6], (u[:-1] + u[1:]) / 2, [u[-1] + 1e-6]])
    real, spoof = np.sort(p[y == 0]), np.sort(p[y == 1])
    bpcer = 1 - np.searchsorted(real, cands, side="left") / len(real)  # real 중 p >= t 비율
    apcer = np.searchsorted(spoof, cands, side="left") / len(spoof)  # spoof 중 p < t 비율
    diff = np.abs(bpcer - apcer)
    best = cands[diff == diff.min()]
    return float(np.median(best))


def _stat(values: list) -> dict:
    """None을 뺀 값들의 평균·표준편차(ddof=0)·개수."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}


def summarize(per_fold: list[dict]) -> dict:
    """fold별 지표를 평균 ± 표준편차로 요약한다. apcer는 공격 종류별로 요약."""
    out: dict = {}
    keys = [k for k in dict.fromkeys(k for m in per_fold for k in m) if k not in ("apcer", "n")]
    for k in keys:
        out[k] = _stat([m.get(k) for m in per_fold])
    attacks = sorted({a for m in per_fold for a in (m.get("apcer") or {})})
    out["apcer"] = {a: _stat([(m.get("apcer") or {}).get(a) for m in per_fold]) for a in attacks}
    return out
