"""위조 탐지 지표 테스트 (손으로 계산한 값과 비교)."""

import pytest

from facecheck.metrics import compute_metrics, summarize


def test_metrics_hand_computed():
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.7, 0.3, 0.9, 0.4, 0.8, 0.95]  # real 1개 거부, phone 1개 통과
    a = ["none"] * 4 + ["phone", "phone", "print", "print"]
    m = compute_metrics(y, p, a)
    assert m["bpcer"] == 0.25 and m["apcer"] == {"phone": 0.5, "print": 0.0}
    assert m["apcer_max"] == 0.5 and m["acer"] == pytest.approx(0.375)
    assert m["accuracy"] == 0.75 and m["n"] == 8
    assert m["f1"] == pytest.approx(0.75)  # TP 3, FP 1, FN 1
    assert m["auc"] == pytest.approx(0.9375)


def test_metrics_no_spoof():
    m = compute_metrics([0, 0, 0], [0.1, 0.6, 0.2], ["none"] * 3)
    assert m["auc"] is None and m["apcer"] == {} and m["apcer_max"] is None and m["acer"] is None
    assert m["bpcer"] == pytest.approx(1 / 3)


def test_metrics_no_real():
    m = compute_metrics([1, 1], [0.9, 0.2], ["phone", "phone"])
    assert m["bpcer"] is None and m["acer"] is None and m["auc"] is None
    assert m["apcer"] == {"phone": 0.5}


def test_summarize_skips_none():
    s = summarize([{"acer": 0.2, "auc": None, "apcer": {"phone": 0.1}},
                   {"acer": 0.4, "auc": 0.9, "apcer": {"phone": 0.3}}])
    assert s["acer"]["mean"] == pytest.approx(0.3) and s["auc"] == {"mean": 0.9, "std": 0.0, "n": 1}
    assert s["apcer"]["phone"]["mean"] == pytest.approx(0.2)


def test_metrics_no_spoof_f1_is_none():
    # 위조가 없는 fold의 F1은 정의되지 않음 → 0.0으로 평균을 깎지 않도록 None
    m = compute_metrics([0, 0, 0], [0.1, 0.6, 0.2], ["none"] * 3)
    assert m["f1"] is None


def test_eer_threshold():
    from facecheck.metrics import eer_threshold
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    p = [0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.7, 0.8]
    # 0.35와 0.4 사이(중간값 0.375)에서 BPCER 1/4(0.4 거부) = APCER 1/4(0.35 통과)
    assert eer_threshold(y, p) == pytest.approx(0.375)


def test_eer_threshold_needs_both_classes():
    from facecheck.metrics import eer_threshold
    with pytest.raises(ValueError):
        eer_threshold([0, 0], [0.1, 0.2])
