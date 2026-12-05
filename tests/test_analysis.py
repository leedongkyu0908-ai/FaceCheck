"""얼굴 크기별 오류 분석 테스트."""

import pandas as pd
import pytest

from facecheck.analysis import size_bias


def test_size_bias_bins_real_rejection():
    pred = pd.DataFrame({"rel_path": ["a", "b", "c", "d"], "label": ["real", "real", "real", "spoof"],
                         "p_spoof": [0.05, 0.5, 0.9, 0.9]})
    index = pd.DataFrame({"rel_path": ["a", "b", "c", "d"], "w": [200, 500, 520, 300]})
    t = size_bias(pred, index, threshold=0.123, bins=(0, 450, 2000))
    assert list(t["n"]) == [1, 2]
    assert list(t["bpcer"]) == pytest.approx([0.0, 1.0])  # 큰 얼굴 진짜만 거부됨 (spoof 행은 제외)


def test_size_bias_by_frame_ratio():
    # 노트북마다 해상도가 달라(a 1920px, b 1280px) px 대신 화면 너비 대비 비율로 나눈다
    pred = pd.DataFrame({"rel_path": ["a", "b"], "label": ["real", "real"], "p_spoof": [0.05, 0.9]})
    index = pd.DataFrame({"rel_path": ["a", "b"], "w": [384, 384], "frame_w": [1920, 1280]})
    t = size_bias(pred, index, threshold=0.5, by="ratio")
    assert list(t["size"].astype(str)) == ["20~25%", "30~35%"]
    assert list(t["bpcer"]) == pytest.approx([0.0, 1.0])
