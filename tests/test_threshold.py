"""교차 검증 기준점(다른 사람들의 테스트 점수로 정한 EER 기준점) 테스트."""

import pandas as pd
import pytest

from facecheck.threshold import oof_rescore


def _pred(fold, person, reals, spoofs):
    rows = [{"fold": fold, "rel_path": f"{person}/r{i}", "person": person, "label": "real",
             "attack": "none", "p_spoof": p} for i, p in enumerate(reals)]
    rows += [{"fold": fold, "rel_path": f"{person}/s{i}", "person": person, "label": "spoof",
              "attack": "phone", "p_spoof": p} for i, p in enumerate(spoofs)]
    return rows


def _toy() -> pd.DataFrame:
    # B·C는 0.2 근처에서 갈림 → A의 기준점은 0.2 근처, A 자신의 점수(0.3/0.4)는 쓰지 않음
    return pd.DataFrame(_pred("f1_A", "A", [0.05, 0.1], [0.3, 0.4])
                        + _pred("f2_B", "B", [0.05, 0.1], [0.2, 0.9])
                        + _pred("f3_C", "C", [0.1, 0.15], [0.25, 0.8]))


def test_threshold_uses_only_other_people():
    res = oof_rescore(_toy())
    a = res["folds"][0]
    assert a["name"] == "f1_A"
    assert 0.15 < a["threshold"] <= 0.2  # B·C의 real 최대 0.15, spoof 최소 0.2
    assert a["metrics"]["apcer"] == {"phone": 0.0}  # 0.3·0.4 모두 막힘 (0.5였다면 전부 통과)


def test_threshold_independent_of_test_labels():
    # A의 점수를 바꿔도 A의 기준점은 그대로 (테스트 정답을 쓰지 않음)
    df = _toy()
    t1 = oof_rescore(df)["folds"][0]["threshold"]
    df.loc[df.person == "A", "p_spoof"] = [0.9, 0.95, 0.01, 0.02]
    assert oof_rescore(df)["folds"][0]["threshold"] == t1


def test_global_threshold_and_summary():
    res = oof_rescore(_toy())
    assert 0 < res["global_threshold"] < 1  # 데모 앱용: 모든 사람 점수로 정한 기준점
    assert "acer" in res["summary"] and res["summary"]["acer"]["n"] == 3


def test_single_fold_falls_back_to_default():
    # 다른 사람이 없으면(시험 실행 1 fold) 기준점을 정할 수 없음 → 0.5로 두고 표시
    res = oof_rescore(_toy()[lambda d: d.fold == "f1_A"])
    assert res["folds"][0]["threshold"] == 0.5 and res["folds"][0]["threshold_fallback"] is True


def test_rescore_dir_updates_metrics_json(tmp_path):
    import json
    from facecheck.threshold import rescore_dir
    _toy().to_csv(tmp_path / "predictions.csv", index=False)
    (tmp_path / "metrics.json").write_text(json.dumps({"folds": [], "summary": {}}), encoding="utf-8")
    res = rescore_dir(tmp_path)
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["threshold_oof"]["global_threshold"] == res["global_threshold"]
    assert saved["folds"] == []  # 기존 내용은 그대로
