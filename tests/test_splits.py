"""사람 단위 LOPO 분할 테스트 (가짜 index.csv DataFrame 사용)."""

import pandas as pd
import pytest

from facecheck.splits import lopo_folds, prepare_frames


def _rows(person, video, attack, n, n_faces=None):
    """한 영상의 프레임 n장을 index.csv 행 형식으로 만든다."""
    y = 0 if attack == "none" else 1
    return [{
        "rel_path": f"{person}/{video}/f{i:06d}.jpg", "person_id": person,
        "label": "real" if y == 0 else "spoof", "y": y, "attack": attack,
        "video": video, "frame_idx": i,
        "n_faces": (n_faces or {}).get(i, 1),
    } for i in range(n)]


def _toy() -> pd.DataFrame:
    rows = []
    rows += _rows("a1", "real_s1_a.mp4", "none", 10)
    rows += _rows("a1", "spoof_phone_s1_a.mp4", "phone", 4)
    rows += _rows("a1", "spoof_print_s1_a.mp4", "print", 4, n_faces={2: 2})  # 얼굴 2개 프레임
    rows += _rows("a2", "real_s1_a.mp4", "none", 10)
    rows += _rows("a2", "single.mp4", "none", 1)
    rows += _rows("a2", "spoof_phone_s1_a.mp4", "phone", 4)
    for p in ("b1", "b2"):
        rows += _rows(p, "real_s1_b.mp4", "none", 4)
        rows += _rows(p, "spoof_phone_s1_b.mp4", "phone", 4)
        rows += _rows(p, "spoof_print_s1_b.mp4", "print", 4)
    return pd.DataFrame(rows)


def test_merge_and_exclude_multi_face():
    df = prepare_frames(_toy(), merge_people=[["b1", "b2"]])
    assert set(df.person) == {"a1", "a2", "b1"}  # b2 → b1
    assert (df.n_faces <= 1).all()
    assert len(df) == len(_toy()) - 1


def test_merge_ignores_missing_ids():
    with pytest.warns(UserWarning, match="b9"):
        df = prepare_frames(_toy(), merge_people=[["b1", "b9"]])  # b9 없음 → 경고만
    assert "b1" in set(df.person)


def test_lopo_no_person_leak():
    folds = lopo_folds(prepare_frames(_toy(), merge_people=[["b1", "b2"]]))
    assert [f.test_person for f in folds] == ["a1", "a2", "b1"]
    assert folds[0].name == "fold1_a1"
    for f in folds:
        assert set(f.test.person) == {f.test_person}
        assert f.test_person not in set(f.train.person) | set(f.val.person)


def test_val_tail_per_video():
    # 영상 하나 프레임 10장 → 뒤 2장(frame_idx 큰 쪽)이 val, 1장짜리 영상은 전부 train
    f = lopo_folds(prepare_frames(_toy()))[0]
    v = f.val[(f.val.person == "a2") & (f.val.video == "real_s1_a.mp4")]
    assert sorted(v.frame_idx) == [8, 9]
    assert "single.mp4" not in set(f.val.video)
    assert "single.mp4" in set(f.train.video)
    # train과 val은 겹치지 않는다
    assert not set(f.train.rel_path) & set(f.val.rel_path)


def test_train_attacks_filter_keeps_test():
    f = lopo_folds(prepare_frames(_toy()), train_attacks=["phone"])[0]
    assert "print" not in set(f.train.attack) | set(f.val.attack)
    assert "none" in set(f.train.attack)  # Real은 남긴다
    assert "print" in set(f.test.attack)  # 테스트에는 학습에 없던 공격도 남김


def test_lopo_needs_two_people():
    with pytest.raises(ValueError, match="2명"):
        lopo_folds(prepare_frames(_toy()[lambda d: d.person_id == "a1"]))


def test_val_tail_per_original_video_after_merge():
    # b1·b2를 합쳐도 영상 이름이 같은(real_s1_b.mp4) 두 영상은 각각 뒤 20%가 val
    df = pd.DataFrame(_rows("a1", "real_s1_a.mp4", "none", 4)
                      + _rows("b1", "real_s1_b.mp4", "none", 10)
                      + _rows("b2", "real_s1_b.mp4", "none", 4))  # 길이가 다른 같은 이름 영상
    f = lopo_folds(prepare_frames(df, merge_people=[["b1", "b2"]]))[0]  # test=a1
    v = f.val[f.val.video == "real_s1_b.mp4"]
    assert sorted(v[v.person_id == "b1"].frame_idx) == [8, 9]
    assert sorted(v[v.person_id == "b2"].frame_idx) == [3]


def test_train_attacks_unknown_name():
    with pytest.raises(ValueError, match="phnoe"):
        lopo_folds(prepare_frames(_toy()), train_attacks=["phnoe"])


def test_all_data_split_uses_everyone():
    from facecheck.splits import all_data_split
    df = prepare_frames(_toy(), merge_people=[["b1", "b2"]])
    f = all_data_split(df)
    assert f.name == "final" and len(f.test) == 0
    assert set(f.train.person) == {"a1", "a2", "b1"}
    assert len(f.train) + len(f.val) == len(df)
