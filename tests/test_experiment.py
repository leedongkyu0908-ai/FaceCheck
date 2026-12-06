"""학습·평가 파이프라인 스모크 테스트 (가짜 3명, 32px 이미지, 1 epoch)."""

import json

import pandas as pd
import pytest
from PIL import Image

from facecheck.experiment import load_config, load_config_dict, run_experiment


@pytest.fixture
def fake_data(tmp_path):
    """3명(p1·p2·p3) × (real 6장 + phone 6장) 가짜 크롭과 index.csv."""
    root = tmp_path / "crops"
    rows = []
    for p in ("p1", "p2", "p3"):
        for video, attack, y, color in [("real_s1_a", "none", 0, (90, 60, 50)),
                                        ("spoof_phone_s1_a", "phone", 1, (150, 150, 170))]:
            d = root / "s1.5" / p / video
            d.mkdir(parents=True)
            for i in range(6):
                Image.new("RGB", (32, 32), color).save(d / f"f{i:06d}.jpg")
                rows.append({"rel_path": f"{p}/{video}/f{i:06d}.jpg", "person_id": p,
                             "label": "real" if y == 0 else "spoof", "y": y, "attack": attack,
                             "video": f"{video}.mp4", "frame_idx": i, "n_faces": 1})
    idx = tmp_path / "index.csv"
    pd.DataFrame(rows).to_csv(idx, index=False)
    return load_config_dict({"name": "t", "data": {"index": str(idx), "crops_root": str(root),
                                                   "input_size": 32, "merge_people": None},
                             "model": {"name": "cnn"}, "train": {"epochs": 1, "batch_size": 8}})


def test_load_config_dict_fills_defaults():
    cfg = load_config_dict({"name": "x", "model": {"name": "cnn"}})
    assert cfg["data"]["crop_scale"] == 1.5 and cfg["data"]["val_ratio"] == 0.2
    assert cfg["model"]["finetune"] == "full" and cfg["train"]["seed"] == 42
    assert cfg["augment"]["color_jitter"] is True


def test_load_config_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: y\ntrain: {epochs: 3}\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg["name"] == "y" and cfg["train"]["epochs"] == 3 and cfg["train"]["batch_size"] == 32


def test_run_experiment_smoke(fake_data, tmp_path):
    out = tmp_path / "out"
    res = run_experiment(fake_data, out)
    assert [f["test_person"] for f in res["folds"]] == ["p1", "p2", "p3"]
    for name in ["config.yaml", "metrics.json", "predictions.csv", "curves.png"]:
        assert (out / name).exists()
    assert (out / "fold1_p1" / "history.csv").exists()
    assert len(list((out / "weights").glob("*.pt"))) == 3
    assert "acer" in res["summary"]
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))["summary"] == res["summary"]
    pred = pd.read_csv(out / "predictions.csv")
    assert set(pred.columns) >= {"fold", "rel_path", "person", "label", "attack", "p_spoof"}
    assert len(pred) == 36  # 모든 프레임이 정확히 한 번씩 테스트됨


def test_run_experiment_max_folds(fake_data, tmp_path):  # 시험 실행용
    res = run_experiment(fake_data, tmp_path / "o2", max_folds=1)
    assert len(res["folds"]) == 1


def test_resolve_threads():
    from facecheck.experiment import resolve_threads
    assert resolve_threads(None, cpu_count=18) == 12  # 기본: 논리 코어의 2/3 (전부 쓰면 오히려 느림)
    assert resolve_threads(None, cpu_count=1) == 1
    assert resolve_threads(4, cpu_count=18) == 4  # config로 지정하면 그대로


def test_run_experiment_nan_val_and_no_real(fake_data, tmp_path, monkeypatch):
    # val 손실이 계속 NaN(발산)이어도, 테스트 인물에 real이 없어도 죽지 않고 끝까지 기록
    import facecheck.experiment as ex
    real_run = ex._run_epoch

    def nan_val(model, loader, loss_fn, device, optimizer=None):
        loss = real_run(model, loader, loss_fn, device, optimizer)
        return loss if optimizer is not None else float("nan")

    monkeypatch.setattr(ex, "_run_epoch", nan_val)
    idx = pd.read_csv(fake_data["data"]["index"])
    idx = idx[~((idx.person_id == "p1") & (idx.y == 0))]  # p1은 위조 영상만
    idx.to_csv(fake_data["data"]["index"], index=False)
    res = run_experiment(fake_data, tmp_path / "o3", max_folds=1)
    assert res["folds"][0]["metrics"]["bpcer"] is None
    assert res["folds"][0]["best_epoch"] == 1


def test_run_experiment_writes_oof_threshold(fake_data, tmp_path):
    res = run_experiment(fake_data, tmp_path / "o4")
    assert "threshold_oof" in res and len(res["threshold_oof"]["folds"]) == 3
    assert 0 < res["threshold_oof"]["global_threshold"] < 1


def test_train_final_writes_demo_checkpoint(fake_data, tmp_path):
    import torch
    from facecheck.experiment import train_final
    from facecheck.models import build_model
    out = tmp_path / "models" / "demo.pt"
    info = train_final(fake_data, out, threshold=0.123)
    ckpt = torch.load(out, weights_only=False)
    assert ckpt["threshold"] == 0.123 and ckpt["input_size"] == 32 and ckpt["crop_scale"] == 1.5
    assert ckpt["model"]["name"] == "cnn" and ckpt["people"] == ["p1", "p2", "p3"]
    build_model("cnn", pretrained=False).load_state_dict(ckpt["state_dict"])  # 그대로 불러올 수 있음
    assert info["best_epoch"] == 1
