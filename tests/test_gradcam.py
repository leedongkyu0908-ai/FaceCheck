"""Grad-CAM 테스트 (사전학습 없는 작은 입력, 얼굴 데이터 없이)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from facecheck.gradcam import face_area, face_ratio, grad_cam, overlay, target_layer
from facecheck.infer import load_demo_model
from facecheck.models import build_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["cnn", "mobilenet_v3_small", "resnet18"])
def test_grad_cam_shape_and_range(name):
    model = build_model(name, pretrained=False).eval()
    x = torch.randn(2, 3, 64, 64)
    cam = grad_cam(model, x, sign=torch.tensor([1.0, -1.0]))
    assert cam.shape == (2, 64, 64)
    assert cam.min() >= 0 and cam.max() <= 1 + 1e-6
    assert all(p.grad is None for p in model.parameters())  # 파라미터 기울기를 남기지 않음


def test_grad_cam_works_with_frozen_params():
    model = build_model("mobilenet_v3_small", pretrained=False, finetune="head").eval()
    cam = grad_cam(model, torch.randn(1, 3, 64, 64))
    assert cam.shape == (1, 64, 64)


def test_target_layer_unknown_model():
    with pytest.raises(ValueError):
        target_layer(torch.nn.Linear(2, 1))


def test_face_ratio_center_vs_border():
    cam = np.zeros((90, 90), np.float32)
    cam[30:60, 30:60] = 1.0  # 가운데만
    assert face_ratio(cam, 1.5) == pytest.approx(1.0)
    border = np.ones((90, 90), np.float32)
    border[15:75, 15:75] = 0  # 얼굴 박스(가운데 60×60) 밖만
    assert face_ratio(border, 1.5) == pytest.approx(0.0)
    assert face_ratio(np.ones((90, 90), np.float32), 1.5) == pytest.approx(face_area(1.5), abs=0.01)
    assert np.isnan(face_ratio(np.zeros((9, 9), np.float32), 1.5))


def test_overlay_keeps_image_size():
    out = overlay(Image.new("RGB", (40, 30), (0, 0, 0)), np.ones((10, 10), np.float32))
    assert out.shape == (30, 40, 3) and out.dtype == np.uint8 and out.max() > 0


def test_demo_model_explain(tmp_path):
    path = tmp_path / "demo.pt"
    torch.save({"state_dict": build_model("cnn").state_dict(),
                "model": {"name": "cnn", "pretrained": False, "finetune": "full"},
                "input_size": 32, "crop_scale": 1.5, "threshold": 0.5, "people": ["p1"]}, path)
    m = load_demo_model(path)
    crop = Image.new("RGB", (256, 256), (120, 80, 60))
    cam = m.explain(crop, float(m.score([crop])[0]))
    assert cam.shape == (32, 32)


def test_gradcam_script_on_fake_experiment(tmp_path):
    """가짜 실험 폴더(작은 CNN, 무작위 크롭)로 스크립트 끝까지 실행 → 평균 히트맵·json 생성."""
    crops = tmp_path / "crops"
    rows = []
    rng = np.random.default_rng(0)
    for i, (label, attack) in enumerate([("real", "none")] * 3 + [("spoof", "phone")] * 3 + [("spoof", "print")] * 2):
        rel = f"p1/v{i}/f{i:06d}.jpg"
        (crops / "s1.5" / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(crops / "s1.5" / rel)
        rows.append({"fold": "fold1_p1", "rel_path": rel, "person": "p1", "label": label,
                     "attack": attack, "p_spoof": 0.5})
    exp = tmp_path / "exp"
    (exp / "weights").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(exp / "predictions.csv", index=False)
    cfg = {"data": {"crops_root": str(crops), "crop_scale": 1.5, "input_size": 32},
           "model": {"name": "cnn", "pretrained": False, "finetune": "full"}}
    (exp / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.save(build_model("cnn").state_dict(), exp / "weights" / "fold1_p1.pt")

    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gradcam.py"), str(exp), "--per-group", "5"],
                       capture_output=True, text=True, encoding="utf-8", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    res = json.loads((exp / "gradcam" / "gradcam.json").read_text(encoding="utf-8"))
    assert set(res["face_ratio"]) == {"real", "phone", "print"}
    assert res["face_ratio"]["real"]["n"] == 3
    assert (exp / "gradcam" / "mean_cam.png").exists()
    assert not (tmp_path / "data").exists()  # --examples 없으면 얼굴 예시를 저장하지 않음
