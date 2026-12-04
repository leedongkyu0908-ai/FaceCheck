"""데모 추론 테스트: 모델 찾기, 모델 복원·판정, 영상 판정, 최종 판정 규칙 (가짜 검출기 사용)."""

import os
import time

import cv2
import numpy as np
import pytest
import torch
import yaml

from facecheck.experiment import load_config_dict
from facecheck.face import FaceBox
from facecheck.inference import SpoofClassifier, find_models, predict_video, summarize
from facecheck.models import build_model


def make_exp(root, name, weights=("final",), model="cnn", config=True):
    """가짜 실험 폴더: config.yaml + weights/<이름>.pt (작은 입력 크기로 빠르게)."""
    d = root / name
    (d / "weights").mkdir(parents=True)
    cfg = load_config_dict({"name": name, "model": {"name": model, "pretrained": False},
                            "data": {"crop_size": 48, "input_size": 32}})
    if config:
        (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.manual_seed(0)
    state = build_model(model, pretrained=False).state_dict()
    for w in weights:
        torch.save(state, d / "weights" / f"{w}.pt")
    return d


class FakeDetector:
    """프레임 가운데에 얼굴 n개가 있다고 답하는 검출기."""

    def __init__(self, n=1):
        self.n = n

    def detect(self, img):
        h, w = img.shape[:2]
        return [FaceBox(w / 4, h / 4, w / 2, h / 2, 0.9) for _ in range(self.n)]


# ---------- 모델 찾기 ----------
def test_find_models_final_only_newest_first(tmp_path):
    old = make_exp(tmp_path, "20261201_1000_cnn_final")
    new = make_exp(tmp_path, "20261204_1000_mobilenet_final")
    make_exp(tmp_path, "20261203_1000_cnn", weights=("fold1_a1", "fold2_b1"))  # LOPO
    make_exp(tmp_path, "broken", config=False)  # config 없으면 복원 불가 → 제외
    t = time.time()
    os.utime(old / "weights" / "final.pt", (t - 100, t - 100))
    os.utime(new / "weights" / "final.pt", (t, t))

    assert [m.label for m in find_models(tmp_path)] == ["20261204_1000_mobilenet_final", "20261201_1000_cnn_final"]
    labels = [m.label for m in find_models(tmp_path, include_folds=True)]
    assert labels[:2] == ["20261204_1000_mobilenet_final", "20261201_1000_cnn_final"]  # 최종 모델이 먼저
    assert set(labels[2:]) == {"20261203_1000_cnn · fold1_a1", "20261203_1000_cnn · fold2_b1"}


def test_find_models_empty(tmp_path):
    assert find_models(tmp_path / "없음") == []


def test_model_info_reads_final_json(tmp_path):
    d = make_exp(tmp_path, "x_final")
    (d / "final.json").write_text('{"people": ["a1", "b1"], "n_train": 10, "best_epoch": 3}', encoding="utf-8")
    assert find_models(tmp_path)[0].info()["people"] == ["a1", "b1"]


# ---------- 모델 복원·판정 ----------
@pytest.mark.parametrize("model", ["cnn", "mobilenet_v3_small"])
def test_classifier_loads_and_predicts(tmp_path, model):
    d = make_exp(tmp_path, "m_final", model=model)
    clf = SpoofClassifier(d, d / "weights" / "final.pt")
    assert clf.crop_scale == 1.5 and clf.crop_size == 48
    frame = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)

    r = clf.predict_frame(frame, FakeDetector(1))
    assert r.n_faces == 1 and 0.0 <= r.p_spoof <= 1.0
    assert r.crop.shape == (48, 48, 3)  # config의 crop_size로 자름 (학습 크롭과 같게)
    # 같은 크롭이면 같은 확률 (eval 모드: dropout·BN 고정)
    assert clf.predict_crops([r.crop, r.crop]) == pytest.approx([r.p_spoof] * 2, abs=1e-5)


def test_classifier_no_face(tmp_path):
    d = make_exp(tmp_path, "m_final")
    clf = SpoofClassifier(d, d / "weights" / "final.pt")
    r = clf.predict_frame(np.zeros((60, 80, 3), np.uint8), FakeDetector(0))
    assert r.n_faces == 0 and r.p_spoof is None and r.face is None


def test_old_config_without_crop_size_uses_default(tmp_path):
    # crop_size가 생기기 전 config도 기본값(전처리 기본 256)으로 읽힌다
    d = make_exp(tmp_path, "old_final")
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    del cfg["data"]["crop_size"]
    (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert SpoofClassifier(d, d / "weights" / "final.pt").crop_size == 256


# ---------- 영상 판정 ----------
def test_predict_video_samples_at_target_fps(tmp_path):
    path = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    rng = np.random.default_rng(0)
    for _ in range(20):  # 10fps × 2초
        vw.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    vw.release()

    d = make_exp(tmp_path, "m_final")
    clf = SpoofClassifier(d, d / "weights" / "final.pt")
    seen = []
    rows = predict_video(path, clf, FakeDetector(1), target_fps=2.5, on_progress=seen.append)
    assert [r.frame_idx for r in rows] == [0, 4, 8, 12, 16]  # 10fps에서 초당 2.5장 = 4프레임마다
    assert rows[1].time_sec == pytest.approx(0.4)
    assert all(r.p_spoof is not None for r in rows) and seen == [0, 4, 8, 12, 16]


def test_predict_video_unreadable(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    d = make_exp(tmp_path, "m_final")
    clf = SpoofClassifier(d, d / "weights" / "final.pt")
    with pytest.raises(ValueError):
        predict_video(bad, clf, FakeDetector(1))


# ---------- 최종 판정 규칙 ----------
def test_summarize_uses_single_face_frames_only():
    # 얼굴 0개·2개 프레임은 판정에서 뺀다 (학습에서도 뺀 프레임)
    v = summarize([0.9, None, 0.1, 0.2], [1, 0, 2, 1], threshold=0.5)
    assert v.n_used == 2 and v.n_total == 4
    assert v.p_mean == pytest.approx(0.55) and v.is_spoof is True
    assert v.spoof_ratio == pytest.approx(0.5)


def test_summarize_threshold_and_empty():
    assert summarize([0.3, 0.4], [1, 1], threshold=0.5).is_spoof is False
    assert summarize([0.3, 0.4], [1, 1], threshold=0.3).is_spoof is True
    v = summarize([None, None], [0, 0])
    assert v.is_spoof is None and v.p_mean is None and v.n_used == 0
