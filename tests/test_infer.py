"""데모 추론 로직 테스트 (작은 CNN 체크포인트와 가짜 영상 사용, YuNet 없이)."""

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from facecheck.face import FaceBox
from facecheck.infer import (ScoreSmoother, analyze_video, bar_position, load_demo_model,
                             prepare_crop, verdict)
from facecheck.models import build_model


def test_bar_position_centers_threshold():
    assert bar_position(0.0, 0.123) == 0.0
    assert bar_position(0.123, 0.123) == pytest.approx(0.5)
    assert bar_position(1.0, 0.123) == pytest.approx(1.0)
    assert bar_position(0.0615, 0.123) == pytest.approx(0.25)   # 기준점 아래는 0~50%로 늘림
    assert bar_position(0.5615, 0.123) == pytest.approx(0.75)   # 기준점 위는 50~100%로 늘림


def test_verdict_boundary():
    assert verdict(0.122, 0.123) == "real"
    assert verdict(0.123, 0.123) == "spoof"  # 학습 지표와 같은 규칙: p >= 기준점이면 spoof


def test_smoother_averages_last_n():
    s = ScoreSmoother(n=3)
    assert s.add(0.9) == pytest.approx(0.9)
    s.add(0.0)
    s.add(0.0)
    assert s.add(0.3) == pytest.approx(0.1)  # 0.9는 밀려남
    s.reset()
    assert s.add(0.5) == pytest.approx(0.5)


def test_prepare_crop_is_rgb_256():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, :, 0] = 255  # BGR 파랑
    crop = prepare_crop(frame, FaceBox(270, 190, 100, 100, 0.9), crop_scale=1.5)
    assert crop.size == (256, 256) and crop.mode == "RGB"
    r, g, b = crop.getpixel((128, 128))
    assert b > 200 and r < 50  # BGR → RGB 변환됨


def _checkpoint(tmp_path, threshold=0.3):
    path = tmp_path / "demo.pt"
    torch.save({"state_dict": build_model("cnn").state_dict(),
                "model": {"name": "cnn", "pretrained": False, "finetune": "full"},
                "input_size": 32, "crop_scale": 1.5, "threshold": threshold,
                "people": ["p1"], "best_epoch": 1, "config": {}}, path)
    return path


def test_load_demo_model_and_score(tmp_path):
    m = load_demo_model(_checkpoint(tmp_path))
    assert m.threshold == 0.3 and m.crop_scale == 1.5
    p = m.score([Image.new("RGB", (256, 256))] * 2)
    assert p.shape == (2,) and ((0 <= p) & (p <= 1)).all()
    assert m.score([]).shape == (0,)


def test_load_demo_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="train_final"):
        load_demo_model(tmp_path / "none.pt")


class _FakeDetector:
    """가운데 얼굴 1개를 돌려주는 검출기 (YuNet 대신)."""

    def detect(self, img):
        h, w = img.shape[:2]
        return [FaceBox(w / 2 - 40, h / 2 - 40, 80, 80, 0.9)]


class _NoFace:
    def detect(self, img):
        return []


def _video(tmp_path, n=20, fps=10):
    path = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(n):
        vw.write(np.full((240, 320, 3), i * 10 % 255, np.uint8))
    vw.release()
    return path


def test_analyze_video_samples_frames(tmp_path):
    df = analyze_video(_video(tmp_path), _FakeDetector(), load_demo_model(_checkpoint(tmp_path)), fps=2.5)
    assert len(df) == 5  # 2초 영상 × 2.5fps
    assert list(df.columns) == ["time_sec", "p_spoof", "n_faces", "face_ratio"]
    assert df["face_ratio"].iloc[0] == pytest.approx(80 / 320)  # 얼굴 너비 / 화면 너비
    assert df["p_spoof"].notna().all() and (df["n_faces"] == 1).all()


def test_analyze_video_no_face(tmp_path):
    df = analyze_video(_video(tmp_path), _NoFace(), load_demo_model(_checkpoint(tmp_path)), fps=2.5)
    assert df["p_spoof"].isna().all() and (df["n_faces"] == 0).all()


def test_prepare_crop_matches_training_pipeline(tmp_path):
    # 학습 크롭: crop_face → cv2.imwrite(jpg 95) → PIL.open().convert("RGB") 와 픽셀까지 같아야 한다
    from facecheck.face import crop_face
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    face = FaceBox(250, 170, 120, 130, 0.9)
    crop, _ = crop_face(frame, face, 1.5, 256)
    cv2.imwrite(str(tmp_path / "c.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    expected = np.array(Image.open(tmp_path / "c.jpg").convert("RGB"))
    assert np.array_equal(np.array(prepare_crop(frame, face, 1.5)), expected)


def test_smoother_tolerates_short_face_loss():
    s = ScoreSmoother(n=3, max_miss=2)
    s.add(0.8)
    assert s.miss() == pytest.approx(0.8)  # 한두 프레임 놓쳐도 평균 유지
    assert s.miss() == pytest.approx(0.8)
    assert s.miss() is None  # 계속 놓치면 초기화
    assert s.add(0.2) == pytest.approx(0.2)


def test_analyze_video_releases_file_on_error(tmp_path):
    # 분석 중 예외가 나도 영상 파일을 놓아야 임시 파일을 지울 수 있다 (Windows 파일 잠금)
    class Boom:
        crop_scale = 1.5

        def score(self, crops):
            raise RuntimeError("boom")

    path = _video(tmp_path)
    with pytest.raises(RuntimeError):
        analyze_video(path, _FakeDetector(), Boom())
    path.unlink()  # 잠겨 있으면 PermissionError
    assert not path.exists()


def test_bar_position_clamps():
    assert bar_position(-0.5, 0.123) == 0.0 and bar_position(1.5, 0.123) == pytest.approx(1.0)


def test_face_too_close():
    from facecheck.infer import face_too_close
    # 학습 데이터 진짜 얼굴 90%가 1280px 화면에서 너비 429px 이하 → 화면 너비의 35% 넘으면 너무 가까움
    assert face_too_close(FaceBox(0, 0, 460, 500, 0.9), frame_w=1280) is True
    assert face_too_close(FaceBox(0, 0, 400, 450, 0.9), frame_w=1280) is False
    assert face_too_close(FaceBox(0, 0, 230, 250, 0.9), frame_w=640) is True  # 해상도와 무관하게 비율로


def test_timed_check_judges_by_median_after_window():
    # 페이스 ID처럼 몇 초 모은 뒤 한 번 판정: 잠깐 튄 SPOOF 점수 몇 개로 뒤집히지 않는다
    from facecheck.infer import TimedCheck
    c = TimedCheck(seconds=4.0, min_frames=3)
    c.start(now=100.0)
    for p in [0.05, 0.9, 0.1, 0.08, 0.95]:
        c.add(p)
    assert not c.done(now=103.9)
    assert c.done(now=104.0)
    r = c.result(threshold=0.5)
    assert r["verdict"] == "real"
    assert r["n"] == 5
    assert r["p_spoof"] == pytest.approx(0.1)
    assert r["spoof_frac"] == pytest.approx(0.4)


def test_timed_check_too_few_faces_gives_no_verdict():
    from facecheck.infer import TimedCheck
    c = TimedCheck(seconds=4.0, min_frames=3)
    c.start(now=0.0)
    c.add(0.9)
    assert c.result(threshold=0.5) is None
    assert c.progress(now=2.0) == pytest.approx(0.5)
