"""전처리 함수 단위 테스트 (얼굴 검출 모델 없이 실행 가능)."""

import numpy as np
import pytest

from facecheck.face import FaceBox, crop_face, face_brightness, square_crop_box
from facecheck.preprocess import FrameSampler, parse_video_name


# ---------- 파일명 파싱 ----------
# 규칙: real_<세션>[_기타], spoof_<기기>_<세션>[_기타]  (세션: s1, s2 ..., 기타: 촬영자·카메라 코드)
def test_parse_real():
    m = parse_video_name("real_s1_kqz")
    assert (m.label, m.attack, m.session, m.extra, m.y) == ("real", "none", "s1", "kqz", 0)


def test_parse_spoof():
    m = parse_video_name("Spoof_Phone_s2_kqz")
    assert (m.label, m.attack, m.session, m.extra, m.y) == ("spoof", "phone", "s2", "kqz", 1)


def test_parse_missing_parts():
    m = parse_video_name("spoof_print")
    assert (m.attack, m.session, m.extra) == ("print", "unknown", "")


def test_parse_invalid():
    with pytest.raises(ValueError):
        parse_video_name("video_001")


# ---------- 얼굴 밝기 (조명 분석용, index.csv) ----------
def test_face_brightness_uses_face_region_only():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:60, 30:70] = 200                       # 얼굴 영역만 밝음
    assert face_brightness(img, FaceBox(30, 20, 40, 40, 0.9)) == pytest.approx(200, abs=1)


def test_face_brightness_clips_to_image():
    img = np.full((50, 50, 3), 80, dtype=np.uint8)
    assert face_brightness(img, FaceBox(-10, -10, 30, 30, 0.9)) == pytest.approx(80, abs=1)


# ---------- 프레임 샘플링 ----------
def picked(video_fps, target_fps, n):
    s = FrameSampler(video_fps, target_fps)
    return [i for i in range(n) if s(i)]


def test_sampler_30fps_to_3fps():
    # 30fps 영상 2초 → 6장, 10프레임 간격
    assert picked(30, 3, 60) == [0, 10, 20, 30, 40, 50]


def test_sampler_fractional_step():
    # 30fps → 2.5fps: 간격 12프레임, 1초에 2.5장
    assert picked(30, 2.5, 60) == [0, 12, 24, 36, 48]


def test_sampler_target_above_source():
    # 원본보다 많이 요청하면 모든 프레임
    assert picked(10, 30, 5) == [0, 1, 2, 3, 4]


def test_sampler_unknown_fps_defaults_to_30():
    assert picked(0, 3, 30) == [0, 10, 20]


# ---------- 정사각형 크롭 ----------
def test_crop_box_centered():
    face = FaceBox(x=400, y=200, w=100, h=120, score=0.9)
    x0, y0, side, clipped = square_crop_box(face, 1280, 720, scale=1.5)
    assert side == 180  # 긴 변 120 × 1.5
    assert (x0 + side / 2, y0 + side / 2) == (450, 260)  # 얼굴 중심 유지
    assert not clipped


def test_crop_box_shifted_inside_not_padded():
    # 왼쪽 위 모서리에 붙은 얼굴 → 여백 없이 안쪽으로 밀려야 함
    face = FaceBox(x=0, y=0, w=100, h=100, score=0.9)
    x0, y0, side, clipped = square_crop_box(face, 640, 480, scale=2.0)
    assert (x0, y0, side, clipped) == (0, 0, 200, True)


def test_crop_box_larger_than_image():
    face = FaceBox(x=100, y=50, w=400, h=400, score=0.9)
    x0, y0, side, clipped = square_crop_box(face, 640, 480, scale=2.0)
    assert side == 480 and clipped
    assert 0 <= x0 <= 640 - side and y0 == 0


def test_crop_face_output_shape():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    crop, _ = crop_face(img, FaceBox(300, 200, 50, 60, 0.9), scale=1.5, size=256)
    assert crop.shape == (256, 256, 3)
