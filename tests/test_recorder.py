"""녹화 모듈 테스트: 실제 웹캠 대신 가짜 카메라와 가짜 시계를 쓴다."""

import cv2
import numpy as np
import pytest

from facecheck.recorder import (
    CameraError,
    FaceStats,
    RecordError,
    open_camera,
    record_clip,
    run_countdown,
)


class FakeSource:
    """정해진 개수만큼 프레임을 내고, fail_at 번째 읽기부터 실패하는 가짜 카메라."""

    def __init__(self, n=1000, fail_at=None):
        self.i, self.n, self.fail_at, self.released = 0, n, fail_at, False

    def read(self):
        self.i += 1
        if (self.fail_at and self.i >= self.fail_at) or self.i > self.n:
            return False, None
        return True, np.full((48, 64, 3), self.i % 255, np.uint8)

    def release(self):
        self.released = True


class FakeClock:
    """호출될 때마다 1/30초씩 흐르는 시계 (30fps 카메라 흉내)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1 / 30
        return self.t


def test_countdown_measures_fps():
    assert run_countdown(FakeSource(), 3, clock=FakeClock()) == pytest.approx(30, rel=0.1)


def test_record_clip_writes_final_file(tmp_path):
    dest = tmp_path / "real_lab_fluor_dk.mp4"
    r = record_clip(FakeSource(), dest, seconds=2, fps=30, clock=FakeClock())
    assert dest.exists() and not (tmp_path / "real_lab_fluor_dk.part.mp4").exists()
    assert r.path == dest and r.frames == pytest.approx(60, abs=2)
    cap = cv2.VideoCapture(str(dest))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == pytest.approx(60, abs=2)
    cap.release()


def test_record_failure_keeps_previous_file(tmp_path):
    dest = tmp_path / "real_lab_fluor_dk.mp4"
    dest.write_bytes(b"old")
    with pytest.raises(RecordError):
        record_clip(FakeSource(fail_at=10), dest, seconds=2, fps=30, clock=FakeClock())
    # 실패해도 이전 완성 파일은 그대로, 임시 파일은 남지 않아야 한다
    assert dest.read_bytes() == b"old"
    assert not (tmp_path / "real_lab_fluor_dk.part.mp4").exists()


def test_record_calls_on_frame(tmp_path):
    seen = []
    record_clip(FakeSource(), tmp_path / "x.mp4", seconds=1, fps=30,
                on_frame=lambda f, i: seen.append(i), clock=FakeClock())
    assert seen[:3] == [0, 1, 2] and len(seen) == pytest.approx(30, abs=2)


def test_open_camera_failure_raises():
    with pytest.raises(CameraError):
        open_camera(99, 640, 480)


def test_face_stats():
    s = FaceStats()
    assert s.single_ratio == 0.0
    for n in [1, 1, 1, 0, 2]:
        s.add(n)
    assert s.checked == 5 and s.single_ratio == pytest.approx(0.6) and s.needs_retake


# ---------- 최종 리뷰 #2: Streamlit 재실행 신호(BaseException)는 삼키지 않고 그대로 올려야 함 ----------
class FakeRerun(BaseException):
    """Streamlit의 RerunException/StopException 흉내 (Exception이 아닌 BaseException)."""


def test_record_reraises_control_flow_and_cleans_up(tmp_path):
    def on_frame(frame, i):
        if i == 5:
            raise FakeRerun()

    dest = tmp_path / "real_lab_fluor_dk.mp4"
    with pytest.raises(FakeRerun):
        record_clip(FakeSource(), dest, seconds=2, fps=30, on_frame=on_frame, clock=FakeClock())
    assert not dest.exists() and not (tmp_path / "real_lab_fluor_dk.part.mp4").exists()


# ---------- 최종 리뷰 #4: 카메라가 열렸는데 영상이 안 오면(다른 앱 점유) 안내 문구 ----------
def test_countdown_read_failure_mentions_other_apps():
    with pytest.raises(RecordError, match="줌·팀즈"):
        run_countdown(FakeSource(n=0), 3, clock=FakeClock())
