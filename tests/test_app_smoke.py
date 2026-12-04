"""Streamlit 화면 동작 테스트 (카메라는 열지 않음)."""

import sys

from streamlit.testing.v1 import AppTest

from facecheck.collect import CollectorSettings, RawSummary, load_collector, save_settings
from facecheck.face import REPO_ROOT

APP = REPO_ROOT / "app"
sys.path.insert(0, str(APP))  # app/ui.py import용
from ui import status_chips  # noqa: E402


def _collect(tmp_path, monkeypatch, session=None):
    """데이터 폴더를 격리하고 촬영자를 a(이동규)로 정한 뒤 수집 화면을 띄운다."""
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    save_settings(CollectorSettings(code="a"), tmp_path / "collector.yaml")
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30)
    if session:
        at.session_state["session"] = session
    return at.run()


def _start_session(at):
    at.checkbox(key="consent").check().run()
    at.button(key="start_session").click().run()
    return at


# ---------- 시작 화면 ----------
def test_collect_page_renders(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    assert not at.exception
    assert at.text_input(key="person_id").value == "a1"
    assert not at.selectbox  # 장소·조명 입력 없음
    # 리뷰(#15): 같은 사람이 두 노트북에서 다른 ID를 받으면 누수 → 한 노트북에서만 찍도록 안내
    assert any("한 노트북에서만" in m.value for m in at.markdown)


def test_first_run_asks_collector(tmp_path, monkeypatch):
    # 설정 파일이 없으면 촬영자(이동규 a / 정민수 b)를 고르는 화면만 보인다
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    assert not at.exception
    assert not at.text_input  # 아직 인물 ID 입력 없음
    at.button(key="choose_b").click().run()
    assert load_collector(tmp_path / "collector.yaml").code == "b"
    assert at.text_input(key="person_id").value == "b1"


def test_person_id_limit_blocks_start(tmp_path, monkeypatch):
    (tmp_path / "raw" / "a100").mkdir(parents=True)
    at = _collect(tmp_path, monkeypatch)
    assert not at.exception
    assert any("100" in e.value for e in at.error)
    assert at.button(key="start_session").disabled


def test_session_start_requires_consent(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    assert at.button(key="start_session").disabled  # 동의 전에는 시작 불가
    _start_session(at)
    assert not at.exception
    assert at.session_state["session"] == {"person_id": "a1", "session": "s1"}
    assert (tmp_path / "raw" / "a1" / "meta.json").exists()


def test_session_rejects_other_collector_prefix(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    at.text_input(key="person_id").set_value("b3")
    _start_session(at)
    assert "session" not in at.session_state
    assert at.error and "촬영자 코드" in at.error[0].value


def test_same_person_again_gets_next_session(tmp_path, monkeypatch):
    d = tmp_path / "raw" / "a1"
    d.mkdir(parents=True)
    (d / "real_s1_a.mp4").write_bytes(b"x")
    at = _collect(tmp_path, monkeypatch)
    at.text_input(key="person_id").set_value("a1")  # 같은 사람을 한 번 더 촬영
    _start_session(at)
    assert at.session_state["session"] == {"person_id": "a1", "session": "s2"}


def test_detector_failure_shows_error_without_opening_camera(tmp_path, monkeypatch):
    import urllib.error

    import facecheck.face
    import facecheck.recorder

    def broken_detector(*a, **k):
        raise urllib.error.URLError("offline")

    opened = []
    monkeypatch.setattr(facecheck.face, "FaceDetector", broken_detector)
    monkeypatch.setattr(facecheck.recorder, "open_camera", lambda *a, **k: opened.append(a))
    at = _start_session(_collect(tmp_path, monkeypatch))
    at.button(key="record").click().run()
    assert not at.exception
    assert opened == []
    assert any("검출 모델" in e.value for e in at.error)


# ---------- 촬영 화면 (3단: 목록 / 미리보기 / 다음 촬영) ----------
def _with_real_done(tmp_path):
    d = tmp_path / "raw" / "a1"
    d.mkdir(parents=True)
    (d / "real_s1_a.mp4").write_bytes(b"x")
    return {"person_id": "a1", "session": "s1"}


def test_current_item_is_first_not_done(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch, session=_with_real_done(tmp_path))
    assert not at.exception
    assert at.session_state["current_kind"] == "phone"
    assert at.button(key="record").label == "녹화 시작"


def test_pick_done_item_offers_retake(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch, session=_with_real_done(tmp_path))
    at.button(key="pick_real").click().run()
    assert at.session_state["current_kind"] == "real"
    assert at.button(key="record").label == "다시 찍기 (덮어쓰기)"


# ---------- 데모 ----------
def _demo(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    return AppTest.from_file(str(APP / "views" / "demo.py"), default_timeout=30).run()


def test_demo_without_model_shows_train_command(tmp_path, monkeypatch):
    at = _demo(tmp_path, monkeypatch)
    assert not at.exception
    assert at.warning and "최종 모델이 없습니다" in at.warning[0].value
    assert any("--final" in c.value for c in at.code)
    assert not at.tabs


def test_demo_lists_new_model_and_shows_tabs(tmp_path, monkeypatch):
    from test_inference import make_exp

    make_exp(tmp_path / "experiments", "20261204_1200_cnn_final")
    at = _demo(tmp_path, monkeypatch)
    assert not at.exception and not at.error
    assert at.selectbox(key="model").options == ["20261204_1200_cnn_final"]
    assert [t.label for t in at.tabs] == ["영상 업로드", "실시간 웹캠"]
    assert at.button(key="live_stop").disabled  # 시작 전에는 멈춤 불가

    # 새로 학습하면 새로고침만으로 목록 맨 위에 나타난다
    make_exp(tmp_path / "experiments", "20261205_0900_mobilenet_final", model="mobilenet_v3_small")
    at.button(key="refresh_models").click().run()
    assert at.selectbox(key="model").options[0] == "20261205_0900_mobilenet_final"


def test_demo_live_camera_error_resets(tmp_path, monkeypatch):
    import facecheck.face
    import facecheck.recorder
    from test_inference import FakeDetector, make_exp

    def no_camera(*a, **k):
        raise facecheck.recorder.CameraError("카메라를 열 수 없습니다.")

    make_exp(tmp_path / "experiments", "x_final")
    monkeypatch.setattr(facecheck.face, "FaceDetector", lambda *a, **k: FakeDetector(1))
    monkeypatch.setattr(facecheck.recorder, "open_camera", no_camera)
    at = _demo(tmp_path, monkeypatch)
    at.button(key="live_start").click().run()
    assert not at.exception
    assert any("카메라" in e.value for e in at.error)
    assert at.session_state["live_running"] is False


# ---------- 상태 칩 ----------
def test_status_chips_idle():
    chips = status_chips(CollectorSettings(code="a"), None, RawSummary(0, 0, 0))
    assert chips == [("ok", "촬영자 이동규 · a"), ("muted", "저장 0명 · 영상 0개")]


def test_status_chips_not_chosen():
    assert status_chips(None, None, RawSummary(0, 0, 0))[0] == ("warn", "촬영자 선택 필요")


def test_status_chips_in_session():
    sess = {"person_id": "b3", "session": "s1"}
    chips = status_chips(CollectorSettings(code="b"), sess, RawSummary(2, 9, 1))
    assert chips == [("ok", "촬영자 정민수 · b"), ("info", "촬영 중 b3 · s1"), ("muted", "저장 2명 · 영상 9개")]


# ---------- 메인 (localhost 강제, 상단 탭) ----------
def _main_with_address(monkeypatch, tmp_path, address):
    import streamlit

    real = streamlit.get_option
    monkeypatch.setattr(streamlit, "get_option",
                        lambda k: address if k == "server.address" else real(k))
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    return AppTest.from_file(str(APP / "main.py"), default_timeout=30).run()


def test_main_stops_when_exposed_to_network(monkeypatch, tmp_path):
    at = _main_with_address(monkeypatch, tmp_path, None)
    assert not at.exception
    assert at.error and "localhost" in at.error[0].value
    assert not at.text_input  # 수집 화면을 그리지 않음


def test_main_runs_on_localhost(monkeypatch, tmp_path):
    at = _main_with_address(monkeypatch, tmp_path, "localhost")
    assert not at.exception and not at.error


def test_demo_live_loop_with_fake_camera(tmp_path, monkeypatch):
    # 가짜 카메라가 3장을 주고 끊기면: 3장을 판정해 결과를 남기고, 실행 상태를 끄고, 카메라를 놓는다
    import numpy as np

    import facecheck.face
    import facecheck.recorder
    from test_inference import FakeDetector, make_exp

    released = []

    class FakeCam:
        def __init__(self):
            self.n = 0

        def read(self):
            self.n += 1
            if self.n > 3:
                return False, None
            return True, np.full((120, 160, 3), 100, np.uint8)

        def release(self):
            released.append(True)

    make_exp(tmp_path / "experiments", "x_final")
    monkeypatch.setattr(facecheck.face, "FaceDetector", lambda *a, **k: FakeDetector(1))
    monkeypatch.setattr(facecheck.recorder, "open_camera", lambda *a, **k: FakeCam())
    at = _demo(tmp_path, monkeypatch)
    at.button(key="live_start").click().run()
    assert not at.exception
    assert released == [True]
    assert at.session_state["live_running"] is False
    res = at.session_state["live_result"]
    assert len(res["ps"]) == 3 and res["nf"] == [1, 1, 1]
    assert at.success or at.error  # 최종 판정 상자 (Real 통과 또는 Spoof 차단)
