"""Streamlit 화면 동작 테스트 (카메라는 열지 않음)."""

import sys

from streamlit.testing.v1 import AppTest

from facecheck.collect import CollectorSettings, RawSummary, save_settings
from facecheck.face import REPO_ROOT

APP = REPO_ROOT / "app"
sys.path.insert(0, str(APP))  # app/ui.py import용
from ui import status_chips  # noqa: E402


def _collect(tmp_path, monkeypatch, code="a", saved=True):
    """데이터 폴더를 격리하고(필요하면 촬영자 설정 저장) 수집 화면을 띄운다."""
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    if saved:
        save_settings(CollectorSettings(code=code, camera_name="dk"), tmp_path / "collector.yaml")
    return AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()


def _start_session(at):
    # 기존 장소가 없을 때만 '새로 입력' 칸이 나온다 (있으면 기존 장소 lab이 기본 선택)
    if any(t.key == "new_place" for t in at.text_input):
        at.text_input(key="new_place").set_value("lab")
    at.checkbox(key="consent").check().run()
    at.button(key="start_session").click().run()
    return at


# ---------- 수집 화면 ----------
def test_collect_page_renders(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    assert not at.exception
    assert at.text_input(key="person_id").value == "a01"


def test_collect_requires_settings_first(tmp_path, monkeypatch):
    # 촬영자 설정 전에는 세션을 시작할 수 없다 (기본 코드 a로 찍혀 두 노트북 ID가 겹치는 것 방지)
    at = _collect(tmp_path, monkeypatch, saved=False)
    at.text_input(key="new_place").set_value("lab")
    at.checkbox(key="consent").check().run()
    assert at.button(key="start_session").disabled
    assert any("설정" in w.value for w in at.warning)


def test_collect_session_start_requires_consent(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    assert at.button(key="start_session").disabled  # 동의 전에는 시작 불가
    _start_session(at)
    assert not at.exception
    assert at.session_state["session"]["person_id"] == "a01"
    assert (tmp_path / "raw" / "a01" / "meta.json").exists()


def test_session_rejects_other_collector_prefix(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    at.text_input(key="person_id").set_value("b03")
    _start_session(at)
    assert "session" not in at.session_state
    assert at.error and "촬영자 코드" in at.error[0].value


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
def test_current_item_is_first_not_done(tmp_path, monkeypatch):
    # Real을 이미 찍었으면 다음 촬영은 폰 화면
    d = tmp_path / "raw" / "a01"
    d.mkdir(parents=True)
    (d / "real_lab_fluor_dk.mp4").write_bytes(b"x")
    at = _collect(tmp_path, monkeypatch)
    at.text_input(key="person_id").set_value("a01")  # 같은 사람을 이어서 촬영 (자동 ID는 a02)
    at = _start_session(at)
    assert not at.exception
    assert at.session_state["current_kind"] == "phone"
    assert at.button(key="record").label == "녹화 시작"


def test_pick_done_item_offers_retake(tmp_path, monkeypatch):
    d = tmp_path / "raw" / "a01"
    d.mkdir(parents=True)
    (d / "real_lab_fluor_dk.mp4").write_bytes(b"x")
    at = _collect(tmp_path, monkeypatch)
    at.text_input(key="person_id").set_value("a01")  # 같은 사람을 이어서 촬영 (자동 ID는 a02)
    at = _start_session(at)
    at.button(key="pick_real").click().run()
    assert at.session_state["current_kind"] == "real"
    assert at.button(key="record").label == "다시 찍기 (덮어쓰기)"


# ---------- 설정 화면 ----------
def test_settings_save_changes_next_person_id(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "settings.py"), default_timeout=30).run()
    assert not at.exception
    at.text_input(key="set_code").set_value("b")
    at.text_input(key="set_cam").set_value("ms")
    at.button(key="save_settings").click().run()
    assert not at.exception
    assert (tmp_path / "collector.yaml").exists()
    # 수집 화면을 새로 열면 새 코드로 시작
    at2 = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    assert at2.text_input(key="person_id").value == "b01"


def test_settings_rejects_bad_code(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "settings.py"), default_timeout=30).run()
    at.text_input(key="set_code").set_value("ab")
    at.button(key="save_settings").click().run()
    assert at.error and not (tmp_path / "collector.yaml").exists()


def test_settings_locked_during_session(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "settings.py"), default_timeout=30)
    at.session_state["session"] = {"person_id": "a01", "place": "lab", "light": "fluor"}
    at.run()
    assert at.button(key="save_settings").disabled


def test_demo_page_renders():
    at = AppTest.from_file(str(APP / "views" / "demo.py")).run()
    assert not at.exception


# ---------- 상태 칩 ----------
def test_status_chips_before_settings():
    chips = status_chips(None, None, RawSummary(0, 0, 0))
    assert chips[0] == ("warn", "촬영자 설정 필요")
    assert chips[-1] == ("muted", "저장 0명 · 영상 0개")


def test_status_chips_in_session():
    s = CollectorSettings(code="b", camera_name="ms")
    sess = {"person_id": "b03", "place": "lab", "light": "dark"}
    chips = status_chips(s, sess, RawSummary(2, 9, 1))
    assert chips == [("ok", "촬영자 b · ms"), ("info", "세션 b03 · lab · 어두움"), ("muted", "저장 2명 · 영상 9개")]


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
