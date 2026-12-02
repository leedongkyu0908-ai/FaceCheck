"""Streamlit 화면이 오류 없이 그려지는지 확인 (카메라는 열지 않음)."""

from streamlit.testing.v1 import AppTest

from facecheck.face import REPO_ROOT

APP = REPO_ROOT / "app"


def test_collect_page_renders(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    assert not at.exception
    # 데이터가 없으면 기본 촬영자 코드 a의 첫 ID
    assert at.text_input(key="person_id").value == "a01"


def test_collect_session_start_requires_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    assert at.button(key="start_session").disabled  # 동의 전에는 시작 불가
    at.text_input(key="new_place").set_value("lab")  # 첫 촬영이라 기존 장소가 없음 → 새로 입력
    at.checkbox(key="consent").check().run()
    at.button(key="start_session").click().run()
    assert not at.exception
    assert at.session_state["session"]["person_id"] == "a01"
    assert (tmp_path / "raw" / "a01" / "meta.json").exists()


def test_demo_page_renders():
    at = AppTest.from_file(str(APP / "views" / "demo.py")).run()
    assert not at.exception


# ---------- 최종 리뷰 #1: 촬영자 코드를 바꾸면 인물 ID도 따라 바뀌어야 함 ----------
def test_changing_code_updates_person_id(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    assert at.text_input(key="person_id").value == "a01"
    at.text_input(key="set_code").set_value("b")
    at.text_input(key="set_cam").set_value("ms")
    at.button(key="save_settings").click().run()
    assert not at.exception
    assert at.text_input(key="person_id").value == "b01"


def test_session_rejects_other_collector_prefix(tmp_path, monkeypatch):
    # 촬영자 코드 a인데 b03을 입력하면 세션을 시작하지 않아야 함 (두 노트북 ID 충돌 방지)
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    at.text_input(key="person_id").set_value("b03")
    at.text_input(key="new_place").set_value("lab")
    at.checkbox(key="consent").check().run()
    at.button(key="start_session").click().run()
    assert "session" not in at.session_state
    assert at.error and "촬영자 코드" in at.error[0].value


# ---------- 최종 리뷰 #3: 검출 모델을 못 내려받으면 카메라를 열지 않고 안내 ----------
def test_detector_failure_shows_error_without_opening_camera(tmp_path, monkeypatch):
    import urllib.error

    import facecheck.face
    import facecheck.recorder

    def broken_detector(*a, **k):
        raise urllib.error.URLError("offline")

    opened = []
    monkeypatch.setattr(facecheck.face, "FaceDetector", broken_detector)
    monkeypatch.setattr(facecheck.recorder, "open_camera", lambda *a, **k: opened.append(a))
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP / "views" / "collect.py"), default_timeout=30).run()
    at.text_input(key="new_place").set_value("lab")
    at.checkbox(key="consent").check().run()
    at.button(key="start_session").click().run()
    at.button(key="rec_real").click().run()
    assert not at.exception
    assert opened == []
    assert any("검출 모델" in e.value for e in at.error)


# ---------- 최종 리뷰 #8: localhost가 아닌 주소로 열리면 앱을 멈춤 ----------
def _main_with_address(monkeypatch, tmp_path, address):
    import streamlit

    real = streamlit.get_option
    monkeypatch.setattr(streamlit, "get_option",
                        lambda k: address if k == "server.address" else real(k))
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    return AppTest.from_file(str(APP / "main.py"), default_timeout=30).run()


def test_main_stops_when_exposed_to_network(monkeypatch, tmp_path):
    at = _main_with_address(monkeypatch, tmp_path, None)  # 설정 파일을 못 읽음 → 0.0.0.0
    assert not at.exception
    assert at.error and "localhost" in at.error[0].value
    assert not at.title  # 수집 화면을 그리지 않음


def test_main_runs_on_localhost(monkeypatch, tmp_path):
    at = _main_with_address(monkeypatch, tmp_path, "localhost")
    assert not at.exception and not at.error
