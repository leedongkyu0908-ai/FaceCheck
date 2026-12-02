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
