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


def test_topup_mode_records_close_real_for_existing_person(tmp_path, monkeypatch):
    # 이슈 #20: 기존 인물을 골라 새 세션으로 '가까이 진짜'만 찍는다
    d = tmp_path / "raw" / "a2"
    d.mkdir(parents=True)
    (d / "real_s1_a.mp4").write_bytes(b"x")
    at = _collect(tmp_path, monkeypatch)
    at.radio(key="mode").set_value("가까이 진짜만 추가").run()
    assert at.selectbox(key="topup_person").options == ["a2"]
    _start_session(at)
    assert not at.exception
    assert at.session_state["session"] == {"person_id": "a2", "session": "s2", "mode": "topup"}
    assert [b.key for b in at.button if b.key and b.key.startswith("pick_")] == ["pick_real"]
    assert any("가까이" in m.value for m in at.markdown)


def test_topup_mode_without_people_blocks_start(tmp_path, monkeypatch):
    at = _collect(tmp_path, monkeypatch)
    at.radio(key="mode").set_value("가까이 진짜만 추가").run()
    assert not at.exception
    assert at.button(key="start_session").disabled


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


# ---------- 데모 페이지 ----------
def _demo(tmp_path, monkeypatch, with_model: bool):
    """데모 모델 경로를 격리해 데모 페이지를 띄운다 (카메라는 켜지 않음)."""
    import torch
    from facecheck.models import build_model
    path = tmp_path / "demo.pt"
    if with_model:
        torch.save({"state_dict": build_model("cnn").state_dict(),
                    "model": {"name": "cnn", "pretrained": False, "finetune": "full"},
                    "input_size": 32, "crop_scale": 1.5, "threshold": 0.123,
                    "people": ["p1"], "best_epoch": 1, "config": {}}, path)
    monkeypatch.setenv("FACECHECK_DEMO_MODEL", str(path))
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    return AppTest.from_file(str(APP / "views" / "demo.py"), default_timeout=30).run()


def test_demo_without_model_shows_train_command(tmp_path, monkeypatch):
    at = _demo(tmp_path, monkeypatch, with_model=False)
    assert not at.exception
    assert any("train_final" in e.value for e in at.error)


def test_demo_with_model_renders_modes(tmp_path, monkeypatch):
    at = _demo(tmp_path, monkeypatch, with_model=True)
    assert not at.exception and not at.error
    assert [t.label for t in at.tabs] == ["실시간 웹캠", "영상 업로드"]
    assert at.toggle(key="webcam_on").value is False  # 카메라는 사용자가 켤 때만
    assert at.button(key="remeasure").disabled  # 다시 측정은 웹캠을 켜야 누를 수 있음
    assert any("0.123" in m.value for m in [*at.markdown, *at.caption])  # 기준점 표시


def test_bar_html_marks_position():
    from ui import bar_html
    html = bar_html(0.0615, 0.123)
    assert "left: 25.0%" in html and "REAL" in html and "SPOOF" in html


def test_demo_threshold_override_from_env(tmp_path, monkeypatch):
    # 재학습 없이 데모 기준점만 바꿔 볼 수 있다 (가까운 진짜가 SPOOF로 뜰 때)
    monkeypatch.setenv("FACECHECK_DEMO_THRESHOLD", "0.7")
    at = _demo(tmp_path, monkeypatch, with_model=True)
    assert not at.exception and not at.error
    assert any("0.700 (직접 지정)" in m.value for m in [*at.markdown, *at.caption])
