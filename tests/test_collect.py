"""수집 앱 순수 로직 테스트 (카메라·Streamlit 없이 실행)."""

import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from facecheck.collect import (
    ChecklistItem,
    CollectorSettings,
    RawSummary,
    checklist_status,
    COLLECTORS,
    MAX_PERSON,
    choose_collector,
    load_collector,
    export_zip,
    load_checklist,
    load_settings,
    next_person_id,
    next_session,
    save_settings,
    summarize_raw,
    update_meta,
    validate_person_id,
    video_filename,
)
from facecheck.face import REPO_ROOT
from facecheck.preprocess import parse_video_name


# ---------- 촬영자 (노트북마다 처음 한 번 선택: a = 이동규, b = 정민수) ----------
def test_load_collector_missing_or_unknown(tmp_path):
    p = tmp_path / "collector.yaml"
    assert load_collector(p) is None                      # 아직 고르지 않음
    save_settings(CollectorSettings(code="jok"), p)       # 예전 자동 코드 → 다시 고르게
    assert load_collector(p) is None


def test_choose_collector_saves(tmp_path):
    p = tmp_path / "collector.yaml"
    s = choose_collector(p, "b")
    assert s.code == "b" and load_collector(p) == s
    with pytest.raises(ValueError):
        choose_collector(p, "c")


def test_collectors_mapping():
    assert COLLECTORS == {"a": "이동규", "b": "정민수"} and MAX_PERSON == 100


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "collector.yaml"
    s = CollectorSettings(code="a", camera_index=1)
    save_settings(s, p)
    assert load_settings(p) == s


# ---------- 인물 ID: a1 ~ a100, b1 ~ b100 ----------
def test_next_person_id_empty(tmp_path):
    assert next_person_id(tmp_path, "a") == "a1"


def test_next_person_id_ignores_others(tmp_path):
    # 다른 촬영자 코드, 규칙 밖 폴더는 무시. 번호는 앞에 0을 붙이지 않는다
    for d in ["a1", "a7", "b9", "p01", "tmp", "ab3"]:
        (tmp_path / d).mkdir()
    assert next_person_id(tmp_path, "a") == "a8"
    assert next_person_id(tmp_path, "b") == "b10"


def test_next_person_id_limit(tmp_path):
    (tmp_path / "a99").mkdir()
    assert next_person_id(tmp_path, "a") == "a100"
    (tmp_path / "a100").mkdir()
    with pytest.raises(ValueError, match="100"):
        next_person_id(tmp_path, "a")


def test_validate_person_id():
    assert validate_person_id(" A3 ") == "a3"
    assert validate_person_id("b100") == "b100"
    for bad in ["3", "a0", "a101", "a03", "ab1", "c1x", ""]:
        with pytest.raises(ValueError):
            validate_person_id(bad)


# ---------- 세션 번호 ----------
def test_next_session(tmp_path):
    assert next_session(tmp_path, "a1") == "s1"                   # 처음
    d = tmp_path / "a1"
    d.mkdir()
    (d / "real_s1_a.part.mp4").write_bytes(b"x")                  # 미완성만 있으면 s1 그대로
    assert next_session(tmp_path, "a1") == "s1"
    (d / "real_s1_a.mp4").write_bytes(b"x")
    (d / "spoof_phone_s2_a.mp4").write_bytes(b"x")
    assert next_session(tmp_path, "a1") == "s3"


# ---------- 파일명 ----------
def test_video_filename_roundtrip():
    assert video_filename("real", "s1", "a") == "real_s1_a.mp4"
    # 전처리의 파일명 파서로 되읽을 수 있어야 한다
    m = parse_video_name(Path(video_filename("phone", "s2", "a")).stem)
    assert (m.label, m.attack, m.session, m.extra) == ("spoof", "phone", "s2", "a")


# ---------- 촬영 목록 ----------
def test_checklist_status_per_session(tmp_path):
    items = [ChecklistItem("real", 60, ""), ChecklistItem("phone", 30, "")]
    d = tmp_path / "a1"
    d.mkdir()
    (d / "real_s1_a.mp4").write_bytes(b"x")
    (d / "spoof_phone_s1_a.part.mp4").write_bytes(b"x")  # 미완성 녹화
    assert checklist_status(tmp_path, "a1", items, "s1", "a") == {"real": True, "phone": False}
    # 같은 사람이라도 세션이 다르면 따로 센다
    assert checklist_status(tmp_path, "a1", items, "s2", "a") == {"real": False, "phone": False}


def test_load_checklist_default_file():
    items = load_checklist(REPO_ROOT / "app" / "collect_config.yaml")
    # 모니터·태블릿은 뺌 (2026-12-02): 화면 계열은 폰, 다른 계열은 인쇄 사진으로 충분
    assert [(i.kind, i.seconds) for i in items] == [("real", 60), ("phone", 30), ("print", 30), ("replay", 30)]
    assert next(i for i in items if i.kind == "replay").optional


def test_load_checklist_topup_section():
    # 이슈 #20: 가까이 찍은 진짜만 보강하는 모드 → 진짜 한 항목만
    items = load_checklist(REPO_ROOT / "app" / "collect_config.yaml", section="topup")
    assert [i.kind for i in items] == ["real"]
    assert "가까이" in items[0].guide


def test_existing_person_ids(tmp_path):
    from facecheck.collect import existing_person_ids
    for d, has_video in [("a2", True), ("a10", True), ("a3", False), ("b1", True)]:
        (tmp_path / d).mkdir()
        if has_video:
            (tmp_path / d / "real_s1_a.mp4").write_bytes(b"x")
    # 영상이 있는 이 촬영자의 인물만, 번호 순
    assert existing_person_ids(tmp_path, "a") == ["a2", "a10"]
    assert existing_person_ids(tmp_path / "none", "a") == []


def test_is_close_face():
    from facecheck.collect import CLOSE_FACE_RATIO, is_close_face
    assert CLOSE_FACE_RATIO == 0.22  # 위조가 몰린 20~30% 구간 (30% 넘으면 검출이 잘 안 됨)
    assert is_close_face(430, 1920) and not is_close_face(400, 1920)  # 해상도와 무관하게 비율로
    assert is_close_face(290, 1280) and not is_close_face(270, 1280)


# ---------- meta.json ----------
def test_update_meta_appends_sessions_without_names(tmp_path):
    s = CollectorSettings(code="a")
    t = datetime(2026, 12, 3, 15, 30)
    update_meta(tmp_path, "a1", s, "s1", True, t)
    p = update_meta(tmp_path, "a1", s, "s2", True, t)
    meta = json.loads(p.read_text(encoding="utf-8"))
    assert meta["person_id"] == "a1" and meta["collector"] == "a"
    assert [x["session"] for x in meta["sessions"]] == ["s1", "s2"]
    assert all(x["consent"] is True for x in meta["sessions"])


# ---------- 내보내기 ----------
def _make_raw(tmp_path):
    """a01: 완성 영상 2개 + meta.json, a02: 미완성 영상만."""
    raw = tmp_path / "raw"
    for pid, files in {"a01": ["real_s1_a.mp4", "spoof_phone_s1_a.mp4", "meta.json"],
                       "a02": ["real_s1_a.part.mp4"]}.items():
        (raw / pid).mkdir(parents=True)
        for f in files:
            (raw / pid / f).write_bytes(b"0123456789")
    return raw


def test_summarize_raw_excludes_part(tmp_path):
    assert summarize_raw(_make_raw(tmp_path)) == RawSummary(n_people=1, n_videos=2, size_bytes=20)


def test_export_zip_paths(tmp_path):
    raw = _make_raw(tmp_path)
    z = export_zip(raw, tmp_path / "exports", "a", datetime(2026, 12, 3, 15, 30))
    assert z.name == "facecheck_raw_a_20261203_1530.zip"
    names = sorted(zipfile.ZipFile(z).namelist())
    assert names == ["raw/a01/meta.json", "raw/a01/real_s1_a.mp4", "raw/a01/spoof_phone_s1_a.mp4"]


def test_export_empty_raises(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(ValueError):
        export_zip(tmp_path / "raw", tmp_path / "exports", "a", datetime(2026, 12, 3))
