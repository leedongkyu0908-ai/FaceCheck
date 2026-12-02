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
    default_collector_code,
    ensure_settings,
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


# ---------- 촬영자 코드 (노트북 이름으로 자동) ----------
def test_default_code_is_stable_three_letters():
    code = default_collector_code("DESKTOP-AB12CD")
    assert len(code) == 3 and code.isalpha() and code.islower()
    assert default_collector_code("DESKTOP-AB12CD") == code       # 같은 노트북 → 항상 같은 코드
    assert default_collector_code("DESKTOP-ZZ99XY") != code       # 이름 앞부분이 같아도 다른 코드


def test_ensure_settings_creates_once(tmp_path):
    p = tmp_path / "collector.yaml"
    s = ensure_settings(p, hostname="LAPTOP-1")
    assert p.exists() and s.code == default_collector_code("LAPTOP-1")
    # 이미 있으면 그대로 읽는다 (노트북 이름이 바뀌어도 코드 유지)
    assert ensure_settings(p, hostname="OTHER").code == s.code


def test_settings_roundtrip(tmp_path):
    p = tmp_path / "collector.yaml"
    s = CollectorSettings(code="kqz", camera_index=1)
    save_settings(s, p)
    assert load_settings(p) == s


# ---------- 인물 ID ----------
def test_next_person_id_empty(tmp_path):
    assert next_person_id(tmp_path, "kqz") == "kqz01"


def test_next_person_id_ignores_others(tmp_path):
    # 다른 촬영자 코드, 규칙 밖 폴더는 무시해야 한다
    for d in ["kqz01", "kqz07", "abc09", "p01", "tmp", "kq01"]:
        (tmp_path / d).mkdir()
    assert next_person_id(tmp_path, "kqz") == "kqz08"
    assert next_person_id(tmp_path, "abc") == "abc10"


def test_validate_person_id():
    assert validate_person_id(" KQZ03 ") == "kqz03"
    assert validate_person_id("a03") == "a03"
    for bad in ["03", "kqz3", "abcd01", "p 01", ""]:
        with pytest.raises(ValueError):
            validate_person_id(bad)


# ---------- 세션 번호 ----------
def test_next_session(tmp_path):
    assert next_session(tmp_path, "kqz01") == "s1"                   # 처음
    d = tmp_path / "kqz01"
    d.mkdir()
    (d / "real_s1_kqz.part.mp4").write_bytes(b"x")                  # 미완성만 있으면 s1 그대로
    assert next_session(tmp_path, "kqz01") == "s1"
    (d / "real_s1_kqz.mp4").write_bytes(b"x")
    (d / "spoof_phone_s2_kqz.mp4").write_bytes(b"x")
    assert next_session(tmp_path, "kqz01") == "s3"


# ---------- 파일명 ----------
def test_video_filename_roundtrip():
    assert video_filename("real", "s1", "kqz") == "real_s1_kqz.mp4"
    # 전처리의 파일명 파서로 되읽을 수 있어야 한다
    m = parse_video_name(Path(video_filename("phone", "s2", "kqz")).stem)
    assert (m.label, m.attack, m.session, m.extra) == ("spoof", "phone", "s2", "kqz")


# ---------- 촬영 목록 ----------
def test_checklist_status_per_session(tmp_path):
    items = [ChecklistItem("real", 60, ""), ChecklistItem("phone", 30, "")]
    d = tmp_path / "kqz01"
    d.mkdir()
    (d / "real_s1_kqz.mp4").write_bytes(b"x")
    (d / "spoof_phone_s1_kqz.part.mp4").write_bytes(b"x")  # 미완성 녹화
    assert checklist_status(tmp_path, "kqz01", items, "s1", "kqz") == {"real": True, "phone": False}
    # 같은 사람이라도 세션이 다르면 따로 센다
    assert checklist_status(tmp_path, "kqz01", items, "s2", "kqz") == {"real": False, "phone": False}


def test_load_checklist_default_file():
    items = load_checklist(REPO_ROOT / "app" / "collect_config.yaml")
    assert [(i.kind, i.seconds) for i in items] == [
        ("real", 60), ("phone", 30), ("monitor", 30), ("print", 30), ("tablet", 30), ("replay", 30)]
    assert next(i for i in items if i.kind == "tablet").test_only
    assert next(i for i in items if i.kind == "replay").optional


# ---------- meta.json ----------
def test_update_meta_appends_sessions_without_names(tmp_path):
    s = CollectorSettings(code="kqz")
    t = datetime(2026, 12, 3, 15, 30)
    update_meta(tmp_path, "kqz01", s, "s1", True, t)
    p = update_meta(tmp_path, "kqz01", s, "s2", True, t)
    meta = json.loads(p.read_text(encoding="utf-8"))
    assert meta["person_id"] == "kqz01" and meta["collector"] == "kqz"
    assert [x["session"] for x in meta["sessions"]] == ["s1", "s2"]
    assert all(x["consent"] is True for x in meta["sessions"])


# ---------- 내보내기 ----------
def _make_raw(tmp_path):
    """a01: 완성 영상 2개 + meta.json, a02: 미완성 영상만."""
    raw = tmp_path / "raw"
    for pid, files in {"a01": ["real_s1_kqz.mp4", "spoof_phone_s1_kqz.mp4", "meta.json"],
                       "a02": ["real_s1_kqz.part.mp4"]}.items():
        (raw / pid).mkdir(parents=True)
        for f in files:
            (raw / pid / f).write_bytes(b"0123456789")
    return raw


def test_summarize_raw_excludes_part(tmp_path):
    assert summarize_raw(_make_raw(tmp_path)) == RawSummary(n_people=1, n_videos=2, size_bytes=20)


def test_export_zip_paths(tmp_path):
    raw = _make_raw(tmp_path)
    z = export_zip(raw, tmp_path / "exports", "kqz", datetime(2026, 12, 3, 15, 30))
    assert z.name == "facecheck_raw_kqz_20261203_1530.zip"
    names = sorted(zipfile.ZipFile(z).namelist())
    assert names == ["raw/a01/meta.json", "raw/a01/real_s1_kqz.mp4", "raw/a01/spoof_phone_s1_kqz.mp4"]


def test_export_empty_raises(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(ValueError):
        export_zip(tmp_path / "raw", tmp_path / "exports", "kqz", datetime(2026, 12, 3))
