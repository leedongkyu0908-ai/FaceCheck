"""수집 앱 순수 로직 테스트 (카메라·Streamlit 없이 실행)."""

import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from facecheck.collect import (
    ChecklistItem,
    CollectorSettings,
    checklist_status,
    load_checklist,
    load_settings,
    next_person_id,
    save_settings,
    update_meta,
    validate_slug,
    video_filename,
)
from facecheck.face import REPO_ROOT
from facecheck.preprocess import parse_video_name


# ---------- 인물 ID ----------
def test_next_person_id_empty(tmp_path):
    assert next_person_id(tmp_path, "a") == "a01"


def test_next_person_id_ignores_others(tmp_path):
    # 다른 촬영자 코드, 규칙 밖 폴더는 무시해야 한다
    for d in ["a01", "a07", "b09", "p01", "tmp"]:
        (tmp_path / d).mkdir()
    assert next_person_id(tmp_path, "a") == "a08"
    assert next_person_id(tmp_path, "b") == "b10"


# ---------- 파일명 ----------
def test_video_filename_roundtrip():
    assert video_filename("real", "lab", "fluor", "dk") == "real_lab_fluor_dk.mp4"
    # 전처리의 파일명 파서로 되읽을 수 있어야 한다
    m = parse_video_name(Path(video_filename("phone", "lab", "dark", "dk")).stem)
    assert (m.label, m.attack, m.place, m.light, m.extra) == ("spoof", "phone", "lab", "dark", "dk")


@pytest.mark.parametrize("bad", ["Lab Room", "랩", "a_b", ""])
def test_validate_slug_rejects(bad):
    with pytest.raises(ValueError):
        validate_slug(bad)


def test_validate_slug_normalizes():
    assert validate_slug("  Lab2 ") == "lab2"


# ---------- 촬영 목록 ----------
def test_checklist_status_per_condition(tmp_path):
    items = [ChecklistItem("real", 60, ""), ChecklistItem("phone", 30, "")]
    d = tmp_path / "a01"
    d.mkdir()
    (d / "real_lab_fluor_dk.mp4").write_bytes(b"x")
    (d / "spoof_phone_lab_fluor_dk.part.mp4").write_bytes(b"x")  # 미완성 녹화
    assert checklist_status(tmp_path, "a01", items, "lab", "fluor", "dk") == {"real": True, "phone": False}
    # 같은 사람이라도 조명이 다르면 따로 센다
    assert checklist_status(tmp_path, "a01", items, "lab", "dark", "dk") == {"real": False, "phone": False}


def test_load_checklist_default_file():
    items = load_checklist(REPO_ROOT / "app" / "collect_config.yaml")
    assert [(i.kind, i.seconds) for i in items] == [
        ("real", 60), ("phone", 30), ("monitor", 30), ("print", 30), ("tablet", 30), ("replay", 30)]
    assert next(i for i in items if i.kind == "tablet").test_only
    assert next(i for i in items if i.kind == "replay").optional


# ---------- 설정 ----------
def test_settings_roundtrip_and_default(tmp_path):
    p = tmp_path / "collector.yaml"
    assert load_settings(p) == CollectorSettings()
    s = CollectorSettings(code="b", camera_name="ms", camera_index=1)
    save_settings(s, p)
    assert load_settings(p) == s


# ---------- meta.json ----------
def test_update_meta_appends_sessions_without_names(tmp_path):
    s = CollectorSettings(code="a", camera_name="dk")
    t = datetime(2026, 12, 3, 15, 30)
    update_meta(tmp_path, "a01", s, "lab", "fluor", True, t)
    p = update_meta(tmp_path, "a01", s, "home", "dark", True, t)
    meta = json.loads(p.read_text(encoding="utf-8"))
    assert meta["person_id"] == "a01" and meta["collector"] == "a" and meta["camera"] == "dk"
    assert [(x["place"], x["light"]) for x in meta["sessions"]] == [("lab", "fluor"), ("home", "dark")]
    assert all(x["consent"] is True for x in meta["sessions"])


# ---------- 내보내기 ----------
from facecheck.collect import RawSummary, export_zip, summarize_raw  # noqa: E402


def _make_raw(tmp_path):
    """a01: 완성 영상 2개 + meta.json, a02: 미완성 영상만."""
    raw = tmp_path / "raw"
    for pid, files in {"a01": ["real_lab_fluor_dk.mp4", "spoof_phone_lab_fluor_dk.mp4", "meta.json"],
                       "a02": ["real_lab_fluor_dk.part.mp4"]}.items():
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
    assert names == ["raw/a01/meta.json", "raw/a01/real_lab_fluor_dk.mp4", "raw/a01/spoof_phone_lab_fluor_dk.mp4"]


def test_export_empty_raises(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(ValueError):
        export_zip(tmp_path / "raw", tmp_path / "exports", "a", datetime(2026, 12, 3))


# ---------- 화면 보조 (Task 4에서 추가) ----------
from facecheck.collect import known_places, validate_person_id  # noqa: E402


def test_validate_person_id():
    assert validate_person_id(" A03 ") == "a03"
    for bad in ["03", "a3", "ab01", "p 01", ""]:
        with pytest.raises(ValueError):
            validate_person_id(bad)


def test_known_places_from_filenames(tmp_path):
    for pid, name in [("a01", "real_lab_fluor_dk.mp4"), ("a01", "spoof_phone_home_dark_dk.mp4"),
                      ("a02", "real_lab_dark_dk.mp4"), ("a02", "clip.mp4"), ("a02", "real_cafe_fluor_dk.part.mp4")]:
        (tmp_path / pid).mkdir(exist_ok=True)
        (tmp_path / pid / name).write_bytes(b"x")
    # 규칙 밖 파일·미완성 녹화는 무시, 정렬된 중복 없는 목록
    assert known_places(tmp_path) == ["home", "lab"]
    assert known_places(tmp_path / "없음") == []
