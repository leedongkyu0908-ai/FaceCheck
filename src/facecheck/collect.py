"""웹 데이터 수집 앱의 순수 로직.

카메라·Streamlit 없이 테스트할 수 있도록 파일 경로와 이름 규칙만 다룬다.
- 촬영자 설정(collector.yaml), 인물 ID 자동 부여, 파일명 만들기
- 촬영 목록(collect_config.yaml) 읽기와 완료 상태
- 세션 기록(meta.json)
"""

from __future__ import annotations

import json
import os
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import yaml

from facecheck.face import REPO_ROOT
from facecheck.preprocess import parse_video_name

LIGHTS = ("fluor", "natural", "dark")
PART_SUFFIX = ".part.mp4"  # 녹화 중인 임시 파일 접미사 (완성되면 .mp4로 바뀜)

_SLUG_RE = re.compile(r"^[a-z0-9]+$")
_CODE_RE = re.compile(r"^[a-z]$")


# ---------- 경로 ----------
def data_dir() -> Path:
    """데이터 루트. 테스트에서는 FACECHECK_DATA_DIR 환경변수로 바꾼다."""
    env = os.environ.get("FACECHECK_DATA_DIR")
    return Path(env) if env else REPO_ROOT / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def settings_path() -> Path:
    return data_dir() / "collector.yaml"


# ---------- 촬영자 설정 ----------
@dataclass
class CollectorSettings:
    """노트북마다 한 번 정하는 촬영자 설정."""

    code: str = "a"  # 촬영자 코드 (인물 ID 앞글자, 두 노트북이 서로 달라야 함)
    camera_name: str = "cam"  # 파일명 끝에 붙는 카메라 이름
    camera_index: int = 0  # cv2.VideoCapture 번호
    width: int = 1280
    height: int = 720


def load_settings(path: Path) -> CollectorSettings:
    """설정 파일을 읽는다. 없으면 기본값."""
    path = Path(path)
    if not path.exists():
        return CollectorSettings()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    known = CollectorSettings.__dataclass_fields__
    return CollectorSettings(**{k: v for k, v in data.items() if k in known})


def save_settings(s: CollectorSettings, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(s), allow_unicode=True), encoding="utf-8")


# ---------- 입력 검증 ----------
def validate_slug(text: str) -> str:
    """장소·카메라 이름: 앞뒤 공백 제거·소문자화 후 영문 소문자·숫자만 허용."""
    s = (text or "").strip().lower()
    if not _SLUG_RE.match(s):
        raise ValueError(f"영문 소문자와 숫자만 쓸 수 있습니다: '{text}'")
    return s


def validate_code(text: str) -> str:
    """촬영자 코드: 영문 소문자 한 글자."""
    s = (text or "").strip().lower()
    if not _CODE_RE.match(s):
        raise ValueError(f"촬영자 코드는 영문 소문자 한 글자입니다: '{text}'")
    return s


_PERSON_RE = re.compile(r"^[a-z]\d{2,}$")


def validate_person_id(text: str) -> str:
    """인물 ID: 촬영자 코드 1글자 + 두 자리 이상 숫자 (예: a03)."""
    s = (text or "").strip().lower()
    if not _PERSON_RE.match(s):
        raise ValueError(f"인물 ID는 촬영자 코드 + 두 자리 숫자입니다 (예: a03): '{text}'")
    return s


# ---------- 인물 ID ----------
def next_person_id(raw: Path, code: str) -> str:
    """raw 폴더에서 같은 촬영자 코드의 가장 큰 번호 + 1 (예: a07 → a08)."""
    pattern = re.compile(rf"^{re.escape(code)}(\d{{2,}})$")
    nums = [
        int(m.group(1))
        for d in (Path(raw).iterdir() if Path(raw).exists() else [])
        if d.is_dir() and (m := pattern.match(d.name))
    ]
    return f"{code}{max(nums, default=0) + 1:02d}"


# ---------- 파일명 / 촬영 목록 ----------
def video_filename(kind: str, place: str, light: str, camera: str) -> str:
    """data/README.md 규칙의 파일명. kind가 real이 아니면 위조 기기 이름."""
    if kind == "real":
        return f"real_{place}_{light}_{camera}.mp4"
    return f"spoof_{kind}_{place}_{light}_{camera}.mp4"


@dataclass
class ChecklistItem:
    """촬영 목록 한 줄."""

    kind: str
    seconds: int
    guide: str
    optional: bool = False
    test_only: bool = False


def load_checklist(path: Path) -> list[ChecklistItem]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [ChecklistItem(**item) for item in data.get("items", [])]


def checklist_status(raw: Path, person_id: str, items: list[ChecklistItem],
                     place: str, light: str, camera: str) -> dict[str, bool]:
    """항목별로 완성된 영상(.mp4, 임시 파일 제외)이 있는지."""
    folder = Path(raw) / person_id
    return {it.kind: (folder / video_filename(it.kind, place, light, camera)).is_file() for it in items}


def known_places(raw: Path) -> list[str]:
    """이미 찍은 영상 파일명에서 장소 이름을 모은다 (화면의 장소 선택 목록용)."""
    places = set()
    for p in Path(raw).glob("*/*.mp4") if Path(raw).exists() else []:
        if p.name.endswith(PART_SUFFIX):
            continue
        try:
            meta = parse_video_name(p.stem)
        except ValueError:
            continue  # 규칙 밖 파일
        if meta.place != "unknown":
            places.add(meta.place)
    return sorted(places)


# ---------- 세션 기록 ----------
def update_meta(raw: Path, person_id: str, settings: CollectorSettings,
                place: str, light: str, consent: bool, now: datetime) -> Path:
    """raw/<인물ID>/meta.json에 세션을 추가한다. 실명은 저장하지 않는다."""
    folder = Path(raw) / person_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sessions": []}
    meta.update(person_id=person_id, collector=settings.code, camera=settings.camera_name)
    meta["sessions"].append({
        "place": place, "light": light, "consent": bool(consent),
        "started_at": now.isoformat(timespec="seconds"),
    })
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


# ---------- 내보내기 ----------
@dataclass
class RawSummary:
    """내보내기 전에 보여 줄 요약."""

    n_people: int  # 완성 영상이 1개 이상 있는 인물 수
    n_videos: int
    size_bytes: int  # 완성 영상 용량 합계


def _is_video(p: Path) -> bool:
    """완성된 녹화 영상인지 (임시 파일 제외)."""
    return p.is_file() and p.name.endswith(".mp4") and not p.name.endswith(PART_SUFFIX)


def summarize_raw(raw: Path) -> RawSummary:
    videos = [p for p in Path(raw).glob("*/*") if _is_video(p)] if Path(raw).exists() else []
    return RawSummary(
        n_people=len({p.parent.name for p in videos}),
        n_videos=len(videos),
        size_bytes=sum(p.stat().st_size for p in videos),
    )


def export_zip(raw: Path, out_dir: Path, code: str, now: datetime) -> Path:
    """raw 폴더를 zip 하나로 묶는다. zip 안 경로는 raw/<인물ID>/<파일> → 받는 쪽은 data/에 풀면 된다.

    영상은 이미 압축돼 있어 다시 압축해도 거의 줄지 않으므로 ZIP_STORED(묶기만)를 쓴다.
    """
    raw = Path(raw)
    if summarize_raw(raw).n_videos == 0:
        raise ValueError("내보낼 영상이 없습니다")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"facecheck_raw_{code}_{now:%Y%m%d_%H%M}.zip"
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(raw.glob("*/*")):
            # 미완성 녹화는 빼고, 영상이 하나도 없는 인물 폴더도 뺀다
            if not p.is_file() or p.name.endswith(PART_SUFFIX):
                continue
            if not any(_is_video(v) for v in p.parent.iterdir()):
                continue
            zf.write(p, f"raw/{p.parent.name}/{p.name}")
    return dest
