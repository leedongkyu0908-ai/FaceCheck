"""웹 데이터 수집 앱의 순수 로직.

카메라·Streamlit 없이 테스트할 수 있도록 파일 경로와 이름 규칙만 다룬다.
- 촬영자: 노트북마다 처음 한 번 고른다 (a = 이동규 → a1~a100, b = 정민수 → b1~b100). 두 노트북 ID 충돌 방지
- 인물 ID·세션 번호 자동 부여, 파일명 만들기
- 촬영 목록(collect_config.yaml) 읽기와 완료 상태
- 세션 기록(meta.json), 요약·zip 내보내기

파일명 규칙: raw/<인물ID>/real_<세션>_<코드>.mp4, spoof_<기기>_<세션>_<코드>.mp4
(장소·조명은 입력받지 않는다. 조명은 전처리에서 얼굴 밝기로 자동 기록)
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

PART_SUFFIX = ".part.mp4"  # 녹화 중인 임시 파일 접미사 (완성되면 .mp4로 바뀜)

# 촬영자 코드 → 이름. 노트북마다 하나를 골라 인물 ID 앞글자로 쓴다.
COLLECTORS = {"a": "이동규", "b": "정민수"}
MAX_PERSON = 100  # 노트북마다 a1 ~ a100, b1 ~ b100

_PERSON_RE = re.compile(r"^([a-z])([1-9]\d*)$")  # 앞에 0을 붙이지 않음 (a1, a10, a100)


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
    """노트북마다 한 번 자동으로 정해지는 설정."""

    code: str = "a"  # 촬영자 코드 (COLLECTORS의 키, 인물 ID 앞글자, 파일명 끝 표시)
    camera_index: int = 0  # cv2.VideoCapture 번호 (화면에서는 바꾸지 않음)
    width: int = 1280
    height: int = 720


def load_settings(path: Path) -> CollectorSettings:
    """설정 파일을 읽는다. 없으면 기본값 (알 수 없는 키는 무시)."""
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


def load_collector(path: Path) -> CollectorSettings | None:
    """이 노트북의 촬영자 설정. 아직 고르지 않았거나 알 수 없는 코드면 None (→ 화면에서 고르게 함)."""
    path = Path(path)
    if not path.exists():
        return None
    s = load_settings(path)
    return s if s.code in COLLECTORS else None


def choose_collector(path: Path, code: str) -> CollectorSettings:
    """촬영자를 골라 저장한다 (노트북마다 처음 한 번)."""
    if code not in COLLECTORS:
        raise ValueError(f"촬영자 코드는 {', '.join(COLLECTORS)} 중 하나입니다: '{code}'")
    s = load_settings(path)
    s.code = code
    save_settings(s, path)
    return s


# ---------- 인물 ID / 세션 ----------
def validate_person_id(text: str) -> str:
    """인물 ID: 촬영자 코드 1글자 + 1~100 (예: a3, b100). 앞에 0을 붙이지 않는다."""
    s = (text or "").strip().lower()
    m = _PERSON_RE.match(s)
    if not m or int(m.group(2)) > MAX_PERSON:
        raise ValueError(f"인물 ID는 촬영자 코드 + 1~{MAX_PERSON} 번호입니다 (예: a3): '{text}'")
    return s


def next_person_id(raw: Path, code: str) -> str:
    """raw 폴더에서 같은 촬영자 코드의 가장 큰 번호 + 1 (예: a7 → a8). 100을 넘으면 ValueError."""
    pattern = re.compile(rf"^{re.escape(code)}([1-9]\d*)$")
    nums = [
        int(m.group(1))
        for d in (Path(raw).iterdir() if Path(raw).exists() else [])
        if d.is_dir() and (m := pattern.match(d.name))
    ]
    n = max(nums, default=0) + 1
    if n > MAX_PERSON:
        raise ValueError(f"이 노트북의 인물 ID {code}1~{code}{MAX_PERSON}을 모두 썼습니다")
    return f"{code}{n}"


def _videos(folder: Path) -> list[Path]:
    """완성된 녹화 영상 목록 (임시 파일 제외)."""
    return [p for p in folder.glob("*.mp4") if p.is_file() and not p.name.endswith(PART_SUFFIX)] \
        if folder.exists() else []


def next_session(raw: Path, person_id: str) -> str:
    """같은 사람의 다음 세션 번호. 완성 영상이 있는 가장 큰 세션 + 1 (없으면 s1)."""
    nums = []
    for p in _videos(Path(raw) / person_id):
        try:
            sess = parse_video_name(p.stem).session
        except ValueError:
            continue
        if re.fullmatch(r"s\d+", sess):
            nums.append(int(sess[1:]))
    return f"s{max(nums, default=0) + 1}"


# ---------- 파일명 / 촬영 목록 ----------
def video_filename(kind: str, session: str, camera: str) -> str:
    """data/README.md 규칙의 파일명. kind가 real이 아니면 위조 기기 이름."""
    if kind == "real":
        return f"real_{session}_{camera}.mp4"
    return f"spoof_{kind}_{session}_{camera}.mp4"


@dataclass
class ChecklistItem:
    """촬영 목록 한 줄."""

    kind: str
    seconds: int
    guide: str
    optional: bool = False


def load_checklist(path: Path, section: str = "items") -> list[ChecklistItem]:
    """촬영 목록. section="items"는 전체 촬영, "topup"은 가까이 찍은 진짜만 보강하는 모드 (이슈 #20)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return [ChecklistItem(**item) for item in data.get(section, [])]


# ---------- 보강 촬영 (이슈 #20) ----------
# 얼굴 너비 / 화면 너비. 위조는 20~30%에 몰려 있는데(중앙값 25.8%) 이 구간에 진짜가 부족하다.
# 30%를 넘기면 얼굴 검출이 잘 안 돼서 22% 이상을 목표로 한다 (2026-12-05 실측)
CLOSE_FACE_RATIO = 0.22


def is_close_face(face_w: float, frame_w: int) -> bool:
    """보강 촬영 목표만큼 가까운지 (위조처럼 얼굴이 크게 찍혔는지)."""
    return face_w / frame_w >= CLOSE_FACE_RATIO


def existing_person_ids(raw: Path, code: str) -> list[str]:
    """완성 영상이 있는 이 촬영자의 인물 ID (번호 순). 보강 촬영은 기존 인물에 새 세션을 추가한다."""
    pattern = re.compile(rf"^{re.escape(code)}([1-9]\d*)$")
    found = [(int(m.group(1)), d.name) for d in (Path(raw).iterdir() if Path(raw).exists() else [])
             if d.is_dir() and (m := pattern.match(d.name)) and _videos(d)]
    return [name for _, name in sorted(found)]


def checklist_status(raw: Path, person_id: str, items: list[ChecklistItem],
                     session: str, camera: str) -> dict[str, bool]:
    """항목별로 이 세션의 완성된 영상(.mp4, 임시 파일 제외)이 있는지."""
    folder = Path(raw) / person_id
    return {it.kind: (folder / video_filename(it.kind, session, camera)).is_file() for it in items}


# ---------- 세션 기록 ----------
def update_meta(raw: Path, person_id: str, settings: CollectorSettings,
                session: str, consent: bool, now: datetime) -> Path:
    """raw/<인물ID>/meta.json에 세션을 추가한다. 실명은 저장하지 않는다."""
    folder = Path(raw) / person_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"sessions": []}
    meta.update(person_id=person_id, collector=settings.code)
    meta["sessions"].append({
        "session": session, "consent": bool(consent),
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


def summarize_raw(raw: Path) -> RawSummary:
    videos = [v for d in Path(raw).iterdir() if d.is_dir() for v in _videos(d)] if Path(raw).exists() else []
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
        for d in sorted(p for p in raw.iterdir() if p.is_dir()):
            if not _videos(d):  # 영상이 하나도 없는 인물 폴더는 뺀다
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and not p.name.endswith(PART_SUFFIX):  # 미완성 녹화 제외
                    zf.write(p, f"raw/{d.name}/{p.name}")
    return dest
