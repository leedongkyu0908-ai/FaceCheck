# 웹 데이터 수집 앱 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 각자 노트북에서 Streamlit 화면의 촬영 목록을 따라 Real/Spoof 영상을 파일명 규칙대로 `data/raw`에 녹화하고, zip으로 내보낸다.

**Architecture:** 순수 로직(`src/facecheck/collect.py`)과 녹화(`src/facecheck/recorder.py`)를 Streamlit 화면(`app/`)과 분리한다. 화면은 이 둘과 기존 `face.py`(YuNet)만 호출한다. 카메라는 `FrameSource` 프로토콜로 감싸 테스트에서 가짜 카메라로 바꾼다.

**Tech Stack:** Python 3.12, Streamlit 1.68 (`st.navigation`, `streamlit.testing.v1.AppTest`), opencv-python 5.x (`VideoCapture`, `VideoWriter` mp4v), PyYAML, pytest

**Spec:** [docs/superpowers/specs/2026-12-02-collect-app-design.md](../specs/2026-12-02-collect-app-design.md)

## Global Constraints

- 코드 주석·docstring은 한국어.
- 경로는 `pathlib`. 데이터 루트는 환경변수 `FACECHECK_DATA_DIR`가 있으면 그것, 없으면 `REPO_ROOT / "data"` (테스트 격리용).
- 인물 ID: `<촬영자코드 1글자 a-z><두 자리 이상 번호>` (예: `a03`).
- 장소·카메라 이름: 영문 소문자·숫자만 (`^[a-z0-9]+$`). 조명: `fluor` / `natural` / `dark`.
- 파일명: `real_<장소>_<조명>_<카메라>.mp4`, `spoof_<기기>_<장소>_<조명>_<카메라>.mp4` — 기존 `parse_video_name`으로 되읽혀야 한다.
- 녹화는 `<이름>.part.mp4`에 쓰고 성공 시에만 `<이름>.mp4`로 바꾼다. `.part.mp4`는 완료 표시·zip·요약에서 제외.
- 실명은 어디에도 저장하지 않는다.
- 다시 찍기 권고 기준: 얼굴이 정확히 1개인 검사 프레임 비율 **80% 미만**.
- 카운트다운 **3초**. 기본 촬영 목록: real 60, phone 30, monitor 30, print 30, tablet 30(테스트용), replay 30(선택·기본 꺼짐).
- zip 이름: `exports/facecheck_raw_<코드>_<YYYYMMDD_HHMM>.zip`, zip 안 경로 `raw/<인물ID>/<파일>`.
- `data/`, `exports/`는 git 제외. CLAUDE.md·PROJECT_GUIDE.md는 PR #10과 충돌하므로 이 브랜치에서 수정하지 않는다.

## Review Focus

- 카메라가 열리지 않음(다른 앱 사용 중, 번호 틀림) → 앱이 죽지 않고 안내 문구 표시. (Task 3 `test_open_camera_failure_raises`, Task 4 화면 처리)
- 녹화 도중 프레임 읽기 실패·예외 → `.part.mp4`가 남지 않고 기존 완성 파일도 그대로. (Task 3 `test_record_failure_keeps_previous_file`)
- 같은 인물을 다른 장소·조명으로 다시 찍음 → 완료 표시가 장소·조명별로 따로 나와야 함. (Task 1 `test_checklist_status_per_condition`)
- `data/raw`에 규칙 밖 폴더(`p01`, `tmp`)가 섞여 있음 → 다음 ID 계산이 무시. (Task 1 `test_next_person_id_ignores_others`)
- 내보낼 영상이 하나도 없음 → zip을 만들지 않고 안내. (Task 2 `test_export_empty_raises`)

---

### Task 1: 수집 로직 — 설정, ID, 파일명, 촬영 목록, meta.json

**Files:**
- Create: `src/facecheck/collect.py`
- Create: `app/collect_config.yaml`
- Test: `tests/test_collect.py`

**Interfaces:**
- Consumes: `facecheck.face.REPO_ROOT`, `facecheck.preprocess.parse_video_name(stem) -> VideoMeta`
- Produces:
  - `data_dir() -> Path`, `raw_dir() -> Path` (= `data_dir()/"raw"`), `settings_path() -> Path` (= `data_dir()/"collector.yaml"`)
  - `LIGHTS = ("fluor", "natural", "dark")`, `PART_SUFFIX = ".part.mp4"`
  - `@dataclass CollectorSettings(code="a", camera_name="cam", camera_index=0, width=1280, height=720)`
  - `load_settings(path: Path) -> CollectorSettings` (없으면 기본값), `save_settings(s: CollectorSettings, path: Path) -> None`
  - `validate_slug(text: str) -> str` (strip·lower 후 `^[a-z0-9]+$` 아니면 `ValueError`), `validate_code(text: str) -> str` (`^[a-z]$`)
  - `next_person_id(raw: Path, code: str) -> str`
  - `@dataclass ChecklistItem(kind: str, seconds: int, guide: str, optional: bool = False, test_only: bool = False)` — `kind`는 `"real"` 또는 기기 이름
  - `load_checklist(path: Path) -> list[ChecklistItem]`
  - `video_filename(kind: str, place: str, light: str, camera: str) -> str`
  - `checklist_status(raw: Path, person_id: str, items: list[ChecklistItem], place: str, light: str, camera: str) -> dict[str, bool]`
  - `update_meta(raw: Path, person_id: str, settings: CollectorSettings, place: str, light: str, consent: bool, now: datetime) -> Path`

- [ ] **Step 1: 실패하는 테스트 작성** (`tests/test_collect.py`, `tmp_path` 사용)

```python
def test_next_person_id_empty(tmp_path):
    assert next_person_id(tmp_path, "a") == "a01"

def test_next_person_id_ignores_others(tmp_path):
    for d in ["a01", "a07", "b09", "p01", "tmp"]:
        (tmp_path / d).mkdir()
    assert next_person_id(tmp_path, "a") == "a08"
    assert next_person_id(tmp_path, "b") == "b10"

def test_video_filename_roundtrip():
    real = video_filename("real", "lab", "fluor", "dk")
    assert real == "real_lab_fluor_dk.mp4"
    m = parse_video_name(Path(video_filename("phone", "lab", "dark", "dk")).stem)
    assert (m.label, m.attack, m.place, m.light, m.extra) == ("spoof", "phone", "lab", "dark", "dk")

@pytest.mark.parametrize("bad", ["Lab Room", "랩", "a_b", ""])
def test_validate_slug_rejects(bad):
    with pytest.raises(ValueError):
        validate_slug(bad)

def test_validate_slug_normalizes():
    assert validate_slug("  Lab2 ") == "lab2"

def test_checklist_status_per_condition(tmp_path):
    items = [ChecklistItem("real", 60, ""), ChecklistItem("phone", 30, "")]
    d = tmp_path / "a01"; d.mkdir()
    (d / "real_lab_fluor_dk.mp4").write_bytes(b"x")
    (d / "spoof_phone_lab_fluor_dk.part.mp4").write_bytes(b"x")   # 미완성
    assert checklist_status(tmp_path, "a01", items, "lab", "fluor", "dk") == {"real": True, "phone": False}
    assert checklist_status(tmp_path, "a01", items, "lab", "dark", "dk") == {"real": False, "phone": False}

def test_settings_roundtrip_and_default(tmp_path):
    p = tmp_path / "collector.yaml"
    assert load_settings(p) == CollectorSettings()
    s = CollectorSettings(code="b", camera_name="ms", camera_index=1)
    save_settings(s, p)
    assert load_settings(p) == s

def test_load_checklist_default_file():
    items = load_checklist(REPO_ROOT / "app" / "collect_config.yaml")
    assert [(i.kind, i.seconds) for i in items] == [
        ("real", 60), ("phone", 30), ("monitor", 30), ("print", 30), ("tablet", 30), ("replay", 30)]
    assert next(i for i in items if i.kind == "tablet").test_only
    assert next(i for i in items if i.kind == "replay").optional

def test_update_meta_appends_sessions_without_names(tmp_path):
    s = CollectorSettings(code="a", camera_name="dk")
    t = datetime(2026, 12, 3, 15, 30)
    update_meta(tmp_path, "a01", s, "lab", "fluor", True, t)
    p = update_meta(tmp_path, "a01", s, "home", "dark", True, t)
    meta = json.loads(p.read_text(encoding="utf-8"))
    assert meta["person_id"] == "a01" and meta["collector"] == "a" and meta["camera"] == "dk"
    assert [(x["place"], x["light"]) for x in meta["sessions"]] == [("lab", "fluor"), ("home", "dark")]
    assert all(x["consent"] is True for x in meta["sessions"])
```

- [ ] **Step 2: 실패 확인** — Run: `.venv/Scripts/python -m pytest tests/test_collect.py -q` → Expected: `ModuleNotFoundError: facecheck.collect`

- [ ] **Step 3: `app/collect_config.yaml` 작성** — 최상위 키 `items:` 아래 위 순서의 6개 항목. 각 항목 `kind`, `seconds`, `guide`, (tablet) `test_only: true`, (replay) `optional: true`. 안내 문구(그대로 사용):
  - real: "정면 → 좌우로 천천히 → 가까이/멀리 → 표정 바꾸기 (안경·모자 있으면 착용/벗기)"
  - phone: "폰에 본인 얼굴 사진을 띄워 웹캠에 비추기. 밝기와 각도를 바꿔가며. 든 사람 얼굴은 화면 밖으로"
  - monitor: "다른 노트북이나 모니터 화면에 본인 사진을 띄워 비추기 (이 노트북 화면은 찍을 수 없음)"
  - print: "컬러 인쇄한 얼굴 사진을 들고 비추기. 기울이거나 살짝 구부려 보기"
  - tablet: "태블릿 화면에 본인 사진 띄우기 (테스트 전용, 학습에 쓰지 않음)"
  - replay: "폰으로 본인 얼굴 영상을 재생해 비추기 (선택)"

- [ ] **Step 4: `src/facecheck/collect.py` 구현** — 위 Interfaces 시그니처 그대로. `update_meta`는 `raw/<id>/meta.json`을 읽어(없으면 새로) `sessions`에 `{"place","light","consent","started_at": now.isoformat(timespec="seconds")}`를 추가하고 `person_id`, `collector`, `camera`를 갱신해 UTF-8·`ensure_ascii=False`로 저장. YAML은 `yaml.safe_load`/`safe_dump(allow_unicode=True)`.

- [ ] **Step 5: 통과 확인** — `.venv/Scripts/python -m pip install -q pyyaml` 후 `.venv/Scripts/python -m pytest -q` → Expected: 기존 12개 + 신규 전부 PASS

- [ ] **Step 6: Commit** — `git add src/facecheck/collect.py app/collect_config.yaml tests/test_collect.py && git commit -m "feat: 수집 앱 로직(촬영자 설정·인물 ID·파일명·촬영 목록·meta.json) 추가"`

---

### Task 2: 내보내기 — 요약과 zip

**Files:**
- Modify: `src/facecheck/collect.py` (함수 추가)
- Modify: `.gitignore` (`exports/` 추가)
- Test: `tests/test_collect.py` (추가)

**Interfaces:**
- Consumes: Task 1의 `PART_SUFFIX`
- Produces:
  - `@dataclass RawSummary(n_people: int, n_videos: int, size_bytes: int)`
  - `summarize_raw(raw: Path) -> RawSummary` — 영상 1개 이상인 인물 폴더만 사람으로 셈, `.part.mp4` 제외
  - `export_zip(raw: Path, out_dir: Path, code: str, now: datetime) -> Path` — 영상이 없으면 `ValueError("내보낼 영상이 없습니다")`

- [ ] **Step 1: 실패하는 테스트 추가**

```python
def _make_raw(tmp_path):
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
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_collect.py -q` → `ImportError: summarize_raw`

- [ ] **Step 3: 구현** — `zipfile.ZIP_STORED`(영상은 이미 압축돼 있어 다시 압축해도 크기가 거의 안 줄고 느림). `.part.mp4` 제외, `meta.json` 포함. `.gitignore`에 `exports/` 한 줄.

- [ ] **Step 4: 통과 확인** — `pytest -q` → 전부 PASS

- [ ] **Step 5: Commit** — `git commit -m "feat: 수집 데이터 요약과 zip 내보내기 추가"`

---

### Task 3: 녹화 — 카메라, 카운트다운, 클립 녹화, 얼굴 통계

**Files:**
- Create: `src/facecheck/recorder.py`
- Test: `tests/test_recorder.py`

**Interfaces:**
- Consumes: Task 1의 `PART_SUFFIX`
- Produces:
  - `class FrameSource(Protocol)`: `read() -> tuple[bool, np.ndarray | None]`, `release() -> None`
  - `class CameraError(RuntimeError)`, `class RecordError(RuntimeError)`
  - `open_camera(index: int, width: int, height: int) -> FrameSource` — `cv2.VideoCapture`; 안 열리면 `CameraError("카메라를 열 수 없습니다. 다른 앱(줌·팀즈 등)이 카메라를 쓰는지, 카메라 번호가 맞는지 확인하세요.")`. Windows에서는 `cv2.CAP_DSHOW` 백엔드로 연다 (MSMF는 여는 데 수 초 걸림).
  - `run_countdown(source: FrameSource, seconds: float, on_frame: Callable[[np.ndarray, float], None] | None = None, clock: Callable[[], float] = time.monotonic) -> float` — `seconds` 동안 프레임을 읽어 `on_frame(frame, 남은초)` 호출, **측정 fps** 반환 (프레임 수 ÷ 경과 시간, 1~120 밖이면 30.0)
  - `@dataclass RecordResult(path: Path, frames: int, seconds: float, fps: float)`
  - `record_clip(source: FrameSource, dest: Path, seconds: float, fps: float, on_frame: Callable[[np.ndarray, int], None] | None = None, clock=time.monotonic) -> RecordResult` — 첫 프레임 크기로 `VideoWriter(dest의 .part.mp4, mp4v, fps)` 생성, 경과 시간이 `seconds`에 도달할 때까지 쓰기, 끝나면 `Path.replace`로 `dest`에. 프레임 읽기 실패·예외·0프레임이면 part 삭제 후 `RecordError`. 기존 `dest`는 실패 시 그대로.
  - `class FaceStats`: `add(n_faces: int) -> None`, 속성 `checked: int`, `single_ratio: float` (checked 0이면 0.0), `needs_retake: bool` (= `single_ratio < 0.8`)

- [ ] **Step 1: 실패하는 테스트 작성** — 가짜 카메라와 가짜 시계:

```python
class FakeSource:
    """정해진 개수만큼 프레임을 내고, fail_at 번째에서 실패하는 가짜 카메라."""
    def __init__(self, n=1000, fail_at=None):
        self.i, self.n, self.fail_at, self.released = 0, n, fail_at, False
    def read(self):
        self.i += 1
        if self.fail_at and self.i >= self.fail_at or self.i > self.n:
            return False, None
        return True, np.full((48, 64, 3), self.i % 255, np.uint8)
    def release(self): self.released = True

class FakeClock:
    """read 한 번마다 1/30초씩 흐르는 시계."""
    def __init__(self): self.t = 0.0
    def __call__(self):
        self.t += 1 / 30
        return self.t

def test_countdown_measures_fps():
    assert run_countdown(FakeSource(), 3, clock=FakeClock()) == pytest.approx(30, rel=0.1)

def test_record_clip_writes_final_file(tmp_path):
    dest = tmp_path / "real_lab_fluor_dk.mp4"
    r = record_clip(FakeSource(), dest, seconds=2, fps=30, clock=FakeClock())
    assert dest.exists() and not (tmp_path / "real_lab_fluor_dk.part.mp4").exists()
    assert r.frames == pytest.approx(60, abs=2)
    cap = cv2.VideoCapture(str(dest)); assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == pytest.approx(60, abs=2)

def test_record_failure_keeps_previous_file(tmp_path):
    dest = tmp_path / "real_lab_fluor_dk.mp4"
    dest.write_bytes(b"old")
    with pytest.raises(RecordError):
        record_clip(FakeSource(fail_at=10), dest, seconds=2, fps=30, clock=FakeClock())
    assert dest.read_bytes() == b"old"
    assert not (tmp_path / "real_lab_fluor_dk.part.mp4").exists()

def test_open_camera_failure_raises():
    with pytest.raises(CameraError):
        open_camera(99, 640, 480)

def test_face_stats():
    s = FaceStats()
    for n in [1, 1, 1, 0, 2]:
        s.add(n)
    assert s.checked == 5 and s.single_ratio == pytest.approx(0.6) and s.needs_retake
```

- [ ] **Step 2: 실패 확인** — `pytest tests/test_recorder.py -q` → `ModuleNotFoundError`

- [ ] **Step 3: `src/facecheck/recorder.py` 구현** — 위 시그니처. `record_clip`은 `try/except BaseException`으로 writer 해제·part 삭제 후 `RecordError`로 다시 던짐.

- [ ] **Step 4: 통과 확인** — `pytest -q` → 전부 PASS (`test_open_camera_failure_raises`가 느리면 1회 재실행해 수 초 이내인지 확인)

- [ ] **Step 5: Commit** — `git commit -m "feat: 웹캠 녹화 모듈(카운트다운 fps 측정, 임시 파일 녹화, 얼굴 통계) 추가"`

---

### Task 4: Streamlit 앱 — 수집 화면과 데모 자리

**Files:**
- Create: `app/main.py`, `app/views/collect.py`, `app/views/demo.py`
- Modify: `requirements.txt` (변경 없음 확인 — streamlit·pyyaml 이미 있음)
- Test: `tests/test_app_smoke.py`

**Interfaces:**
- Consumes: Task 1~3 전부, `facecheck.face.FaceDetector`, `FaceBox`
- Produces: `streamlit run app/main.py`

- [ ] **Step 1: 실패하는 스모크 테스트 작성**

```python
from streamlit.testing.v1 import AppTest

def test_collect_page_renders(tmp_path, monkeypatch):
    monkeypatch.setenv("FACECHECK_DATA_DIR", str(tmp_path))
    at = AppTest.from_file("app/views/collect.py", default_timeout=30).run()
    assert not at.exception
    assert at.text_input(key="person_id").value == "a01"   # 빈 데이터 → 기본 코드 a의 첫 ID

def test_demo_page_renders():
    at = AppTest.from_file("app/views/demo.py").run()
    assert not at.exception
```

- [ ] **Step 2: 실패 확인** — `.venv/Scripts/python -m pip install -q streamlit` 후 `pytest tests/test_app_smoke.py -q` → 파일 없음으로 FAIL

- [ ] **Step 3: `app/main.py`** — `sys.path`에 `src` 추가, `st.set_page_config(page_title="FaceCheck", layout="wide")`, `st.navigation([st.Page("views/collect.py", title="데이터 수집", icon="📹"), st.Page("views/demo.py", title="데모 (준비 중)", icon="🔍")]).run()`

- [ ] **Step 4: `app/views/demo.py`** — 제목과 "모델 준비 후 영상 업로드·실시간 웹캠 판정이 추가됩니다" 안내만. 단독 실행 대비 `sys.path` 처리 포함.

- [ ] **Step 5: `app/views/collect.py`** — 설계 문서 "화면" 그대로 세 구역:
  1. **사이드바 촬영자 설정**: 코드·카메라 이름·카메라 번호 입력 → [저장] 시 `validate_code`/`validate_slug` 통과하면 `save_settings`, 실패하면 `st.error`.
  2. **세션 시작** (`st.session_state["session"]`이 없을 때): `text_input(key="person_id")` 기본 `next_person_id`, 장소 `selectbox`(기존 파일명에서 모은 장소 + "새로 입력") / 새 장소 `text_input`, 조명 `selectbox(LIGHTS)`, 동의 `checkbox` → [세션 시작]은 동의 체크 시에만 활성, 시작 시 `update_meta` 호출 후 session_state에 `{person_id, place, light}` 저장. 세션 중에는 상단에 "인물 · 장소 · 조명" 고정 표시와 [세션 끝내기].
  3. **촬영 목록**: `load_checklist` 항목마다 한 줄 — 상태(✅/☐), 이름, 초, 안내 문구, 테스트용·선택 표시, 버튼([녹화 시작] 또는 완료 시 [다시 찍기] → 확인 체크 후 녹화). 선택 항목은 "선택 항목 보기" 토글이 켜졌을 때만 표시.
  - **녹화 흐름** (버튼 클릭 시): `open_camera` (`CameraError` → `st.error` 후 중단) → `run_countdown(3초)`로 미리보기에 남은 초 표시·fps 측정 → `record_clip`; `on_frame`은 **3프레임마다** `FaceDetector().detect` → 박스 그리기(`cv2.rectangle`, 얼굴 1개 초록·그 외 빨강) → `FaceStats.add` → `st.empty().image(frame, channels="BGR")`와 상태 문구(✅ 얼굴 1개 / ⚠ 얼굴 없음 / ⚠ 얼굴 2개 이상, 든 사람 얼굴이 보이는지 확인). 끝나면 `source.release()`, 결과 "길이 X초 · 얼굴 1개인 프레임 Y%" 표시, `needs_retake`면 `st.warning("다시 찍기를 권장합니다")`, `st.rerun()` 없이 다음 렌더에서 ✅ 갱신. `FaceDetector`는 `@st.cache_resource`로 한 번만 생성.
  4. **내보내기** (`st.expander`): `summarize_raw` → "인물 N명 · 영상 M개 · 약 K MB", [zip 만들기] → `export_zip(raw_dir(), REPO_ROOT/"exports", code, datetime.now())` → 경로 표시와 "Drive 비공개 폴더에 올리고 링크를 팀원에게 보내 주세요. 받는 쪽은 zip을 `data/` 폴더에 풀면 됩니다." `ValueError`는 `st.info`.

- [ ] **Step 6: 통과 확인** — `pytest -q` → 전부 PASS

- [ ] **Step 7: 실제 실행 확인** — `.venv/Scripts/python -m streamlit run app/main.py --server.headless true` 를 백그라운드로 띄워 `curl -s localhost:8501/_stcore/health` → `ok`. 웹캠 녹화는 사용자가 브라우저에서 한 세션(Real 1개 이상)을 찍어 확인 (자동 환경에는 웹캠 없음).

- [ ] **Step 8: Commit** — `git commit -m "feat: Streamlit 앱 뼈대와 웹 데이터 수집 화면 추가"`

---

### Task 5: 문서 갱신과 전처리 연결 확인

**Files:**
- Modify: `README.md` (설치 및 실행 → "데이터 수집 (웹)" 소절: `streamlit run app/main.py`, 촬영자 코드 규칙, 내보내기·받는 법)
- Modify: `data/README.md` (파일명 예시에 카메라 이름, `meta.json`, 인물 ID 규칙 `a01`/`b01`, 받는 쪽 zip 풀기)
- Test: 수동 E2E

**Interfaces:**
- Consumes: Task 1~4

- [ ] **Step 1: E2E 확인** — 테스트 데이터 폴더(`FACECHECK_DATA_DIR`=스크래치)에 Task 3의 가짜 카메라로 `record_clip` 을 써서 `a01/real_lab_fluor_dk.mp4`(얼굴 사진 영상)를 만들고 `export_zip` → 다른 폴더의 `data/`에 풀기 → `python scripts/extract_faces.py --raw <풀린 raw> --out <crops>` 가 영상 1개를 처리하고 `index.csv`에 `person_id=a01, extra=dk`가 찍히는지 확인
- [ ] **Step 2: 문서 수정** — 위 Files 내용
- [ ] **Step 3: 전체 테스트** — `pytest -q` → 전부 PASS
- [ ] **Step 4: Commit** — `git commit -m "docs: 웹 데이터 수집 사용법과 데이터 전달 방법 문서화"`
