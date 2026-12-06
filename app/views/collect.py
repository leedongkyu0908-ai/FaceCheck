"""📹 데이터 수집 화면 (DESIGN.md 5장: 카드 하나에 한 가지 일).

흐름: (처음 한 번 촬영자 선택: 이동규 a / 정민수 b) → 안내 + 세션 시작(인물 ID 자동·동의) → 촬영 목록
     → 촬영 목록을 순서대로 녹화 → 카드 아래 '진행자용: 내보내기'
녹화 중에는 3프레임마다 얼굴을 검출해 박스와 경고를 보여 준다.
"""

import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

# 단독 실행(테스트)에서도 facecheck 패키지와 app/ui.py를 찾도록 경로 추가
_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_APP.parent / "src"))
sys.path.insert(0, str(_APP))

from facecheck.collect import (  # noqa: E402
    CLOSE_FACE_RATIO,
    COLLECTORS,
    MAX_PERSON,
    CollectorSettings,
    checklist_status,
    choose_collector,
    existing_person_ids,
    is_close_face,
    load_collector,
    export_zip,
    load_checklist,
    next_person_id,
    next_session,
    raw_dir,
    settings_path,
    summarize_raw,
    update_meta,
    validate_person_id,
    video_filename,
)
from facecheck.face import REPO_ROOT, FaceDetector  # noqa: E402
from facecheck.recorder import (  # noqa: E402
    CameraError,
    FaceStats,
    RecordError,
    open_camera,
    record_clip,
    run_countdown,
)
from ui import render_updated_at  # noqa: E402

CHECKLIST_PATH = REPO_ROOT / "app" / "collect_config.yaml"
EXPORT_DIR = REPO_ROOT / "exports"
COUNTDOWN_SEC = 3
DETECT_EVERY = 3  # 녹화 중 몇 프레임마다 얼굴 검출·미리보기를 갱신할지
KIND_LABELS = {
    "real": "Real · 진짜 얼굴", "phone": "폰 화면", "print": "컬러 인쇄 사진", "replay": "폰 영상 재생",
}
MODE_FULL, MODE_TOPUP = "전체 촬영", "가까이 진짜만 추가"  # 보강 모드: 이슈 #20


@st.cache_resource
def get_detector() -> FaceDetector:
    """YuNet 검출기는 한 번만 만든다 (첫 녹화 때 모델 자동 다운로드)."""
    return FaceDetector()


def total_minutes(items) -> int:
    """촬영 목록 전체 소요 시간(분): 녹화 + 카운트다운 + 준비 시간 항목당 20초."""
    sec = sum(it.seconds + COUNTDOWN_SEC + 20 for it in items if not it.optional)
    return math.ceil(sec / 60)


# ====================== 세션 시작 (안내 + 폼) ======================
def intro_and_form(s: CollectorSettings) -> None:
    st.caption("데이터 수집")
    mode = st.radio("수집 모드", [MODE_FULL, MODE_TOPUP], key="mode", horizontal=True,
                    help="가까이 진짜만 추가: 이미 찍은 사람의 '아주 가까이 찍은 진짜' 영상만 새 세션으로 보강합니다")
    if mode == MODE_TOPUP:
        topup_form(s)
    else:
        full_form(s)


def topup_form(s: CollectorSettings) -> None:
    """보강 촬영: 기존 인물을 골라 가까이 찍은 진짜만 새 세션으로 추가 (이슈 #20)."""
    items = load_checklist(CHECKLIST_PATH, section="topup")
    st.markdown(f"### 이미 찍은 사람의 '아주 가까이 찍은 진짜' 영상만 추가합니다. 한 사람에 {total_minutes(items)}분쯤 걸립니다.")
    st.markdown(
        "- 위조(폰·인쇄)는 카메라에 가까이 대야 인식돼서 얼굴이 크게 찍혔는데, 진짜는 가까이 찍은 영상이 거의 없습니다. "
        "그래서 모델이 '얼굴이 크면 가짜'로 배웠습니다. **진짜를 가까이 찍어 이 차이를 없앱니다.**\n"
        f"- 녹화 중 미리보기에 얼굴 크기가 보입니다. **{CLOSE_FACE_RATIO:.0%}~30%**면 딱 좋습니다 "
        "(위조를 찍을 때와 비슷한 거리, 더 붙으면 얼굴이 인식되지 않습니다).\n"
        "- 처음 찍었을 때와 비슷한 장소·조명에서 찍어 주세요 (새 장소에서만 찍으면 배경을 외워버립니다).\n"
        "- 데모 리허설용으로 남겨 둔 사람(학습에 넣지 않을 사람)은 찍지 마세요."
    )
    people = existing_person_ids(raw_dir(), s.code)
    c1, _ = st.columns([1, 2])
    if people:
        pid = c1.selectbox("인물 ID (이미 찍은 사람)", people, key="topup_person",
                           help="같은 사람끼리 합쳐진 ID(예: 다른 날 찍은 같은 사람)는 처음 ID를 골라 주세요")
    else:
        pid = None
        st.info("이 노트북에서 찍은 사람이 없습니다. 먼저 '전체 촬영'으로 찍어 주세요.")
    consent = st.checkbox("촬영 대상자에게 **촬영 동의**를 받았습니다 (수업 프로젝트 학습·평가·발표 용도)", key="consent")
    if st.button("수집 시작", key="start_session", type="primary", disabled=not consent or not pid):
        session = next_session(raw_dir(), pid)
        update_meta(raw_dir(), pid, s, session, True, datetime.now())
        st.session_state["session"] = {"person_id": pid, "session": session, "mode": "topup"}
        st.rerun()


def full_form(s: CollectorSettings) -> None:
    """전체 촬영: 새 사람(또는 같은 사람 새 세션)의 촬영 목록 전체."""
    raw = raw_dir()
    items = load_checklist(CHECKLIST_PATH)
    st.markdown(f"### 얼굴 위조 탐지 모델을 학습시키기 위한 영상을 모읍니다. 한 사람에 {total_minutes(items)}분쯤 걸립니다.")
    st.markdown(
        "- 한 자리에서 촬영 목록을 위에서부터 이어서 찍습니다. 항목마다 **녹화 시작**을 누르면 3초 뒤 기록합니다.\n"
        "- **한 사람은 한 노트북에서만** 찍어 주세요. 다시 찍을 때도 같은 노트북에서 그 사람의 ID로 시작하면 세션이 s2로 늘어납니다 "
        "(두 노트북에서 찍으면 같은 사람이 a3, b2처럼 다른 ID가 되어 학습·테스트에 섞입니다).\n"
        "- 사람마다 장소와 조명(형광등·어두운 곳)을 바꿔 가며 찍어 주세요. 밝기는 자동으로 기록됩니다.\n"
        "- Real은 정면 → 좌우 → **얼굴이 화면을 꽉 채울 만큼 아주 가까이**(절반 이상) → 보통 거리 순으로 천천히 움직여 주세요. "
        "위조는 가까이 대야 인식되므로 진짜도 가까이 찍어야 모델이 얼굴 크기로 판단하지 않습니다.\n"
        "- 위조용 얼굴 사진은 그 자리에서 폰으로 찍어 띄웁니다.\n"
        "- 잘못 찍은 항목은 목록에서 다시 찍을 수 있습니다.\n"
        "- 영상은 이 노트북의 `data/` 폴더에만 저장됩니다. 실명은 저장하지 않습니다."
    )
    try:
        default_pid = next_person_id(raw, s.code)
        full = False
    except ValueError as e:  # a1~a100을 모두 씀
        st.error(f"{e}. 새 사람을 더 찍으려면 팀원과 번호 범위를 다시 정해 주세요.")
        default_pid, full = "", True
    c1, _ = st.columns([1, 2])
    pid = c1.text_input(f"인물 ID ({s.code}1 ~ {s.code}{MAX_PERSON})", value=default_pid, key="person_id",
                        help="자동으로 다음 번호가 들어갑니다. 같은 사람을 한 번 더 찍을 때만 그 사람의 ID로 바꾸세요 "
                             "(세션 번호가 s2, s3로 자동 증가)")
    consent = st.checkbox("촬영 대상자에게 **촬영 동의**를 받았습니다 (수업 프로젝트 학습·평가·발표 용도)", key="consent")

    if st.button("수집 시작", key="start_session", type="primary", disabled=not consent or full):
        try:
            pid = validate_person_id(pid)
            if pid[0] != s.code:
                raise ValueError(f"인물 ID는 이 노트북의 촬영자 코드 '{s.code}'로 시작해야 합니다 "
                                 f"(다른 노트북과 ID가 겹치지 않도록): '{pid}'")
        except ValueError as e:
            st.error(str(e))
            return
        session = next_session(raw, pid)
        update_meta(raw, pid, s, session, True, datetime.now())
        st.session_state["session"] = {"person_id": pid, "session": session}
        st.rerun()


def end_session() -> None:
    """세션 종료: 다음 사람을 위해 입력값을 비운다."""
    for k in ["session", "person_id", "consent", "last_result", "current_kind"]:
        st.session_state.pop(k, None)


# ====================== 녹화 ======================
def draw_faces(frame, faces):
    """얼굴 박스 그리기: 1개면 초록, 아니면 빨강."""
    color = (72, 161, 36) if len(faces) == 1 else (40, 30, 218)  # BGR: Carbon green / red
    out = frame.copy()
    for f in faces:
        cv2.rectangle(out, (int(f.x), int(f.y)), (int(f.x + f.w), int(f.y + f.h)), color, 3)
    return out


def face_message(n: int) -> str:
    if n == 1:
        return "얼굴 1개"
    if n == 0:
        return "⚠️ 얼굴이 보이지 않습니다 — 화면 가운데로"
    return "⚠️ 얼굴이 2개 이상 — 든 사람 얼굴이 화면에 보이지 않게"


def record_item(item, s: CollectorSettings, sess: dict, preview, status) -> None:
    """항목 하나 녹화: 검출기 준비 → 카메라 열기 → 카운트다운(fps 측정) → 녹화 → 결과 저장."""
    dest = raw_dir() / sess["person_id"] / video_filename(item.kind, sess["session"], s.code)
    # 검출기를 카메라보다 먼저 준비한다 (첫 실행 때 모델 다운로드가 실패해도 카메라를 잡지 않게)
    try:
        det = get_detector()
    except Exception as e:
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. 첫 녹화 때 인터넷 연결이 필요합니다. ({e})")
        return
    stats = FaceStats()
    topup = sess.get("mode") == "topup"
    close: list[bool] = []  # 보강 모드: 얼굴이 잡힌 프레임마다 충분히 가까웠는지
    try:
        src = open_camera(s.camera_index, s.width, s.height)
    except CameraError as e:
        st.error(str(e))
        return

    def on_countdown(frame, remain):
        preview.image(frame, channels="BGR", use_container_width=True)
        status.info(f"{math.ceil(remain)}초 후 녹화 시작 — {KIND_LABELS.get(item.kind, item.kind)}  \n"
                    "녹화 중 다른 버튼을 누르면 녹화가 취소됩니다.")

    def on_frame(frame, i):
        if i % DETECT_EVERY:
            return
        faces = det.detect(frame)
        stats.add(len(faces))
        preview.image(draw_faces(frame, faces), channels="BGR", use_container_width=True)
        msg = f"● 녹화 중 {i / fps:.0f} / {item.seconds}초 · {face_message(len(faces))}"
        if topup and len(faces) == 1:
            ok = is_close_face(faces[0].w, frame.shape[1])
            close.append(ok)
            pct = faces[0].w / frame.shape[1]
            msg += f" · 얼굴 크기 {pct:.0%} " + ("✓ 충분히 가까움" if ok else f"→ 더 가까이 ({CLOSE_FACE_RATIO:.0%} 이상)")
        status.error(msg)

    try:
        fps = run_countdown(src, COUNTDOWN_SEC, on_countdown)
        r = record_clip(src, dest, item.seconds, fps, on_frame)
    except RecordError as e:
        st.error(str(e))
        return
    finally:
        src.release()
    st.session_state["last_result"] = {
        "kind": item.kind, "seconds": r.seconds, "ratio": stats.single_ratio, "retake": stats.needs_retake,
        "close": (sum(close) / len(close) if close else 0.0) if topup else None,
    }
    st.session_state.pop("current_kind", None)  # 다음 미완료 항목으로 자동 이동
    st.rerun()


def show_last_result() -> None:
    r = st.session_state.get("last_result")
    if not r:
        return
    msg = (f"{KIND_LABELS.get(r['kind'], r['kind'])}: 길이 {r['seconds']:.1f}초 · "
           f"얼굴 1개인 프레임 {r['ratio'] * 100:.0f}%")
    if r.get("close") is not None:
        msg += f" · 충분히 가까운 프레임 {r['close'] * 100:.0f}%"
    if r["retake"]:
        st.warning(msg + " → **다시 찍기를 권장합니다** (얼굴이 안 보이거나 여러 개인 구간이 많음)")
    elif r.get("close") is not None and r["close"] < 0.5:
        st.warning(msg + f" → **더 가까이 다시 찍어 주세요** (얼굴 크기 {CLOSE_FACE_RATIO:.0%} 이상인 구간이 절반은 넘어야 함)")
    else:
        st.success(msg)


# ====================== 촬영 화면: 목록 / 미리보기 / 다음 촬영 ======================
def item_note(it) -> str:
    """오른쪽 참고 상자 문구."""
    lines = [f"{it.seconds}초 동안 녹화합니다. 버튼을 누르면 3초 카운트다운 뒤 시작합니다."]
    if it.kind != "real":
        lines.append("위조물을 든 사람의 얼굴이 화면에 나오지 않게 해 주세요.")
    return "  \n".join(lines)


def checklist_view(s: CollectorSettings) -> None:
    sess = st.session_state["session"]
    show_optional = st.session_state.get("show_optional", False)
    section = "topup" if sess.get("mode") == "topup" else "items"
    items = [i for i in load_checklist(CHECKLIST_PATH, section) if show_optional or not i.optional]
    done = checklist_status(raw_dir(), sess["person_id"], items, sess["session"], s.code)
    # 현재 항목: 고른 항목이 없으면 아직 안 찍은 첫 항목 (다 찍었으면 첫 항목)
    if st.session_state.get("current_kind") not in done:
        st.session_state["current_kind"] = next((i.kind for i in items if not done[i.kind]), items[0].kind)
    cur = next(i for i in items if i.kind == st.session_state["current_kind"])

    left, mid, right = st.columns([1.1, 2, 1.3], gap="large")

    # ---- 왼쪽: 항목 목록 (누르면 선택) ----
    with left:
        st.caption(f"데이터 수집 · 인물 {sess['person_id']}")
        st.caption(f"세션 {sess['session']}" + (" · 가까이 진짜 보강" if section == "topup" else ""))
        for it in items:
            name = KIND_LABELS.get(it.kind, it.kind)
            if it.kind == cur.kind:
                label = f"**▶ {name}**"
            else:
                label = f"{'✓' if done[it.kind] else '·'} {name}"
            if st.button(label, key=f"pick_{it.kind}", type="tertiary"):
                st.session_state["current_kind"] = it.kind
                st.rerun()
        n_done = sum(done.values())
        st.progress(n_done / len(items), text=f"{n_done} / {len(items)} 완료")
        st.toggle("선택 항목 보기", key="show_optional")
        if st.button("세션 끝내기", key="end_session"):
            end_session()
            st.rerun()

    # ---- 가운데: 미리보기 ----
    with mid:
        preview = st.empty()
        status = st.empty()
        preview.html('<div class="fc-preview-empty">녹화를 시작하면 여기에 웹캠 화면이 나옵니다</div>')
        show_last_result()

    # ---- 오른쪽: 다음 촬영 ----
    with right:
        st.caption("다시 찍기" if done[cur.kind] else "다음 촬영")
        st.markdown(f"## {KIND_LABELS.get(cur.kind, cur.kind)}")
        st.markdown(cur.guide)
        with st.container(border=True, key="note"):
            st.markdown(item_note(cur))
        if done[cur.kind]:
            clicked = st.button("다시 찍기 (덮어쓰기)", key="record", use_container_width=True)
        else:
            clicked = st.button("녹화 시작", key="record", type="primary", use_container_width=True)
        if clicked:
            record_item(cur, s, sess, preview, status)


# ====================== 진행자용: 내보내기 ======================
def export_view(s: CollectorSettings) -> None:
    with st.expander("진행자용: 내보내기 (팀원에게 보내기)"):
        summ = summarize_raw(raw_dir())
        st.markdown(f"인물 **{summ.n_people}명** · 영상 **{summ.n_videos}개** · 약 **{summ.size_bytes / 1e6:.0f} MB**")
        if st.button("zip 만들기", key="export"):
            try:
                path = export_zip(raw_dir(), EXPORT_DIR, s.code, datetime.now())
            except ValueError as e:
                st.info(str(e))
            else:
                st.success(f"만들었습니다: `{path}`")
                st.markdown("**Google Drive 비공개 폴더**에 올리고 링크를 팀원에게 보내 주세요 (메일 첨부는 용량 초과).  \n"
                            "받는 쪽은 zip을 저장소의 `data/` 폴더에 풀면 `data/raw/<인물ID>/`로 들어갑니다.")


# ====================== 화면 ======================
def choose_collector_view() -> None:
    """처음 실행한 노트북: 촬영자를 한 번 고른다 (인물 ID 앞글자가 됨)."""
    st.caption("처음 설정")
    st.markdown("### 이 노트북으로 촬영하는 사람을 골라 주세요.")
    st.markdown("두 노트북의 인물 ID가 겹치지 않도록 앞글자를 나눕니다. 한 번 고르면 다시 묻지 않습니다.")
    cols = st.columns(len(COLLECTORS))
    for col, (code, name) in zip(cols, COLLECTORS.items()):
        if col.button(f"{name} — {code}1 ~ {code}{MAX_PERSON}", key=f"choose_{code}",
                      type="primary", use_container_width=True):
            choose_collector(settings_path(), code)
            st.session_state.pop("person_id", None)
            st.rerun()
    st.caption("잘못 골랐다면 data/collector.yaml 파일을 지우고 앱을 다시 여세요.")


settings = load_collector(settings_path())  # 아직 고르지 않았으면 None
if settings is None:
    with st.container(border=True, key="card"):
        choose_collector_view()
    st.stop()
with st.container(border=True, key="card"):
    if "session" in st.session_state:
        checklist_view(settings)
    else:
        intro_and_form(settings)
    st.divider()
    export_view(settings)
render_updated_at()
