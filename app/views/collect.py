"""📹 데이터 수집 화면.

흐름: 촬영자 설정(사이드바, 노트북마다 1번) → 세션 시작(인물·장소·조명·동의)
     → 촬영 목록을 순서대로 녹화 → 내보내기(zip)
녹화 중에는 3프레임마다 얼굴을 검출해 박스와 경고를 보여 준다.
"""

import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

# 단독 실행(테스트)에서도 facecheck 패키지를 찾도록 src/ 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from facecheck.collect import (  # noqa: E402
    LIGHTS,
    CollectorSettings,
    checklist_status,
    export_zip,
    known_places,
    load_checklist,
    load_settings,
    next_person_id,
    raw_dir,
    save_settings,
    settings_path,
    summarize_raw,
    update_meta,
    validate_code,
    validate_person_id,
    validate_slug,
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

CHECKLIST_PATH = REPO_ROOT / "app" / "collect_config.yaml"
EXPORT_DIR = REPO_ROOT / "exports"
COUNTDOWN_SEC = 3
DETECT_EVERY = 3  # 녹화 중 몇 프레임마다 얼굴 검출·미리보기를 갱신할지
NEW_PLACE = "(새로 입력)"
KIND_LABELS = {
    "real": "Real · 진짜 얼굴", "phone": "폰 화면", "monitor": "노트북·모니터 화면",
    "print": "컬러 인쇄 사진", "tablet": "태블릿 화면", "replay": "폰 영상 재생",
}
LIGHT_LABELS = {"fluor": "형광등 (fluor)", "natural": "자연광 (natural)", "dark": "어두움 (dark)"}


@st.cache_resource
def get_detector() -> FaceDetector:
    """YuNet 검출기는 한 번만 만든다 (첫 녹화 때 모델 자동 다운로드)."""
    return FaceDetector()


# ====================== 사이드바: 촬영자 설정 ======================
def settings_sidebar(locked: bool) -> CollectorSettings:
    s = load_settings(settings_path())
    with st.sidebar:
        st.header("촬영자 설정")
        if not settings_path().exists():
            st.warning("처음이면 촬영자 코드를 정해 주세요. **팀원과 겹치면 안 됩니다** (예: 동규 a, 민수 b).")
        with st.form("settings"):
            code = st.text_input("촬영자 코드 (영문 소문자 1글자)", s.code, key="set_code")
            cam = st.text_input("카메라 이름 (영문 소문자·숫자)", s.camera_name, key="set_cam",
                                help="파일명 끝에 붙습니다. 노트북 구분용 (예: dk, ms)")
            idx = st.number_input("카메라 번호", min_value=0, max_value=9, value=s.camera_index,
                                  key="set_idx", help="내장 웹캠은 보통 0")
            if st.form_submit_button("저장", disabled=locked, key="save_settings"):
                try:
                    s = CollectorSettings(code=validate_code(code), camera_name=validate_slug(cam),
                                          camera_index=int(idx), width=s.width, height=s.height)
                    save_settings(s, settings_path())
                    # 촬영자 코드가 바뀌면 인물 ID 기본값도 새 코드로 다시 계산되게 입력값을 비운다
                    st.session_state.pop("person_id", None)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        if locked:
            st.caption("세션 중에는 설정을 바꿀 수 없습니다.")
    return s


# ====================== 세션 시작 ======================
def session_form(s: CollectorSettings) -> None:
    raw = raw_dir()
    st.subheader("① 세션 시작")
    c1, c2, c3 = st.columns(3)
    with c1:
        pid = st.text_input("인물 ID", value=next_person_id(raw, s.code), key="person_id",
                            help="자동으로 다음 번호가 들어갑니다. 같은 사람을 다른 장소·조명에서 다시 찍을 때만 수정")
    with c2:
        places = known_places(raw)
        choice = st.selectbox("장소", places + [NEW_PLACE], key="place_choice")
        new_place = ""
        if choice == NEW_PLACE:
            new_place = st.text_input("새 장소 이름 (영문 소문자·숫자, 예: lab, home, cafe)", key="new_place")
    with c3:
        light = st.selectbox("조명", LIGHTS, format_func=LIGHT_LABELS.get, key="light")
    consent = st.checkbox("촬영 대상자에게 **촬영 동의**를 받았습니다 (수업 프로젝트 학습·평가·발표 용도)",
                          key="consent")
    st.caption("실명은 저장하지 않습니다. 인물 ID와 실명의 대응은 저장소 밖에서 따로 관리하세요.")
    if st.button("세션 시작", key="start_session", type="primary", disabled=not consent):
        try:
            pid = validate_person_id(pid)
            if pid[0] != s.code:
                raise ValueError(f"인물 ID는 이 노트북의 촬영자 코드 '{s.code}'로 시작해야 합니다 "
                                 f"(다른 노트북과 ID가 겹치지 않도록): '{pid}'")
            place = validate_slug(new_place if choice == NEW_PLACE else choice)
        except ValueError as e:
            st.error(str(e))
            return
        update_meta(raw, pid, s, place, light, True, datetime.now())
        st.session_state["session"] = {"person_id": pid, "place": place, "light": light}
        st.rerun()


def end_session() -> None:
    """세션 종료: 다음 사람을 위해 입력값을 비운다."""
    for k in ["session", "person_id", "consent", "last_result", "new_place"]:
        st.session_state.pop(k, None)


# ====================== 녹화 ======================
def draw_faces(frame, faces):
    """얼굴 박스 그리기: 1개면 초록, 아니면 빨강."""
    color = (0, 200, 0) if len(faces) == 1 else (0, 0, 255)
    out = frame.copy()
    for f in faces:
        cv2.rectangle(out, (int(f.x), int(f.y)), (int(f.x + f.w), int(f.y + f.h)), color, 3)
    return out


def face_message(n: int) -> str:
    if n == 1:
        return "✅ 얼굴 1개"
    if n == 0:
        return "⚠️ 얼굴이 보이지 않습니다 — 화면 가운데로"
    return "⚠️ 얼굴이 2개 이상 — 든 사람 얼굴이 화면에 보이지 않게"


def record_item(item, s: CollectorSettings, sess: dict, preview, status) -> None:
    """항목 하나 녹화: 카메라 열기 → 카운트다운(fps 측정) → 녹화 → 결과 저장."""
    dest = raw_dir() / sess["person_id"] / video_filename(item.kind, sess["place"], sess["light"], s.camera_name)
    # 검출기를 카메라보다 먼저 준비한다 (첫 실행 때 모델 다운로드가 실패해도 카메라를 잡지 않게)
    try:
        det = get_detector()
    except Exception as e:
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. 첫 녹화 때 인터넷 연결이 필요합니다. ({e})")
        return
    stats = FaceStats()
    try:
        src = open_camera(s.camera_index, s.width, s.height)
    except CameraError as e:
        st.error(str(e))
        return

    def on_countdown(frame, remain):
        preview.image(frame, channels="BGR", width=640)
        status.info(f"⏱️ {math.ceil(remain)}초 후 녹화 시작 — {KIND_LABELS.get(item.kind, item.kind)}  \n"
                    "녹화 중 다른 버튼을 누르면 녹화가 취소됩니다.")

    def on_frame(frame, i):
        if i % DETECT_EVERY:
            return
        faces = det.detect(frame)
        stats.add(len(faces))
        preview.image(draw_faces(frame, faces), channels="BGR", width=640)
        status.warning(f"🔴 녹화 중 {i / fps:.0f} / {item.seconds}초 · {face_message(len(faces))}")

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
    }
    st.rerun()


def show_last_result() -> None:
    r = st.session_state.get("last_result")
    if not r:
        return
    msg = (f"{KIND_LABELS.get(r['kind'], r['kind'])}: 길이 {r['seconds']:.1f}초 · "
           f"얼굴 1개인 프레임 {r['ratio'] * 100:.0f}%")
    if r["retake"]:
        st.warning(msg + " → **다시 찍기를 권장합니다** (얼굴이 안 보이거나 여러 개인 구간이 많음)")
    else:
        st.success(msg)


# ====================== 촬영 목록 ======================
def checklist_view(s: CollectorSettings) -> None:
    sess = st.session_state["session"]
    top1, top2 = st.columns([4, 1])
    top1.subheader(f"② 촬영 목록 — 인물 {sess['person_id']} · {sess['place']} · {LIGHT_LABELS[sess['light']]}")
    if top2.button("세션 끝내기", key="end_session"):
        end_session()
        st.rerun()

    show_optional = st.toggle("선택 항목 보기", key="show_optional")
    items = [i for i in load_checklist(CHECKLIST_PATH) if show_optional or not i.optional]
    done = checklist_status(raw_dir(), sess["person_id"], items, sess["place"], sess["light"], s.camera_name)
    st.progress(sum(done.values()) / len(items), text=f"{sum(done.values())} / {len(items)} 완료")
    show_last_result()

    left, right = st.columns([3, 2])
    with right:
        preview = st.empty()
        status = st.empty()
        preview.caption("녹화를 시작하면 여기에 웹캠 화면이 나옵니다.")
    with left:
        for it in items:
            c1, c2 = st.columns([4, 1])
            tags = (" · 🧪 테스트 전용" if it.test_only else "") + (" · 선택" if it.optional else "")
            c1.markdown(f"{'✅' if done[it.kind] else '⬜'} **{KIND_LABELS.get(it.kind, it.kind)}** "
                        f"{it.seconds}초{tags}  \n<small>{it.guide}</small>", unsafe_allow_html=True)
            if done[it.kind]:
                ok = c2.checkbox("덮어쓰기", key=f"ow_{it.kind}")
                clicked = c2.button("다시 찍기", key=f"rec_{it.kind}", disabled=not ok)
            else:
                clicked = c2.button("녹화 시작", key=f"rec_{it.kind}", type="primary")
            if clicked:
                record_item(it, s, sess, preview, status)


# ====================== 내보내기 ======================
def export_view(s: CollectorSettings) -> None:
    with st.expander("③ 내보내기 (팀원에게 보내기)"):
        summ = summarize_raw(raw_dir())
        st.write(f"인물 **{summ.n_people}명** · 영상 **{summ.n_videos}개** · 약 **{summ.size_bytes / 1e6:.0f} MB**")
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
st.title("📹 데이터 수집")
in_session = "session" in st.session_state
settings = settings_sidebar(locked=in_session)
if in_session:
    checklist_view(settings)
else:
    session_form(settings)
export_view(settings)
