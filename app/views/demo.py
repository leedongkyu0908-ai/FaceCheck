"""데모 페이지: 실시간 웹캠 / 영상 업로드로 Real·Spoof를 판정한다.

- 모델: models/demo_mobilenet_v3.pt (scripts/train_final.py 출력). 환경변수 FACECHECK_DEMO_MODEL로 바꿀 수 있다.
- 입력 처리는 학습과 같다 (facecheck.infer: YuNet → 크롭 → JPEG 95 → 정규화).
- 판정: 실시간은 최근 10프레임 평균, 영상은 샘플 프레임 전체 평균. 점수 ≥ 기준점이면 SPOOF.
- 판단 근거: Grad-CAM 히트맵 (facecheck.gradcam). 빨간 곳일수록 판정에 크게 작용한 부분.
- 영상·프레임은 저장하지 않는다 (업로드 영상은 임시 파일로 분석 후 바로 삭제).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from facecheck.collect import CollectorSettings, load_collector, settings_path
from facecheck.face import REPO_ROOT, FaceDetector
from facecheck.gradcam import overlay
from facecheck.infer import (TOO_CLOSE_RATIO, ScoreSmoother, analyze_video, face_too_close, load_demo_model,
                             prepare_crop, verdict)
from facecheck.recorder import CameraError, open_camera
from ui import bar_html

SMOOTH_N = 10  # 실시간 판정에 쓰는 최근 프레임 수
CAM_EVERY = 3  # 실시간 Grad-CAM은 3프레임마다 (역전파가 추론보다 느려서)
CAM_HELP = "빨간 곳일수록 판정에 크게 작용한 부분입니다. 테두리·배경이 아니라 얼굴 안쪽이 빨가면 얼굴 질감을 보고 판정한 것입니다."
VERDICT_TEXT = {"real": "REAL · 통과", "spoof": "SPOOF · 차단"}
TOO_CLOSE_MSG = "얼굴이 너무 가깝습니다. 조금 떨어져 주세요 (가까우면 SPOOF로 치우칠 수 있음)"
BOX_BGR = {"real": (72, 161, 36), "spoof": (40, 30, 218)}  # Carbon success / error


def model_path() -> Path:
    return Path(os.environ.get("FACECHECK_DEMO_MODEL", REPO_ROOT / "models" / "demo_mobilenet_v3.pt"))


@st.cache_resource
def get_detector() -> FaceDetector:
    """YuNet 검출기는 한 번만 만든다."""
    return FaceDetector()


@st.cache_resource(max_entries=1)
def get_model(path: str, mtime: float):
    """데모 모델은 한 번만 읽는다 (파일이 바뀌면 mtime이 달라져 다시 읽음)."""
    return load_demo_model(Path(path))


def render_score(slot, p: float | None, threshold: float, note: str, warn: str | None = None) -> None:
    """판정 글자 + 가로 막대 + 점수 숫자 (+ 거리 안내)."""
    with slot.container():
        if p is None:
            st.markdown('<p class="fc-verdict fc-verdict--none">얼굴을 찾는 중</p>', unsafe_allow_html=True)
            st.caption("얼굴이 화면 가운데에 오도록 해 주세요.")
            return
        kind = verdict(p, threshold)
        st.markdown(f'<p class="fc-verdict fc-verdict--{kind}">{VERDICT_TEXT[kind]}</p>', unsafe_allow_html=True)
        st.markdown(bar_html(p, threshold), unsafe_allow_html=True)
        st.caption(f"spoof 점수 {p:.3f} · 기준점 {threshold:.3f} · {note}")
        if warn:
            st.warning(warn)


def run_webcam(model, settings: CollectorSettings, frame_slot, score_slot, cam_slot=None) -> None:
    """웹캠을 읽어 프레임마다 판정한다. 토글을 끄면 Streamlit이 다시 실행되며 루프가 끝나고 카메라를 놓는다.

    cam_slot이 있으면 CAM_EVERY 프레임마다 얼굴 크롭 위에 Grad-CAM 히트맵을 그린다.
    """
    try:
        det = get_detector()
    except Exception as e:
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. 처음 한 번은 인터넷 연결이 필요합니다. ({e})")
        return
    try:
        src = open_camera(settings.camera_index, settings.width, settings.height)
    except CameraError as e:
        st.error(str(e))
        return
    smoother = ScoreSmoother(SMOOTH_N)
    n_frame = 0
    try:
        while True:
            n_frame += 1
            ok, frame = src.read()
            if not ok or frame is None:
                st.error("카메라에서 화면을 읽지 못했습니다. 다른 앱(줌·팀즈 등)이 카메라를 쓰고 있는지 확인해 주세요.")
                return
            faces = det.detect(frame)
            if faces:
                crop = prepare_crop(frame, faces[0], model.crop_scale)
                p_now = float(model.score([crop])[0])
                p = smoother.add(p_now)
                if cam_slot is not None and n_frame % CAM_EVERY == 0:
                    cam_slot.image(overlay(crop, model.explain(crop, p)), width=240,
                                   caption=f"판단 근거 (Grad-CAM) · {VERDICT_TEXT[verdict(p, model.threshold)]} 쪽")
                f = faces[0]
                cv2.rectangle(frame, (int(f.x), int(f.y)), (int(f.x + f.w), int(f.y + f.h)),
                              BOX_BGR[verdict(p, model.threshold)], 3)
                close = face_too_close(f, frame.shape[1])  # 가까우면 SPOOF로 치우침 (이슈 #20)
                render_score(score_slot, p, model.threshold, f"최근 {len(smoother.buf)}프레임 평균",
                             TOO_CLOSE_MSG if close else None)
            else:
                p = smoother.miss()  # 한두 프레임 놓친 건 평균 유지, 오래 놓치면 초기화
                render_score(score_slot, p, model.threshold, f"최근 {len(smoother.buf)}프레임 평균")
            frame_slot.image(frame, channels="BGR", width="stretch")
            time.sleep(0.01)  # 화면 갱신이 밀리지 않게 잠깐 양보
    finally:
        src.release()


def webcam_tab(model):
    """웹캠 탭 화면을 그리고, 켜져 있으면 루프에 쓸 (frame_slot, score_slot)을 돌려준다.

    루프는 스크립트 맨 끝에서 돌린다 (탭 안에서 돌리면 아래 '영상 업로드' 탭이 그려지지 않는다).
    """
    left, right = st.columns([3, 2], gap="large")
    with right:
        on = st.toggle("웹캠 켜기", key="webcam_on")
        score_slot = st.empty()
        st.caption(f"최근 {SMOOTH_N}프레임 평균으로 판정합니다. 얼굴 하나만 화면에 나오게 해 주세요.")
        cam_on = st.toggle("판단 근거(Grad-CAM) 보기", key="cam_on", help=CAM_HELP)
        cam_slot = st.empty() if cam_on else None
    with left:
        frame_slot = st.empty()
        if not on:
            frame_slot.markdown('<div class="fc-preview-empty">웹캠 켜기를 누르면 판정을 시작합니다</div>',
                                unsafe_allow_html=True)
    return (frame_slot, score_slot, cam_slot) if on else None


def _analyze_upload(up, det, model, crops: dict) -> pd.DataFrame | None:
    """업로드 영상을 임시 파일로 분석하고 바로 지운다 (영상은 남기지 않는다). crops에 얼굴 크롭을 모은다."""
    fd, tmp = tempfile.mkstemp(suffix=Path(up.name).suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(up.getbuffer())
        with st.spinner("분석 중…"):
            return analyze_video(Path(tmp), det, model, crops=crops)
    except ValueError as e:
        st.error(str(e))
        return None
    finally:
        try:
            Path(tmp).unlink(missing_ok=True)
        except OSError:
            st.warning(f"임시 영상 파일을 지우지 못했습니다. 직접 지워 주세요: {tmp}")


def upload_tab(model) -> None:
    up = st.file_uploader("영상 파일 (mp4 · mov · avi · webm)", type=["mp4", "mov", "avi", "webm"], key="upload")
    if up is None:
        st.caption("즉석에서 찍은 영상을 올리면 초당 2.5장씩 얼굴을 잘라 판정합니다. 영상은 저장하지 않습니다.")
        return
    try:
        det = get_detector()
    except Exception as e:
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. ({e})")
        return
    # 같은 파일이면 다시 분석하지 않는다 (다른 위젯을 눌러 다시 실행될 때마다 수 초씩 걸리지 않게)
    key = (up.file_id, model.threshold)
    if st.session_state.get("upload_key") != key:
        crops: dict = {}
        df = _analyze_upload(up, det, model, crops)
        if df is None:
            return
        st.session_state["upload_key"], st.session_state["upload_df"] = key, df
        st.session_state["upload_crops"] = crops  # 화면 표시용 (메모리에만, 파일로 남기지 않음)
    df = st.session_state["upload_df"]
    if df.empty:
        st.error("영상에서 프레임을 읽지 못했습니다. 파일이 손상됐거나 지원하지 않는 코덱일 수 있습니다.")
        return

    valid = df.dropna(subset=["p_spoof"])
    if valid.empty:
        st.warning(f"얼굴을 찾지 못했습니다 (프레임 {len(df)}장). 얼굴이 잘 보이는 영상인지 확인해 주세요.")
        return
    p = float(valid["p_spoof"].mean())
    left, right = st.columns([3, 2], gap="large")
    with right:
        render_score(st.empty(), p, model.threshold, f"얼굴이 잡힌 {len(valid)}/{len(df)}프레임 평균")
        n_close = int((valid["face_ratio"] > TOO_CLOSE_RATIO).sum())
        if n_close:
            st.warning(f"얼굴이 너무 가깝게 찍힌 프레임 {n_close}장 — 가까우면 SPOOF로 치우칠 수 있습니다")
        n_spoof = int((valid["p_spoof"] >= model.threshold).sum())
        st.caption(f"프레임별: SPOOF {n_spoof} · REAL {len(valid) - n_spoof}")
    with left:
        line = alt.Chart(valid).mark_line(point=True).encode(
            x=alt.X("time_sec:Q", title="시간 (초)"),
            y=alt.Y("p_spoof:Q", title="spoof 점수", scale=alt.Scale(domain=[0, 1])),
        )
        rule = alt.Chart(pd.DataFrame({"y": [model.threshold]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(line + rule, width="stretch")
        st.caption("점선 = 기준점. 점선보다 위면 SPOOF 쪽입니다.")
    cam_section(valid, st.session_state.get("upload_crops", {}), model)


def cam_section(valid: pd.DataFrame, crops: dict, model) -> None:
    """점수가 가장 높은·중간·가장 낮은 프레임의 Grad-CAM (판단 근거)."""
    if not crops:
        return
    order = valid.sort_values("p_spoof")
    picks = list(dict.fromkeys([order.index[-1], order.index[len(order) // 2], order.index[0]]))
    st.subheader("판단 근거 (Grad-CAM)")
    st.caption(CAM_HELP)
    for col, (label, i) in zip(st.columns(3), zip(["점수 가장 높음", "중간", "점수 가장 낮음"], picks)):
        if i not in crops:
            continue
        p = float(valid.loc[i, "p_spoof"])
        with col:
            st.image(overlay(crops[i], model.explain(crops[i], p)), width="stretch",
                     caption=f"{label} · {valid.loc[i, 'time_sec']:.1f}초 · 점수 {p:.3f} → "
                             f"{VERDICT_TEXT[verdict(p, model.threshold)]}")


st.title("데모")
path = model_path()
try:
    model = get_model(str(path), path.stat().st_mtime if path.exists() else 0.0)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
except Exception as e:  # 깨졌거나 형식이 다른 체크포인트
    st.error(f"데모 모델을 읽지 못했습니다: {path} ({e})  \nscripts/train_final.py 로 다시 학습해 주세요.")
    st.stop()

st.caption(f"모델 {path.name} · 기준점 {model.threshold:.3f} · 학습 인물 {len(model.people)}명 · 이 노트북에서만 실행")
tab_cam, tab_up = st.tabs(["실시간 웹캠", "영상 업로드"])
with tab_cam:
    cam_slots = webcam_tab(model)
with tab_up:
    upload_tab(model)
if cam_slots:  # 두 탭을 다 그린 뒤에 웹캠 루프 시작
    with tab_cam:
        run_webcam(model, load_collector(settings_path()) or CollectorSettings(), *cam_slots)
