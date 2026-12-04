"""🔍 데모 화면: 학습된 최종 모델로 Real(통과) / Spoof(차단)를 판정한다.

- 모델 목록은 experiments/*/weights/final.pt를 매번 다시 훑는다 → 새로 학습하면 새로고침만으로 반영.
- 영상 업로드: 초당 2.5장(전처리와 같음)을 뽑아 얼굴이 1개인 프레임의 평균 spoof 확률로 판정.
- 실시간 웹캠: 매 프레임 판정해 최근 몇 장의 평균으로 표시. 멈추면 그동안의 평균으로 최종 판정.
"""

import os
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import altair as alt
import cv2
import pandas as pd
import streamlit as st

# 단독 실행(테스트)에서도 facecheck 패키지와 app/ui.py를 찾도록 경로 추가
_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_APP.parent / "src"))
sys.path.insert(0, str(_APP))

from facecheck.collect import load_settings, settings_path  # noqa: E402
from facecheck.face import REPO_ROOT, FaceDetector  # noqa: E402
from facecheck.inference import (  # noqa: E402
    ModelEntry,
    SpoofClassifier,
    count_video_frames,
    find_models,
    predict_video,
    summarize,
)
from facecheck.recorder import CameraError, open_camera  # noqa: E402
from ui import render_updated_at  # noqa: E402

# 모델을 찾을 폴더 (테스트에서는 환경변수로 바꾼다)
EXPERIMENTS_DIR = Path(os.environ.get("FACECHECK_EXPERIMENTS_DIR", REPO_ROOT / "experiments"))
VIDEO_FPS = 2.5  # 영상에서 초당 몇 장 판정할지 (전처리 extract_faces 기본값과 같음)
LIVE_SMOOTH = 8  # 실시간 표시: 최근 몇 장의 평균으로 보여 줄지 (한 장씩은 깜빡임)
LIVE_MAX_SEC = 300  # 실시간 판정 최대 시간 (켜 둔 채 잊어도 카메라를 놓도록)
THUMBS = 6  # 영상 결과에 보여 줄 얼굴 크롭 수
REAL_BGR, SPOOF_BGR = (72, 161, 36), (40, 30, 218)  # Carbon green / red (BGR)


@st.cache_resource
def get_detector() -> FaceDetector:
    """YuNet 검출기는 한 번만 만든다."""
    return FaceDetector()


@st.cache_resource(max_entries=3)
def get_classifier(exp_dir: str, weights: str, mtime: float) -> SpoofClassifier:
    """모델은 (경로, 수정 시각)마다 한 번만 불러온다. 같은 이름으로 다시 학습해도 mtime이 바뀌어 새로 읽는다."""
    return SpoofClassifier(Path(exp_dir), Path(weights))


def verdict_text(is_spoof: bool) -> str:
    return "Spoof · 차단" if is_spoof else "Real · 통과"


def show_verdict(v, threshold: float, where=st) -> None:
    """최종 판정 상자 (상태색 + 문구, 색만으로 전달하지 않음)."""
    if v.is_spoof is None:
        where.warning("판정할 수 있는 프레임이 없습니다. 얼굴이 하나만 잘 보이게 다시 찍어 주세요.")
        return
    msg = (f"### {verdict_text(v.is_spoof)}\n"
           f"평균 spoof 확률 **{v.p_mean:.2f}** (기준 {threshold:.2f}) · "
           f"판정 프레임 {v.n_used} / {v.n_total}장 · 프레임 단위 spoof 비율 {v.spoof_ratio * 100:.0f}%")
    (where.error if v.is_spoof else where.success)(msg, icon="⛔" if v.is_spoof else "✅")


# ====================== 모델 선택 ======================
def model_picker() -> tuple[ModelEntry | None, float]:
    """모델 선택 + 진행자용 설정(판정 기준). (선택한 모델, 기준값)."""
    show_folds = st.session_state.get("show_folds", False)
    models = find_models(EXPERIMENTS_DIR, include_folds=show_folds)
    if not models:
        st.warning("학습된 최종 모델이 없습니다. 먼저 아래 명령으로 모든 인물로 학습해 주세요.")
        st.code("python scripts/train.py --config experiments/configs/mobilenet_v3.yaml --final", language="bash")
        st.caption("끝나면 이 페이지를 새로고침하면 목록에 나타납니다.")
        return None, 0.5
    labels = {m.label: m for m in models}
    c1, c2 = st.columns([3, 1])
    name = c1.selectbox("모델", list(labels), key="model",
                        help="experiments/ 안의 학습 결과입니다. 새로 학습하면 새로고침만 하면 맨 위에 나타납니다.")
    c2.button("목록 새로고침", key="refresh_models", use_container_width=True)
    entry = labels[name]
    info = entry.info()
    cfg_line = f"학습 {entry.trained_at}"
    if info:
        cfg_line += (f" · 인물 {len(info['people'])}명 · 프레임 {info['n_train']:,}장 · best epoch {info['best_epoch']}")
    if not entry.is_final:
        cfg_line += " · ⚠️ LOPO fold 모델 (한 사람을 빼고 학습한 것)"
    st.caption(cfg_line)

    with st.expander("진행자용 설정"):
        threshold = st.slider("판정 기준 (spoof 확률이 이 값 이상이면 차단)", 0.05, 0.95, 0.5, 0.05, key="threshold")
        st.checkbox("LOPO fold 모델도 목록에 보이기", key="show_folds")
        st.caption("기준을 바꾸면 Real을 막는 비율(BPCER)과 위조를 통과시키는 비율(APCER)이 서로 반대로 움직입니다.")
    return entry, threshold


# ====================== 영상 업로드 ======================
def prob_chart(df: pd.DataFrame, threshold: float) -> alt.LayerChart:
    """시간에 따른 spoof 확률 (선 1개 + 판정 기준 점선, 마우스를 올리면 값)."""
    base = alt.Chart(df).encode(
        x=alt.X("time_sec:Q", title="시간 (초)"),
        y=alt.Y("p_spoof:Q", title=None, scale=alt.Scale(domain=[0, 1])),  # 세로 한글 제목은 읽기 어려워 위 캡션으로
    )
    line = base.mark_line(strokeWidth=2)
    points = base.mark_circle(size=64, opacity=0).encode(
        tooltip=[alt.Tooltip("time_sec:Q", title="시간(초)"), alt.Tooltip("p_spoof:Q", title="spoof 확률", format=".2f")]
    )
    rule = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(strokeDash=[4, 4], color="#8d8d8d").encode(y="y:Q")
    return (line + points + rule).properties(height=220)


def video_tab(clf: SpoofClassifier, threshold: float) -> None:
    st.markdown("즉석에서 찍은 영상을 올리면 초당 2.5장씩 얼굴을 찾아 판정합니다. 영상은 판정 후 바로 지웁니다.")
    up = st.file_uploader("영상 파일", type=["mp4", "mov", "avi", "mkv", "webm"], key="video")
    if up is None:
        return
    key = (up.file_id, st.session_state.get("model"))
    if st.session_state.get("video_key") != key:
        st.session_state["video_key"] = key
        st.session_state["video_rows"] = run_video(up, clf)
    rows = st.session_state["video_rows"]
    if rows is None:
        return
    v = summarize([r.p_spoof for r in rows], [r.n_faces for r in rows], threshold)
    show_verdict(v, threshold)

    df = pd.DataFrame([{"time_sec": r.time_sec, "p_spoof": r.p_spoof} for r in rows if r.n_faces == 1])
    if not df.empty:
        st.caption("시간별 spoof 확률 (점선 = 판정 기준)")
        st.altair_chart(prob_chart(df, threshold), use_container_width=True)
    n_none = sum(r.n_faces == 0 for r in rows)
    n_multi = sum(r.n_faces > 1 for r in rows)
    if n_none or n_multi:
        st.caption(f"판정에서 뺀 프레임: 얼굴 없음 {n_none}장, 얼굴 2개 이상 {n_multi}장")

    used = [r for r in rows if r.n_faces == 1 and r.crop is not None]
    if used:
        st.markdown("**모델이 본 얼굴** (영상 전체에서 고르게)")
        pick = [used[round(i * (len(used) - 1) / max(THUMBS - 1, 1))] for i in range(min(THUMBS, len(used)))]
        for col, r in zip(st.columns(THUMBS), pick):
            col.image(r.crop, channels="BGR", use_container_width=True)
            col.caption(f"{r.time_sec:.1f}초 · {r.p_spoof:.2f}")


def run_video(up, clf: SpoofClassifier):
    """업로드 파일을 임시 파일로 저장해 판정하고 바로 지운다. 실패하면 None."""
    try:
        det = get_detector()
    except Exception as e:
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. 처음 한 번은 인터넷 연결이 필요합니다. ({e})")
        return None
    suffix = Path(up.name).suffix or ".mp4"
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(up.getbuffer())
        total = count_video_frames(Path(tmp))
        bar = st.progress(0.0, text="판정 중…")

        def on_progress(idx: int) -> None:
            if total:
                bar.progress(min((idx + 1) / total, 1.0), text=f"판정 중… {idx + 1} / {total} 프레임")

        rows = predict_video(Path(tmp), clf, det, VIDEO_FPS, on_progress)
        bar.empty()
    except ValueError as e:
        st.error(str(e))
        return None
    finally:
        Path(tmp).unlink(missing_ok=True)
    if not rows:
        st.error("영상에서 프레임을 읽지 못했습니다. 다른 형식(mp4)으로 저장해 보세요.")
        return None
    return rows


# ====================== 실시간 웹캠 ======================
def draw_result(frame, face, p: float | None, threshold: float):
    """얼굴 박스와 판정 문구를 프레임에 그린다 (문구는 영문: OpenCV는 한글을 못 그림)."""
    out = frame.copy()
    if face is None or p is None:
        return out
    spoof = p >= threshold
    color = SPOOF_BGR if spoof else REAL_BGR
    x0, y0, x1, y1 = int(face.x), int(face.y), int(face.x + face.w), int(face.y + face.h)
    cv2.rectangle(out, (x0, y0), (x1, y1), color, 3)
    text = f"{'SPOOF' if spoof else 'REAL'} {p:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    ty = max(y0 - 10, th + 10)
    cv2.rectangle(out, (x0, ty - th - 10), (x0 + tw + 12, ty + 4), color, -1)
    cv2.putText(out, text, (x0 + 6, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def live_tab(clf: SpoofClassifier, threshold: float) -> None:
    st.markdown("웹캠 앞에 진짜 얼굴이나 사진·폰 화면을 비추면 바로 판정합니다. "
                f"최근 {LIVE_SMOOTH}장의 평균으로 표시하고, **멈춤**을 누르면 그동안의 평균으로 최종 판정합니다.")
    running = st.session_state.get("live_running", False)
    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("판정 시작", key="live_start", type="primary", disabled=running, use_container_width=True):
        st.session_state["live_running"] = True
        st.session_state.pop("live_result", None)
        st.rerun()
    if c2.button("멈춤", key="live_stop", disabled=not running, use_container_width=True):
        st.session_state["live_running"] = False
        st.rerun()

    left, right = st.columns([3, 2])
    preview = left.empty()
    status = right.empty()
    if not running:
        result = st.session_state.get("live_result")
        if result is not None:  # 판정 기준을 바꾸면 다시 계산되도록 프레임별 값을 저장해 둔다
            show_verdict(summarize(result["ps"], result["nf"], threshold), threshold, right)
            right.caption(f"{result['seconds']:.0f}초 동안 {len(result['ps'])}장 판정")
        else:
            preview.html('<div class="fc-preview-empty">판정 시작을 누르면 웹캠 영상이 여기에 나옵니다</div>')
        return
    run_live(clf, threshold, preview, status)


def run_live(clf: SpoofClassifier, threshold: float, preview, status) -> None:
    """카메라를 열어 멈춤(다른 버튼 클릭 → 재실행)이나 최대 시간까지 판정한다.

    진행 중 결과를 session_state에 계속 써 두므로, 멈춤으로 스크립트가 끊겨도 마지막 결과가 남는다.
    """
    try:
        det = get_detector()
    except Exception as e:
        st.session_state["live_running"] = False
        st.error(f"얼굴 검출 모델을 준비하지 못했습니다. 처음 한 번은 인터넷 연결이 필요합니다. ({e})")
        return
    cam = load_settings(settings_path())
    try:
        src = open_camera(cam.camera_index, cam.width, cam.height)
    except CameraError as e:
        st.session_state["live_running"] = False
        st.error(str(e))
        return

    recent: deque[float] = deque(maxlen=LIVE_SMOOTH)
    ps, nf = [], []
    start = time.monotonic()
    try:
        while time.monotonic() - start < LIVE_MAX_SEC:
            ok, frame = src.read()
            if not ok:
                st.error("카메라에서 영상을 읽지 못했습니다. 다른 앱(줌·팀즈 등)이 카메라를 쓰는지 확인하세요.")
                break
            r = clf.predict_frame(frame, det)
            ps.append(r.p_spoof)
            nf.append(r.n_faces)
            if r.n_faces == 1:
                recent.append(r.p_spoof)
            p_show = sum(recent) / len(recent) if recent and r.n_faces == 1 else None
            preview.image(draw_result(frame, r.face, p_show, threshold), channels="BGR", use_container_width=True)
            if r.n_faces == 0:
                status.info("얼굴이 보이지 않습니다 — 화면 가운데로")
            elif r.n_faces > 1:
                status.warning("얼굴이 2개 이상입니다 — 한 얼굴만 비춰 주세요")
            else:
                spoof = p_show >= threshold
                (status.error if spoof else status.success)(
                    f"### {verdict_text(spoof)}\n최근 {len(recent)}장 평균 spoof 확률 **{p_show:.2f}**",
                    icon="⛔" if spoof else "✅")
            st.session_state["live_result"] = {"ps": ps, "nf": nf, "seconds": time.monotonic() - start}
    finally:
        src.release()
    # 최대 시간이 지났거나 카메라 오류로 끝난 경우
    st.session_state["live_running"] = False
    st.rerun()


# ====================== 화면 ======================
with st.container(border=True, key="card"):
    st.caption("데모")
    st.markdown("### 진짜 얼굴은 통과, 사진·화면 속 얼굴은 차단합니다.")
    entry, threshold = model_picker()
    if entry is not None:
        try:
            clf = get_classifier(str(entry.exp_dir), str(entry.weights), entry.mtime)
        except Exception as e:  # config와 가중치가 맞지 않는 등
            st.error(f"모델을 불러오지 못했습니다: {entry.label} ({e})")
        else:
            tab_video, tab_live = st.tabs(["영상 업로드", "실시간 웹캠"])
            with tab_video:
                video_tab(clf, threshold)
            with tab_live:
                live_tab(clf, threshold)
render_updated_at()
