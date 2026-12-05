"""FaceCheck 로컬 웹앱 진입점.

실행: 저장소 루트에서 streamlit run app/main.py
- 상단 탭: 데이터 수집 / 데모
- 오른쪽 위 상태 칩: 촬영자, 진행 중인 세션, 저장 현황
화면 규칙은 DESIGN.md.
"""

import sys
from pathlib import Path

import streamlit as st

# src/ 와 app/ 를 import 경로에 추가 (설치 없이 facecheck 패키지·ui 모듈 사용)
_APP = Path(__file__).resolve().parent
sys.path.insert(0, str(_APP.parent / "src"))
sys.path.insert(0, str(_APP))

from facecheck.collect import load_collector, raw_dir, settings_path, summarize_raw  # noqa: E402
from ui import inject_css, render_status_bar, status_chips  # noqa: E402

st.set_page_config(page_title="FaceCheck", page_icon="🙂", layout="wide")

# 카메라·얼굴 데이터를 다루므로 이 노트북(localhost)에서만 열려야 한다.
# .streamlit/config.toml은 실행 위치 기준으로 읽히므로, 다른 폴더에서 실행하면 네트워크에 열릴 수 있다.
if st.get_option("server.address") not in ("localhost", "127.0.0.1"):
    st.error("이 앱은 이 노트북에서만 열려야 합니다(localhost). 저장소 루트 폴더에서 "
             "`streamlit run app/main.py` 로 실행하거나 `--server.address localhost` 를 붙여 주세요.")
    st.stop()

inject_css()
st.logo(str(_APP / "assets" / "logo.svg"), size="large")
page = st.navigation(
    [
        st.Page("views/collect.py", title="데이터 수집", default=True),
        st.Page("views/demo.py", title="데모"),
    ],
    position="top",
)

# 데모 탭은 다시 실행돼도 카메라를 열어 둔다(views/demo.py). 다른 탭으로 가면 놓아서 수집 화면이 카메라를 쓸 수 있게
if page.title != "데모" and (cam := st.session_state.pop("_demo_camera", None)) is not None:
    try:
        cam.release()
    except Exception:
        pass

# 상태 칩 (촬영자를 아직 고르지 않았으면 '촬영자 선택 필요')
settings = load_collector(settings_path())
render_status_bar(status_chips(settings, st.session_state.get("session"), summarize_raw(raw_dir())))
page.run()
