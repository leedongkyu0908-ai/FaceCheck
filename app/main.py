"""FaceCheck 로컬 웹앱 진입점.

실행: streamlit run app/main.py
- 📹 데이터 수집: 촬영 목록을 따라 웹캠 영상을 녹화해 data/raw에 저장, zip 내보내기
- 🔍 데모: 모델 준비 후 추가 (영상 업로드 / 실시간 웹캠 판정)
"""

import sys
from pathlib import Path

import streamlit as st

# src/ 를 import 경로에 추가 (설치 없이 facecheck 패키지 사용)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

st.set_page_config(page_title="FaceCheck", page_icon="🙂", layout="wide")

# 카메라·얼굴 데이터를 다루므로 이 노트북(localhost)에서만 열려야 한다.
# .streamlit/config.toml은 실행 위치 기준으로 읽히므로, 다른 폴더에서 실행하면 네트워크에 열릴 수 있다.
if st.get_option("server.address") not in ("localhost", "127.0.0.1"):
    st.error("이 앱은 이 노트북에서만 열려야 합니다(localhost). 저장소 루트 폴더에서 "
             "`streamlit run app/main.py` 로 실행하거나 `--server.address localhost` 를 붙여 주세요.")
    st.stop()

pages = [
    st.Page("views/collect.py", title="데이터 수집", icon="📹", default=True),
    st.Page("views/demo.py", title="데모 (준비 중)", icon="🔍"),
]
st.navigation(pages).run()
