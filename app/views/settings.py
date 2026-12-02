"""설정 화면: 노트북마다 처음 한 번 촬영자 코드와 카메라를 정한다."""

import sys
from pathlib import Path

import streamlit as st

# 단독 실행(테스트)에서도 facecheck 패키지를 찾도록 src/ 추가
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from facecheck.collect import (  # noqa: E402
    CollectorSettings,
    load_settings,
    save_settings,
    settings_path,
    validate_code,
    validate_slug,
)

locked = "session" in st.session_state  # 세션 중에는 파일명이 바뀌지 않도록 잠금
s = load_settings(settings_path())

with st.container(border=True, key="card"):
    st.caption("설정")
    st.markdown("### 촬영자 설정")
    st.markdown("노트북마다 처음 한 번 정합니다. **촬영자 코드는 팀원끼리 겹치면 안 됩니다** "
                "(예: 동규 `a`, 민수 `b`). 인물 ID가 `a01`, `b01`처럼 이 코드로 시작합니다.")
    if not settings_path().exists():
        st.warning("아직 저장하지 않았습니다. 저장해야 데이터 수집을 시작할 수 있습니다.")

    with st.form("settings", border=False):
        c1, c2, c3 = st.columns(3)
        code = c1.text_input("촬영자 코드 (영문 소문자 1글자)", s.code, key="set_code")
        cam = c2.text_input("카메라 이름 (영문 소문자·숫자)", s.camera_name, key="set_cam",
                            help="파일명 끝에 붙습니다. 노트북 구분용 (예: dk, ms)")
        idx = c3.number_input("카메라 번호", min_value=0, max_value=9, value=s.camera_index,
                              key="set_idx", help="내장 웹캠은 보통 0")
        if st.form_submit_button("저장", type="primary", disabled=locked, key="save_settings"):
            try:
                new = CollectorSettings(code=validate_code(code), camera_name=validate_slug(cam),
                                        camera_index=int(idx), width=s.width, height=s.height)
            except ValueError as e:
                st.error(str(e))
            else:
                save_settings(new, settings_path())
                # 수집 화면의 인물 ID 기본값이 새 코드로 다시 계산되게 입력값을 비운다
                st.session_state.pop("person_id", None)
                st.success("저장했습니다.")
    if locked:
        st.caption("세션 중에는 설정을 바꿀 수 없습니다. 데이터 수집 탭에서 세션을 끝낸 뒤 바꿔 주세요.")

    st.divider()
    st.caption("화면 테마(라이트·다크)는 오른쪽 위 ⋮ → Settings 에서 바꿀 수 있습니다.")
