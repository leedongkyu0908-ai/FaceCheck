"""화면 공통 요소: CSS 주입, 상단 상태 칩, 마지막 갱신 시각 (DESIGN.md 5장)."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import streamlit as st

from facecheck.collect import CollectorSettings, RawSummary

STYLE_PATH = Path(__file__).with_name("style.css")
LIGHT_LABELS = {"fluor": "형광등", "natural": "자연광", "dark": "어두움"}


def inject_css() -> None:
    """Streamlit 테마 설정으로 안 되는 것(자간, 본문 폭, 칩)만 CSS로 덧붙인다."""
    st.html(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>")


def status_chips(settings: CollectorSettings | None, session: dict | None,
                 summary: RawSummary) -> list[tuple[str, str]]:
    """상단 오른쪽 상태 칩 목록 [(종류, 문구)]. 종류: ok / warn / info / muted.

    settings가 None이면 아직 촬영자 설정을 저장하지 않은 노트북이다.
    """
    chips = []
    if settings is None:
        chips.append(("warn", "촬영자 설정 필요"))
    else:
        chips.append(("ok", f"촬영자 {settings.code} · {settings.camera_name}"))
    if session:
        chips.append(("info", f"세션 {session['person_id']} · {session['place']} · "
                              f"{LIGHT_LABELS.get(session['light'], session['light'])}"))
    chips.append(("muted", f"저장 {summary.n_people}명 · 영상 {summary.n_videos}개"))
    return chips


def render_status_bar(chips: list[tuple[str, str]]) -> None:
    spans = "".join(f'<span class="fc-chip fc-chip--{kind}">{html.escape(text)}</span>' for kind, text in chips)
    st.html(f'<div class="fc-chips">{spans}</div>')


def render_updated_at(now: datetime | None = None) -> None:
    """페이지 맨 아래 '마지막 갱신 오후 12:28:01'."""
    now = now or datetime.now()
    ampm = "오전" if now.hour < 12 else "오후"
    hour = now.hour % 12 or 12
    st.caption(f"마지막 갱신 {ampm} {hour}:{now:%M:%S}")
