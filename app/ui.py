"""화면 공통 요소: CSS 주입, 상단 상태 칩, 마지막 갱신 시각 (DESIGN.md 5장)."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import streamlit as st

from facecheck.collect import COLLECTORS, CollectorSettings, RawSummary

STYLE_PATH = Path(__file__).with_name("style.css")


def inject_css() -> None:
    """Streamlit 테마 설정으로 안 되는 것(자간, 본문 폭, 칩)만 CSS로 덧붙인다."""
    st.html(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>")


def status_chips(settings: CollectorSettings | None, session: dict | None,
                 summary: RawSummary) -> list[tuple[str, str]]:
    """상단 오른쪽 상태 칩 목록 [(종류, 문구)]. 종류: ok / warn / info / muted.

    settings가 None이면 이 노트북의 촬영자를 아직 고르지 않은 상태다.
    """
    if settings is None:
        chips = [("warn", "촬영자 선택 필요")]
    else:
        chips = [("ok", f"촬영자 {COLLECTORS[settings.code]} · {settings.code}")]
    if session:
        chips.append(("info", f"촬영 중 {session['person_id']} · {session['session']}"))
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


def bar_html(p_spoof: float, threshold: float) -> str:
    """REAL ◀ ─ 기준점(가운데) ─ ▶ SPOOF 가로 막대. 위치는 infer.bar_position (기준점 양쪽을 각각 늘림)."""
    from facecheck.infer import bar_position, verdict

    pos = bar_position(p_spoof, threshold) * 100
    kind = verdict(p_spoof, threshold)
    return (
        f'<div class="fc-bar fc-bar--{kind}">'
        '<div class="fc-bar__labels"><span class="fc-bar__real">REAL</span>'
        '<span class="fc-bar__mid">기준점</span><span class="fc-bar__spoof">SPOOF</span></div>'
        '<div class="fc-bar__track"><div class="fc-bar__center"></div>'
        f'<div class="fc-bar__marker" style="left: {pos:.1f}%"></div></div>'
        "</div>"
    )
