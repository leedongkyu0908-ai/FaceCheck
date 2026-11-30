"""영상 전처리 보조 함수: 파일명 파싱, 프레임 샘플링."""

from __future__ import annotations

from dataclasses import dataclass

LABELS = ("real", "spoof")


@dataclass
class VideoMeta:
    """파일명에서 읽어낸 영상 정보."""

    label: str  # "real" 또는 "spoof"
    attack: str  # 위조 기기 (phone/monitor/print/tablet/...), real이면 "none"
    place: str
    light: str
    extra: str  # 규칙 뒤에 붙은 나머지 (예: 카메라 종류), 없으면 ""

    @property
    def y(self) -> int:
        """학습용 정수 라벨: real=0, spoof=1."""
        return LABELS.index(self.label)


def parse_video_name(stem: str) -> VideoMeta:
    """파일명(확장자 제외)을 해석한다. data/README.md 의 명명 규칙을 따른다.

    real_<장소>_<조명>[_기타...]
    spoof_<기기>_<장소>_<조명>[_기타...]
    빠진 항목은 "unknown". 첫 토큰이 real/spoof가 아니면 ValueError.
    """
    parts = stem.lower().split("_")
    label = parts[0]
    if label not in LABELS:
        raise ValueError(f"파일명은 real_ 또는 spoof_ 로 시작해야 합니다: {stem}")
    rest = parts[1:]
    if label == "real":
        attack = "none"
    else:
        attack = rest.pop(0) if rest else "unknown"
    place = rest.pop(0) if rest else "unknown"
    light = rest.pop(0) if rest else "unknown"
    return VideoMeta(label, attack, place, light, "_".join(rest))


class FrameSampler:
    """원본 fps 영상에서 초당 target_fps 장을 고르게 뽑는다.

    프레임 번호를 순서대로 넣으면 저장할 프레임인지 True/False로 알려준다.
    (영상 전체 프레임 수를 몰라도 동작 → 스트리밍 처리 가능)
    """

    def __init__(self, video_fps: float, target_fps: float):
        if target_fps <= 0:
            raise ValueError("target_fps는 0보다 커야 합니다")
        # fps 정보가 없거나 이상한 영상은 30fps로 가정
        video_fps = video_fps if video_fps and video_fps > 0 else 30.0
        # 원본보다 많이 뽑을 수는 없으므로 최소 간격은 1프레임
        self.step = max(video_fps / target_fps, 1.0)
        self._next = 0.0

    def __call__(self, idx: int) -> bool:
        if idx + 1e-9 >= self._next:
            self._next += self.step
            return True
        return False
