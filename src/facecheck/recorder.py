"""웹캠 녹화: 카메라 열기, 카운트다운(fps 측정), 정해진 시간 녹화, 얼굴 통계.

- 카메라는 FrameSource 프로토콜로 감싸 테스트에서 가짜 카메라로 바꿔 끼운다.
- 녹화는 <이름>.part.mp4 에 쓰고, 끝까지 성공했을 때만 <이름>.mp4 로 바꾼다.
  (중간에 실패하면 반쯤 찍힌 파일이 정상 파일처럼 남지 않고, 이전 완성 파일도 그대로 남는다)
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from facecheck.collect import PART_SUFFIX

DEFAULT_FPS = 30.0


class CameraError(RuntimeError):
    """카메라를 열 수 없을 때."""


class RecordError(RuntimeError):
    """녹화 도중 실패했을 때 (임시 파일은 이미 지워진 상태)."""


class FrameSource(Protocol):
    """프레임을 내는 카메라 (실제: OpenCV, 테스트: 가짜)."""

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def release(self) -> None: ...


class _CvCamera:
    """cv2.VideoCapture 래퍼."""

    def __init__(self, cap: cv2.VideoCapture):
        self._cap = cap

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._cap.read()

    def release(self) -> None:
        self._cap.release()


def open_camera(index: int, width: int, height: int) -> FrameSource:
    """웹캠을 연다. Windows는 DirectShow 백엔드(기본 MSMF는 여는 데 수 초 걸림)."""
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap.release()
        raise CameraError("카메라를 열 수 없습니다. 다른 앱(줌·팀즈 등)이 카메라를 쓰는지, 카메라 번호가 맞는지 확인하세요.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return _CvCamera(cap)


def run_countdown(source: FrameSource, seconds: float,
                  on_frame: Callable[[np.ndarray, float], None] | None = None,
                  clock: Callable[[], float] = time.monotonic) -> float:
    """seconds 동안 프레임을 읽으며 on_frame(프레임, 남은 초)을 부르고, 실제 측정 fps를 돌려준다.

    카메라가 알려 주는 fps는 틀린 경우가 많아, 녹화 직전에 직접 재서 VideoWriter에 넘긴다.
    """
    start = clock()
    n = 0
    while (now := clock()) - start < seconds:
        ok, frame = source.read()
        if not ok:
            # Windows DSHOW는 다른 앱이 카메라를 잡고 있어도 열리기는 하고 read만 실패하는 경우가 많다
            raise RecordError("카메라에서 영상을 읽지 못했습니다. 다른 앱(줌·팀즈 등)이 카메라를 쓰는지 확인하세요.")
        n += 1
        if on_frame:
            on_frame(frame, seconds - (now - start))
    elapsed = clock() - start
    fps = n / elapsed if elapsed > 0 else 0.0
    return fps if 1.0 <= fps <= 120.0 else DEFAULT_FPS


@dataclass
class RecordResult:
    path: Path
    frames: int
    seconds: float
    fps: float


def _part_path(dest: Path) -> Path:
    """x.mp4 → x.part.mp4"""
    return dest.with_name(dest.stem + PART_SUFFIX)


def record_clip(source: FrameSource, dest: Path, seconds: float, fps: float,
                on_frame: Callable[[np.ndarray, int], None] | None = None,
                clock: Callable[[], float] = time.monotonic) -> RecordResult:
    """seconds 동안 녹화해 dest(.mp4)에 저장한다. on_frame(프레임, 번호)은 미리보기·검출용."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = _part_path(dest)
    writer = None
    frames = 0
    try:
        start = clock()
        while (now := clock()) - start < seconds:
            ok, frame = source.read()
            if not ok:
                raise RecordError("녹화 중 카메라 영상이 끊겼습니다.")
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise RecordError(f"영상 파일을 만들 수 없습니다: {part}")
            writer.write(frame)
            if on_frame:
                on_frame(frame, frames)
            frames += 1
        if frames == 0:
            raise RecordError("녹화된 프레임이 없습니다.")
        writer.release()
        writer = None
        part.replace(dest)  # 성공했을 때만 최종 이름으로 (기존 파일은 덮어씀)
        return RecordResult(path=dest, frames=frames, seconds=now - start, fps=fps)
    except BaseException as e:
        # 실패: writer를 닫고 임시 파일을 지운다. 이전 완성 파일(dest)은 건드리지 않는다.
        if writer is not None:
            writer.release()
        part.unlink(missing_ok=True)
        # 일반 오류만 RecordError로 감싼다. Streamlit의 재실행·중지 신호(BaseException)는
        # 그대로 올려야 사용자가 누른 버튼 동작이 실행된다.
        if isinstance(e, Exception) and not isinstance(e, RecordError):
            raise RecordError(f"녹화 실패: {e}") from e
        raise


class FaceStats:
    """녹화 중 검사한 프레임의 얼굴 개수 통계 → 다시 찍기 권고에 쓴다."""

    RETAKE_BELOW = 0.8  # 얼굴이 정확히 1개인 비율이 이보다 낮으면 다시 찍기 권고

    def __init__(self):
        self.checked = 0
        self._single = 0

    def add(self, n_faces: int) -> None:
        self.checked += 1
        self._single += int(n_faces == 1)

    @property
    def single_ratio(self) -> float:
        return self._single / self.checked if self.checked else 0.0

    @property
    def needs_retake(self) -> bool:
        return self.single_ratio < self.RETAKE_BELOW
