"""얼굴 검출 + 정사각형 크롭.

전처리 스크립트와 데모 앱이 **같은 함수**를 쓰도록 여기에 모아둔다.
(학습 때와 추론 때 크롭 방식이 다르면 성능이 떨어지므로)

검출기는 OpenCV 내장 YuNet(cv2.FaceDetectorYN)을 사용한다.
- 추가 의존성 없이 opencv-python만으로 동작, CPU에서도 빠름
- 모델 파일(약 230KB)은 처음 실행 시 models/ 에 자동 다운로드 (git 제외)
"""

from __future__ import annotations

import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# 저장소 루트 (src/facecheck/face.py 기준 두 단계 위)
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "face_detection_yunet_2023mar.onnx"


@dataclass
class FaceBox:
    """검출된 얼굴 박스 (픽셀 좌표, 좌상단 x·y와 너비·높이) + 신뢰도."""

    x: float
    y: float
    w: float
    h: float
    score: float

    @property
    def area(self) -> float:
        return self.w * self.h


def ensure_model(path: Path = DEFAULT_MODEL_PATH) -> Path:
    """YuNet 모델 파일이 없으면 내려받고 경로를 반환한다."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[face] YuNet 모델 다운로드: {MODEL_URL}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceDetector:
    """YuNet 얼굴 검출기 래퍼. 입력 크기가 바뀌면 자동으로 맞춘다."""

    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, score_threshold: float = 0.7):
        self.score_threshold = score_threshold
        self._det = cv2.FaceDetectorYN.create(
            str(ensure_model(model_path)), "", (320, 320), score_threshold, 0.3, 5000
        )
        self._size: tuple[int, int] | None = None
        # 데모 앱은 검출기 하나를 여러 세션(새로고침·탭 2개)이 같이 쓴다. 동시에 부르면 YuNet이 깨져 서버가 죽음
        self._lock = threading.Lock()

    def detect(self, img_bgr: np.ndarray) -> list[FaceBox]:
        """BGR 이미지에서 얼굴을 찾아 **면적이 큰 순서**로 반환한다."""
        h, w = img_bgr.shape[:2]
        with self._lock:
            if self._size != (w, h):
                self._det.setInputSize((w, h))
                self._size = (w, h)
            _, faces = self._det.detect(img_bgr)
        if faces is None:
            return []
        # faces의 각 행: [x, y, w, h, 랜드마크 10개, score]
        boxes = [FaceBox(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces]
        return sorted(boxes, key=lambda b: b.area, reverse=True)


def face_brightness(img_bgr: np.ndarray, face: FaceBox) -> float:
    """얼굴 박스 안의 평균 밝기(그레이 0~255). 조명 조건을 입력받는 대신 이 값으로 분석한다."""
    h, w = img_bgr.shape[:2]
    x0, y0 = max(int(face.x), 0), max(int(face.y), 0)
    x1, y1 = min(int(face.x + face.w), w), min(int(face.y + face.h), h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    gray = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def square_crop_box(face: FaceBox, img_w: int, img_h: int, scale: float) -> tuple[int, int, int, bool]:
    """얼굴 중심 기준 정사각형 크롭 영역 (x0, y0, side, clipped)을 계산한다.

    - side = 얼굴 박스 긴 변 × scale  (scale이 클수록 배경을 더 포함 → 크롭 범위 실험 변인)
    - 영역이 이미지 밖으로 나가면 **검은 여백을 채우지 않고 박스를 안쪽으로 밀어 넣는다.**
      여백 유무가 Real/Spoof와 상관되면 모델이 그걸 지름길로 학습할 수 있기 때문.
    - 이미지보다 크면 이미지 짧은 변으로 줄인다. 이렇게 조정된 경우 clipped=True.
    """
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    side = int(round(max(face.w, face.h) * scale))
    clipped = False
    if side > min(img_w, img_h):
        side = min(img_w, img_h)
        clipped = True
    side = max(side, 1)
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    # 이미지 안쪽으로 이동
    nx0 = min(max(x0, 0), img_w - side)
    ny0 = min(max(y0, 0), img_h - side)
    if (nx0, ny0) != (x0, y0):
        clipped = True
    return nx0, ny0, side, clipped


def crop_face(img_bgr: np.ndarray, face: FaceBox, scale: float, size: int) -> tuple[np.ndarray, bool]:
    """얼굴을 정사각형으로 잘라 size×size로 리사이즈한다. (크롭 이미지, clipped) 반환."""
    h, w = img_bgr.shape[:2]
    x0, y0, side, clipped = square_crop_box(face, w, h, scale)
    crop = img_bgr[y0 : y0 + side, x0 : x0 + side]
    # 축소는 INTER_AREA(모아레 왜곡이 적음), 확대는 INTER_CUBIC
    interp = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=interp), clipped
