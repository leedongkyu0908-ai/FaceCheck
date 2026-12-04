"""데모 추론: 학습과 같은 방식으로 얼굴을 잘라 spoof 점수를 내고, 화면 표시용 값을 계산한다.

입력 처리 순서는 학습 데이터 만들 때와 같아야 한다 (scripts/extract_faces.py + data.py):
YuNet 검출 → 가장 큰 얼굴 → crop_face(crop_scale, 256) → JPEG 95 저장·읽기 → RGB → Resize → 정규화
"""

from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn

from facecheck.data import build_transforms
from facecheck.face import FaceBox, crop_face
from facecheck.models import build_model
from facecheck.preprocess import FrameSampler

CROP_SIZE = 256  # 전처리 저장 크기 (extract_faces.py --size 기본값)
JPEG_QUALITY = 95  # 전처리 저장 품질 (extract_faces.py --quality 기본값)


def bar_position(p_spoof: float, threshold: float) -> float:
    """가로 막대 위치(0=REAL 끝, 0.5=기준점, 1=SPOOF 끝). 기준점 양쪽을 각각 늘려 기준점을 가운데에 둔다."""
    p = min(max(float(p_spoof), 0.0), 1.0)
    if p < threshold:
        return 0.5 * p / threshold
    return 0.5 + 0.5 * (p - threshold) / (1 - threshold) if threshold < 1 else 1.0


def verdict(p_spoof: float, threshold: float) -> str:
    """학습 지표와 같은 규칙: p >= 기준점이면 spoof."""
    return "spoof" if p_spoof >= threshold else "real"


class ScoreSmoother:
    """최근 n프레임 점수 평균 (실시간 판정이 프레임마다 흔들리지 않게)."""

    def __init__(self, n: int = 10):
        self.buf: deque[float] = deque(maxlen=n)

    def add(self, p: float) -> float:
        self.buf.append(float(p))
        return float(np.mean(self.buf))

    def reset(self) -> None:
        self.buf.clear()


def prepare_crop(frame_bgr: np.ndarray, face: FaceBox, crop_scale: float, size: int = CROP_SIZE) -> Image.Image:
    """학습 크롭과 같은 이미지: 정사각 크롭 → JPEG 95 왕복(압축 조건 맞춤) → RGB PIL."""
    crop, _ = crop_face(frame_bgr, face, crop_scale, size)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("크롭 JPEG 인코딩 실패")
    return Image.open(io.BytesIO(buf.tobytes())).convert("RGB")


@dataclass
class DemoModel:
    """데모용 모델 + 학습 때의 입력 설정 + 기준점."""

    model: nn.Module
    threshold: float
    input_size: int
    crop_scale: float
    people: list[str]

    def __post_init__(self):
        self.transform = build_transforms(False, self.input_size)

    @torch.no_grad()
    def score(self, crops: list[Image.Image]) -> np.ndarray:
        """크롭 이미지들의 spoof 확률."""
        if not crops:
            return np.zeros(0)
        x = torch.stack([self.transform(c) for c in crops])
        return torch.sigmoid(self.model(x).squeeze(1)).numpy()


def load_demo_model(path: Path) -> DemoModel:
    """scripts/train_final.py 가 저장한 체크포인트를 읽는다."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"데모 모델이 없습니다: {path}\n먼저 학습하세요: python scripts/train_final.py "
            "--config experiments/configs/mobilenet_v3.yaml --threshold-from experiments/<LOPO 실험 폴더>")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    m = ckpt["model"]
    model = build_model(m["name"], pretrained=False, finetune="full")  # 가중치는 체크포인트에서
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return DemoModel(model, float(ckpt["threshold"]), int(ckpt["input_size"]),
                     float(ckpt["crop_scale"]), list(ckpt.get("people", [])))


def analyze_video(path: Path, detector, model: DemoModel, fps: float = 2.5) -> pd.DataFrame:
    """영상에서 초당 fps장을 뽑아 프레임별 spoof 점수를 낸다. 얼굴이 없으면 p_spoof는 NaN."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {path}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    sampler = FrameSampler(vfps, fps)
    rows = []
    idx = -1
    while cap.grab():
        idx += 1
        if not sampler(idx):
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        faces = detector.detect(frame)
        p = float(model.score([prepare_crop(frame, faces[0], model.crop_scale)])[0]) if faces else float("nan")
        rows.append({"time_sec": idx / vfps if vfps > 0 else float(idx), "p_spoof": p, "n_faces": len(faces)})
    cap.release()
    return pd.DataFrame(rows, columns=["time_sec", "p_spoof", "n_faces"])
