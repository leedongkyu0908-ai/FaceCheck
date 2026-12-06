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
from facecheck.gradcam import grad_cam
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


TOO_CLOSE_RATIO = 0.35  # 학습 데이터 진짜 얼굴 90%가 화면 너비의 약 33.5%(1280px 중 429px) 이하


def face_too_close(face: FaceBox, frame_w: int, max_ratio: float = TOO_CLOSE_RATIO) -> bool:
    """얼굴이 학습 데이터의 진짜 얼굴보다 크게 찍혔는지 (가까우면 모델이 SPOOF 쪽으로 치우침, 이슈 #20)."""
    return face.w / frame_w > max_ratio


def verdict(p_spoof: float, threshold: float) -> str:
    """학습 지표와 같은 규칙: p >= 기준점이면 spoof."""
    return "spoof" if p_spoof >= threshold else "real"


class ScoreSmoother:
    """최근 n프레임 점수 평균 (실시간 판정이 프레임마다 흔들리지 않게).

    얼굴을 max_miss 프레임까지 놓쳐도 평균을 유지한다 (검출이 한두 프레임 끊길 때 깜빡임 방지).
    """

    def __init__(self, n: int = 10, max_miss: int = 5):
        self.buf: deque[float] = deque(maxlen=n)
        self.max_miss = max_miss
        self.misses = 0

    def add(self, p: float) -> float:
        self.misses = 0
        self.buf.append(float(p))
        return float(np.mean(self.buf))

    def miss(self) -> float | None:
        """이번 프레임에 얼굴이 없음. 아직 유지 중이면 평균, 너무 오래 놓쳤으면 초기화하고 None."""
        self.misses += 1
        if self.misses > self.max_miss or not self.buf:
            self.reset()
            return None
        return float(np.mean(self.buf))

    def reset(self) -> None:
        self.buf.clear()
        self.misses = 0


class TimedCheck:
    """페이스 ID처럼 정해진 시간(초) 동안 점수를 모은 뒤 한 번 판정한다.

    계속 띄워 두면 잠깐 튄 프레임 때문에 판정이 흔들리므로, 구간 점수의 중앙값으로 결정한다.
    """

    def __init__(self, seconds: float = 4.0, min_frames: int = 10):
        self.seconds = seconds
        self.min_frames = min_frames
        self.t0: float | None = None
        self.scores: list[float] = []

    def start(self, now: float) -> None:
        self.t0 = now
        self.scores = []

    def add(self, p: float) -> None:
        self.scores.append(float(p))

    def progress(self, now: float) -> float:
        """진행률 0~1."""
        return 0.0 if self.t0 is None else min(max((now - self.t0) / self.seconds, 0.0), 1.0)

    def done(self, now: float) -> bool:
        return self.t0 is not None and now - self.t0 >= self.seconds

    def result(self, threshold: float) -> dict | None:
        """판정 결과. 얼굴이 잡힌 프레임이 min_frames 미만이면 None (다시 측정)."""
        if len(self.scores) < self.min_frames:
            return None
        s = np.asarray(self.scores)
        med = float(np.median(s))
        return {"verdict": verdict(med, threshold), "p_spoof": med, "n": len(s),
                "spoof_frac": float((s >= threshold).mean())}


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

    def explain(self, crop: Image.Image, p_spoof: float) -> np.ndarray:
        """판정 쪽 근거 Grad-CAM [H,W] (0~1). SPOOF 판정이면 spoof 근거, REAL 판정이면 real 근거."""
        sign = 1.0 if verdict(p_spoof, self.threshold) == "spoof" else -1.0
        return grad_cam(self.model, self.transform(crop).unsqueeze(0), sign)[0]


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


def analyze_video(path: Path, detector, model: DemoModel, fps: float = 2.5,
                  crops: dict[int, Image.Image] | None = None) -> pd.DataFrame:
    """영상에서 초당 fps장을 뽑아 프레임별 spoof 점수를 낸다. 얼굴이 없으면 p_spoof는 NaN.

    face_ratio = 얼굴 너비 / 화면 너비 (너무 가까운 프레임 안내용, TOO_CLOSE_RATIO 참고)
    crops: dict를 넘기면 {결과 행 번호: 얼굴 크롭}을 채운다 (Grad-CAM 표시용, 파일로 저장하지 않음).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {path}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    vfps = vfps if vfps and vfps > 0 else 30.0  # FrameSampler와 같은 대체값 (fps 정보 없는 영상)
    sampler = FrameSampler(vfps, fps)
    rows = []
    idx = -1
    try:  # 예외가 나도 파일을 놓아야 호출한 쪽이 임시 파일을 지울 수 있다 (Windows 파일 잠금)
        while cap.grab():
            idx += 1
            if not sampler(idx):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            faces = detector.detect(frame)
            crop = prepare_crop(frame, faces[0], model.crop_scale) if faces else None
            p = float(model.score([crop])[0]) if crop is not None else float("nan")
            if crop is not None and crops is not None:
                crops[len(rows)] = crop
            ratio = faces[0].w / frame.shape[1] if faces else float("nan")
            rows.append({"time_sec": idx / vfps, "p_spoof": p, "n_faces": len(faces), "face_ratio": ratio})
    finally:
        cap.release()
    return pd.DataFrame(rows, columns=["time_sec", "p_spoof", "n_faces", "face_ratio"])
