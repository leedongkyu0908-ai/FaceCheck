"""데모 추론: 학습된 모델 찾기 · 불러오기 · 프레임/영상 판정.

- 모델 목록은 experiments/*/weights/*.pt 를 매번 다시 훑는다 → 새로 학습하면 새로고침만으로 반영된다.
- 모델 구조·크롭 방식은 같은 실험 폴더의 config.yaml에서 읽는다 (학습 때와 똑같이 자르고 변환해야 한다).
- 추론 크롭 = 전처리(extract_faces)와 같은 함수: YuNet 가장 큰 얼굴 → 정사각 crop_scale배 → crop_size px
  → (학습 이미지가 JPEG로 저장됐으므로) JPEG 재압축 → 평가 변환(Resize·정규화).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from facecheck.data import build_transforms
from facecheck.experiment import load_config
from facecheck.face import FaceBox, FaceDetector, crop_face
from facecheck.models import build_model
from facecheck.preprocess import FrameSampler

JPEG_QUALITY = 95  # extract_faces 기본 저장 품질과 같게


@dataclass
class ModelEntry:
    """실험 폴더 안의 가중치 파일 하나."""

    exp_dir: Path
    weights: Path
    mtime: float

    @property
    def is_final(self) -> bool:
        return self.weights.stem == "final"

    @property
    def label(self) -> str:
        """선택 목록에 보일 이름. 예) '20261204_1530_mobilenet_v3_final' / '… · fold2_b1'."""
        if self.is_final:
            return self.exp_dir.name
        return f"{self.exp_dir.name} · {self.weights.stem}"

    @property
    def trained_at(self) -> str:
        return datetime.fromtimestamp(self.mtime).strftime("%m/%d %H:%M")

    def info(self) -> dict:
        """final.json(최종 모델 학습 정보). 없으면 빈 dict."""
        p = self.exp_dir / "final.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def find_models(root: Path, include_folds: bool = False) -> list[ModelEntry]:
    """root/*/weights/*.pt 중 config.yaml이 있는 것을 최근 학습 순으로 돌려준다.

    include_folds=False면 최종 모델(final.pt)만. LOPO fold 모델은 한 사람을 빼고 학습한 것이라 데모용이 아니다.
    """
    entries = []
    for w in Path(root).glob("*/weights/*.pt"):
        exp_dir = w.parent.parent
        if not (exp_dir / "config.yaml").exists():
            continue
        if w.stem != "final" and not include_folds:
            continue
        entries.append(ModelEntry(exp_dir, w, w.stat().st_mtime))
    # 최종 모델을 먼저, 그 안에서는 최근 것부터
    return sorted(entries, key=lambda e: (not e.is_final, -e.mtime))


@dataclass
class FrameResult:
    """프레임 한 장의 판정. 얼굴이 없으면 face·p_spoof가 None."""

    n_faces: int
    face: FaceBox | None = None
    p_spoof: float | None = None
    crop: np.ndarray | None = None  # 모델에 들어간 얼굴 크롭 (BGR, 화면 표시용)


class SpoofClassifier:
    """실험 폴더의 config.yaml + 가중치로 모델을 복원해 얼굴 크롭의 spoof 확률을 낸다."""

    def __init__(self, exp_dir: Path, weights: Path, device: str = "cpu"):
        self.cfg = load_config(Path(exp_dir) / "config.yaml")
        m, d = self.cfg["model"], self.cfg["data"]
        # 학습된 가중치를 덮어쓰므로 사전학습 가중치는 내려받지 않는다
        self.model = build_model(m["name"], pretrained=False, finetune=m["finetune"])
        state = torch.load(weights, map_location=device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        self.device = device
        self.crop_scale = float(d["crop_scale"])
        self.crop_size = int(d["crop_size"])
        self.transform = build_transforms(False, int(d["input_size"]))

    def crop(self, frame_bgr: np.ndarray, face: FaceBox) -> np.ndarray:
        """학습 크롭과 같은 방식으로 얼굴을 잘라 JPEG 재압축한 BGR 이미지를 돌려준다."""
        crop, _ = crop_face(frame_bgr, face, self.crop_scale, self.crop_size)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else crop

    @torch.no_grad()
    def predict_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """얼굴 크롭(BGR) 여러 장 → spoof 확률 배열."""
        if not crops_bgr:
            return np.zeros(0)
        x = torch.stack([self.transform(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops_bgr])
        return torch.sigmoid(self.model(x.to(self.device)).squeeze(1)).cpu().numpy().astype(float)

    def predict_frame(self, frame_bgr: np.ndarray, detector: FaceDetector) -> FrameResult:
        """프레임 한 장: 가장 큰 얼굴을 판정한다 (전처리와 같은 규칙)."""
        faces = detector.detect(frame_bgr)
        if not faces:
            return FrameResult(0)
        crop = self.crop(frame_bgr, faces[0])
        p = float(self.predict_crops([crop])[0])
        return FrameResult(len(faces), faces[0], p, crop)


def iter_video_frames(path: Path, target_fps: float) -> Iterator[tuple[int, float, np.ndarray]]:
    """영상에서 초당 target_fps장을 고르게 뽑아 (프레임 번호, 초, BGR 프레임)을 낸다."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"영상을 열 수 없습니다: {Path(path).name}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    sampler = FrameSampler(fps, target_fps)
    fps = fps if fps and fps > 0 else 30.0
    idx = -1
    try:
        while cap.grab():
            idx += 1
            if not sampler(idx):
                continue
            ok, frame = cap.retrieve()
            if ok:
                yield idx, idx / fps, frame
    finally:
        cap.release()


def count_video_frames(path: Path) -> int:
    """영상 전체 프레임 수 (진행 막대용, 모르면 0)."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return max(n, 0)


@dataclass
class VideoFrame:
    """영상 판정 결과의 한 줄."""

    frame_idx: int
    time_sec: float
    n_faces: int
    p_spoof: float | None
    crop: np.ndarray | None


def predict_video(path: Path, clf: SpoofClassifier, detector: FaceDetector, target_fps: float = 2.5,
                  on_progress: Callable[[int], None] | None = None) -> list[VideoFrame]:
    """영상을 target_fps로 훑어 프레임별 spoof 확률을 낸다. on_progress(현재 프레임 번호)."""
    out = []
    for idx, t, frame in iter_video_frames(path, target_fps):
        r = clf.predict_frame(frame, detector)
        out.append(VideoFrame(idx, round(t, 2), r.n_faces, r.p_spoof, r.crop))
        if on_progress:
            on_progress(idx)
    return out


@dataclass
class Verdict:
    """여러 프레임을 모은 최종 판정."""

    is_spoof: bool | None  # 판정할 프레임이 없으면 None
    p_mean: float | None  # 얼굴이 1개인 프레임의 평균 spoof 확률
    n_used: int  # 판정에 쓴 프레임 수
    n_total: int  # 뽑은 프레임 수
    spoof_ratio: float | None  # 프레임 단위로 spoof로 본 비율


def summarize(p_spoofs: list[float | None], n_faces: list[int], threshold: float = 0.5) -> Verdict:
    """얼굴이 정확히 1개인 프레임의 평균 확률로 판정한다.

    얼굴 2개 이상 프레임은 학습에서도 뺐으므로(라벨 오염 가능) 판정에도 쓰지 않는다.
    """
    used = [p for p, n in zip(p_spoofs, n_faces) if n == 1 and p is not None]
    if not used:
        return Verdict(None, None, 0, len(p_spoofs), None)
    p_mean = float(np.mean(used))
    ratio = float(np.mean([p >= threshold for p in used]))
    return Verdict(p_mean >= threshold, p_mean, len(used), len(p_spoofs), ratio)
