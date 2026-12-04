"""크롭 이미지 데이터셋과 학습·평가 변환.

- 이미지 경로: <crops_root>/s<crop_scale:g>/<rel_path>
- 학습 증강의 ColorJitter는 Real(어두움)·Spoof(밝음) 밝기 차이라는 지름길 단서를 약하게 만든다.
- brightness 열은 분석용이며 모델 입력으로 쓰지 않는다.
"""

from __future__ import annotations

import io
import random
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomJpeg:
    """품질 30~90 사이로 무작위 JPEG 재압축 (압축이 모아레·질감 단서를 지우는지 실험용)."""

    def __init__(self, quality: tuple[int, int] = (30, 90)):
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(*self.quality))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomResolution:
    """확률 p로 이미지를 원래 크기의 min_frac~max_frac 배로 줄였다가 다시 키운다 (해상도·선명도 흔들기).

    멀리 있는 얼굴은 작게 찍혀 크롭을 키우면 흐릿해지고, 가까운 얼굴은 선명하다.
    학습 데이터에서 위조가 더 크게(가깝게) 찍혀 '선명하면 위조'라는 지름길이 생겼으므로 이를 약하게 한다 (이슈 #20).
    """

    def __init__(self, min_frac: float = 0.3, max_frac: float = 0.9, p: float = 0.5):
        self.min_frac, self.max_frac, self.p = min_frac, max_frac, p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return img
        w, h = img.size
        f = random.uniform(self.min_frac, self.max_frac)
        small = img.resize((max(1, round(w * f)), max(1, round(h * f))), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)


def build_transforms(train: bool, input_size: int, augment: dict | None = None) -> Callable:
    """학습(증강 포함) 또는 평가용 변환을 만든다.

    augment 키: color_jitter(기본 True), blur(기본 False), jpeg(기본 False),
               scale_min(RandomResizedCrop 최소 비율, 기본 0.8 — 낮추면 얼굴을 확대한 크롭이 섞임),
               res_jitter(기본 False — RandomResolution으로 해상도 흔들기)
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((input_size, input_size)), *norm])
    aug = {"color_jitter": True, "blur": False, "jpeg": False, "scale_min": 0.8, "res_jitter": False,
           **(augment or {})}
    steps: list = []
    if aug["res_jitter"]:
        steps.append(RandomResolution())
    steps += [T.RandomResizedCrop(input_size, scale=(aug["scale_min"], 1.0)), T.RandomHorizontalFlip()]
    if aug["color_jitter"]:
        steps.append(T.ColorJitter(0.4, 0.3, 0.2, 0.02))
    if aug["blur"]:
        steps.append(T.GaussianBlur(5))
    if aug["jpeg"]:
        steps.append(RandomJpeg())
    return T.Compose([*steps, *norm])


class FaceCropDataset(Dataset):
    """index.csv 행 → (이미지 텐서, 라벨 float32, 행 위치)."""

    def __init__(self, df: pd.DataFrame, crops_root: Path, crop_scale: float, transform: Callable):
        self.df = df.reset_index(drop=True)
        self.root = Path(crops_root) / f"s{crop_scale:g}"
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        path = self.root / row["rel_path"]
        if not path.exists():
            raise FileNotFoundError(f"크롭 이미지가 없습니다: {path} (전처리를 다시 돌려 보세요)")
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, torch.tensor(float(row["y"]), dtype=torch.float32), i
