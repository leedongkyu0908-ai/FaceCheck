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


def build_transforms(train: bool, input_size: int, augment: dict | None = None) -> Callable:
    """학습(증강 포함) 또는 평가용 변환을 만든다.

    augment 키: color_jitter(기본 True), blur(기본 False), jpeg(기본 False)
    """
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((input_size, input_size)), *norm])
    aug = {"color_jitter": True, "blur": False, "jpeg": False, **(augment or {})}
    steps: list = [T.RandomResizedCrop(input_size, scale=(0.8, 1.0)), T.RandomHorizontalFlip()]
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
