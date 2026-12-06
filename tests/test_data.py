"""크롭 이미지 데이터셋·변환 테스트 (tmp_path에 가짜 이미지 생성)."""

import pandas as pd
import pytest
import torch
from PIL import Image

from facecheck.data import FaceCropDataset, build_transforms


def _df(root, missing=False) -> pd.DataFrame:
    """s1.5/a1/v/ 아래 이미지 2장과 그 행을 만든다. missing이면 파일 없는 행 하나."""
    d = root / "s1.5" / "a1" / "v"
    d.mkdir(parents=True)
    rows = []
    for i, y in enumerate([0, 1]):
        Image.new("RGB", (64, 64), (i * 100, 50, 50)).save(d / f"f00000{i}.jpg")
        rows.append({"rel_path": f"a1/v/f00000{i}.jpg", "y": y})
    if missing:
        rows = [{"rel_path": "a1/v/f000009.jpg", "y": 0}]
    return pd.DataFrame(rows)


def test_dataset_item(tmp_path):
    ds = FaceCropDataset(_df(tmp_path), tmp_path, 1.5, build_transforms(False, 32))
    assert len(ds) == 2
    x, y, i = ds[1]
    assert x.shape == (3, 32, 32) and y.dtype == torch.float32 and float(y) == 1.0 and i == 1


def test_train_transform_shape():
    t = build_transforms(True, 32, {"blur": True, "jpeg": True})
    assert t(Image.new("RGB", (64, 64))).shape == (3, 32, 32)


def test_eval_transform_is_deterministic():
    t = build_transforms(False, 32)
    img = Image.new("RGB", (64, 64), (10, 200, 30))
    assert torch.equal(t(img), t(img))


def test_dataset_missing_file(tmp_path):
    ds = FaceCropDataset(_df(tmp_path, missing=True), tmp_path, 1.5, build_transforms(False, 32))
    with pytest.raises(FileNotFoundError, match="f000009"):
        ds[0]
