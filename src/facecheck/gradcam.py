"""Grad-CAM: 모델이 판정할 때 크롭의 어느 부분을 근거로 삼았는지 히트맵으로 보여 준다.

- 모델 출력은 로짓 1개(sigmoid = spoof 확률)다. spoof 쪽 근거는 +로짓, real 쪽 근거는 -로짓의 기울기로 계산한다.
- 대상 층: MobileNetV3 = 마지막 특징 블록, ResNet18 = layer4, 자체 CNN = 마지막 ReLU (모두 공간 정보가 남은 마지막 층).
- face_ratio: 히트맵 질량 중 가운데 얼굴 박스 안에 든 비율. 크롭은 얼굴 박스 × crop_scale 정사각형이라
  얼굴 박스는 가운데 (1/crop_scale)² 면적이다. 이 값이 면적 비율보다 크면 테두리·배경보다 얼굴을 더 본다는 뜻이다.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import models as tvm


def target_layer(model: nn.Module) -> nn.Module:
    """모델 종류별 Grad-CAM 대상 층."""
    if isinstance(model, tvm.MobileNetV3):
        return model.features[-1]
    if isinstance(model, tvm.ResNet):
        return model.layer4
    if hasattr(model, "features") and isinstance(model.features, nn.Sequential):  # SimpleCNN: [..., ReLU, MaxPool]
        return model.features[-2]
    raise ValueError(f"Grad-CAM 대상 층을 모르는 모델입니다: {type(model).__name__}")


def grad_cam(model: nn.Module, x: torch.Tensor, sign: torch.Tensor | float = 1.0) -> np.ndarray:
    """입력 배치 x [B,3,H,W]의 Grad-CAM [B,H,W] (각 장 최댓값 1로 정규화, 0~1).

    sign: +1이면 spoof 근거, -1이면 real 근거. 장마다 다르게 주려면 길이 B 텐서.
    모델은 eval 상태여야 한다 (BatchNorm이 배치에 따라 바뀌지 않도록). 파라미터는 바꾸지 않는다.
    """
    layer = target_layer(model)
    store: dict[str, torch.Tensor] = {}

    def hook(_m, _inp, out):
        out.retain_grad()
        store["act"] = out

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)  # 파라미터가 고정돼 있어도 기울기가 흐르게
            logit = model(x).reshape(-1)
            s = torch.as_tensor(sign, dtype=logit.dtype).reshape(-1)
            (logit * s).sum().backward()
            act, grad = store["act"], store["act"].grad
            w = grad.mean(dim=(2, 3), keepdim=True)  # 채널별 중요도 = 기울기 공간 평균
            cam = F.relu((w * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
    cam = cam.detach().cpu().numpy()
    peak = cam.reshape(len(cam), -1).max(axis=1).reshape(-1, 1, 1)
    return np.where(peak > 0, cam / np.maximum(peak, 1e-12), 0.0).astype(np.float32)


def face_ratio(cam: np.ndarray, crop_scale: float) -> float:
    """히트맵 질량 중 가운데 얼굴 박스(크롭 한 변의 1/crop_scale) 안의 비율. 히트맵이 0이면 nan."""
    h, w = cam.shape
    fw, fh = w / crop_scale, h / crop_scale
    x0, y0 = int(round((w - fw) / 2)), int(round((h - fh) / 2))
    inside = cam[y0:y0 + int(round(fh)), x0:x0 + int(round(fw))].sum()
    total = cam.sum()
    return float(inside / total) if total > 0 else float("nan")


def face_area(crop_scale: float) -> float:
    """히트맵이 고르게 퍼졌을 때의 face_ratio (= 얼굴 박스 면적 비율). 비교 기준선."""
    return 1.0 / crop_scale ** 2


def overlay(img: Image.Image, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """RGB 크롭 위에 히트맵(빨강 = 판정에 크게 작용)을 겹친 RGB 배열."""
    rgb = np.asarray(img.convert("RGB"))
    heat = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    color = cv2.applyColorMap(np.uint8(255 * np.clip(heat, 0, 1)), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8(np.clip((1 - alpha) * rgb + alpha * color, 0, 255))
