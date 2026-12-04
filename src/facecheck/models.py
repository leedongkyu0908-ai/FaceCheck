"""분류 모델 3종: 자체 CNN(기준), MobileNetV3-Small, ResNet18 (사전학습 비교).

모든 모델은 로짓 1개를 출력한다 (sigmoid = spoof 확률).
finetune: full(전체) / head(분류기만) / last(마지막 블록 + 분류기) — 파인튜닝 범위 실험용.
"""

from __future__ import annotations

from torch import nn
from torchvision import models as tvm

MODEL_NAMES = ("cnn", "mobilenet_v3_small", "resnet18")
FINETUNE_MODES = ("full", "head", "last")


class SimpleCNN(nn.Module):
    """자체 설계 기준 모델: Conv-BN-ReLU-MaxPool 블록 4개 → GAP → Dropout → Linear."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 3
        for c in channels:
            layers += [nn.Conv2d(c_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, 1))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def _freeze_except(model: nn.Module, trainable: list[nn.Module]) -> None:
    """trainable에 든 모듈만 학습하고 나머지 파라미터는 고정한다."""
    for p in model.parameters():
        p.requires_grad = False
    for m in trainable:
        for p in m.parameters():
            p.requires_grad = True


def build_model(name: str, pretrained: bool = True, finetune: str = "full") -> nn.Module:
    """이름으로 모델을 만든다. 사전학습 가중치는 첫 실행 때 torchvision이 내려받는다."""
    if finetune not in FINETUNE_MODES:
        raise ValueError(f"알 수 없는 finetune: {finetune} (가능: {FINETUNE_MODES})")
    if name == "cnn":
        return SimpleCNN()  # 사전학습 없음 → pretrained/finetune 무시
    if name == "mobilenet_v3_small":
        weights = tvm.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = tvm.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
        if finetune == "head":
            _freeze_except(model, [model.classifier])
        elif finetune == "last":
            _freeze_except(model, [model.features[-3:], model.classifier])
        return model
    if name == "resnet18":
        weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        if finetune == "head":
            _freeze_except(model, [model.fc])
        elif finetune == "last":
            _freeze_except(model, [model.layer4, model.fc])
        return model
    raise ValueError(f"알 수 없는 모델: {name} (가능: {MODEL_NAMES})")


def count_trainable(model: nn.Module) -> int:
    """학습되는(requires_grad) 파라미터 수."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
