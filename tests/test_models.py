"""모델 3종 테스트 (사전학습 가중치 다운로드 없이 pretrained=False)."""

import pytest
import torch

from facecheck.models import MODEL_NAMES, build_model, count_trainable


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_forward_shape(name):
    m = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 224, 224)).shape == (2, 1)


def test_finetune_head_freezes_backbone():
    full = count_trainable(build_model("resnet18", pretrained=False, finetune="full"))
    head = count_trainable(build_model("resnet18", pretrained=False, finetune="head"))
    last = count_trainable(build_model("resnet18", pretrained=False, finetune="last"))
    assert head == 513 and head < last < full


def test_mobilenet_finetune_levels():
    full = count_trainable(build_model("mobilenet_v3_small", pretrained=False, finetune="full"))
    head = count_trainable(build_model("mobilenet_v3_small", pretrained=False, finetune="head"))
    last = count_trainable(build_model("mobilenet_v3_small", pretrained=False, finetune="last"))
    assert head < last < full


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vit", pretrained=False)


def test_unknown_finetune():
    with pytest.raises(ValueError):
        build_model("resnet18", pretrained=False, finetune="half")
