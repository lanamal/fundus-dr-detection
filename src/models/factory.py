import timm
import torch.nn as nn


def build_model(
    model_name: str,
    num_classes: int = 5,
    pretrained: bool = True,
    drop_rate: float = 0.2,
) -> nn.Module:
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model