"""Model registry for image classification experiments."""

from torch import nn

from .resnet import Baseblock, ResNet18
from .resnet_cifar_gn import ResNetCIFARGN, build_pfedccg_resnet10_gn
from .smallcnn import SmallCNN


SUPPORTED_MODELS = ("resnet10_gn", "resnet18", "smallcnn")


def validate_model_compatibility(model_name: str, input_channels: int) -> None:
    key = str(model_name).strip().lower()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Supported: {list(SUPPORTED_MODELS)}."
        )
    if key == "resnet10_gn" and int(input_channels) != 3:
        raise ValueError(
            f"Model 'resnet10_gn' requires 3-channel RGB images (got input_channels={input_channels}). "
            "Use 'resnet18' or 'smallcnn' for 1-channel grayscale datasets."
        )


def build_model(model_name: str, num_classes: int, input_channels: int = 3) -> nn.Module:
    key = str(model_name).strip().lower()
    validate_model_compatibility(key, input_channels)
    if key == "resnet10_gn":
        return build_pfedccg_resnet10_gn(num_classes=int(num_classes))
    if key == "resnet18":
        return ResNet18(input_channels=int(input_channels), num_classes=int(num_classes))
    if key == "smallcnn":
        return SmallCNN(input_channels=int(input_channels), num_classes=int(num_classes))
    raise ValueError(f"Unsupported model '{model_name}'.")


__all__ = [
    "SUPPORTED_MODELS",
    "Baseblock",
    "ResNet18",
    "ResNetCIFARGN",
    "SmallCNN",
    "build_pfedccg_resnet10_gn",
    "build_model",
    "validate_model_compatibility",
]


