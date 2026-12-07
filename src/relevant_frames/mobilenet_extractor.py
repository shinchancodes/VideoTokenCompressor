"""MobileNet feature extraction wrapper for video frames."""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms


_MOBILENET_REGISTRY: Dict[str, Tuple[Callable[..., torch.nn.Module], object]] = {
    "mobilenet_v3_large": (
        models.mobilenet_v3_large,
        models.MobileNet_V3_Large_Weights.DEFAULT,
    ),
    "mobilenet_v3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT,
    ),
    "mobilenet_v2": (
        models.mobilenet_v2,
        models.MobileNet_V2_Weights.DEFAULT,
    ),
}


def _default_imagenet_transform() -> transforms.Compose:
    """Return standard ImageNet preprocessing transforms for offline initialization."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


class MobileNetFeatureExtractor:
    """Extracts per-frame embeddings by average-pooling MobileNet feature maps."""

    def __init__(
        self,
        model_name: str = "mobilenet_v3_large",
        device: Optional[str] = None,
        pretrained: bool = True,
    ) -> None:
        if model_name not in _MOBILENET_REGISTRY:
            supported = ", ".join(sorted(_MOBILENET_REGISTRY))
            raise ValueError(
                f"Unsupported MobileNet model {model_name!r}. Choose from: {supported}."
            )

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pretrained = pretrained
        self._model: Optional[torch.nn.Module] = None
        self._transform: Optional[Callable[[Image.Image], torch.Tensor]] = None

    def _load(self) -> None:
        """Lazily load the MobileNet backbone and preprocessing transform."""
        if self._model is not None and self._transform is not None:
            return

        builder, default_weights = _MOBILENET_REGISTRY[self.model_name]
        weights = default_weights if self.pretrained else None
        model = builder(weights=weights).to(self.device)
        model.eval()

        self._model = model
        self._transform = (
            default_weights.transforms()
            if self.pretrained
            else _default_imagenet_transform()
        )

    def extract_features(
        self,
        images: List[Image.Image],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Compute CLS-like embeddings by average pooling MobileNet feature maps.

        Args:
            images: List of RGB PIL images.
            batch_size: Number of images to process per forward pass.

        Returns:
            A ``(N, D)`` float32 NumPy array of pooled feature vectors.

        Raises:
            ValueError: If ``batch_size`` is not positive.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if not images:
            return np.empty((0, 0), dtype=np.float32)

        self._load()
        assert self._model is not None and self._transform is not None

        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                batch_images = images[start : start + batch_size]
                batch_tensor = torch.stack(
                    [self._transform(img.convert("RGB")) for img in batch_images]
                ).to(self.device)

                feature_map = self._model.features(batch_tensor)
                cls_tokens = feature_map.mean(dim=(2, 3))
                chunks.append(cls_tokens.detach().cpu().numpy().astype(np.float32))

        return np.vstack(chunks)
