"""CLIP model wrapper for scoring frames against a text prompt."""

from typing import List, Optional

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

"""
model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = Image.open(requests.get(url, stream=True).raw)

inputs = processor(text=["a photo of a cat", "a photo of a dog"], images=image, return_tensors="pt", padding=True)

outputs = model(**inputs)
logits_per_image = outputs.logits_per_image # this is the image-text similarity score
probs = logits_per_image.softmax(dim=1)
"""


class ClipMatcher:
    """Computes cosine similarity between a text prompt and video frames using CLIP."""

    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model: Optional[CLIPModel] = None
        self._processor: Optional[CLIPProcessor] = None

    def _load(self) -> None:
        """Lazily load the CLIP model and processor."""
        if self._model is None or self._processor is None:
            self._processor = CLIPProcessor.from_pretrained(self.model_name)
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device).to(self.device)
            self._model.eval()

    def score_frames(
        self,
        prompt: str,
        images: List[Image.Image],
        batch_size: int = 16,
    ) -> List[float]:
        """Score each image against the text prompt using normalized CLIP embeddings.

        Args:
            prompt: Natural-language query.
            images: List of RGB PIL images.
            batch_size: Number of images to process per batch.

        Returns:
            Cosine similarity scores aligned with ``images``.
        """
        if not images:
            return []

        self._load()
        assert self._processor is not None and self._model is not None

        with torch.no_grad():
            inputs = self._processor(text=[prompt], images=images, return_tensors="pt", padding=True).to(self.device)

            outputs = self._model(**inputs)
    
            logits_per_text = outputs.logits_per_text
            similarity = logits_per_text.softmax(dim=1)
            similarity = similarity.detach().cpu().tolist()

        return similarity
