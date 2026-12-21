"""SigLIP 2 wrapper: turn images and words into "meaning codes" (unit-length embeddings).

Similar meaning -> similar direction, so cosine similarity (a dot product of unit vectors)
says how well a word matches an image.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from labels import STRUCTURE_LABELS  # noqa: F401  (re-exported for index_scan.py)

DEFAULT_MODEL = "google/siglip2-base-patch16-224"
# Averaging a few phrasings ("prompt ensembling") makes text queries more robust.
TEMPLATES = ["a photo of a {}.", "a {} in a room.", "{}"]
# Small vocabulary used to give each 3D object a human-readable guess.
VOCABULARY = [
    "chair", "table", "desk", "sofa", "bed", "pillow", "lamp", "plant", "book", "bookshelf",
    "laptop", "monitor", "keyboard", "phone", "charger", "cable", "cup", "mug", "bottle",
    "bag", "backpack", "box", "cube", "ball", "shoe", "clothes", "towel", "door", "window",
    "floor", "wall", "rug", "curtain", "cabinet", "shelf", "picture frame", "clock", "fan",
    "red cube", "blue box", "green ball", "yellow cube",
    "purple box", "orange ball", "white ball",
]


class Siglip:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_name, dtype=self.dtype).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.logit_scale = float(self.model.logit_scale.detach().exp())
        self.logit_bias = float(self.model.logit_bias.detach())

    @staticmethod
    def _normalize(x) -> np.ndarray:
        # transformers >= 5 returns a model output object; older versions a plain tensor
        if not isinstance(x, torch.Tensor):
            x = x.pooler_output
        return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()

    @torch.inference_mode()
    def embed_images(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            inputs = self.processor(images=images[i:i + batch_size], return_tensors="pt")
            inputs = inputs.to(self.device, self.dtype)
            out.append(self._normalize(self.model.get_image_features(**inputs)))
        dim = self.model.config.vision_config.hidden_size
        return np.concatenate(out) if out else np.zeros((0, dim), np.float32)

    @torch.inference_mode()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, padding="max_length", max_length=64,
                                return_tensors="pt").to(self.device)
        return self._normalize(self.model.get_text_features(**inputs))

    def embed_query(self, query: str) -> np.ndarray:
        """One unit vector for a search query, averaged over a few phrasings."""
        vecs = self.embed_texts([t.format(query) for t in TEMPLATES])
        mean = vecs.mean(axis=0)
        return mean / np.linalg.norm(mean)

    def probability(self, cosine: np.ndarray) -> np.ndarray:
        """SigLIP's own match probability: sigmoid(scale * cosine + bias)."""
        return 1 / (1 + np.exp(-(self.logit_scale * cosine + self.logit_bias)))
