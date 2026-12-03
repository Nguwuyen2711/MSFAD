import torch
import torch.nn.functional as F
from torch import nn

from .clip_encoder import TEXT_EMBED_DIM


class FCASPredictor(nn.Module):
    """Use cosine similarities as class logits and predict separate box deltas."""

    def __init__(self, in_features, num_classes, class_agnostic=False):
        super().__init__()
        self.projection = nn.Linear(in_features, TEXT_EMBED_DIM, bias=False)
        self.class_agnostic = class_agnostic
        self.bbox_pred = nn.Linear(in_features, 4 if class_agnostic else 4 * num_classes)
        self.register_buffer("text_embeddings", torch.zeros(num_classes, TEXT_EMBED_DIM))

    @torch.no_grad()
    def set_text_embeddings(self, embeddings):
        if embeddings.ndim != 2 or embeddings.shape[1] != TEXT_EMBED_DIM or embeddings.shape[0] < 2:
            raise ValueError("expected a background embedding followed by foreground embeddings")
        if not self.class_agnostic and embeddings.shape != self.text_embeddings.shape:
            raise ValueError("changing the vocabulary requires class-agnostic box regression")
        self.text_embeddings = embeddings.to(self.text_embeddings)

    def forward(self, features):
        projected = F.normalize(self.projection(features).float(), dim=-1)
        class_logits = projected @ self.text_embeddings.T
        return class_logits.float(), self.bbox_pred(features)
