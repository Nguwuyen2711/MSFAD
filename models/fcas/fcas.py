import torch
import torch.nn.functional as F
from torch import nn

from .clip_encoder import TEXT_EMBED_DIM


class FCASPredictor(nn.Module):
    """Use cosine similarities as class logits and predict separate box deltas."""

    def __init__(self, in_features, num_classes):
        super().__init__()
        self.projection = nn.Linear(in_features, TEXT_EMBED_DIM, bias=False)
        self.bbox_pred = nn.Linear(in_features, 4 * num_classes)
        self.register_buffer("text_embeddings", torch.zeros(num_classes, TEXT_EMBED_DIM))

    def forward(self, features):
        projected = F.normalize(self.projection(features).float(), dim=-1)
        class_logits = projected @ self.text_embeddings.T
        return class_logits.float(), self.bbox_pred(features)
