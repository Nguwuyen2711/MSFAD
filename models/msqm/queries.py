import torch
from torch import nn


class ScaleQueries(nn.Module):
    """The detective's question cards for ONE scale.
    num_queries cards of size dim, randomly initialised, learned during training."""

    def __init__(self, num_queries=1, dim=256):
        super().__init__()
        self.embed = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        #nn.Parameter makes the tensor learnable during training
        #randn is to start the query randomly
        #embed 2 and 4 -> (2,4)

    def forward(self, batch_size):
        # SAME CARDS for every proposal: (num_queries, dim) -> (R, num_queries, dim)
        return self.embed.unsqueeze(0).expand(batch_size, -1, -1)