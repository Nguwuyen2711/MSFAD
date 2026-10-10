import torch
from torch import nn


def sine_pos_encoding_2d(h, w, dim=256, temperature=10000.0):
    """Fixed 2D sine/cosine 'seat numbers' for an h x w grid.
    Returns (h*w, dim). Row-major order, matching tensor.flatten(2) on (C, h, w)."""
    assert dim % 4 == 0, "dim must be divisible by 4 (half for rows, half for columns)"
    pos_dim = dim // 2                                    # half for y, half for x
    y = torch.arange(h, dtype=torch.float32).unsqueeze(1).expand(h, w) #flattening
    x = torch.arange(w, dtype=torch.float32).unsqueeze(0).expand(h, w)
    freq = temperature ** (torch.arange(0, pos_dim, 2, dtype=torch.float32) / pos_dim)

    def encode(p):                                        # p: (h, w) positions
        p = p.reshape(-1, 1) / freq                       # (h*w, pos_dim/2)
        return torch.cat([p.sin(), p.cos()], dim=1)       # (h*w, pos_dim)

    return torch.cat([encode(y), encode(x)], dim=1)       # (h*w, dim)


class PosEncoding2D(nn.Module):
    """Holds the fixed encoding as a buffer (moves with .to(device), never trained)."""

    def __init__(self, h=7, w=7, dim=256):
        super().__init__()
        self.register_buffer("pe", sine_pos_encoding_2d(h, w, dim).unsqueeze(0))  # (1, h*w, dim)

    def forward(self):
        return self.pe