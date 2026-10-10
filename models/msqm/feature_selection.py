import torch
from torch import nn


class ScaleSelection(nn.Module):
    """The supervisor. Scores each scale's report, then picks (hard) or blends (soft).

    feats: list of 3 tensors [A_S, A_M, A_L], each (R, N, d)
    returns: a_opt (R, N, d), weights (R, 3) in the order of feats
    """

    def __init__(self, dim=256, mode="soft", score="variance"):
        super().__init__()
        assert mode in ("soft", "hard")
        assert score in ("variance", "learned")
        self.mode, self.score = mode, score
        self.beta = nn.Parameter(torch.tensor(1.0))                 
        #beta is one learnable number
        # sharpness of the choice
        self.gate = nn.Linear(dim, 1) if score == "learned" else None

    def _score(self, a):# a: (R, N, d) -> (R,)
        if self.score == "variance":
            # float32 so log() is safe under mixed precision
            var = a.float().var(dim=-1, unbiased=False).mean(dim=-1)
            return torch.log(var + 1e-6) #1e-6 is to stop log(0)
        return self.gate(a.mean(dim=1)).squeeze(-1).float()

    def forward(self, feats):
        stack = torch.stack(feats, dim=1)                           # (R, 3, N, d)
        scores = torch.stack([self._score(a) for a in feats], dim=1)  # (R, 3)
        logits = self.beta * scores
        if self.mode == "soft":
            w = logits.softmax(dim=1)
        else:
            idx = logits.argmax(dim=1, keepdim=True)
            w = torch.zeros_like(logits).scatter_(1, idx, 1.0)
        a_opt = (w.to(stack.dtype)[:, :, None, None] * stack).sum(dim=1)  # (R, N, d)
        return a_opt, w