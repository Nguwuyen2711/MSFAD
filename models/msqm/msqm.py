import torch
from torch import nn

from models.msqm.queries import ScaleQueries
from models.msqm.pos_encoding import PosEncoding2D
from models.msqm.cross_attention import DecoderBlock
from models.msqm.feature_selection import ScaleSelection

SCALES = ("S", "M", "L")


class MSQM(nn.Module):
    """Multi-scale query matching.

    forward(tokens) with tokens = {'S': (R,49,d), 'M': (R,49,d), 'L': (R,49,d)}
    returns:
        a_opt   (R, d)  one feature vector per proposal
        weights (R, 3)  how much each scale (S, M, L) contributed
    """

    def __init__(self, dim=256, num_heads=8, ffn_dim=1024, num_queries=1,
                 select_mode="soft", score="variance", dropout=0.1, grid=7):
        
        super().__init__()
        self.queries = nn.ModuleDict({s: ScaleQueries(num_queries, dim) for s in SCALES})
        self.blocks = nn.ModuleDict(
            {s: DecoderBlock(dim, num_heads, ffn_dim, dropout) for s in SCALES})
        self.out_proj = nn.ModuleDict({s: nn.Linear(dim, dim) for s in SCALES})  # the Linear in Fig. 2
        self.pos = PosEncoding2D(grid, grid, dim)
        self.select = ScaleSelection(dim, select_mode, score)

    def forward(self, tokens):
        R = tokens["S"].shape[0]
        pos = self.pos()
        reports = []
        for s in SCALES:
            q = self.queries[s](R)                          # (R, N, d)
            a = self.blocks[s](q, tokens[s], pos)           # (R, N, d)
            reports.append(self.out_proj[s](a))             # A_S / A_M / A_L
        a_opt, weights = self.select(reports)               # (R, N, d), (R, 3)
        return a_opt.mean(dim=1), weights                   # pool the N queries -> (R, d)