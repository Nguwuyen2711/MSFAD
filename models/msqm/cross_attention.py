import torch
from torch import nn


class DecoderBlock(nn.Module):
    """One 'inspector' step from Figure 2:
    self-attention -> Add&Norm -> cross-attention -> Add&Norm -> FFN -> Add&Norm.
    The final Linear of Figure 2 is added in msqm.py."""

    def __init__(self, dim=256, num_heads=8, ffn_dim=1024, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        #dim = 256, heads = 8 -> 32 number subspace (one may looks for edges, the other one looks for feature)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        #LayerNorm rescales each vector to a steady range, which keeps training stable.
        self.drop = nn.Dropout(dropout)

    def forward(self, queries, tokens, pos):
        """
        queries: (R, N, d)   learned query identities (DETR's 'query_pos'): they 'steer' attention only
        tokens:  (R, 49, d)  the 7x7 patch of one scale
        pos:     (1, 49, d)  fixed 2D positional encoding
        returns: (R, N, d)   built entirely from image content
        """
        tgt = torch.zeros_like(queries)                    # the stream starts SILENT
        # 1) queries compare notes (identity on queries/keys, content on values)
        qk = tgt + queries
        tgt = self.norm1(tgt + self.drop(self.self_attn(qk, qk, tgt, need_weights=False)[0]))
        # 2) read the tiles: the query steers WHERE to look, the stream receives WHAT is found
        # tgt = self.norm2(tgt + self.drop(
        #     self.cross_attn(tgt + queries, tokens + pos, tokens, need_weights=False)[0]))

        tgt = self.norm2(tgt + self.drop(
            self.cross_attn(tgt + queries, tokens + pos, tokens + pos, need_weights=False)[0]))
        # 3) think it over
        tgt = self.norm3(tgt + self.drop(self.ffn(tgt)))
        return tgt