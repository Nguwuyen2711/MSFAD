import torch
from models.msqm.queries import ScaleQueries
from models.msqm.pos_encoding import PosEncoding2D
from models.msqm.cross_attention import DecoderBlock

torch.manual_seed(0)
R, d = 64, 256
block = DecoderBlock(d, 8, 1024).eval()
pos = PosEncoding2D(7, 7, d)()
tokens = torch.randn(R, 49, d)

with torch.no_grad():
    for N in (1, 3):
        out = block(ScaleQueries(N, d)(R), tokens, pos)
        print(f"N={N}:", tuple(out.shape))

    # does the block notice WHERE a tile is? shuffle tiles, keep seat numbers in place
    q = ScaleQueries(1, d)(R)
    perm = torch.randperm(49)
    zero = torch.zeros_like(pos)
    a, b = block(q, tokens, zero), block(q, tokens[:, perm], zero)
    print("no pos  -> shuffled tiles give same output:", torch.allclose(a, b, atol=1e-5))
    a, b = block(q, tokens, pos), block(q, tokens[:, perm], pos)
    print("with pos -> shuffled tiles give same output:", torch.allclose(a, b, atol=1e-5))

# do gradients reach the learnable queries?
block.train()
qs = ScaleQueries(1, d)
block(qs(R), tokens, pos).sum().backward()
print("queries get gradient:", qs.embed.grad.abs().sum().item() > 0)
print("params in one block:", sum(p.numel() for p in block.parameters()))