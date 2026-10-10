import torch
from models.msqm.msqm import MSQM, SCALES

torch.manual_seed(0)
R, d = 64, 256
tokens = {s: torch.randn(R, 49, d) for s in SCALES}

model = MSQM(dim=d, num_queries=1, select_mode="soft").eval()
with torch.no_grad():
    a_opt, w = model(tokens)
print("a_opt:", tuple(a_opt.shape), "| weights:", tuple(w.shape),
      "| sum to 1:", torch.allclose(w.sum(1), torch.ones(R)))
print("params:", sum(p.numel() for p in model.parameters()))

# the three offices must NOT share weights
pS = next(model.blocks["S"].parameters())
pM = next(model.blocks["M"].parameters())
print("offices independent:", pS.data_ptr() != pM.data_ptr() and not torch.allclose(pS, pM))

# gradients reach every office under soft selection (queries and blocks)
model.train()
a_opt, w = model(tokens)
a_opt.sum().backward()
for s in SCALES:
    print(s, "queries grad:", model.queries[s].embed.grad.abs().sum().item() > 0,
          "| block grad:", any(p.grad is not None and p.grad.abs().sum() > 0
                               for p in model.blocks[s].parameters()))

# other settings still work
for n, mode in ((3, "soft"), (1, "hard")):
    m = MSQM(dim=d, num_queries=n, select_mode=mode).eval()
    with torch.no_grad():
        o, ww = m(tokens)
    print(f"N={n}, {mode}:", tuple(o.shape), tuple(ww.shape))