import json
import sys
from pathlib import Path

h = json.loads(Path(sys.argv[1]).read_text())

print(f"{'ep':>3} {'loss':>7} {'mAP50':>7} {'mAP':>7} {'APs':>7} {'APm':>7} {'APl':>7}")
for r in h:
    print(f"{r['epoch']:>3} {r['train_loss']:>7.3f} {r['map_50']:>7.3f} {r['map']:>7.3f} "
          f"{r['map_small']:>7.3f} {r['map_medium']:>7.3f} {r['map_large']:>7.3f}")

best = max(h, key=lambda r: r["map"])
print("\nbest epoch:", best["epoch"], "| val mAP:", round(best["map"], 4))
print("per-class AP at the best epoch:")
for k, v in best["per_class"].items():
    print(f"  {k:16s} {v:.3f}")