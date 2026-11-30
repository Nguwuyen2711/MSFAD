## MSFAD with MobileCLIP-S2

Install the extra training dependencies with `python -m pip install open_clip_torch timm`.
Start a separate run to keep the existing checkpoints:

```powershell
python train.py --model msfad --out-dir outputs_msfad
python test.py --weights outputs_msfad/best.pth --split val
```

The first training run downloads MobileCLIP-S2's DataCompDR weights. FCAS
uses fixed text embeddings for the VisDrone classes and a background prompt.
The detector checkpoint stores those embeddings, so evaluation can load it
without downloading MobileCLIP. The RoI loss averages IoU loss over positive
proposals. Smooth L1 sums decoded center and size errors within each positive
proposal and averages across positive proposals. This normalization adapts
the paper's summed loss to batches with varying numbers of positive proposals.
KL and cross entropy are averaged over sampled proposals, including background.
The regression terms use weight 0.7 and the classification terms use weight
0.5. The training objective also includes the Faster R-CNN proposal losses.
