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

## Zero-shot VisDrone evaluation

Use `--holdout-ids` with `--model msfad` to train with a shared box regressor.
For example, hold out bicycle (3) and bus (9):

```powershell
python train.py --model msfad --holdout-ids 3 9 --out-dir outputs/msfad_zero_shot
python test.py --weights outputs/msfad_zero_shot/best.pth --split val --zero-shot
python boxed.py --weights outputs/msfad_zero_shot/best.pth --image test1.jpg --prompts "a bicycle" "a bus"
```

The RPN and RoI head exclude held-out objects from positive matching and
ignore background candidates substantially covered by a held-out box. The
ResNet backbone uses ImageNet initialization and the detection layers start
without COCO detection weights. Training selects checkpoints using seen-class
validation mAP. Zero-shot evaluation adds the held-out prompts, runs seen
and unseen classes together, and reports AP for each group separately. Use
`--prompt "3=a bicycle"` on `test.py` to override a category's default wording.
