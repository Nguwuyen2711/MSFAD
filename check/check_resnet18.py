
import torch
import yaml

from models.msfad import build_model

with open("configs/msfad.yaml") as f:
    cfg = yaml.safe_load(f)

cfg["backbone"] = "resnet18"

# First test does not download weights.
model = build_model(
    cfg,
    name="msqm",
    pretrained=False
).eval()

print("FPN channels:", model.backbone.out_channels)

x = torch.rand(3, 256, 256)

with torch.inference_mode():
    predictions = model([x])

print("Boxes:", predictions[0]["boxes"].shape)
print("Scores:", predictions[0]["scores"].shape)
print("Labels:", predictions[0]["labels"].shape)

params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {params / 1e6:.2f}M")

print("ResNet-18 MSQM forward pass succeeded")
