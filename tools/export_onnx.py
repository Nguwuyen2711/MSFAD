import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.msfad import build_model


class ExportDetector(nn.Module):
    """Batch size 1; return tensors instead of a list of dictionaries."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        prediction = self.detector([images[0]])[0]
        return (
            prediction["boxes"],
            prediction["labels"],
            prediction["scores"],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    metadata_path = output.with_suffix(".validation.json")

    if output.exists() or metadata_path.exists():
        raise FileExistsError(
            "Output already exists. Choose a new filename."
        )
    output.parent.mkdir(parents=True, exist_ok=True)

    # Load only checkpoints you trust.
    checkpoint = torch.load(
        args.weights,
        map_location="cpu",
        weights_only=False,
    )
    cfg = dict(checkpoint["cfg"])

    # This exporter targets STANDARD ResNet-50 + MSQM.
    # Clear stale narrowing settings from older checkpoints.
    cfg["backbone"] = "resnet50"
    cfg["c4"] = None
    cfg["c5"] = None
    cfg["blocks"] = [6, 3]

    saved_model = cfg.get("model", "msqm")
    if saved_model != "msqm":
        raise ValueError(
            f"Checkpoint says model={saved_model!r}; "
            "this script targets MSQM."
        )

    print("Building standard ResNet-50 + MSQM...", flush=True)
    detector = build_model(cfg, "msqm", pretrained=False)
    detector.load_state_dict(checkpoint["model"], strict=True)
    detector.cpu().eval()

    wrapper = ExportDetector(detector).eval()

    # RGB, float32, [0, 1]. Detector performs its own resize/normalize.
    with Image.open(args.image) as image:
        sample = to_tensor(image.convert("RGB")).unsqueeze(0)

    print("Fixed ONNX input shape:", tuple(sample.shape), flush=True)

    # Avoid PyTorch's inference-only native attention fast path,
    # which can be problematic for legacy ONNX export.
    original_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)

    try:
        with torch.no_grad():
            print("Exporting ONNX...", flush=True)

            torch.onnx.export(
                wrapper,
                (sample,),
                str(output),
                export_params=True,
                opset_version=17,
                dynamo=False,
                do_constant_folding=True,
                input_names=["images"],
                output_names=["boxes", "labels", "scores"],
                # Input size is fixed. Detection count may vary.
                dynamic_axes={
                    "boxes": {0: "num_detections"},
                    "labels": {0: "num_detections"},
                    "scores": {0: "num_detections"},
                },
            )

            print("Checking ONNX graph...", flush=True)
            onnx.checker.check_model(str(output))

            print("Checking ONNX Runtime predictions...", flush=True)
            session = ort.InferenceSession(
                str(output),
                providers=["CPUExecutionProvider"],
            )

            checks = []

            # Two basic checks; broader dataset validation is still needed.
            examples = [
                ("original", sample),
                ("horizontal_flip", sample.flip(-1).contiguous()),
            ]

            for name, tensor in examples:
                reference = [
                    value.cpu().numpy() for value in wrapper(tensor)
                ]
                actual = session.run(
                    ["boxes", "labels", "scores"],
                    {"images": tensor.numpy()},
                )

                ref_boxes, ref_labels, ref_scores = reference
                boxes, labels, scores = actual

                if any(
                    expected.shape != observed.shape
                    for expected, observed in zip(reference, actual)
                ):
                    raise RuntimeError(
                        f"{name}: prediction shapes differ. "
                        f"PyTorch={[x.shape for x in reference]}, "
                        f"ONNX={[x.shape for x in actual]}. "
                        "Export exists, but prediction validation failed."
                    )

                np.testing.assert_array_equal(labels, ref_labels)
                np.testing.assert_allclose(
                    boxes, ref_boxes, rtol=1e-4, atol=0.1
                )
                np.testing.assert_allclose(
                    scores, ref_scores, rtol=1e-3, atol=1e-4
                )

                checks.append({
                    "image": name,
                    "detections": int(len(labels)),
                    "passed": True,
                })
                print(
                    f"  {name}: passed, {len(labels)} detections",
                    flush=True,
                )

    finally:
        torch.backends.mha.set_fastpath_enabled(original_fastpath)

    metadata = {
        "checkpoint": str(args.weights),
        "input_shape": list(sample.shape),
        "input_format": "NCHW RGB float32 in [0, 1]",
        "batch_size": 1,
        "opset": 17,
        "config": cfg,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "checks": checks,
        "notes": [
            "Includes detector resizing, normalization and postprocessing.",
            "Output boxes use coordinates of the supplied input image.",
            "Two-image numerical checks are not a full accuracy evaluation.",
            "TensorRT compatibility and Jetson performance are untested.",
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("ONNX saved:", output.resolve())
    print("Validation saved:", metadata_path.resolve())


if __name__ == "__main__":
    main()