"""Profile narrowed ResNet-50 + FPN detection inference."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile, record_function
from torchvision.transforms.functional import to_tensor
import yaml

# This file must be inside the project's tools/ directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.msfad import build_model


@contextmanager
def stage_labels(model):
    """Temporarily label stages without changing their computation."""
    stages = {
        "transform": (model.transform, "forward"),
        "backbone_fpn": (model.backbone, "forward"),
        "backbone_resnet": (model.backbone.body, "forward"),
        "fpn": (model.backbone.fpn, "forward"),
        "rpn": (model.rpn, "forward"),
        "roi_heads": (model.roi_heads, "forward"),
        "roi_align": (model.roi_heads.box_roi_pool, "forward"),
        "box_head": (model.roi_heads.box_head, "forward"),
        "prediction_head": (model.roi_heads.box_predictor, "forward"),
        "detection_postprocess": (
            model.roi_heads,
            "postprocess_detections",
        ),
        "resize_boxes_to_original": (
            model.transform,
            "postprocess",
        ),
    }

    if hasattr(model.roi_heads.box_head, "msqm"):
        msqm = model.roi_heads.box_head.msqm
        stages["msqm"] = (msqm, "forward")
        for scale, block in msqm.blocks.items():
            stages[f"msqm_decoder_{scale}"] = (block, "forward")

    def labeled(function, label):
        @wraps(function)
        def call(*args, **kwargs):
            with record_function(f"stage/{label}"):
                return function(*args, **kwargs)

        return call

    with ExitStack() as stack:
        for name, (module, method) in stages.items():
            original = getattr(module, method)
            stack.enter_context(
                patch.object(module, method, labeled(original, name))
            )
        yield


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (
        ordered[high] - ordered[low]
    ) * (index - low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/msfad_narrow.yaml"
    )
    parser.add_argument(
        "--weights",
        help="Trusted train.py checkpoint; uses its saved configuration",
    )
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument(
        "--model",
        choices=["baseline", "baseline_randhead", "msqm"],
        default=None,
    )
    parser.add_argument(
        "--images", nargs="+", default=["test1.jpg"]
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--max-size", type=int)
    parser.add_argument("--proposals", type=int)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--profile-iterations", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--output", default="outputs/profile/resnet50_pruned"
    )
    args = parser.parse_args()

    if min(
        args.iterations, args.profile_iterations, args.threads
    ) < 1 or args.warmup < 0:
        parser.error(
            "Iterations and threads must be positive; "
            "warmup must be nonnegative"
        )

    if any(
        value is not None and value <= 0
        for value in (
            args.min_size, args.max_size, args.proposals
        )
    ):
        parser.error("Sizes and proposal limit must be positive")

    if args.weights and args.random_init:
        parser.error("--weights and --random-init cannot be combined")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    if args.amp and args.device != "cuda":
        parser.error("--amp requires --device cuda")

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    device = torch.device(args.device)

    checkpoint = None
    if args.weights:
        # Only load checkpoints you trust.
        checkpoint = torch.load(
            args.weights, map_location="cpu", weights_only=False
        )
        cfg = dict(checkpoint["cfg"])
    else:
        cfg = yaml.safe_load(Path(args.config).read_text())

    name = args.model or cfg.get(
        "model", "baseline" if checkpoint else "msqm"
    )

    if (
        checkpoint
        and args.model
        and args.model != cfg.get("model", "baseline")
    ):
        parser.error("--model must match the checkpoint")

    if args.min_size is not None:
        cfg["min_size"] = args.min_size
    if args.max_size is not None:
        cfg["max_size"] = args.max_size

    c4 = cfg.get("c4")
    c5 = cfg.get("c5")
    blocks = cfg.get("blocks", [6, 3])

    if cfg.get("backbone", "resnet50") != "resnet50":
        parser.error("This script requires backbone: resnet50")

    if any(
        not isinstance(c, int) or c <= 0 or c % 128
        for c in (c4, c5)
    ):
        parser.error(
            "Set c4 and c5 to positive multiples of 128 "
            "for the GroupNorm backbone"
        )

    if (
        not isinstance(blocks, (list, tuple))
        or len(blocks) != 2
        or any(not isinstance(n, int) or n < 1 for n in blocks)
    ):
        parser.error("blocks must contain two positive integers")

    print(
        f"Building narrowed ResNet-50: "
        f"C4={c4}, C5={c5}, blocks={blocks}",
        flush=True,
    )

    # Use the actual project builder. Do not replace it with a
    # standard torchvision ResNet-50 through monkey-patching.
    model = build_model(
        cfg,
        name,
        pretrained=not (checkpoint or args.random_init),
    )

    actual_channels = [
        model.backbone.body.layer3[-1].conv3.out_channels,
        model.backbone.body.layer4[-1].conv3.out_channels,
    ]
    actual_blocks = [
        len(model.backbone.body.layer3),
        len(model.backbone.body.layer4),
    ]

    if actual_channels != [c4, c5]:
        raise RuntimeError(
            f"Actual C4/C5={actual_channels}, requested {[c4, c5]}. "
            "Check that load_detector forwards c4 and c5."
        )

    if actual_blocks != list(blocks):
        raise RuntimeError(
            f"Actual block counts={actual_blocks}, requested {blocks}"
        )

    print(
        f"Confirmed C4/C5={actual_channels}; "
        f"FPN channels={model.backbone.out_channels}; "
        f"CPU threads={torch.get_num_threads()}",
        flush=True,
    )

    if checkpoint:
        model.load_state_dict(checkpoint["model"], strict=True)

    if args.proposals is not None:
        model.rpn._post_nms_top_n["testing"] = args.proposals

    model.to(device).eval()

    images = []
    for filename in args.images:
        with Image.open(filename) as image:
            images.append(
                to_tensor(image.convert("RGB")).to(device)
            )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def infer():
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if args.amp else nullcontext()
        )
        with context:
            return model(images)

    with torch.inference_mode():
        print(
            f"Warming up ({args.warmup} iterations)...",
            flush=True,
        )
        for _ in range(args.warmup):
            infer()
        synchronize()

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        print(
            f"Measuring latency ({args.iterations} iterations)...",
            flush=True,
        )
        times = []
        for _ in range(args.iterations):
            synchronize()
            start = time.perf_counter()
            predictions = infer()
            synchronize()
            times.append((time.perf_counter() - start) * 1000)

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            if device.type == "cuda" else None
        )

        # Count proposals separately from the latency measurements.
        proposal_counts = []

        def count_proposals(module, inputs):
            proposal_counts.append(
                [len(boxes) for boxes in inputs[1]]
            )

        handle = (
            model.roi_heads.box_roi_pool
            .register_forward_pre_hook(count_proposals)
        )
        try:
            infer()
            synchronize()
        finally:
            handle.remove()

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        print("Collecting operator trace...", flush=True)
        with stage_labels(model), profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            for _ in range(args.profile_iterations):
                with record_function("stage/inference"):
                    infer()
                profiler.step()
            synchronize()

    events = profiler.key_averages()
    sort_key = (
        "self_cuda_time_total"
        if device.type == "cuda" else "self_cpu_time_total"
    )
    table = events.table(sort_by=sort_key, row_limit=40)
    (output / "operators.txt").write_text(table, encoding="utf-8")

    stages = []
    for event in events:
        if not event.key.startswith("stage/"):
            continue

        cuda_ms = None
        if device.type == "cuda":
            gpu_us = (
                event.device_time_total
                if hasattr(event, "device_time_total")
                else event.cuda_time_total
            )
            cuda_ms = gpu_us / 1000 / args.profile_iterations

        stages.append({
            "stage": event.key.removeprefix("stage/"),
            "calls": event.count,
            "cpu_total_ms_per_inference": (
                event.cpu_time_total
                / 1000
                / args.profile_iterations
            ),
            "device_total_ms_per_inference": cuda_ms,
        })

    report = {
        "model": name,
        "device": str(device),
        "torch": torch.__version__,
        "gpu": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" else None
        ),
        "precision": "fp16_autocast" if args.amp else "fp32",
        "weights": (
            args.weights if args.weights else
            "random" if args.random_init else
            "ImageNet transfer with newly initialized components"
        ),
        "config": cfg,
        "arguments": vars(args),
        "actual_c4_c5": actual_channels,
        "actual_blocks": actual_blocks,
        "cpu_threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "input_shapes": [list(image.shape) for image in images],
        "rpn_post_nms_cap": model.rpn.post_nms_top_n(),
        "actual_proposals_per_image": proposal_counts[0],
        "final_detections_per_image": [
            len(prediction["boxes"]) for prediction in predictions
        ],
        "latency_ms": {
            "mean": statistics.mean(times),
            "p50": percentile(times, 0.50),
            "p95": percentile(times, 0.95),
            "samples": times,
        },
        "peak_cuda_allocated_bytes": peak_memory,
        "stages": stages,
        "notes": [
            "Latency measures model inference on preloaded device tensors.",
            "Image decoding, device transfers and model loading are excluded.",
            "Stage/operator timings come from a separate profiler run.",
            "Stage timings are inclusive and nested; do not sum them.",
            "CUDA stage totals are attributed work, not wall-clock latency.",
            "Repeated images are a timing sample, not an accuracy benchmark.",
        ],
    }

    (output / "summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (output / "stages.txt").write_text(
        json.dumps(stages, indent=2), encoding="utf-8"
    )
    profiler.export_chrome_trace(str(output / "trace.json"))

    print(table)
    print("\nInclusive stage times (ms; nested, do not sum):")
    for stage in stages:
        cpu_ms = stage["cpu_total_ms_per_inference"]
        cuda_ms = stage["device_total_ms_per_inference"]
        line = f"  {stage['stage']:28s} CPU {cpu_ms:.3f}"
        if cuda_ms is not None:
            line += f" | CUDA work {cuda_ms:.3f}"
        print(line)

    print("\nLatency (ms):", {
        key: round(value, 3)
        for key, value in report["latency_ms"].items()
        if key != "samples"
    })
    print("Proposals per image:", proposal_counts[0])
    print("Saved:", output.resolve())


if __name__ == "__main__":
    main()