"""Profile MSFAD ResNet-18 inference stages without changing the model implementation.

Run from the MSFAD repository root. Requires the ResNet-18-capable build_model().
"""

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

# Works from the repository root OR from a scripts/check subdirectory.
HERE = Path(__file__).resolve().parent
if (HERE / 'models').is_dir():
    ROOT = HERE
elif (HERE.parent / 'models').is_dir():
    ROOT = HERE.parent
else:
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from models.msfad import build_model


@contextmanager
def stage_labels(model):
    """Temporarily label nested stages; restore even if inference fails."""
    stages = {
        'transform': (model.transform, 'forward'),
        'backbone_fpn': (model.backbone, 'forward'),
        'backbone_resnet18': (model.backbone.body, 'forward'),
        'fpn': (model.backbone.fpn, 'forward'),
        'rpn': (model.rpn, 'forward'),
        'roi_heads': (model.roi_heads, 'forward'),
        'roi_align': (model.roi_heads.box_roi_pool, 'forward'),
        'box_head': (model.roi_heads.box_head, 'forward'),
        'prediction_head': (model.roi_heads.box_predictor, 'forward'),
        'detection_postprocess': (model.roi_heads, 'postprocess_detections'),
        'resize_boxes_to_original': (model.transform, 'postprocess'),
    }
    if hasattr(model.roi_heads.box_head, 'msqm'):
        msqm = model.roi_heads.box_head.msqm
        stages['msqm'] = (msqm, 'forward')
        for scale, block in msqm.blocks.items():
            stages[f'msqm_decoder_{scale}'] = (block, 'forward')

    with ExitStack() as stack:
        for name, (module, method) in stages.items():
            original = getattr(module, method)

            def wrap(fn, label):
                @wraps(fn)
                def call(*args, **kwargs):
                    with record_function('stage/' + label):
                        return fn(*args, **kwargs)
                return call

            stack.enter_context(patch.object(module, method, wrap(original, name)))
        yield


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/msfad.yaml')
    p.add_argument('--weights', help='Trusted ResNet-18 checkpoint from train.py')
    p.add_argument('--random-init', action='store_true', help='Offline architecture timing only')
    p.add_argument('--model', choices=['baseline', 'baseline_randhead', 'msqm'], default=None)
    p.add_argument('--images', nargs='+', default=['test1.jpg'])
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--amp', action='store_true', help='CUDA FP16 autocast')
    p.add_argument('--min-size', type=int)
    p.add_argument('--max-size', type=int)
    p.add_argument('--proposals', type=int, help='RPN post-NMS inference proposal cap')
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--iterations', type=int, default=30)
    p.add_argument('--profile-iterations', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--output', default='outputs/profile_resnet18')
    a = p.parse_args()

    if min(a.iterations, a.profile_iterations, a.threads) < 1 or a.warmup < 0:
        p.error('iterations, profile-iterations and threads must be positive; warmup must be nonnegative')
    if any(v is not None and v <= 0 for v in (a.min_size, a.max_size, a.proposals)):
        p.error('sizes and proposal cap must be positive')
    if a.weights and a.random_init:
        p.error('--weights and --random-init are mutually exclusive')
    if not a.weights and not a.random_init:
        p.error('Supply --weights for trained model, or --random-init for a diagnostic run')
    if a.amp and a.device != 'cuda':
        p.error('--amp requires --device cuda')
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA is unavailable on this machine')

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    device = torch.device(a.device)

    checkpoint = torch.load(a.weights, map_location='cpu', weights_only=False) if a.weights else None
    cfg = dict(checkpoint['cfg']) if checkpoint else yaml.safe_load(Path(a.config).read_text())
    name = a.model or cfg.get('model', 'msqm')
    if checkpoint and a.model and a.model != cfg.get('model', 'baseline'):
        p.error('--model must match the checkpoint architecture')

    # A checkpoint from the updated train.py should record the backbone.
    # Do not silently reconstruct ResNet-50 if it is missing.
    if checkpoint and cfg.get('backbone') != 'resnet18':
        p.error(f"Checkpoint cfg['backbone'] must be 'resnet18', found {cfg.get('backbone')!r}")
    cfg['backbone'] = 'resnet18'

    if a.min_size is not None:
        cfg['min_size'] = a.min_size
    if a.max_size is not None:
        cfg['max_size'] = a.max_size

    # The project loader already supports pretrained=False; no patch needed.
    # This also avoids downloading pretrained weights while reconstructing checkpoint.
    model = build_model(cfg, name=name, pretrained=False)
    if checkpoint:
        model.load_state_dict(checkpoint['model'], strict=True)
    if a.proposals:
        model.rpn._post_nms_top_n['testing'] = a.proposals
    model.to(device).eval()

    images = []
    for path in a.images:
        with Image.open(path) as image:
            images.append(to_tensor(image.convert('RGB')).to(device))

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def infer():
        ctx = torch.autocast('cuda', dtype=torch.float16) if a.amp else nullcontext()
        with ctx:
            return model(images)

    with torch.inference_mode():
        for _ in range(a.warmup):
            infer()
        sync()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        times = []
        for _ in range(a.iterations):
            sync()
            start = time.perf_counter()
            prediction = infer()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None

        proposal_counts = []

        def count_proposals(module, args):
            proposal_counts.append([len(boxes) for boxes in args[1]])

        handle = model.roi_heads.box_roi_pool.register_forward_pre_hook(count_proposals)
        try:
            infer()
            sync()
        finally:
            handle.remove()

        activities = [ProfilerActivity.CPU]
        if device.type == 'cuda':
            activities.append(ProfilerActivity.CUDA)
        with stage_labels(model), profile(
            activities=activities, record_shapes=True, profile_memory=True
        ) as prof:
            for _ in range(a.profile_iterations):
                with record_function('stage/inference'):
                    infer()
                prof.step()
            sync()

    events = prof.key_averages()
    sort_key = 'self_cuda_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
    table = events.table(sort_by=sort_key, row_limit=40)
    (out / 'operators.txt').write_text(table, encoding='utf-8')

    stages = []
    for event in events:
        if event.key.startswith('stage/'):
            stages.append({
                'stage': event.key.removeprefix('stage/'),
                'calls': event.count,
                'cpu_total_ms_per_inference': event.cpu_time_total / 1000 / a.profile_iterations,
                'device_total_ms_per_inference': (
                    (event.device_time_total if hasattr(event, 'device_time_total') else event.cuda_time_total)
                    / 1000 / a.profile_iterations
                ) if device.type == 'cuda' else None,
            })

    report = {
        'model': name,
        'backbone': 'resnet18',
        'device': str(device),
        'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'precision': 'fp16_autocast' if a.amp else 'fp32',
        'weights': str(a.weights) if a.weights else 'random',
        'config': cfg,
        'arguments': vars(a),
        'input_shapes': [list(im.shape) for im in images],
        'rpn_post_nms_cap': model.rpn.post_nms_top_n(),
        'actual_proposals_per_image': proposal_counts[0] if proposal_counts else [],
        'final_detections_per_image': [len(pred['boxes']) for pred in prediction],
        'latency_ms': {
            'mean': statistics.mean(times),
            'p50': percentile(times, .5),
            'p95': percentile(times, .95),
            'samples': times,
        },
        'peak_cuda_allocated_bytes': peak,
        'stages': stages,
        'notes': [
            'Latency excludes image decoding, transfer and model loading.',
            'Stage timings are from an instrumented profiling run.',
            'Stage times are inclusive and nested; do not sum parent and child times.',
            'CPU stage time is profiling time, not CPU utilization percentage.',
            'Repeated input batch is not a dataset-level benchmark.',
        ],
    }
    (out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (out / 'stages.txt').write_text(json.dumps(stages, indent=2), encoding='utf-8')
    prof.export_chrome_trace(str(out / 'trace.json'))

    print(table)
    print('Inclusive stage times per profiled inference (ms; nested, do not sum):')
    for stage in stages:
        cuda = stage['device_total_ms_per_inference']
        device_text = f' | CUDA work {cuda:.3f}' if cuda is not None else ''
        print(f"  {stage['stage']:28s} CPU {stage['cpu_total_ms_per_inference']:.3f}{device_text}")
    print('Latency (ms):', {k: round(v, 3) for k, v in report['latency_ms'].items() if k != 'samples'})
    print('FPS:', round(1000 / report['latency_ms']['mean'], 3))
    print('Proposals per image:', report['actual_proposals_per_image'])
    print('Saved:', out.resolve())


if __name__ == '__main__':
    main()
