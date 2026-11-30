"""Compare profiler-counted FLOPs; not a complete detector operation count."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys

import torch
from torch.profiler import profile, ProfilerActivity
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.msfad import build_model


def count_flops(call):
    with profile(activities=[ProfilerActivity.CPU], with_flops=True,
                 record_shapes=True) as prof:
        call()
    events = prof.key_averages()
    counted = {e.key: int(e.flops) for e in events if e.flops}
    uncounted = sorted(e.key for e in events if not e.flops)
    return sum(counted.values()), counted, uncounted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/msfad.yaml')
    p.add_argument('--height', type=int, default=800)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--proposals', type=int, default=100)
    p.add_argument('--threads', type=int, default=2)
    a = p.parse_args()
    if min(a.height, a.width, a.proposals, a.threads) <= 0:
        p.error('sizes, proposals and threads must be positive')
    torch.set_num_threads(a.threads)
    base = yaml.safe_load(Path(a.config).read_text())
    output = Path('outputs/flops') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    rows, details = [], []
    variants = [('resnet50', None, None, (1024, 2048)),
                ('resnet18', None, None, (256, 512)),
                ('resnet50_narrow', 512, 1024, (512, 1024))]
    for label, c4, c5, expected in variants:
        print(f'Counting {label}...', flush=True)
        torch.manual_seed(0)
        cfg = dict(base, backbone='resnet18' if label == 'resnet18' else 'resnet50',
                   c4=c4, c5=c5, blocks=[6, 3],
                   min_size=min(a.height, a.width), max_size=max(a.height, a.width))
        model = build_model(cfg, 'msqm', pretrained=False).eval()
        body = model.backbone.body
        actual = tuple((s[-1].conv3 if hasattr(s[-1], 'conv3') else s[-1].conv2).out_channels
                       for s in (body.layer3, body.layer4))
        if actual != expected:
            raise RuntimeError(f'{label}: expected C4/C5={expected}, got {actual}; fix load_detector')
        model.rpn._post_nms_top_n['testing'] = a.proposals
        image = torch.rand(3, a.height, a.width)
        counts = []
        def capture(module, inputs):
            counts.append(len(inputs[1][0]))
        with torch.inference_mode():
            transformed, _ = model.transform([image])
            padded_shape = list(transformed.tensors.shape)
            model([image])  # Warmup outside counting.
            handle = model.roi_heads.box_roi_pool.register_forward_pre_hook(capture)
            try:
                total, counted, uncounted = count_flops(lambda: model([image]))
            finally:
                handle.remove()
            backbone, _, _ = count_flops(lambda: model.backbone(transformed.tensors))
        row = dict(model=label, parameters_M=sum(x.numel() for x in model.parameters()) / 1e6,
                   counted_GFLOPs=total / 1e9, backbone_FPN_counted_GFLOPs=backbone / 1e9,
                   actual_proposals=counts[0])
        rows.append(row)
        details.append(dict(**row, config=cfg, padded_shape=padded_shape,
                            counted_operations=counted, zero_count_operations=uncounted))
        del model, body, transformed, image
    with (output / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / 'details.json').write_text(json.dumps(dict(
        torch=torch.__version__, arguments=vars(a), models=details,
        notes=[
            'Partial profiler FLOPs: convolution/matrix operations and supported arithmetic; multiply-add counted as two FLOPs.',
            'RoIAlign, NMS, normalization, softmax and fused attention may have zero counts; zero is not zero computational cost.',
            'Backbone+FPN is included in total; do not add the columns.',
            'Random weights and synthetic input; same proposal CAP does not guarantee equal actual proposals.',
            'CPU counting is not a latency prediction for GPU/TensorRT. No accuracy measured.'
        ]), indent=2))
    print(f"{'Model':20} {'Params(M)':>10} {'Counted GFLOPs':>16} {'Backbone+FPN':>14} {'RoIs':>6}")
    for row in rows:
        print(f"{row['model']:20} {row['parameters_M']:10.3f} {row['counted_GFLOPs']:16.3f} {row['backbone_FPN_counted_GFLOPs']:14.3f} {row['actual_proposals']:6}")
    print('Partial operation count; see coverage notes in details.json.')
    print('Saved:', output.resolve())


if __name__ == '__main__':
    main()
