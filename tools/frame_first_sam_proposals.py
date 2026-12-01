"""Generate SAM entity masks on the common frame shortlist."""
import json
import time

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from tools.frame_first_temporal_evidence import READ, ROOT, SIZE, event_data, event_ids, save


def mask_overlap(mask, heat):
    total = float(heat.sum())
    return float(heat[mask].sum() / total) if total else None


def seeds(heat):
    grid = [.125, .375, .625, .875]
    points = [(x * SIZE, y * SIZE) for y in grid for x in grid]
    field = heat.copy()
    yy, xx = np.indices(heat.shape)
    for _ in range(4):
        if not field.any():
            break
        y, x = np.unravel_index(field.argmax(), field.shape)
        points.append(((x + .5) * SIZE / heat.shape[1], (y + .5) * SIZE / heat.shape[0]))
        field[(xx - x) ** 2 + (yy - y) ** 2 <= 12 ** 2] = 0
    return [[p] for p in points]


def generate(sam, processor, image, heat):
    import torch
    from torch.nn.functional import interpolate

    points = seeds(heat)
    inputs = processor(images=image, input_points=[points], return_tensors='pt')
    device = next(sam.parameters()).device
    args = {key: inputs[key].to(device) for key in ('pixel_values', 'input_points')}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        output = sam(**args, multimask_output=True)
        logits = output.pred_masks[0].flatten(0, 1).unsqueeze(1).float()
        # The clean model inputs are square, with no crop or aspect-ratio padding.
        logits = interpolate(logits, size=heat.shape, mode='bilinear', align_corners=False)[:, 0]
        masks = (logits > 0).cpu().numpy()
        stable = ((logits > .5).sum((-1, -2)) / (logits > -.5).sum((-1, -2)).clamp(min=1)).cpu().tolist()
        ious = output.iou_scores[0].float().flatten().cpu().tolist()

    pool = []
    for index, (mask, iou, stability) in enumerate(zip(masks, ious, stable)):
        if not (.003 <= mask.mean() <= .90 and iou >= .68 and stability >= .72):
            continue
        overlap = mask_overlap(mask, heat)
        pool.append((index, iou, stability, overlap))
    quality = sorted(pool, key=lambda row: -(row[1] + .25 * row[2]))
    gaze = sorted(pool, key=lambda row: -((row[3] or 0) + .15 * row[1]))
    chosen, records = [], []
    # Three high-quality and three gaze-ranked slots, with mask-IoU suppression.
    for row in [candidate for pair in zip(quality, gaze) for candidate in pair]:
        index, iou, stability, overlap = row
        mask = masks[index]
        if any((mask & old).sum() / (mask | old).sum() >= .72 for old in chosen):
            continue
        y, x = np.nonzero(mask)
        chosen.append(mask)
        h, w = heat.shape
        records.append({'id': f'M{len(chosen)}', 'g_raw': overlap, 'sam_iou': iou, 'stability': stability,
                        'area': float(mask.mean()), 'box': [x.min() / w, y.min() / h,
                                                            (x.max() + 1) / w, (y.max() + 1) / h]})
        if len(chosen) == 6:
            break
    return records, np.array(chosen, dtype=bool).reshape((-1, *heat.shape)), len(pool)


def main():
    from transformers import SamModel, SamProcessor

    model_dir = ROOT.parent.parent / 'sam-base'
    processor = SamProcessor.from_pretrained(model_dir, local_files_only=True)
    sam = SamModel.from_pretrained(model_dir, local_files_only=True).to('cuda').eval()
    for number, event_id in enumerate(event_ids(), 1):
        folder = ROOT / 'sam' / event_id
        complete = folder / 'complete.json'
        if complete.exists():
            continue
        global_path = ROOT / 'global_v2' / f'{event_id}.json'
        deadline = time.monotonic() + 300
        while not global_path.exists():
            if time.monotonic() > deadline:
                raise RuntimeError(f'Global pass stalled before {event_id}')
            time.sleep(2)
        event = event_data(event_id)
        views = READ(global_path)['views']
        eligible = {p for m in event['mentions'] if m['kind'] == 'object' for p in views[m['mention_id']]}
        with np.load(ROOT / 'inputs' / event_id / 'density.npz') as archive:
            dense = archive['heat']
        counts = {}
        for panel, heat in zip(event['panels'], dense):
            panel_id = panel['panel_id']
            if panel_id not in eligible:
                continue
            path = folder / f'{panel_id}.json'
            if not path.exists():
                with Image.open(panel['frame_path']) as image:
                    records, masks, count = generate(sam, processor, image.convert('RGB'), heat)
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path.with_suffix('.npz'), masks=masks)
                save(path, {'candidates': records, 'before_suppression': count})
            counts[panel_id] = len(READ(path)['candidates'])
        save(complete, counts)
        print('SAM', number, event_id, json.dumps(counts), flush=True)


if __name__ == '__main__':
    main()
