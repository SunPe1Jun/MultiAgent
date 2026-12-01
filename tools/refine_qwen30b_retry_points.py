"""Generate local-coordinate point candidates on the frozen 56-frame retry shortlist."""
import json
from contextlib import nullcontext
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.audit_qwen_frozen_grounding import embedded_point
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.prepare_region_proposal_iteration import ff
from tools.run_gaze_crop_coordinate_grounding import grid_values
from tools.run_gaze_crop_handoff import corners
from tools.run_qwen30b_all_retry import OUT as PRIOR, POINT_CHECK, binary_support, mark, panel_pair
from tools.run_qwen30b_gaze_crop import answer_completion, load_model
from tools.run_region_proposal_iteration import generate_pair

OUT = PRIOR.with_name('frame_first_qwen30b_retry_refinement_20261127')
LOCAL = ('\nImage 1 is a detail of image 2, the full scene. Using the instruction and both '
         'views, place a point at the center of the bracketed target in image 1. '
         'Return {"point_2d":[x,y]} in image 1 coordinates from 0 to 1000.')
BOX = ('\nImage 1 is the full scene. Image 2 is a detail from the same moment. Locate the '
       'bracketed target in image 1. Return its bounding box as {"bbox_2d":[left,top,right,bottom]} '
       'in image 1 coordinates from 0 to 1000.')


def parse_box(raw):
    boxes = []
    for match in re.finditer(r'"bbox_2d"\s*:\s*', raw):
        try:
            values, _ = json.JSONDecoder().raw_decode(raw[match.end():])
        except ValueError:
            continue
        if grid_values(values, 4) and values[0] < values[2] and values[1] < values[3]:
            box = [v / 1000 for v in values]
            if box not in boxes:
                boxes.append(box)
    return boxes[0] if len(boxes) == 1 else None


def padded_window(box):
    # Center a square on the detected box, leaving context on all four sides.
    side = min(1., max(.12, 1.5 * max(box[2] - box[0], box[3] - box[1])))
    left = min(1 - side, max(0., (box[0] + box[2] - side) / 2))
    top = min(1 - side, max(0., (box[1] + box[3] - side) / 2))
    return [left, top, left + side, top + side]


def in_frame(point, window):
    if point is None:
        return None
    return [window[i] + point[i] * (window[i + 2] - window[i]) for i in (0, 1)]


def generate(runner, qwen, pairs, prompt, parser):
    if not pairs:
        return {}, {}
    stop, _ = answer_completion(runner, len(pairs), lambda _, text: parser(text) is not None, 'coordinates')
    raw, _ = generate_pair(runner, qwen, list(pairs.values()), [prompt] * len(pairs),
                           max_new_tokens=None, stopping_criteria=stop)
    answers = dict(zip(pairs, raw, strict=True))
    return {pid: parser(text) for pid, text in answers.items()}, answers


def native_frames(event, ids, temp):
    panels = [p for p in event['panels'] if p['panel_id'] in ids]
    expr = '+'.join(f"eq(n\\,{p['source_frame_index']})" for p in panels)
    subprocess.run([str(ff.FFMPEG), '-hide_banner', '-loglevel', 'error', '-threads', '4', '-i',
                    event['video_path'], '-vf', f"select='{expr}'", '-vsync', '0', '-threads', '2',
                    str(temp / '%03d.png')], check=True)
    paths = dict(zip((p['panel_id'] for p in panels), sorted(temp.glob('*.png')), strict=True))
    for panel in panels:
        with Image.open(paths[panel['panel_id']]) as native, Image.open(panel['frame_path']) as original:
            assert native.size == (panel['image_width'], panel['image_height'])
            thumb = native.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BOX)
            assert np.abs(np.asarray(thumb, dtype=float) - np.array(original.convert('RGB'))).mean() < 10
    return paths


def refine(runner, qwen, event, mention, trace, native, panels, frames, *, load_pair=panel_pair,
           encoding=nullcontext):
    eid = event['id']
    ids = [trace['anchor'], *trace['schedule']]
    assert len(set(ids)) == len(ids) and set(ids) <= set(trace['views'])
    context = target_text(event, mention)
    pairs = {p: load_pair(eid, panels[p], frames[p]) for p in ids}
    detail_pairs = {p: (zoom, full) for p, (full, zoom) in pairs.items()}
    with encoding(1):  # Full-frame image is second in the local-point prompt.
        gaze_pts, gaze_raw = generate(runner, qwen, detail_pairs, context + LOCAL, embedded_point)
    with encoding(0):
        boxes, box_raw = generate(runner, qwen, pairs, context + BOX, parse_box)
    windows = {p: padded_window(box) for p, box in boxes.items() if box}
    box_pairs = {}
    for p, win in windows.items():
        with Image.open(native[p]) as im, Image.open(panels[p]['frame_path']) as thumbnail:
            full = thumbnail.convert('RGB')
            corners(full, win, (55, 233, 255))
            rect = tuple(v * d for v, d in zip(win, im.size * 2, strict=True))
            detail = im.convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS, box=rect)
            box_pairs[p] = detail, full
    with encoding(1):
        refined, box_point_raw = generate(runner, qwen, box_pairs, context + LOCAL, embedded_point)
    candidates = []
    for pid in ids:
        old = trace['candidates'][pid]
        if old['status'] == 'point':
            candidates.append(dict(panel_id=pid, source='original', point=[old['x_norm'], old['y_norm']],
                                   visual=old['visual']))
    proposals = []
    for p in ids:
        window = [v / SIZE for v in frames[p]['crop_box']]
        proposals.append((p, 'gaze_crop', in_frame(gaze_pts[p], window)))
        box = boxes[p]
        if box:
            proposals.append((p, 'box_center', [(box[0]+box[2])/2, (box[1]+box[3])/2]))
            proposals.append((p, 'box_crop', in_frame(refined[p], windows[p])))
    valid = [(p, source, xy) for p, source, xy in proposals if xy is not None]
    for start in range(0, len(valid), 6):
        chunk = valid[start:start + 6]
        with encoding(0):
            scores = binary_support(runner, qwen, [mark(pairs[p], xy) for p, _, xy in chunk], context + POINT_CHECK)
        for (pid, source, point), score in zip(chunk, scores, strict=True):
            candidates.append(dict(panel_id=pid, source=source, point=point, visual=score))
    return dict(panels=ids, views=trace['views'], candidates=candidates, boxes=boxes, windows=windows,
                gaze_raw=gaze_raw, box_raw=box_raw, box_point_raw=box_point_raw, gt_used=False)


def main():
    runner, qwen = load_model()
    for replication in (False, True):
        group, _, _ = split_config(replication)
        for eid in group.ids:
            event = event_data(eid)
            panels = {p['panel_id']:p for p in event['panels']}
            frames = READ(PRIOR / 'zoom' / eid / 'frames.json')
            pending = {}
            for m in event['mentions']:
                mid = m['mention_id']
                if not (OUT / 'calls' / eid / f'{mid}.json').exists():
                    pending[mid] = READ(PRIOR / 'calls' / eid / f'{mid}.json')
            if not pending:
                continue
            ids = {p for trace in pending.values() for p in [trace['anchor'], *trace['schedule']]}
            with tempfile.TemporaryDirectory() as tmp:
                native = native_frames(event, ids, Path(tmp))
                for m in event['mentions']:
                    mid = m['mention_id']
                    if mid in pending:
                        result = refine(runner, qwen, event, m, pending[mid], native, panels, frames)
                        save(OUT / 'calls' / eid / f'{mid}.json', result)
            print(eid, len(pending), flush=True)


if __name__ == '__main__':
    main()
