"""Localize modifiers and destinations on their original per-mention frame shortlists."""
import argparse
from pathlib import Path

import numpy as np

from tools import run_fresh_gaze_grounding as fresh
from tools.audit_qwen_frozen_grounding import embedded_point
from tools.frame_first_temporal_evidence import READ, save
from tools.iterate_implicit_grounding import frame_heat
from tools.refine_qwen30b_retry_points import parse_box
from tools.run_frame_first_temporal_proposals import speech_mass, LAMBDA_ASR, EPS
from tools.run_gaze_crop_handoff import corners
from tools.run_implicit_holdout_100 import OUT as SOURCE
from tools.run_mention_temporal_retry import views
from tools.run_qwen30b_all_retry import binary_support
from tools.run_qwen30b_gaze_crop import answer_completion, load_model
from tools.run_region_proposal_iteration import generate_pair

OUT = SOURCE.with_name('semantic_region_overlap_100_20261202')
KINDS = ('modifier', 'destination')


def spatial_readout(heat, box, point):
    h, w = heat.shape
    v, u = np.ogrid[:h, :w]
    x, y = (u + .5) / w, (v + .5) / h
    mask = (box[0] <= x) & (x <= box[2]) & (box[1] <= y) & (y <= box[3])
    total = float(heat.sum())
    within = mask * heat
    peak = point
    if within.any():
        i, j = np.unravel_index(within.argmax(), heat.shape)
        peak = [(j + .5) / w, (i + .5) / h]
    shifted = np.roll(heat, (h // 2, w // 2), axis=(0, 1))
    return dict(peak=peak, mass=float(within.sum()) / total if total else None,
                shifted_mass=float(shifted[mask].sum()) / total if total else None)


def experiment(runner, qwen, event, mention, frames, heat, source):
    eid, mid = event['id'], mention['mention_id']
    trace = READ(source/'selection'/eid/f'{mid}.json')
    ids = list(dict.fromkeys(trace['window']['views'] + trace['episodes']['views']))
    timing = dict(trace['window']['speech'], deictic=mention['kind'] == 'destination')
    speech, uniform = speech_mass(list(frames.values()), timing)
    times = dict(zip(frames, LAMBDA_ASR * np.log((np.asarray(speech) + EPS) / (np.asarray(uniform) + EPS)), strict=True))
    panels = {p['panel_id']: dict(p, frame_path=str(source/'frames'/eid/(p['panel_id'] + '.jpg')))
              for p in event['panels']}
    pairs = {pid: views(eid, panels[pid], frames[pid], root=source) for pid in ids}
    context = fresh.target_text(event, mention)
    focus = ('Identify the indicated destination on its supporting surface using the action and nearby landmarks.'
             if mention['kind'] == 'destination' else
             'Identify the specific visible entity described by the bracketed phrase and its modifiers.')
    description = ('\nImage 1 shows the whole scene. Image 2 magnifies the cyan detail area when marked. '
                   'Use both views, visible gestures and spatial relationships. ' + focus)
    prompt = context + description + (
        ' Give the target region and a representative point on that target inside the region. '
        'Return {"bbox_2d":[left,top,right,bottom],"point_2d":[x,y]} '
        'in image 1 coordinates from 0 to 1000.')
    check = context + description + (
        ' The magenta box in image 1 outlines a proposed target region. '
        'Does this region identify the intended target of the bracketed phrase? Answer Yes or No.')
    candidates, raw, grid = [], {}, []
    for start in range(0, len(ids), 6):
        group = ids[start:start + 6]
        stop, _ = answer_completion(runner, len(group), lambda _, s: parse_box(s) is not None
                                    and embedded_point(s) is not None, 'region_and_point')
        answers, grid = generate_pair(runner, qwen, [pairs[p] for p in group], [prompt] * len(group),
                                      max_new_tokens=None, stopping_criteria=stop)
        marked, batch = [], []
        for pid, answer in zip(group, answers, strict=True):
            raw[pid] = answer
            box = parse_box(answer)
            if box is None:
                continue
            point = embedded_point(answer)
            center = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
            inside = point is not None and all(box[i] <= point[i] <= box[i + 2] for i in (0, 1))
            full, crop = pairs[pid]
            image = full.copy()
            corners(image, box, (255, 0, 192))
            marked.append((image, crop))
            batch.append(dict(panel_id=pid, box=box, point=point if inside else center,
                              center=center, model_point_inside=inside, asr=float(times[pid]),
                              **spatial_readout(heat[pid], box, center)))
        if marked:
            for row, visual in zip(batch, binary_support(runner, qwen, marked, check), strict=True):
                candidates.append(dict(row, visual=visual))
    return dict(views=ids, prompt=prompt, check=check, grid_per_image=grid[0],
                raw=raw, candidates=candidates)


def choose(rows, field):
    def score(row):
        mass = row.get(field)
        return row['visual'] + row['asr'] + (fresh.gaze_term(mass) if mass is not None else 0.)
    return max(rows, key=score, default=None)


def infer(source, out):
    fresh.CLOCK = source/'clock'
    runner = qwen = None
    for eid in READ(source/'protocol.json')['events']:
        records = READ(source/'paired'/f'{eid}.json')['results']
        mentions = [r['mention'] for r in records if r['mention']['kind'] in KINDS]
        pending = [(m, out/'calls'/eid/(m['mention_id'] + '.json')) for m in mentions]
        pending = [(m, path) for m, path in pending if not path.exists()]
        if not pending:
            continue
        if runner is None:
            runner, qwen = load_model()
        event = READ(fresh.SOURCE/'prepared'/f'{eid}.json')
        evidence = READ(source/'inputs'/eid/'evidence.json')
        frames = {f['panel_id']: f for f in evidence['frames']}
        heat = frame_heat(event, evidence)
        for pid, field in heat.items():
            if not np.isclose(field.sum(), frames[pid]['supported_duration'], atol=1e-5):
                raise ValueError(f'Heat reconstruction differs at {eid}/{pid}')
        for mention, path in pending:
            result = experiment(runner, qwen, event, mention, frames, heat, source)
            save(path, result)
            print(eid, mention['mention_id'], len(result['candidates']), '/', len(result['views']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    infer(args.source, args.out)
