"""Evaluate independently timed per-mention frame shortlists on the 56-frame cohort."""
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.audit_qwen_frozen_grounding import embedded_point
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.prepare_region_proposal_iteration import native_views
from tools import refine_qwen30b_retry_points as refinement
from tools.replay_gaze_crop_point_ranking import gaze_term
from tools.run_frame_first_temporal_proposals import EPS, LAMBDA_ASR, speech_mass
from tools.run_gaze_crop_handoff import corners
from tools.run_qwen30b_all_retry import POINT_CHECK, POINT_TASK, binary_support, candidate_gaze, mark
from tools.run_qwen30b_gaze_crop import answer_completion, baseline, load_model
from tools.run_region_proposal_iteration import generate_pair

OUT = refinement.OUT.with_name('frame_first_mention_windows_20261127')


def mention_window(frames, speech):
    times = [p['video_time'] for p in frames]
    interval = speech.get('video_range')
    source = speech.get('source')
    if not interval:
        return [times[0], times[-1]]
    margin = 1.0 if source == 'anchored_words' else 1.5 if source == 'neighbor_anchors' else 0.0
    return [max(times[0], interval[0] - margin), min(times[-1], interval[1] + margin)]


def shortlist(frames, window, count=8, *, spoken_range=None):
    times = np.array([p['video_time'] for p in frames])
    inside = np.flatnonzero((times >= window[0]) & (times <= window[1])).tolist()
    if not inside:
        inside = [int(np.argmin(abs(times - sum(window) / 2)))]
    # Eight distinct times spread over the window. When the window contains fewer,
    # use every available frame and keep the recorded interval explicit.
    if len(inside) <= count:
        return [frames[i]['panel_id'] for i in inside]
    reserve = []
    if spoken_range:
        lo, hi = spoken_range
        center = (lo + hi) / 2
        # Keep observations of the spoken reference and its nearest neighbors.
        within = [i for i in inside if lo <= times[i] <= hi]
        before = [i for i in inside if times[i] < lo]
        after = [i for i in inside if times[i] > hi]
        near = [*before[-1:], *within, *after[:1]]
        reserve = sorted(near, key=lambda i: abs(times[i] - center))[:count]
    remaining = [i for i in inside if i not in reserve]
    chosen = reserve + [remaining[i] for i in np.linspace(
        0, len(remaining) - 1, count - len(reserve), dtype=int)]
    return [frames[i]['panel_id'] for i in sorted(chosen)]


def views(eid, panel, frame, *, root=OUT):
    pid = panel['panel_id']
    with Image.open(panel['frame_path']) as im, Image.open(root/'zoom'/eid/f'{pid}.png') as detail:
        full, zoom = im.convert('RGB'), detail.convert('RGB')
    box = frame['crop_box']
    if box != [0, 0, SIZE, SIZE]:
        corners(full, [v/SIZE for v in box], (55, 233, 255))
    return full, zoom


def process(runner, qwen, event, mention, trace, evidence, heat, panels, frames, *, load_views=views,
            refine_count=3, allow_empty=False):
    eid, mid = event['id'], mention['mention_id']
    ids = trace['views']
    context = target_text(event, mention)
    pairs = {pid: load_views(eid, panels[pid], frames[pid]) for pid in ids}
    raw = []
    for start in range(0, len(ids), 4):
        subset = ids[start:start+4]
        stop, _ = answer_completion(runner, len(subset), lambda _, text: embedded_point(text) is not None, 'point')
        answers, _ = generate_pair(runner, qwen, [pairs[p] for p in subset],
                                   [context + POINT_TASK] * len(subset),
                                   max_new_tokens=None, stopping_criteria=stop)
        raw.extend(answers)
    points = {pid: embedded_point(answer) for pid, answer in zip(ids, raw, strict=True)}
    valid = [p for p in ids if points[p] is not None]
    if not valid:
        if refine_count is None or allow_empty:
            return dict(mention_id=mid, window=trace['window'], speech=trace['speech'], views=ids,
                        selected=[], candidates={}, detailed=dict(candidates=[]), raw=dict(zip(ids, raw)),
                        gt_used=False)
        raise ValueError(f'{eid}/{mid} produced no valid point')
    visual = {}
    for start in range(0, len(valid), 6):
        subset = valid[start:start+6]
        scores = binary_support(runner, qwen, [mark(pairs[p], points[p]) for p in subset],
                                context + POINT_CHECK)
        visual.update(zip(subset, scores, strict=True))
    mass, uniform = speech_mass(evidence['frames'], evidence['speech']['mentions'].get(mid, {}))
    asr = {p['panel_id']: LAMBDA_ASR * math.log((a+EPS)/(b+EPS))
           for p, a, b in zip(evidence['frames'], mass, uniform, strict=True)}
    candidates = {}
    for pid in valid:
        evidence_frame = next(row for row in evidence['frames'] if row['panel_id'] == pid)
        g = candidate_gaze(points[pid], heat[pid], evidence_frame, panels[pid])
        candidates[pid] = dict(panel_id=pid, mention_id=mid, mention=mention['text'], status='point',
                               x_norm=points[pid][0], y_norm=points[pid][1], visual=visual[pid],
                               asr_term=asr[pid], gaze_mass=g, fused=visual[pid]+asr[pid]+gaze_term(g))
    ranked = sorted(valid, key=lambda p: candidates[p]['fused'], reverse=True)
    selected = ranked[:refine_count]
    old_trace = dict(anchor=selected[0], schedule=selected[1:], views=ids, candidates=candidates)
    with tempfile.TemporaryDirectory() as temp:
        native = refinement.native_frames(event, set(selected), Path(temp))
        detailed = refinement.refine(runner, qwen, event, mention, old_trace, native, panels, frames,
                                     load_pair=load_views)
    return dict(mention_id=mid, window=trace['window'], speech=trace['speech'], views=ids,
                selected=selected, candidates=candidates, detailed=detailed, raw=dict(zip(ids, raw)),
                gt_used=False)


def main():
    runner, qwen = load_model()
    for rep in (False, True):
        group, _, _ = split_config(rep)
        for eid in group.ids:
            event = event_data(eid)
            evidence = baseline.corrected_evidence(eid, group.evidence)
            panels = {p['panel_id']: p for p in event['panels']}
            traces = {}
            for mention in event['mentions']:
                mid = mention['mention_id']
                speech = evidence['speech']['mentions'].get(mid, {})
                window = mention_window(evidence['frames'], speech)
                traces[mid] = dict(window=window, speech=speech, views=shortlist(evidence['frames'], window))
            native_views(event, traces, OUT, group.evidence)
            frames = READ(OUT/'zoom'/eid/'frames.json')
            with np.load(group.evidence/'inputs'/eid/'density.npz') as archive:
                heat = dict(zip(panels, archive['heat'], strict=True))
            for mention in event['mentions']:
                mid = mention['mention_id']
                path = OUT/'calls'/eid/f'{mid}.json'
                if not path.exists():
                    result = process(runner, qwen, event, mention, traces[mid], evidence, heat, panels, frames)
                    save(path, result)
            print(eid, len(event['mentions']), flush=True)


if __name__ == '__main__':
    main()
