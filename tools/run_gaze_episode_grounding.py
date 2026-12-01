"""Allocate observed gaze episodes to instruction occurrences before selecting image frames."""
import argparse
import math
from collections import Counter
from functools import partial
from types import SimpleNamespace

import numpy as np

from MultiAgent.gaze_evidence import gaze_records
from tools.frame_first_temporal_evidence import CLOCKS, READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config
from tools.prepare_region_proposal_iteration import native_views
from tools.run_mention_temporal_retry import OUT as PREVIOUS, mention_window, process, views
from tools.run_qwen30b_gaze_crop import baseline, load_model

OUT = PREVIOUS.with_name('frame_first_gaze_episodes_20261127')


def episodes(event):
    samples = gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
    unique = {s['telemetry_time_seconds']: s for s in samples}
    stable, active = [], []

    def finish():
        if active and active[-1][0] - active[0][0] >= .10:
            stable.append(dict(start=active[0][0], end=active[-1][0], samples=len(active)))
        active.clear()

    for t, sample in sorted(unique.items()):
        point = sample['gaze_point_world']
        origin = sample['gaze_origin_world']
        if point is None or origin is None or sample['validity'] != 'valid':
            finish()
            continue
        t = t + event['offset']
        if active:
            # Express both world intersections from the current eye origin.
            # This compensates head rotation and translation for a stationary target.
            a, b = np.array(active[0][1]) - origin, np.array(point) - origin
            if t - active[-1][0] > .25 or a @ b < math.cos(math.radians(3)) * np.linalg.norm(a) * np.linalg.norm(b):
                finish()
        active.append((t, point))
    finish()
    return stable


def allocate(event, evidence):
    panels = event['panels']
    assignments, centers = {}, {}
    for m in event['mentions']:
        mid = m['mention_id']
        speech = evidence['speech']['mentions'].get(mid, {})
        window = mention_window(evidence['frames'], speech)
        span = speech.get('video_range') or window
        fraction = .5
        if speech.get('source') == 'utterance' or not speech.get('video_range'):
            fraction = sum(m['span']) / (2 * max(1, len(event['instruction'])))
        centers[mid] = span[0] + fraction * (span[1] - span[0])
        assignments[mid] = dict(text=m['text'], window=window, speech=speech, episodes=[], views=[])
    measured = episodes(event)
    for index, bout in enumerate(measured):
        center = (bout['start'] + bout['end']) / 2
        eligible = []
        for mid, a in assignments.items():
            left = max(bout['start'], a['window'][0])
            right = min(bout['end'], a['window'][1])
            available = [p for p in panels if left <= p['video_time'] <= right and p['clock_source'] in CLOCKS]
            if available:
                panel = min(available, key=lambda p: abs(p['video_time'] - center))
                eligible.append((abs(center - centers[mid]), mid, panel['panel_id']))
        if eligible:
            _, mid, pid = min(eligible, key=lambda choice: choice[0])
            a = assignments[mid]
            a['episodes'].append(dict(index=index, panel_id=pid, **bout))
            if pid not in a['views']:
                a['views'].append(pid)
    for mid, a in assignments.items():
        a['center'] = centers[mid]
        a['fallback'] = not a['views']
        if a['fallback']:
            allowed = [p for p in panels if a['window'][0] <= p['video_time'] <= a['window'][1]]
            nearest = min(allowed or panels, key=lambda p: abs(p['video_time'] - centers[mid]))
            a['views'] = [nearest['panel_id']]
    return dict(instruction=event['instruction'], assignments=assignments, observed_episodes=measured)


def main(plan_only):
    runner, qwen = (None, None) if plan_only else load_model()
    counts = Counter()
    for rep in (False, True):
        cohort, _, _ = split_config(rep)
        for eid in cohort.ids:
            event = event_data(eid)
            evidence = baseline.corrected_evidence(eid, cohort.evidence)
            plan = allocate(event, evidence)
            path = OUT/'allocation'/f'{eid}.json'
            if path.exists() and READ(path) != plan:
                raise ValueError(f'Allocation changed for {eid}; use a separate experiment directory.')
            save(path, plan)
            traces = plan['assignments']
            counts.update(len(t['views']) for t in traces.values())
            if plan_only:
                continue
            panels = {p['panel_id']: p for p in event['panels']}
            native_views(event, traces, OUT, cohort.evidence)
            frames = READ(OUT/'zoom'/eid/'frames.json')
            with np.load(cohort.evidence/'inputs'/eid/'density.npz') as archive:
                heat = dict(zip(panels, archive['heat'], strict=True))
            for mention in event['mentions']:
                mid = mention['mention_id']
                dest = OUT/'calls'/eid/f'{mid}.json'
                if not dest.exists():
                    result = process(runner, qwen, event, mention, traces[mid], evidence, heat, panels, frames,
                                     load_views=partial(views, root=OUT), refine_count=None)
                    save(dest, result)
            print(eid, flush=True)
    print(dict(counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan-only', action='store_true')
    main(parser.parse_args().plan_only)
