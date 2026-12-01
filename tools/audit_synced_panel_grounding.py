"""Verify selected-frame projections and measure grounding on uniquely named targets."""
from collections import Counter, defaultdict
from itertools import combinations
import math
import re
import statistics

from MultiAgent.camera_geometry import project_world
from tools.run_synced_panel_grounding import DEFAULT, DENSE


def identity(mentions, labels):
    # Restrict this diagnostic to unique, explicit noun phrases. Location descriptions,
    # parts, pronouns, and two occurrences of the same noun need annotation review.
    aliases = {'colleague': 'person', 'table': 'dining table', 'blue armchair': 'armchair'}
    def canonical(text):
        text = re.sub(r'^(the|this|that|a|an) ', '', text.lower())
        return aliases.get(text, text)
    names = defaultdict(list)
    for label in labels:
        noun = re.sub(r'\d+$', '', label).replace('_', ' ')
        names[noun].append(label)
    count = Counter(canonical(m['text']) for m in mentions)
    return {m['mention_id']: names[noun][0] for m in mentions for noun in [canonical(m['text'])]
            if len(names[noun]) == 1 and count[noun] == 1}


def audit(out=DEFAULT):
    from tools.probe_dense_video_panels import SOURCE, load, study
    events = load(out / 'observations.json')
    gt = defaultdict(dict)
    for r in study.read_csv(DENSE / 'evaluation/common_projected_manifest.csv'):
        gt[r['scene'], int(r['row_index'])][r['panel_id'], r['referent_name']] = r
    anchors = {}
    for r in study.read_csv(SOURCE / 'manifest.csv'):
        key = r['scene'], int(r['row_index']), r['referent_name']
        if r['anchor_x']:
            anchors[key] = [float(r['anchor_' + k]) for k in 'xyz']
    diagnostics = []
    totals = defaultdict(Counter)
    frame_counts = Counter()
    delays = []
    for e in events:
        event_key = e['scene'], e['row_index']
        rows = gt[event_key]
        labels = {label for _, label in rows}
        ids = identity(e['mentions'], labels)
        panels = {p['panel_id']: p for p in e['panels']}
        for pid, p in panels.items():
            frame_counts['frames'] += 1
            for cue in ('gaze', 'hand'):
                frame_counts[cue] += p[cue]['uv'] is not None
            delays.append(abs(p['telemetry_time'] - p['sensor_time'])*1000)
            for label in labels:
                r = rows[pid, label]
                assert r['frame_path'] == p['frame_path'] and abs(float(r['video_frame_time']) - p['video_time']) < 1e-6
                assert abs(float(r['json_sample_time']) - p['sensor_time']) < 1e-6
                world = anchors.get((*event_key, label))
                projected = project_world(world, p['camera'], int(r['image_width']), int(r['image_height']))
                assert (r['projection_valid'] == 'True') == projected['in_frustum']
                if projected['in_frustum']:
                    assert math.dist(projected['normalized_uv_unclipped'], [float(r['gt_u_norm']), float(r['gt_v_norm'])]) < 1e-8
                frame_counts['verified_target_panel_rows'] += 1
        for mode in ('rgb', 'multimodal'):
            refs = load(out / mode / (e['id'] + '.json'))['referents']
            counts = totals[mode]
            counts['events'] += 1
            counts['mentions'] += len(refs)
            counts.update(r['status'] for r in refs)
            selected = [r['panel_id'] for r in refs if r['panel_id'] in panels]
            if len(refs) > 1:
                counts['multi_mention_events'] += 1
                counts['all_mentions_same_frame_events'] += len(selected) == len(refs) and len(set(selected)) == 1
            counts['last_panel_choices'] += selected.count(e['panels'][-1]['panel_id'])
            counts['last_quarter_choices'] += sum(pid in list(panels)[3 * len(panels) // 4:] for pid in selected)
            for a, b in combinations(refs, 2):
                if (a['status'] == b['status'] == 'point' and
                    all(a[k] == b[k] for k in ('panel_id', 'x_norm', 'y_norm'))):
                    counts['same_point_pairs'] += 1
                    la, lb = ids.get(a['mention_id']), ids.get(b['mention_id'])
                    counts['known_distinct_same_point_pairs'] += bool(la and lb and la != lb)
            for r in refs:
                target = ids.get(r['mention_id'])
                pid = r['panel_id']
                row = rows.get((pid, target))
                valid = bool(row and row['projection_valid'] == 'True')
                p = panels.get(pid, {})
                uv = [float(row['gt_u_norm']), float(row['gt_v_norm'])] if valid else None
                xy = [r['x_norm'], r['y_norm']] if r['status'] == 'point' else None
                dist = None
                if xy and uv:
                    dist = math.hypot((xy[0]-uv[0])*float(row['image_width']), (xy[1]-uv[1])*float(row['image_height']))
                if mode == 'multimodal' and xy:
                    for field in ('gaze', 'hand'):
                        observed = p[field]['uv']
                        if observed is not None:
                            counts[field + '_available_at_point'] += 1
                            counts[field + '_copied_at_prompt_precision'] += xy == [round(v, 4) for v in observed]
                if target:
                    counts['identity_covered'] += 1
                    counts['identity_in_frame'] += valid
                    counts['identity_has_xy_and_gt'] += dist is not None
                    counts['identity_hit100'] += dist is not None and dist <= 100
                diagnostics.append(dict(mode=mode, event=e['id'], mention_id=r['mention_id'], mention=r['mention'],
                                        panel_id=pid, video_time=p.get('video_time'), gaze=p.get('gaze', {}).get('uv'),
                                        right_hand=p.get('hand', {}).get('uv'), status=r['status'], predicted_uv=xy,
                                        target=target, projected_gt_uv=uv, distance_px=dist))
    study.write_csv(out / 'per_mention_audit.csv', diagnostics, list(diagnostics[0]))
    summary = dict(frames=frame_counts, median_sensor_delta_ms=statistics.median(delays), max_sensor_delta_ms=max(delays),
                   conditions={mode: dict(counts=counts,
                                          official=load(out / mode / 'evaluation/2d_eval_summary.json'))
                               for mode, counts in totals.items()})
    study.save_json(out / 'audit_summary.json', summary)


if __name__ == '__main__':
    audit()
