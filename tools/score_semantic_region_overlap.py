"""Compare paired regional readouts and score the corrected per-occurrence and object-set targets."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np

from tools.implicit_holdout_methods import output_for_evaluator
from tools.run_frame_first_temporal_proposals import EPS, LAMBDA_ASR, LAMBDA_GAZE, speech_mass
from tools.run_semantic_region_overlap import KINDS, OUT, SOURCE, READ, choose, frame_heat, fresh, save
from tools.score_mention_reference_metrics import ARTIFACTS

ARMS = ('previous', 'old_box_center', 'visual_time', 'shifted_overlap', 'overlap_point', 'overlap_peak',
        'overlap_mean', 'fixed_frame_point', 'fixed_frame_mean', 'fixed_heat_mean', 'fixed_posterior',
        'by_type', 'overlap_hand', 'overlap_shifted_hand', 'generic_modifier', 'region_anchor',
        'anchor_visual', 'anchor_shifted')


def soft_point(row, heat):
    # Average gaze samples in the target region, with the semantic point carrying the remaining weight.
    point, box = row['point'], row['box']
    if not row['mass']:
        return point
    h, w = heat.shape
    iy, ix = np.nonzero(heat)
    x, y = (ix + .5) / w, (iy + .5) / h
    inside = (box[0] <= x) & (x <= box[2]) & (box[1] <= y) & (y <= box[3])
    weights = heat[iy[inside], ix[inside]]
    mean = np.average(np.column_stack((x[inside], y[inside])), axis=0, weights=weights)
    weight = min(1., float(heat.sum()) / .20) * min(1., row['mass'])
    return (weight * mean + (1 - weight) * np.asarray(point)).tolist()


def posterior_point(row, heat, use_region):
    # A visual region likelihood over the full image preserves gaze evidence outside the proposal.
    iy, ix = np.nonzero(heat)
    if not len(iy):
        return row['point']
    h, w = heat.shape
    xy = np.column_stack(((ix + .5) / w, (iy + .5) / h))
    weight = heat[iy, ix].astype(float)
    if use_region:
        left, top, right, bottom = row['box']
        area = (right - left) * (bottom - top)
        inside = ((left <= xy[:, 0]) & (xy[:, 0] <= right) &
                  (top <= xy[:, 1]) & (xy[:, 1] <= bottom))
        visual = row['visual']
        likelihood = (1 - visual) + visual * inside / area
        if (weight * likelihood).sum() > 0:
            weight *= likelihood
    return np.average(xy, weights=weight, axis=0).tolist()


def hand_support(row, panels, shift=False):
    panel = panels[row['panel_id']]
    hand = panel['hand']
    if panel['clock_source'] not in fresh.CLOCKS or hand['status'] != 'in_frustum_visibility_unknown':
        return 0.
    u, v = hand['uv']
    if shift:
        u, v = (u + .5) % 1., (v + .5) % 1.
    left, top, right, bottom = row['box']
    return LAMBDA_GAZE if left <= u <= right and top <= v <= bottom else 0.


def predictions(source, out, events):
    runs, receipts = {}, {}
    fresh.CLOCK = source/'clock'
    for event in events:
        eid = event['id']
        records = READ(source/'paired'/f'{eid}.json')['results']
        panels = {p['panel_id']: p for p in event['panels']}
        evidence = READ(source/'inputs'/eid/'evidence.json')
        heat = frame_heat(event, evidence) if any(r['mention']['kind'] in KINDS for r in records) else {}
        runs[eid] = {arm: [] for arm in ARMS}
        for entry in records:
            m = entry['mention']
            mid = m['mention_id']
            previous = entry['implicit_previous']
            variants = dict.fromkeys(ARMS, previous)
            if m['kind'] == 'modifier':
                archive = READ(source/'branches/modifier_review'/eid/f'{mid}.json')
                variants['old_box_center'] = archive['winners']['region_center'] or entry['baseline']
            if m['kind'] in KINDS:
                call = READ(out/'calls'/eid/f'{mid}.json')
                rows = call['candidates']
                if m['kind'] == 'destination':
                    # Keep the narrower original deictic ASR score across all new arms.
                    comparison = READ(source/'branches/predictions'/f'{eid}.json')[mid]['comparison']
                    prob, prior = speech_mass(evidence['frames'], comparison['speech'])
                    terms = {f['panel_id']: float(LAMBDA_ASR * np.log((p + EPS) / (u + EPS)))
                             for f, p, u in zip(evidence['frames'], prob, prior, strict=True)}
                    rows = [dict(r, asr=terms[r['panel_id']]) for r in rows]
                real = choose(rows, 'mass')
                fixed = next((r for r in rows if previous and r['panel_id'] == previous['panel_id']), None)
                for arm, best, readout in (
                    ('visual_time', choose(rows, None), 'point'),
                    ('shifted_overlap', choose(rows, 'shifted_mass'), 'point'),
                    ('overlap_point', real, 'point'), ('overlap_peak', real, 'peak'),
                    ('overlap_mean', real, 'mean'), ('fixed_frame_point', fixed, 'point'),
                    ('fixed_frame_mean', fixed, 'mean'), ('fixed_heat_mean', fixed, 'heat'),
                    ('fixed_posterior', fixed, 'posterior'),
                ):
                    if best:
                        pid = best['panel_id']
                        if readout == 'mean':
                            xy = soft_point(best, heat[pid])
                        elif readout in ('heat', 'posterior'):
                            xy = posterior_point(best, heat[pid], readout == 'posterior')
                        else:
                            xy = best[readout]
                        variants[arm] = dict(panel_id=pid, point=xy)
                for arm in ('overlap_hand', 'overlap_shifted_hand'):
                    augmented = [dict(r, visual=r['visual'] + hand_support(r, panels, arm == 'overlap_shifted_hand'))
                                 for r in rows]
                    best = choose(augmented, 'mass')
                    if best:
                        variants[arm] = dict(panel_id=best['panel_id'], point=best['point'])
                variants['by_type'] = (variants['fixed_posterior'] if m['kind'] == 'destination'
                                       else variants['overlap_point'])
                # Keep the existing visual localization for entities as a paired starting point.
                # A supported region can move that point; destinations use the full heat distribution.
                anchor_arms = {'region_anchor': 'mass', 'anchor_shifted': 'shifted_mass', 'anchor_visual': None}
                if m['kind'] == 'modifier':
                    base = entry['baseline']
                    variants['generic_modifier'] = base
                    region = next((r for r in rows if base and r['panel_id'] == base['panel_id']), None)
                    for arm, field in anchor_arms.items():
                        variants[arm] = base
                        if region:
                            mass = region.get(field)
                            confidence = region['visual'] * (min(1., mass) if mass is not None else 1.)
                            xy = (1 - confidence) * np.asarray(base['point']) + confidence * np.asarray(region['point'])
                            variants[arm] = dict(panel_id=region['panel_id'], point=xy.tolist())
                else:
                    for arm in anchor_arms:
                        variants[arm] = variants['fixed_posterior']
                receipts[eid, mid] = dict(selected_panel=real['panel_id'] if real else None, frames=len(call['views']), boxes=len(rows),
                                           in_box=sum(r['model_point_inside'] for r in rows),
                                           hand_in_box=sum(hand_support(r, panels) > 0 for r in rows),
                                           fixed_available=fixed is not None,
                                           selected_box=real['box'] if real else None)
            for arm, pred in variants.items():
                runs[eid][arm].append(output_for_evaluator(m, pred))
    return runs, receipts


def evaluate(source, out, artifacts=ARTIFACTS):
    events = [READ(fresh.SOURCE/'prepared'/f'{eid}.json') for eid in READ(source/'protocol.json')['events']]
    runs, receipts = predictions(source, out, events)
    save(out/'predictions.json', runs)
    manifest = source/'evaluation/manifest_gt_corrected.csv'
    projections = {}
    with manifest.open(encoding='utf-8-sig') as file:
        for r in csv.DictReader(file):
            if r['projection_valid'] == 'True':
                projections[r['scene']+'_'+r['row_index'], r['panel_id'], r['referent_name']] = tuple(
                    float(r[k]) for k in ('gt_u_norm', 'gt_v_norm', 'image_width', 'image_height'))
    labels = READ(artifacts/'mention_level_metrics.json')
    audit = labels['implicit_previous_audit']
    unresolved = {r['event'] for r in labels['unmapped']}
    tiers = {e['id']: fresh.difficulty(e) for e in events}
    outcomes, summary = {}, {}
    for arm in ARMS:
        grouped = defaultdict(Counter)
        predictions_by_id = {(eid, r['mention_id']): r for eid, by_arm in runs.items() for r in by_arm[arm]}
        rows = []
        for item in audit:
            eid, mid = item['event'], item['mention_id']
            p = predictions_by_id[eid, mid]
            own = fresh.own_row(p, item['target'], projections, eid)
            hit = own['hit100']
            if arm == 'previous' and hit != item['hit100']:
                raise ValueError(f'Baseline mismatch {eid}/{mid}')
            for group in ('all', item['kind'], tiers[eid]):
                grouped[group].update(total=1, hit=int(hit), gained=int(hit and not item['hit100']),
                                      lost=int(not hit and item['hit100']))
            rows.append(dict(event=eid, mention_id=mid, mention=item['mention'], kind=item['kind'],
                             target=item['target'], old_hit=item['hit100'], **own))
        # Entire-instruction accuracy is meaningful only when every in-scope occurrence has a target.
        all_hits = defaultdict(list)
        for r in rows:
            if r['event'] not in unresolved:
                all_hits[r['event']].append(r['hit100'])
        complete = dict(events=len(all_hits), all_correct=sum(all(hits) for hits in all_hits.values()))
        summary[arm] = dict(groups=grouped, instruction=complete, object_set=fresh.evaluator(events, runs, manifest, out/'evaluation', arm))
        outcomes[arm] = rows
    coverage = defaultdict(Counter)
    for item in audit:
        key = item['event'], item['mention_id']
        if key not in receipts:
            continue
        trace = READ(out/'calls'/key[0]/f'{key[1]}.json')
        any_hit = any_inside = selected_inside = False
        for c in trace['candidates']:
            gt = projections.get((key[0], c['panel_id'], item['target']))
            if gt is None:
                continue
            u, v, w, h = gt
            left, top, right, bottom = c['box']
            inside = left <= u <= right and top <= v <= bottom
            any_inside |= inside
            selected_inside |= inside and c['panel_id'] == receipts[key]['selected_panel']
            any_hit |= np.hypot((c['point'][0] - u) * w, (c['point'][1] - v) * h) <= 100
        coverage[item['kind']].update(evaluated=1, any_point_hit=int(any_hit),
                                      any_box_contains_gt=int(any_inside),
                                      selected_box_contains_gt=int(selected_inside))
    save(out/'outcomes.json', outcomes)
    save(out/'summary.json', dict(events=len(events), affected=len(receipts), mapped=len(audit),
                                  views=sum(r['frames'] for r in receipts.values()),
                                  boxes=sum(r['boxes'] for r in receipts.values()),
                                  model_point_inside=sum(r['in_box'] for r in receipts.values()),
                                  hand_in_box=sum(r['hand_in_box'] for r in receipts.values()),
                                  fixed_frame_with_box=sum(r['fixed_available'] for r in receipts.values()),
                                  no_box=sum(not r['boxes'] for r in receipts.values()),
                                  candidate_coverage=coverage, arms=summary))
    for arm, data in summary.items():
        print(arm, dict(data['groups']['all']), data['object_set']['f1'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    evaluate(args.source, args.out)
