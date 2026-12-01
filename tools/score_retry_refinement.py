"""Compare candidate generators on the same frames and with the same visual point checker."""
import argparse
from collections import Counter, defaultdict
from math import dist
from statistics import median

from tools.calibrate_retry_point_scores import log_odds
from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config
from tools.refine_qwen30b_retry_points import OUT, PRIOR
from tools.score_frame_first_temporal_proposals import evaluator, own_row
from tools.score_gaze_crop_handoff import ff

SOURCES = ('original', 'gaze_crop', 'box_center', 'box_crop')
MODES = {'baseline': SOURCES[:1], 'add_gaze': ('original', 'gaze_crop'),
         'add_box_center': ('original', 'box_center'), 'add_box_crop': ('original', 'box_crop'),
         'fixed_winner': SOURCES, 'all': SOURCES}
INDEPENDENT_VIEWS = ('original', 'gaze_crop', 'box_crop')


def frame_medoids(candidates, panels):
    representatives = []
    for pid, panel in panels.items():
        group = [c for c in candidates if c['panel_id'] == pid]
        if not group:
            continue
        scale = (panel['image_width'], panel['image_height'])
        pixels = [[v * size for v, size in zip(c['point'], scale)] for c in group]
        index = min(range(len(group)), key=lambda i: (sum(dist(pixels[i], xy) for xy in pixels),
                                                       -group[i]['visual']))
        representatives.append(group[index])
    return representatives


def as_prediction(candidate, mention):
    x, y = candidate['point']
    return dict(mention=mention['text'], mention_id=mention['mention_id'], panel_id=candidate['panel_id'],
                x_norm=x, y_norm=y, status='point', source=candidate['source'])


def predictions(event, modes, detail_check, use_controls):
    eid = event['id']
    rows = {name: [] for name in modes}
    pools = {}
    panels = {p['panel_id']: p for p in event['panels']}
    baseline = READ(PRIOR / 'events' / f'{eid}.json')['predictions']['visual3']
    for mention, reference in zip(event['mentions'], baseline, strict=True):
        mid = mention['mention_id']
        trace = READ(OUT / 'calls' / eid / f'{mid}.json')
        prior = READ(PRIOR / 'calls' / eid / f'{mid}.json')
        assert not trace['gt_used'] and trace['panels'] == [prior['anchor'], *prior['schedule']]
        candidates = trace['candidates']
        if detail_check:
            checks = READ(OUT / 'point_checks' / eid / f'{mid}.json')
            for c, check in zip(candidates, [c for c in checks if c['source'] != 'box_heat'], strict=True):
                assert all(c[k] == check[k] for k in ('source', 'point', 'panel_id','visual'))
            candidates = checks
        if use_controls:
            controls = READ(OUT / 'controls' / eid / f'{mid}.json')
            for c in candidates:
                c['relative'] = log_odds(c['visual']) - controls[c['panel_id']]['reference']
        assert {p['panel_id'] for p in candidates} == set(trace['panels'])
        for c in candidates:
            assert all(0 <= v <= 1 for v in c['point']) and 0 <= c['visual'] <= 1
        pools[mid] = [as_prediction(c, mention) for c in candidates]
        for name, sources in modes.items():
            eligible = [c for c in candidates if c['source'] in sources and
                        (name not in ('fixed_winner', 'detail_fixed_winner') or c['panel_id'] == reference['panel_id'])]
            metric = 'detail' if name.startswith('detail_') else 'visual'
            if name == 'detail_fused':
                metric = 'detail_fused'
            if name.startswith('relative_'):
                metric = 'relative'
            if name in ('consensus', 'consensus_fixed'):
                if name == 'consensus_fixed':
                    eligible = [c for c in eligible if c['panel_id'] == reference['panel_id']]
                eligible = frame_medoids(eligible, {pid: panels[pid] for pid in trace['panels']})
            best = max(eligible, key=lambda c: c[metric])
            rows[name].append(as_prediction(best, mention))
        assert all(rows['baseline'][-1][k] == reference[k] for k in ('panel_id','mention_id','x_norm','y_norm'))
    save(OUT / 'events' / f'{eid}.json', rows)
    return rows, pools


def score(detail_check, use_controls):
    modes = dict(MODES)
    sources = SOURCES
    if detail_check:
        sources = (*SOURCES, 'box_heat')
        modes.update(add_box_heat=('original', 'box_heat'), all_with_heat=sources, detail_original=SOURCES[:1],
                     detail_fixed_winner=sources, detail_all=sources, detail_fused=sources)
        modes.update(consensus=INDEPENDENT_VIEWS, consensus_fixed=INDEPENDENT_VIEWS)
        modes.update(gaze_only=('gaze_crop',), box_center_only=('box_center',), box_crop_only=('box_crop',))
    if use_controls:
        modes.update(relative_original=('original',), relative_all=sources)
    splits = {}
    details = []
    pairs = []
    total = defaultdict(Counter)
    selected = []
    for rep in (False, True):
        group, _, _ = split_config(rep)
        split = 'replication' if rep else 'original'
        base = PRIOR / split / 'evaluation'
        dest = OUT / split / 'evaluation'
        events = [event_data(eid) for eid in group.ids]
        runs, candidates = {}, {}
        for e in events:
            runs[e['id']], candidates[e['id']] = predictions(e, modes, detail_check, use_controls)
            panels = {p['panel_id']: p for p in e['panels']}
            for method, predictions_for_event in runs[e['id']].items():
                for p in predictions_for_event:
                    panel = panels[p['panel_id']]
                    selected.append(dict(split=split, event=e['id'], method=method, mention_id=p['mention_id'],
                                         mention=p['mention'], panel_id=p['panel_id'],
                                         source_frame_index=panel['source_frame_index'], video_time_s=panel['video_time'],
                                         source=p['source'], x_norm=p['x_norm'], y_norm=p['y_norm']))
        manifest = base / 'projected_gt_manifest.csv'
        gt = {(f"{r['scene']}_{r['row_index']}", r['panel_id'], r['referent_name']):
              tuple(float(r[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height'))
              for r in ff.study.read_csv(manifest) if r['projection_valid'] == 'True'}
        refs = {(r['event'], r['mention']):r for r in READ(base / 'occurrences.json')}
        rows = {}
        for e in events:
            eid = e['id']
            for i, m in enumerate(e['mentions']):
                mid = m['mention_id']
                ref = refs[eid, mid]
                target = ref['target']
                by_source = defaultdict(list)
                for c in candidates[eid][mid]:
                    by_source[c['source']].append(own_row(c, target, gt, eid))
                outcomes = {}
                for name, preds in runs[eid].items():
                    p = preds[i]
                    outcomes[name] = dict(own_row(p, target, gt, eid), source=p['source'])
                assert outcomes['baseline']['distance_px'] == ref['methods']['visual3']['distance_px']
                eligible = [v for vals in by_source.values() for v in vals if v['distance_px'] is not None]
                best = min(eligible, key=lambda v:v['distance_px']) if eligible else None
                rows[eid, mid] = dict(event=eid, mention_id=mid, text=m['text'], target=target, split=split,
                                       outcomes=outcomes, candidates=dict(by_source), oracle=best)
        pair_rows = []
        for pair in READ(base / 'pairs.json'):
            eid = pair['event']
            a, b = (rows[eid, mid] for mid in pair['mentions'])
            both = {k:bool(a['outcomes'][k]['hit100'] and b['outcomes'][k]['hit100']) for k in modes}
            both['oracle'] = all(r['oracle'] and r['oracle']['hit100'] for r in (a,b))
            pair_rows.append(dict(event=eid, mentions=pair['mentions'], both_hit=both))
        split_stats = {}
        for k in modes:
            official = evaluator(events, runs, manifest, dest, k)
            summary = Counter({field:official[field] for field in ('tp','fp','fn')})
            for r in rows.values():
                outcome = r['outcomes'][k]
                summary.update(points=1, own_hits=int(bool(outcome['hit100'])), mapped=int(bool(r['target'])),
                               new_source=int(outcome['source'] != 'original'), p01=int(outcome['panel_id']=='P01'))
            summary['both_hit_pairs'] = sum(v['both_hit'][k] for v in pair_rows)
            total[k].update(summary)
            split_stats[k] = dict(summary, f1=official['f1'])
        splits[split] = split_stats
        details.extend(rows.values())
        pairs.extend(pair_rows)
    methods = {}
    for name,c in total.items():
        methods[name] = dict(c, f1=2*c['tp']/(2*c['tp']+c['fp']+c['fn']))
    oracle = {}
    for subset in [[s] for s in sources] + [sources]:
        nearest = []
        for row in details:
            if row['target']:
                distances = [d['distance_px'] for s in subset for d in row['candidates'].get(s, [])
                             if d['distance_px'] is not None]
                if distances:
                    nearest.append(min(distances))
        oracle['+'.join(subset)] = dict(projected=len(nearest), hits=sum(d<=100 for d in nearest),
                                         median_px=median(nearest) if nearest else None)
    summary = dict(methods=methods, splits=splits, candidate_upper_bound=oracle, pairs=pairs,
                   available={s:sum(len(r['candidates'].get(s, [])) for r in details) for s in sources})
    save(OUT / 'occurrences.json', details)
    ff.study.write_csv(OUT / 'selected_frames.csv', selected, list(selected[0]))
    save(OUT / 'summary.json', summary)
    print(methods, oracle, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--detail-check', action='store_true')
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    score(args.detail_check, args.controls)
