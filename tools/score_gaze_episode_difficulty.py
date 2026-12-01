"""Compare timing policies and aggregate the projected-point evaluator by recorded difficulty."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np

from tools.audit_synced_panel_grounding import identity
from tools.frame_first_temporal_evidence import CLOCKS, READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config
from tools.run_gaze_episode_grounding import OUT, PREVIOUS
from tools.run_qwen30b_all_retry import candidate_gaze
from tools.replay_gaze_crop_point_ranking import gaze_term
from tools.score_frame_first_temporal_proposals import evaluator, own_row
from tools.score_gaze_crop_handoff import ff
from tools.score_retry_refinement import PRIOR, as_prediction


@lru_cache
def metadata(scene):
    data = Path(ff.study.TRI)/'data'
    merged = ff.study.read_csv(data/f'{scene}_instruction_set_merged.csv')
    cleaned = None if scene.startswith('scene4_') else ff.study.read_csv(data/f'{scene}_cleaned_v2.csv')
    return merged, cleaned


def difficulty(event):
    merged, cleaned = metadata(event['scene'])
    i = event['row_index']
    row = merged[i]
    assert int(row['instruction_order']) == i + 1 and row['instruction_text'] == event['instruction']
    if cleaned is None:
        label = row['instruction_id'].split('-')[0]
    else:
        source = cleaned[i]
        assert source['Number'] == row['instruction_id'] and source['Instruction'].strip() == event['instruction'].strip()
        label = source['Complexity']
    return {'basic':'simple', 'simple':'simple', 'medium':'medium'}[label.strip().lower()]


def best(candidates, m):
    if not candidates:
        return dict(mention=m['text'], mention_id=m['mention_id'], status='invalid_point',
                    panel_id=None, x_norm=None, y_norm=None)
    return as_prediction(max(candidates, key=lambda c:c['visual']), m)


def groundings(event, include_reparse, window_control=False, evidence_dir=None):
    eid = event['id']
    previous = READ(PREVIOUS/'events'/f'{eid}.json')
    methods = dict(fixed3=previous['window_refined'])
    panels = {}
    if window_control:
        inputs = evidence_dir/'inputs'/eid
        evidence = {f['panel_id']:f for f in READ(inputs/'evidence.json')['frames']}
        cameras = {p['panel_id']:p for p in event['panels']}
        with np.load(inputs/'density.npz') as archive:
            heat = dict(zip(cameras, archive['heat'], strict=True))

    def fused_best(pool, mention, frame_scores):
        def fused(c):
            pid = c['panel_id']
            gaze = candidate_gaze(c['point'], heat[pid], evidence[pid], cameras[pid])
            return c['visual'] + frame_scores[pid]['asr_term'] + gaze_term(gaze)
        return as_prediction(max(pool, key=fused), mention)

    for m in event['mentions']:
        mid = m['mention_id']
        t = READ(OUT/'calls'/eid/f'{mid}.json')
        a = READ(OUT/'allocation'/f'{eid}.json')['assignments'][mid]
        old = READ(PREVIOUS/'calls'/eid/f'{mid}.json')
        assert not t['gt_used'] and t['views'] == a['views']
        anchor = max(old['candidates'].values(), key=lambda c:c['fused'])['panel_id']
        reference = [c for c in old['detailed']['candidates'] if c['panel_id'] == anchor]
        candidates = t['detailed']['candidates']
        alternate = [c for c in candidates if c['panel_id'] != anchor and not a['fallback']]
        for name, pool in [('episodes', candidates), ('anchor', reference), ('anchor_episodes', reference+alternate)]:
            methods.setdefault(name, []).append(best(pool, m))
            panels[name, mid] = sorted({c['panel_id'] for c in pool})
        panels['fixed3', mid] = old['selected']
        if window_control:
            for name,pool in [('old_fused_fixed3',old['detailed']['candidates']),
                              ('old_fused_episodes',reference+alternate)]:
                methods.setdefault(name,[]).append(fused_best(pool,m,{**old['candidates'],**t['candidates']}))
                panels[name,mid] = sorted({c['panel_id'] for c in pool})
    mentions = {name:event['mentions'] for name in methods}
    if include_reparse:
        root = OUT/'reparsed'
        mentions['reparsed'] = READ(root/'language'/f'{eid}.json')['mentions']
        methods['reparsed'] = []
        if window_control:
            for name in ('reparsed_fixed3','reparsed_anchor','reparsed_anchor_episodes','reparsed_fused_episodes',
                         'reparsed_fused_anchor','reparsed_fused_fixed3'):
                mentions[name] = mentions['reparsed']
                methods[name] = []
            assignments = READ(root/'allocation'/f'{eid}.json')['assignments']
        for m in mentions['reparsed']:
            mid = m['mention_id']
            t = READ(root/'calls'/eid/f'{mid}.json')
            methods['reparsed'].append(best(t['detailed']['candidates'], m))
            panels['reparsed', mid] = t['selected']
            if window_control:
                w = READ(root/'window_control'/'calls'/eid/f'{mid}.json')
                anchor = max(w['candidates'].values(), key=lambda c:c['fused'])['panel_id']
                details = w['detailed']['candidates']
                reference = [c for c in details if c['panel_id']==anchor]
                extras = [c for c in t['detailed']['candidates'] if c['panel_id']!=anchor
                          and not assignments[mid]['fallback']]
                for name, pool in [('reparsed_fixed3',details),('reparsed_anchor',reference),
                                   ('reparsed_anchor_episodes',reference+extras)]:
                    methods[name].append(best(pool,m))
                    panels[name,mid] = sorted({c['panel_id'] for c in pool})
                speech_by_frame = {**w['candidates'],**t['candidates']}
                for name,pool in [('reparsed_fused_anchor',reference),('reparsed_fused_fixed3',details),
                                  ('reparsed_fused_episodes',reference+extras)]:
                    methods[name].append(fused_best(pool,m,speech_by_frame))
                    panels[name,mid] = sorted({c['panel_id'] for c in pool})
    return methods, mentions, panels


def main(include_reparse, window_control):
    counts = defaultdict(Counter)
    event_rows, occurrences = [], []
    for rep in (False, True):
        cohort, _, _ = split_config(rep)
        split = 'replication' if rep else 'original'
        manifest = PRIOR/split/'evaluation/projected_gt_manifest.csv'
        labels, projections = defaultdict(set), {}
        for r in ff.study.read_csv(manifest):
            eid = f"{r['scene']}_{r['row_index']}"
            labels[eid].add(r['referent_name'])
            if r['projection_valid'] == 'True':
                projections[eid,r['panel_id'],r['referent_name']] = tuple(float(r[k]) for k in
                              ('gt_u_norm','gt_v_norm','image_width','image_height'))
        events = [event_data(eid) for eid in cohort.ids]
        runs, mentions, panels = {}, {}, {}
        for e in events:
            eid = e['id']
            runs[eid], mentions[eid], panels[eid] = groundings(e, include_reparse, window_control, cohort.evidence)
        for name in next(iter(runs.values())):
            folder = OUT/split/'evaluation'
            evaluator(events, runs, manifest, folder, name)
            official = {(r['scene'],int(r['row_index'])):r for r in ff.study.read_csv(folder/name/'2d_eval_detail.csv')}
            for e in events:
                eid = e['id']
                tier = difficulty(e)
                record = official[e['scene'],e['row_index']]
                tally = Counter({k:int(record[f'point_{k}_100']) for k in ('tp','fp','fn')})
                tally.update(events=1, mentions=len(mentions[eid][name]), refs=int(record['gt_referent_count']))
                tally['clock_supported_events'] = int(any(p['clock_source'] in CLOCKS for p in e['panels']))
                tally['exact_events'] = int(tally['fn'] == 0 and tally['fp'] == 0)
                targets = identity(mentions[eid][name], labels[eid])
                tally['mapped'] = len(targets)
                for m, p in zip(mentions[eid][name], runs[eid][name],strict=True):
                    mid = m['mention_id']
                    row = own_row(p, targets.get(mid), projections, eid)
                    tally['hits'] += int(bool(row['hit100']))
                    selected = panels[eid][name,mid]
                    tally['frames'] += len(selected)
                    occurrences.append(dict(event=eid,tier=tier,method=name,mention_id=mid,text=m['text'],
                                            span=m['span'],target=targets.get(mid),frames=selected,**row))
                event_rows.append(dict(event=eid,instruction=e['instruction'],tier=tier,method=name,
                                       clock_status=e['clock_fit_status'],**tally))
                for group in (tier,'all'):
                    counts[name,group].update(tally)
    summary = defaultdict(dict)
    for (name,group), c in counts.items():
        p = c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else 0.
        r = c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else 0.
        summary[name][group] = dict(c,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,
                                    own_accuracy=c['hits']/c['mapped'] if c['mapped'] else None)
    ref = READ(PREVIOUS/'summary.json')['methods']['window_refined']
    assert all(summary['fixed3']['all'][k] == ref[k] for k in ('tp','fp','fn','mapped'))
    assert summary['fixed3']['all']['hits'] == ref['own_hits']
    save(OUT/'difficulty.json',summary)
    save(OUT/'occurrences.json',occurrences)
    ff.study.write_csv(OUT/'events_by_difficulty.csv',event_rows,list(event_rows[0]))
    for name, rows in summary.items():
        print(name, [(k, round(v['f1']*100,2),v['hits'],v['mapped']) for k,v in rows.items()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--include-reparse', action='store_true')
    parser.add_argument('--window-control', action='store_true')
    args = parser.parse_args()
    main(args.include_reparse or args.window_control, args.window_control)
