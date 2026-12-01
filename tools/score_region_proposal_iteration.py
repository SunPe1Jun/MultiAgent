"""Score the two proposal routes, their reachable recall, and localized paired changes."""
import argparse
from collections import Counter
import json
import math

import numpy as np

from tools.frame_first_temporal_evidence import READ, SOURCE, event_data, event_ids, save
from tools.prepare_region_proposal_iteration import ROOT, RESTORED, PREVIOUS
from tools.run_frame_first_joint_multiframe import ff
from tools.run_region_proposal_iteration import PATHS, MODES
from tools.score_frame_first_temporal_proposals import FIXED, collisions, evaluator, own_row


def box_distance(box, projection):
    if box is None:
        return None
    x, y, w, h = projection
    return math.hypot(w * max(0, box[0]-x, x-box[2]), h * max(0, box[1]-y, y-box[3]))


def mask_metrics(mask, projection):
    x, y, width, height = projection
    h, w = mask.shape
    iy, ix = min(int(y*h), h-1), min(int(x*w), w-1)
    if mask[iy, ix]:
        return True, True
    ys, xs = np.nonzero(mask)
    dx = np.maximum(0, np.maximum(xs-x*w, x*w-(xs+1)))*width/w
    dy = np.maximum(0, np.maximum(ys-y*h, y*h-(ys+1)))*height/h
    return False, bool(np.any(dx*dx+dy*dy <= 100**2))


def audit_regions(event, recovered, root, restored, previous, projections, targets, paths):
    eid = event['id']
    frames = {r['panel_id']:r for r in READ(previous/'inputs'/eid/'evidence.json')['frames']}
    rows = []
    verified = Counter()
    for mention in event['mentions']:
        mid = mention['mention_id']
        if mid not in recovered['traces']:
            continue
        trace = recovered['traces'][mid]
        views = trace['views']
        assert len(set(views)) == 8
        target = targets.get((eid,mid))
        for name in paths:
            is_mask = name in ('old_sam','text_sam','sam_scene')
            if is_mask and mention['kind'] != 'object':
                continue
            if name.startswith('old_'):
                route = 'sam' if is_mask else 'crop'
                record = READ(restored/'rankings_v2'/route/eid/f'{mid}.json')
            else:
                record = READ(root/'proposals'/name/eid/f'{mid}.json')
                grid = [[1,28,28]]*16 if name in ('native_pair','thumb_pair','sam_scene','gaze_neutral','center_neutral') else [[1,28,56]]*8
                assert record['vision_grid'] == grid
            if name=='center_neutral':
                other=READ(root/'proposals/gaze_neutral'/eid/f'{mid}.json')
                assert record['prompts']==other['prompts'] and record['input_ids']==other['input_ids']
                assert [v[1] for v in record['pix_sha256']]==[v[1] for v in other['pix_sha256']]
            assert [r['panel_id'] for r in record['views']] == views
            for r in record['views']:
                pid = r['panel_id']
                proj = projections.get((eid,pid,target))
                verified[name+'_views'] += 1
                if name=='text_sam':
                    spec = READ(root/'semantic'/eid/mid/f'{pid}.json')
                    verified['text_detector_views'] += spec['detected_boxes']>0
                    verified['text_mask_views'] += any(c['source']=='text_box_sam' for c in spec['candidates'])
                if proj is None:
                    continue
                f = frames[pid]
                native = [c/448 for c in f['crop_box']]
                zoom = native != [0,0,1,1]
                input_box=native
                if name=='center_neutral':
                    base=f['crop_box']
                    width,height=base[2]-base[0],base[3]-base[1]
                    left,top=(448-width)//2,(448-height)//2
                    input_box=[v/448 for v in (left,top,left+width,top+height)]
                dist = box_distance(r['box'],proj)
                row = {'event':eid, 'mention':mid, 'target':target, 'panel':pid, 'route':name,
                       'gaze_crop':zoom, 'crop_contains':zoom and box_distance(native,proj)==0,
                       'input_crop_contains':zoom and not is_mask and box_distance(input_box,proj)==0,
                       'box_exists':r['box'] is not None, 'box_contains':dist==0,
                       'box_area':(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]) if r['box'] else None,
                       'box_near':dist is not None and dist<=100}
                if is_mask:
                    folder = restored/'sam'/eid if name=='old_sam' else root/'semantic'/eid/mid
                    maskspec = READ(folder/f'{pid}.json')['candidates']
                    with np.load(folder/f'{pid}.npz') as ar:
                        masks = ar['masks']
                    assert len(masks)==len(maskspec)<=6
                    metrics = {s['id']:mask_metrics(mask,proj) for mask,s in zip(masks,maskspec)}
                    selected = metrics.get(r.get('mask_id'),(False,False))
                    covered = [s for s in maskspec if metrics[s['id']][0]]
                    row.update(any_mask_contains=bool(covered),any_mask_near=any(m[1] for m in metrics.values()),
                               selected_mask_contains=selected[0],selected_mask_near=selected[1],
                               min_covering_mask_area=min((s['area'] for s in covered),default=None))
                rows.append(row)
    return rows, verified


def duplicates(ids, occurrences, names):
    output = []
    for group in READ(PREVIOUS/'evaluation/duplicate_audit.json'):
        eid=group['event']
        if eid not in ids:
            continue
        members=[occurrences[eid,m['mention_id']] for m in group['mentions']]
        known=sorted({m['target'] for m in members if m['target']})
        methods={}
        for name in names:
            sets={t:{tuple(m['outcomes'][name]['point']) for m in members if m['target']==t
                     and m['outcomes'][name]['point']} for t in known}
            separated=all(sets.values()) and all(not sets[a]&sets[b] for a in known for b in known if a<b)
            hits=[m for m in members if m['target'] and m['outcomes'][name]['hit100']]
            methods[name]={'separate':bool(len(known)>1 and separated),
                           'all_targets_hit':bool(len(known)>1 and {m['target'] for m in hits}==set(known)),
                           'all_mapped_mentions_hit':bool(len(known)>1 and len(hits)==sum(bool(m['target']) for m in members))}
        output.append({'event':eid,'known_targets':known,'members':[m['mention'] for m in members],'methods':methods})
    return output


def paired_comparisons(folder, cases, occurrences, names, methods=None):
    """Resample paired events within each scene partition for descriptive uncertainty."""
    defaults = [('old_crop_rerank','native_pair_verify'), ('native_card_verify','native_pair_verify'),
               ('native_pair_rerank','native_pair_verify'), ('old_sam_verify','text_sam_verify'),
               ('old_crop_rerank','thumb_pair_verify'),('center_neutral_verify','gaze_neutral_verify'),
               ('thumb_pair_verify','native_pair_verify'), ('sam_tiles_hybrid_verify','sam_scene_verify')]
    output = {}
    for a,b in defaults if methods is None else methods:
        if a not in names or b not in names:
            continue
        def vectors(method):
            table = ff.study.read_csv(folder/method/'2d_eval_detail.csv')
            return {f"{r['scene']}_{r['row_index']}": [int(r[f'point_{k}_100']) for k in ('tp','fp','fn')]
                    for r in table}
        left,right = vectors(a),vectors(b)
        ids = list(cases)
        pairs = np.array([[left[e],right[e]] for e in ids])
        strata = sorted({e.rsplit('_',1)[0] for e in ids})
        rng = np.random.default_rng(20261125)
        draws = []
        for scene in strata:
            which = [i for i,e in enumerate(ids) if e.rsplit('_',1)[0]==scene]
            draws.append(rng.choice(which,(5000,len(which)),replace=True))
        totals = pairs[np.concatenate(draws,axis=1)].sum(axis=1)
        f1 = 2 * totals[:,:,0] / np.maximum(1,totals.sum(axis=2)+totals[:,:,0])
        interval = np.quantile(f1[:,1]-f1[:,0],[.025,.975]).tolist()
        gains,losses = [],[]
        for r in occurrences.values():
            x,y = r['outcomes'][a],r['outcomes'][b]
            if x['hit100'] != y['hit100']:
                changed = {'event':r['event'],'mention':r['mention'],'target':r['target'],'before':x,'after':y}
                (gains if y['hit100'] else losses).append(changed)
        output[f'{a}_to_{b}'] = {'paired_delta_f1_95pct_bootstrap':interval,'own_gains':gains,'own_losses':losses,
              'event_tp_changes':{e:right[e][0]-left[e][0] for e in ids if right[e][0]!=left[e][0]}}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout', action='store_true')
    parser.add_argument('--supplement', action='store_true')
    parser.add_argument('--spatial',action='store_true')
    args=parser.parse_args()
    holdout=args.holdout
    root,restored,previous=ROOT,RESTORED,PREVIOUS
    if holdout:
        root=ROOT/'holdout12'
        restored,previous=root/'restored',root/'evidence'
    ids=READ(root/'protocol.json')['events'] if holdout else event_ids()
    events=[event_data(e) for e in ids]
    folder=root/'evaluation'
    if holdout:
        source={f"{r['scene']}_{r['row_index']}":json.loads(r['gt_points_json']) for r in ff.study.read_csv(ff.GT_SOURCE)
                if r['gt_mapping_status']=='valid' and f"{r['scene']}_{r['row_index']}" in ids}
        manifest=folder/'projected_gt_manifest.csv'
        projected=ff.build_projected_manifest(events,source)
        ff.study.write_csv(manifest,projected,list(projected[0]))
    else:
        manifest=FIXED/'evaluation/projected_gt_manifest.csv'
    projections={(f"{r['scene']}_{r['row_index']}",r['panel_id'],r['referent_name']):
                 tuple(float(r[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height'))
                 for r in ff.study.read_csv(manifest) if r['projection_valid']=='True'}
    targets={(r['event'],r['mention_id']):r['target'] for r in READ(SOURCE/'evaluation/occurrences.json')
             if r['event'] in ids and r['target']}
    paths=(*PATHS,'thumb_pair','sam_scene') if args.supplement else PATHS
    names=['primary','relative_rgb','crop_visual',*[f'{p}_{mode}' for p in paths for mode in MODES]]
    if args.spatial:
        paths=(*paths,'gaze_neutral','center_neutral')
        names.extend(['gaze_neutral_verify','center_neutral_verify'])
    if args.supplement:
        names.append('sam_tiles_hybrid_verify')
    summary,occurrences,cases={},{},{}
    region_rows=[]
    counts,attempts=Counter(),Counter()
    for event in events:
        eid=event['id']
        base=READ(restored/'recovery'/f'{eid}.json')
        trial=READ(root/'events'/f'{eid}.json')
        assert trial['gt_used_in_inference'] is False and base['gt_used_in_inference'] is False
        case={c:base['predictions'][c] for c in names[:3]}
        case.update(trial['predictions'])
        if args.spatial:
            spatial=READ(root/'spatial'/f'{eid}.json')
            case.update(spatial['predictions'])
            for mid,trace in spatial['traces'].items():
                trial['traces'][mid].update(trace)
        if args.supplement:
            extra=READ(root/'supplement'/f'{eid}.json')
            case.update(extra['predictions'])
            for mid,trace in extra['traces'].items():
                trial['traces'][mid].update(trace)
            hybrid=[]
            for i,m in enumerate(event['mentions']):
                route='text_sam_verify' if m['kind']=='object' else 'native_pair_verify'
                hybrid.append(case[route][i])
                if m['mention_id'] in trial['traces']:
                    t=trial['traces'][m['mention_id']]
                    t['sam_tiles_hybrid_verify']=t[route]
            case['sam_tiles_hybrid_verify']=hybrid
        assert case['old_crop_rerank']==base['predictions']['crop_weighted_then_visual']
        cases[eid]=case
        rows,stats=audit_regions(event,base,root,restored,previous,projections,targets,paths)
        region_rows.extend(rows)
        counts.update(stats)
        for i,(m,first) in enumerate(zip(event['mentions'],case['primary'],strict=True)):
            mid=m['mention_id']
            target=targets.get((eid,mid))
            tr=base['traces'].get(mid)
            counts['primary_points']+=first['status']=='point'
            counts['triggers']+=bool(tr)
            counts['mapped_triggers']+=bool(tr and target)
            for name in names:
                result=case[name][i]
                assert result['mention_id']==mid
                if not tr:
                    assert result==first
                elif name in ('relative_rgb','crop_visual'):
                    attempts[name]+=len(tr['attempts'][name])
                elif name!='primary':
                    t=trial['traces'][mid][name]
                    assert len(set(t['schedule']))==2 and set(t['schedule'])<=set(tr['views'])
                    assert first['panel_id'] not in t['schedule']
                    pids=[a['panel_id'] for a in t['attempts']]
                    assert 1<=len(pids)<=2 and pids==t['schedule'][:len(pids)]
                    assert result==next((a for a in t['attempts'] if a['status']=='point'),first)
                    attempts[name]+=len(pids)
            if m['kind']!='object':
                for mode in MODES:
                    assert case['old_crop_'+mode][i]==case['text_sam_'+mode][i]==case['old_sam_'+mode][i]
                    if args.supplement:
                        assert case['sam_scene_'+mode][i]==case['native_pair_'+mode][i]
            outcomes={c:own_row(case[c][i],target,projections,eid) for c in names}
            occurrences[eid,mid]={'event':eid,'mention':mid,'text':m['text'],'kind':m['kind'],'target':target,
                                  'triggered':bool(tr),'outcomes':outcomes}
    audit=duplicates(ids,occurrences,names)
    for name in names:
        s=evaluator(events,cases,manifest,folder,name)
        s['own_hits']=sum(bool(r['outcomes'][name]['hit100']) for r in occurrences.values())
        s['p01_points']=sum(r.get('panel_id')=='P01' and r['status']=='point' for e in ids for r in cases[e][name])
        s['points']=sum(r['status']=='point' for e in ids for r in cases[e][name])
        s['attempts']=attempts[name]
        s['duplicate_groups']=sum(len(collisions(cases[e][name])) for e in ids)
        s.update({k:sum(g['methods'][name][k] for g in audit)
                  for k in ('separate','all_targets_hit','all_mapped_mentions_hit')})
        summary[name]=s
        print(name,s['tp'],s['fp'],s['fn'],f"{s['f1']:.2%}",s['own_hits'],s['points'],flush=True)
    regions={}
    for route in paths:
        selected=[r for r in region_rows if r['route']==route]
        ds={k:sum(r[k] for r in selected) for k in selected[0] if type(selected[0][k]) is bool} if selected else {}
        for k in ('box_contains','any_mask_contains','selected_mask_contains'):
            ds['mentions_'+k]=len({(r['event'],r['mention']) for r in selected if r.get(k)})
        box_areas=[r['box_area'] for r in selected if r['box_exists']]
        if box_areas:
            ds['median_selected_box_area']=float(np.median(box_areas))
        areas=[r['min_covering_mask_area'] for r in selected if r.get('min_covering_mask_area') is not None]
        if areas:
            ds['median_smallest_covering_area']=float(np.median(areas))
        ds['valid_projected_views']=len(selected)
        ds['mentions_with_valid_projection']=len({(r['event'],r['mention']) for r in selected})
        regions[route]=ds
    save(folder/'comparisons.json',paired_comparisons(folder,cases,occurrences,names))
    save(folder/'occurrences.json',list(occurrences.values()))
    save(folder/'candidate_coverage.json',region_rows)
    save(folder/'original_duplicate_groups.json',audit)
    save(root/'summary.json',{'events':len(ids),'mentions':len(occurrences),'mapped':len(targets),
                              'old_repeat_groups':len(audit),'known_distinct_groups':sum(len(g['known_targets'])>1 for g in audit),
                              'checks':dict(counts),'regions':regions,'methods':summary})


if __name__=='__main__':
    main()
