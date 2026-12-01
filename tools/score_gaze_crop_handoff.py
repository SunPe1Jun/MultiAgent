"""Check proposal, point-verifier, and paired event results on three fixed cohorts."""
import argparse
from collections import Counter
import json

from tools.frame_first_temporal_evidence import READ, SOURCE, event_data, save
from tools.run_gaze_crop_handoff import ROOT, METHODS, cohort, joint
from tools.score_frame_first_temporal_proposals import FIXED, collisions, evaluator, own_row
from tools.score_region_proposal_iteration import box_distance, duplicates, paired_comparisons


ff=joint.ff
COMPARISONS=(
    ('old_crop_rerank','native_text'),('native_text','native_visual'),('native_text','native_local'),
    ('native_text','registered_text'),('registered_text','registered_visual'),('native_text','registered_visual'),
    ('native_text','native_joint'),
)


def ground_truth(batch, events, folder):
    if batch.name=='development36':
        return FIXED/'evaluation/projected_gt_manifest.csv'
    if batch.name=='previous12':
        return batch.proposals/'evaluation/projected_gt_manifest.csv'
    requested=set(batch.ids)
    source={f"{r['scene']}_{r['row_index']}":json.loads(r['gt_points_json']) for r in ff.study.read_csv(ff.GT_SOURCE)
            if r['gt_mapping_status']=='valid' and f"{r['scene']}_{r['row_index']}" in requested}
    projected=ff.build_projected_manifest(events,source)
    manifest=folder/'projected_gt_manifest.csv'
    ff.study.write_csv(manifest,projected,list(projected[0]))
    return manifest


def check_proposals(batch,out,base,mid,eid,target,projections,proposals):
    native=READ(batch.proposals/'proposals/native_pair'/eid/f'{mid}.json')
    registered=READ(out/'registered'/eid/f'{mid}.json')
    assert native['vision_grid']==registered['vision_grid']==[[1,28,28]]*16
    assert [a[0] for a in native['pix_sha256']]==[a[0] for a in registered['pixel_sha256']]
    views=base['traces'][mid]['views']
    assert len(set(views))==8
    for method,record in (('native_pair',native),('registered',registered)):
        assert [r['panel_id'] for r in record['views']]==views
        for row in record['views']:
            panel=row['panel_id']
            proj=projections.get((eid,panel,target))
            if proj is None:
                continue
            dist=box_distance(row['box'],proj)
            window=registered['crop_boxes'][panel]
            crop=[x/448 for x in window]
            proposals.append({'event':eid,'mention':mid,'panel':panel,'proposal':method,
                              'target':target,'crop_used':crop!=[0,0,1,1],
                              'crop_contains':box_distance(crop,proj)==0,
                              'box':row['box'],'region_distance_px':dist,
                              'gaze_overlap':row['g'],'asr_mass':row['a']})


def score(batch,include_joint):
    out=ROOT/batch.name
    folder=out/'evaluation'
    events=[event_data(eid) for eid in batch.ids]
    manifest=ground_truth(batch,events,folder)
    projections={(f"{r['scene']}_{r['row_index']}",r['panel_id'],r['referent_name']):
                 tuple(float(r[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height'))
                 for r in ff.study.read_csv(manifest) if r['projection_valid']=='True'}
    targets={(r['event'],r['mention_id']):r['target'] for r in READ(SOURCE/'evaluation/occurrences.json')
             if r['event'] in batch.ids and r['target']}
    methods=['primary','old_crop_rerank',*METHODS]
    if include_joint:
        methods.append('native_joint')
    cases,occurrences={},{}
    candidates=[]
    attempts={m:Counter() for m in methods}
    switches=Counter()
    for event in events:
        eid=event['id']
        base=READ(batch.restored/'recovery'/f'{eid}.json')
        trial=READ(out/'events'/f'{eid}.json')
        assert base['gt_used_in_inference'] is False and trial['gt_used_in_inference'] is False
        cases[eid]={'primary':base['predictions']['primary'],'old_crop_rerank':base['predictions']['crop_weighted_then_visual'],
                    **trial['predictions']}
        if include_joint:
            combined=READ(out/'joint'/f'{eid}.json')
            assert combined['gt_used_in_inference'] is False
            cases[eid]['native_joint']=combined['predictions']
        if batch.name!='fresh12':
            archive=READ(batch.proposals/'events'/f'{eid}.json')
            assert cases[eid]['native_text']==archive['predictions']['native_pair_verify']
        for i,(mention,first) in enumerate(zip(event['mentions'],cases[eid]['primary'],strict=True)):
            mid=mention['mention_id']
            target=targets.get((eid,mid))
            source=base['traces'].get(mid)
            trial_trace=trial['traces'].get(mid)
            assert bool(source)==bool(trial_trace)
            if trial_trace:
                check_proposals(batch,out,base,mid,eid,target,projections,candidates)
                assert trial_trace['native_text']['schedule']==trial_trace['native_visual']['schedule']==trial_trace['native_local']['schedule']
                assert trial_trace['registered_text']['schedule']==trial_trace['registered_visual']['schedule']
                switches['ranked_first_changed']+=trial_trace['native_text']['schedule'][0]!=trial_trace['registered_text']['schedule'][0]
                switches['schedule_changed']+=trial_trace['native_text']['schedule']!=trial_trace['registered_text']['schedule']
            outcomes={}
            for method in methods:
                result=cases[eid][method][i]
                assert result['mention_id']==mid
                if not trial_trace:
                    assert result==first
                elif method=='old_crop_rerank':
                    attempts[method]['calls']+=len(source['attempts']['crop_weighted_then_visual'])
                elif method=='native_joint':
                    a=combined['traces'].get(mid)
                    if a:
                        assert a['schedule']==trial_trace['native_text']['schedule']
                        assert set(a['image_order'])==set(a['schedule']) and a['vision_grid']==[[1,28,28]]*2
                        attempts[method]['joint_calls']+=1
                        attempts[method]['frames']+=len(a['image_order'])
                        attempts[method][a['status']]+=1
                        if a['status']=='point':
                            assert result['status']=='point' and result['panel_id'] in a['schedule']
                            switches['joint_chose_second_ranked']+=result['panel_id']==a['schedule'][1]
                        else:
                            assert result==first
                    else:
                        assert result==cases[eid]['native_text'][i]
                        attempts[method]['frames']+=len(trial_trace['native_text']['attempts'])
                        attempts[method]['fallback_mentions']+=1
                elif method!='primary':
                    t=trial_trace[method]
                    pids=[a['panel_id'] for a in t['attempts']]
                    assert 1<=len(pids)<=2 and pids==t['schedule'][:len(pids)]
                    assert len(set(t['schedule']))==2 and first['panel_id'] not in t['schedule']
                    assert set(t['schedule'])<=set(source['views'])
                    assert result==next((a for a in t['attempts'] if a['status']=='point'),first)
                    attempts[method]['calls']+=len(pids)
                    attempts[method].update(a['status'] for a in t['attempts'])
                    for attempt in t['attempts']:
                        if 'window' in attempt:
                            receipt=READ(out/'locator/calls'/(attempt['point_call']+'.json'))
                            assert receipt['vision_grid']==[[1,28,28]]
                outcomes[method]=own_row(result,target,projections,eid)
            occurrences[eid,mid]={'event':eid,'mention':mid,'target':target,'text':mention['text'],
                                  'triggered':bool(trial_trace),'outcomes':outcomes}
    audits=duplicates(batch.ids,occurrences,methods)
    summary={}
    for method in methods:
        stats=evaluator(events,cases,manifest,folder,method)
        stats['own_hits']=sum(bool(m['outcomes'][method]['hit100']) for m in occurrences.values())
        stats['points']=sum(r['status']=='point' for eid in batch.ids for r in cases[eid][method])
        stats['p01_points']=sum(r['status']=='point' and r['panel_id']=='P01' for eid in batch.ids for r in cases[eid][method])
        stats['exact_duplicate_groups']=sum(len(collisions(cases[eid][method])) for eid in batch.ids)
        for key in ('separate','all_targets_hit','all_mapped_mentions_hit'):
            stats[key]=sum(g['methods'][method][key] for g in audits)
        stats['retries']=dict(attempts[method])
        summary[method]=stats
        print(batch.name,method,stats['tp'],stats['fp'],stats['fn'],f"{stats['f1']:.2%}",stats['own_hits'],flush=True)
    coverage={}
    for name in ('native_pair','registered'):
        views=[r for r in candidates if r['proposal']==name]
        hit=[r for r in views if r['region_distance_px']==0]
        coverage[name]={'visible':len(views),'boxes':sum(r['box'] is not None for r in views),'covers':len(hit),
                        'covers_outside_gaze_crop':sum(r['crop_used'] and not r['crop_contains'] for r in hit),
                        'outside_gaze_crop':sum(r['crop_used'] and not r['crop_contains'] for r in views),
                        'within100':sum(r['region_distance_px'] is not None and r['region_distance_px']<=100 for r in views)}
    save(folder/'occurrences.json',list(occurrences.values()))
    save(folder/'duplicate_groups.json',audits)
    save(folder/'candidate_coverage.json',candidates)
    save(folder/'comparisons.json',paired_comparisons(folder,cases,occurrences,methods,COMPARISONS))
    save(out/'summary.json',{'events':len(events),'mentions':len(occurrences),'mapped':len(targets),
                             'recovered_mentions':sum(m['triggered'] for m in occurrences.values()),
                             'mapped_recovered_mentions':sum(m['triggered'] and bool(m['target']) for m in occurrences.values()),
                             'groups_known_distinct':sum(len(g['known_targets'])>1 for g in audits),
                             'methods':summary,'coverage':coverage,'schedule_changes':dict(switches)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=('development36','previous12','fresh12'))
    parser.add_argument('--include-joint',action='store_true')
    args=parser.parse_args()
    score(cohort(args.cohort),args.include_joint)


if __name__=='__main__':
    main()
