"""Run the current 56-frame Frame-First pipeline over all Scene 1, 2 and 4 inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from collections import Counter

from tools.run_frame_first_fixed_points import ff, study, model, prepare_seed
from tools.run_speech_panel_retry import inspect, mention_context, rank_frames


ROOT = study.ROOT.parent / 'experiments/frame_first_full_scenes_20261124'
STAGES = ('prepare', 'infer', 'score')
SCENES = ('scene1', 'scene2', 'scene4_room1', 'scene4_room2', 'scene4_room3', 'scene4_room4')


def build_spec():
    gt=study.read_csv(ff.GT_SOURCE)
    gtmap={(r['scene'],int(r['row_index'])):r for r in gt}
    seeds=[]
    for scene in SCENES:
        rows=study.read_csv(study.TRI/'data'/f'{scene}_api_input.csv')
        for i,row in enumerate(rows):
            label=gtmap.get((scene,i))
            if label is None or label['event_id']!=row['event_id'] or label['gt_mapping_status']!='valid':
                raise ValueError(f'Missing valid GT mapping {scene}:{i}')
            folder=ff.sample_folder(scene,i)
            video=folder/Path(row['video_path']).name
            telemetry=folder/'multimodal_data.json'
            if not video.is_file() or not telemetry.is_file() or not row['instruction_text'].strip():
                raise ValueError(f'Missing full-scene source {scene}:{i}')
            seeds.append(dict(id=f'{scene}_{i}',scene_key=scene,row_index=i,event_id=row['event_id'],
                              instruction=row['instruction_text'],mentions=[]))
    expected=2400
    if len(seeds)!=expected:
        raise ValueError(f'Expected {expected} events, got {len(seeds)}')
    dependencies=[ff.GT_SOURCE,*[study.TRI/'data'/f'{s}_api_input.csv' for s in SCENES],
                  Path(__file__).resolve(),Path(ff.__file__).resolve(),
                  study.ROOT/'tools/run_frame_first_fixed_points.py',
                  study.ROOT/'tools/run_speech_panel_retry.py',
                  study.ROOT/'MultiAgent/frame_pose_alignment.py',
                  study.ROOT/'MultiAgent/camera_geometry.py',
                  study.ROOT/'MultiAgent/qwen_video_compat.py',
                  study.TRI/'exam2/build_2d_eval_manifest.py',
                  ff.EVALUATOR,
                  study.ROOT/'tools/run_synced_panel_grounding.py',
                  study.ROOT/'tools/run_dynamic_occurrence_grounding.py']
    spec=dict(version='frame_first_full_scenes_v1',events=seeds,event_count=len(seeds),
              per_partition=dict(Counter(s['scene_key'] for s in seeds)),frames_per_event=56,frame_size=448,
              method='instruction-only occurrence extraction; full-event 56-frame video ranking; inspect ranked top three with same box-then-point system; inspect all three even after early valid point; choose point with maximum corrected gaze-in-box support; original order breaks ties',
              evaluation='frozen predictions; official Experiment 3 projected anchor manifest; original Point@100; separately audit uniquely matchable mention identities',
              optimization_split='Scene 1 and Scene 2 for choosing thresholds; Scene 4 locked confirmation',
              optimization_grid=dict(area_penalty=[0.0,0.25,0.5,1.0,2.0],
                                     minimum_in_box_hits=[0,1,2],switch_margin=[0.0,0.05,0.10]),
              source_hashes={str(x):study.sha_file(Path(x)) for x in dependencies})
    return spec


def freeze():
    ROOT.mkdir(parents=True,exist_ok=True)
    spec=build_spec()
    path=ROOT/'protocol.json'
    if path.is_file():
        previous=ff.read_json(path)
        if previous.get('events')!=spec['events'] or previous.get('version')!=spec['version']:
            raise ValueError('Frozen full-scene event list differs from current sources')
        if all(previous.get(k)==v for k,v in spec.items()):
            return
        spec['protocol_refrozen_before_inference'] = True
        spec['previous_protocol_sha256'] = study.sha_file(path)
    if any((ROOT/'events'/f"{event['id']}.json").is_file() for event in spec['events']):
        raise ValueError('Cannot refreeze protocol after inference has started')
    ff.save_json(path,spec)


def prepare_one(seed):
    dest=ROOT/'prepared'/(seed['id']+'.json')
    if dest.is_file():
        existing=ff.read_json(dest)
        if existing.get('id')!=seed['id']:
            raise ValueError('Prepared event key mismatch')
        return seed['id']
    builder=study.load_module('frame_first_full_manifest_builder',study.TRI/'exam2/build_2d_eval_manifest.py')
    event,health=prepare_seed(ROOT,seed,builder)
    event['prepare_health']=health
    ff.save_json(dest,event)
    return seed['id']


def prepare(workers=4):
    freeze()
    spec=ff.read_json(ROOT/'protocol.json')
    seeds=spec['events']
    prepared_dir=ROOT/'prepared'
    prepared_dir.mkdir(parents=True,exist_ok=True)
    completed={seed['id'] for seed in seeds if (prepared_dir/(seed['id']+'.json')).is_file()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(prepare_one,seed):seed['id'] for seed in seeds if seed['id'] not in completed}
        total=len(completed)
        for n,f in enumerate(as_completed(futures),1):
            event_id=f.result()
            completed.add(event_id)
            if n%20==0 or n==len(futures):
                ff.save_json(ROOT/'prepare_progress.json',dict(done=total+n,total=len(seeds),
                    partitions={scene:sum(seed['scene_key']==scene for seed in seeds if seed['id'] in completed)
                                for scene in SCENES}))
                print(f'PREPARE {total+n}/{len(seeds)} {event_id}',flush=True)



def valid_gaze_evidence(attempt):
    box=attempt.get('box')
    if not box:
        return 0.
    gaze=attempt.get('support',{}).get('gaze',{})
    if not gaze.get('in_frame'):
        return 0.
    left,top,right,bottom=box
    return (gaze['inside']+1)/(gaze['in_frame']+2)-(right-left)*(bottom-top)


def infer():
    spec=ff.read_json(ROOT/'protocol.json')
    seeds=spec['events']
    runner,q=model()
    totals=Counter()
    for n,seed in enumerate(seeds,1):
        path=ROOT/'events'/(seed['id']+'.json')
        if path.is_file():
            continue
        prepared_path=ROOT/'prepared'/(seed['id']+'.json')
        while not prepared_path.is_file():
            if not ROOT.joinpath('prepare_progress.json').is_file():
                time.sleep(10)
                continue
            progress=ff.read_json(ROOT/'prepare_progress.json')
            if progress['done']>=len(seeds):
                raise FileNotFoundError(prepared_path)
            time.sleep(10)
        event=ff.read_json(prepared_path)
        try:
            mentions=ff.recover_mentions(runner,q,event,ROOT/'language'/(seed['id']+'.json'))
            language_error=None
        except (ValueError,KeyError,TypeError) as exc:
            language_error=f'{type(exc).__name__}: {exc}'
            try:
                from tools.run_dynamic_occurrence_grounding import language_repair
                mentions=language_repair(runner,q,event,ROOT/'language'/(seed['id']+'_repair.json'))
                language_error=None
            except (ValueError,KeyError,TypeError) as repair_exc:
                language_error += f'; repair={type(repair_exc).__name__}: {repair_exc}'
                mentions=[]
        mentions=ff.normalize_mentions(event['instruction'],mentions)
        event['mentions']=mentions
        occurrences=[]
        lookup={p['panel_id']:p for p in event['panels']}
        for mention in mentions:
            context=mention_context(event,mention)
            route=dict(center=None,panels=event['panels'])
            if route['panels']:
                ranked,count,key=rank_frames(runner,q,route,context,ROOT)
            else:
                ranked,count,key=[],0,None
            attempts=[inspect(runner,q,event,mention,lookup[pid],context,ROOT) for pid in ranked]
            if attempts:
                best=selected_index(attempts)
                selected=attempts[best]
            else:
                best=0
                selected=dict(panel_id=None,status='no_candidate_frame',x_norm=None,y_norm=None)
            totals.update([a['status'] for a in attempts])
            occurrences.append(dict(mention_id=mention['mention_id'],mention=mention['text'],
                coreference_id=mention.get('coreference_id'),route='whole_event',speech_center=None,
                ranked=ranked,model_ranked_count=count,ranking_call=key,attempts=attempts,
                selected_attempt=best,selected_panel_id=selected['panel_id'],
                selection_scores=[valid_gaze_evidence(a) for a in attempts]))
        result=dict(event=seed['id'],instruction=event['instruction'],mentions=mentions,occurrences=occurrences,
                    language_error=language_error,gt_used_in_inference=False)
        ff.save_json(path,result)
        if n%10==0 or n==len(seeds):
            ff.save_json(ROOT/'infer_progress.json',dict(done=sum((ROOT/'events'/(s['id']+'.json')).is_file() for s in seeds),
                total=len(seeds),attempt_status=dict(totals)))
            print(f'INFER {n}/{len(seeds)} {seed["id"]} mentions={len(mentions)} statuses={dict(totals)}',flush=True)


def selected_index(attempts):
    valid = [i for i, attempt in enumerate(attempts) if attempt['status'] == 'point']
    return max(valid, key=lambda i: valid_gaze_evidence(attempts[i])) if valid else len(attempts)-1


def choose_prediction(occ,mode):
    tries=occ['attempts']
    if not tries:
        return dict(panel_id=None,status='no_candidate_frame',x_norm=None,y_norm=None)
    if mode=='first':
        return tries[0]
    if mode=='retry':
        return next((a for a in tries if a['status']=='point'),tries[-1])
    if mode=='confirm_three':
        i=selected_index(tries)
        return tries[i]
    raise ValueError(mode)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=STAGES)
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if args.stage=='prepare':
        prepare(args.workers)
    elif args.stage=='infer':
        infer()
    else:
        from tools.score_frame_first_full_scenes import score
        score()


if __name__=='__main__':
    main()
