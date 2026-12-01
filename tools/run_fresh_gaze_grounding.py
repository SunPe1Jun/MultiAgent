"""Run instruction parsing, 56-frame selection and post-selection gaze encoding on new events."""
import argparse
from collections import defaultdict
import csv
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from MultiAgent.asr import OfflineASR, clock_alignment, locate_audio
from MultiAgent.attention_volume import build_volume
from MultiAgent.gaze_evidence import gaze_records
from tools.audit_synced_panel_grounding import identity
from tools.compare_fixed_rgb_gaze_grids import gaze_field
from tools.export_recovered_clock_gaze import export as export_clock
from tools.frame_first_temporal_evidence import CLOCKS, READ, SOURCE, anchor_box, event_ids, save, word_intervals
from tools.iterate_qwen30b_frame_selection import target_text
from tools.prepare_region_proposal_iteration import native_views
from tools.recover_gaze_clock import OUT as CLOCK
from tools.refine_qwen30b_retry_points import native_frames
from tools.reparse_gaze_episode_grounding import parse
from tools.replay_gaze_crop_point_ranking import gaze_term
from tools.run_200_frame_first_grounding import extract_panels, probe_video
from tools.run_fixed_rgb_gaze_encoder import ARMS, TASK, load_model, predict, rgb_inputs
from tools.run_gaze_crop_handoff import cohort
from tools.run_gaze_episode_grounding import allocate
from tools.run_mention_temporal_retry import candidate_gaze, process, shortlist, views
from tools.run_qwen30b_all_retry import POINT_CHECK, binary_support, mark
from tools.run_qwen30b_gaze_crop import answer_completion
from tools.run_synced_panel_grounding import decode, response
from tools.score_frame_first_temporal_proposals import collisions, evaluator, own_row
from tools.score_gaze_crop_handoff import ff
from tools.score_gaze_episode_difficulty import difficulty

OUT = SOURCE.parent / 'fresh56_postselection_gaze_20261127'
METHODS = ('candidate_baseline', *ARMS)
SEED = 'after-selection-v1/'


def sample(*, expanded=False):
    excluded = set(event_ids() + cohort('previous12').ids + cohort('fresh12').ids)
    excluded.update(r['event'] for r in READ(CLOCK / 'transfer.json'))
    selected = []
    counts = defaultdict(int)
    target = 100 if expanded else 12
    for e in sorted(READ(SOURCE / 'protocol.json')['events'], key=lambda e: sha256((SEED+e['id']).encode()).digest()):
        if e['id'] in excluded:
            continue
        group = e['scene_key'], difficulty(dict(e, scene=e['scene_key']))
        quota = (9 if group[0] in ('scene1','scene2') else 8) if expanded else 1
        if counts[group] >= quota:
            continue
        obs = READ(SOURCE / 'prepared' / (e['id']+'.json'))
        if len(obs['panels']) == 56:
            selected.append(e['id'])
            counts[group] += 1
        if len(selected) == target:
            break
    assert len(selected) == target
    return selected


def event_inputs(eid, asr):
    event = READ(SOURCE / 'prepared' / (eid+'.json'))
    event['mentions'] = []
    pts, w, h = probe_video(event['video_path'])
    fresh, _, _ = extract_panels(event, pts, w, h, OUT)
    for before, after in zip(event['panels'], fresh, strict=True):
        for key in ('panel_id','source_frame_index','video_time'):
            assert before[key] == after[key]
        before.update(after)
    raw = gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
    unique = {s['telemetry_time_seconds']:s for s in raw}
    gaze = [unique[t] for t in sorted(unique)]
    alignment = clock_alignment(SimpleNamespace(video_path=event['video_path'], timed_samples=[(0., gaze[0])]))
    wav = locate_audio(event['video_path'])
    transcript = asr.transcribe(wav) if wav else dict(words=[], segments=[])
    recovered = None
    if not any(p['clock_source'] in CLOCKS for p in event['panels']):
        audit = READ(CLOCK / eid / 'clock.json')
        if audit['status'] == 'motion_supported' and audit['wrong_telemetry_control']['status'] == 'unresolved':
            export_clock(audit)
            with np.load(CLOCK / eid / 'gaze.npz') as data:
                recovered = dict(zip(data['panel_ids'].tolist(), data['heat'], strict=True))
            event['offset'] = audit['offset_seconds']
    frames, maps = [], {}
    for p in event['panels']:
        pid = p['panel_id']
        if recovered is None:
            time = p['telemetry_time']
            volume, _ = build_volume(gaze, query=time, pose=dict(p['camera'], telemetry_time_seconds=time),
                                     image_size=(112,112), clock_supported=p['clock_source'] in CLOCKS, history=.60)
            heat = volume.sum(axis=0)
        else:
            heat = recovered[pid]
            if heat.any():
                p['clock_source'] = 'VALIDATED_CANDIDATE'
        maps[pid] = heat
        y,x = np.unravel_index(heat.argmax(),heat.shape)
        peak = [(x+.5)/heat.shape[1],(y+.5)/heat.shape[0]] if heat.any() else None
        frames.append(dict(panel_id=pid, video_time=p['video_time'], supported_duration=float(heat.sum()),
                           crop_box=anchor_box(peak), hotspot_uv=peak))
    return event, maps, dict(frames=frames, recovered_clock=recovered is not None,
                             speech=dict(transcript=transcript, audio_to_video=alignment['audio_to_video']
                                         if alignment['clock_available'] else None))


def select(runner, qwen, event, evidence, heat):
    eid = event['id']
    event['mentions'] = parse(runner,qwen,event,root=OUT,reuse=False)
    speech = evidence['speech']
    aligned = word_intervals(event['instruction'],event['mentions'],speech['transcript'])
    first,last = event['panels'][0]['video_time'],event['panels'][-1]['video_time']
    for row in aligned.values():
        offset = speech['audio_to_video']
        span = [t+offset for t in row['audio_range']] if row['audio_range'] and offset is not None else None
        row['video_range'] = span if span and span[1]>=first and span[0]<=last else None
    speech['mentions'] = aligned
    save(OUT/'inputs'/eid/'evidence.json',evidence)
    plan = allocate(event,evidence)
    save(OUT/'allocation'/(eid+'.json'),plan)
    assignment = plan['assignments']
    windows = {mid:dict(t,views=shortlist(evidence['frames'],t['window'])) for mid,t in assignment.items()}
    native_views(event, {mid:dict(views=sorted(set(windows[mid]['views']+t['views'])))
                         for mid,t in assignment.items()}, OUT, OUT)
    panels = {p['panel_id']:p for p in event['panels']}
    rgb_rows = READ(OUT/'zoom'/eid/'frames.json') if assignment else {}
    evidence_frames = {f['panel_id']:f for f in evidence['frames']}
    winners = {}
    for m in event['mentions']:
        mid = m['mention_id']
        kwargs = dict(load_views=partial(views,root=OUT),allow_empty=True)
        window = process(runner,qwen,event,m,windows[mid],evidence,heat,panels,rgb_rows,**kwargs)
        bout = process(runner,qwen,event,m,assignment[mid],evidence,heat,panels,rgb_rows,refine_count=None,**kwargs)
        save(OUT/'selection'/eid/(mid+'.json'),dict(window=window,episodes=bout))
        anchor = max(window['candidates'],key=lambda p:window['candidates'][p]['fused'],default=None)
        candidates = [c for c in window['detailed']['candidates'] if c['panel_id']==anchor]
        candidates += [c for c in bout['detailed']['candidates'] if c['panel_id']!=anchor
                       and not assignment[mid]['fallback']]
        scores = {**window['candidates'],**bout['candidates']}
        def fused(c):
            pid = c['panel_id']
            g = candidate_gaze(c['point'],heat[pid],evidence_frames[pid],panels[pid])
            return c['visual'] + scores[pid]['asr_term'] + gaze_term(g)
        winners[mid] = max(candidates,key=fused,default=None)
    return winners


def infer(events, runner, qwen, *, arms=ARMS, asr=None):
    if asr is None:
        asr = OfflineASR(SOURCE.parent.parent/'ASR/faster-whisper-small.en',device='cpu',compute_type='int8')
    for eid in events:
        dest = OUT/'predictions'/(eid+'.json')
        if dest.exists():
            continue
        event, heat, evidence = event_inputs(eid,asr)
        winners = select(runner,qwen,event,evidence,heat)
        selected = {c['panel_id'] for c in winners.values() if c}
        results = []
        with TemporaryDirectory() as tmp:
            paths = native_frames(event,selected,Path(tmp)) if selected else {}
            for m in event['mentions']:
                winner = winners[m['mention_id']]
                record = dict(mention=m,winner=winner,arms={})
                if winner:
                    pid = winner['panel_id']
                    with Image.open(paths[pid]) as im:
                        rgb = im.convert('RGB').resize((896,896),Image.Resampling.LANCZOS)
                    batch, digest = rgb_inputs(runner,qwen,rgb,target_text(event,m)+TASK)
                    field = gaze_field(heat[pid])
                    record.update(pixel_sha256=digest,heat_active=bool(field.any()))
                    for arm in arms:
                        if arm != 'uniform' and not field.any() and 'uniform' in record['arms']:
                            record['arms'][arm] = dict(point=record['arms']['uniform']['point'],reused='uniform')
                        else:
                            record['arms'][arm] = predict(runner,qwen,batch,field,arm,token_gain=True)
                results.append(record)
        save(dest,dict(event=eid,source_indices=[p['source_frame_index'] for p in event['panels']],results=results))
        print('finished',eid,len(results),flush=True)


def current_heat(panel, gaze, recovered):
    if recovered is not None:
        return recovered[panel['panel_id']]
    t = panel['telemetry_time']
    volume,_ = build_volume(gaze,query=t,pose=dict(panel['camera'],telemetry_time_seconds=t),
                            image_size=(112,112),clock_supported=panel['clock_source'] in CLOCKS,history=.60)
    return volume.sum(axis=0)


def video_grounding(event, records, runner, qwen, heats):
    """Give the VLM the full temporal context and each mention's freshly ranked alternatives."""
    eid = event['id']
    descriptions = []
    allowed = {}
    for r in records:
        m = r['mention']
        trace = READ(OUT/'selection'/eid/(m['mention_id']+'.json'))
        scores = {**trace['window']['candidates'],**trace['episodes']['candidates']}
        ordered = sorted(scores,key=lambda pid:scores[pid]['fused'],reverse=True)
        allowed[m['mention_id']] = ordered
        descriptions.append(dict(id=m['mention_id'],target=m['text'],window_seconds=trace['window']['window'],
                                 candidate_frames=ordered))
    panels = event['panels']
    prompt = ('Instruction: '+event['instruction']+'\nThe video contains the chronological frames listed below. '
              'For each referring expression, choose the frame from its candidates that best shows the intended '
              'target in context. The candidates are ordered by visual, speech and gaze evidence. '
              'Return a JSON object mapping each expression ID to one frame ID.\n'+
              json.dumps(descriptions)+'\nFrame ID and video time in seconds:\n'+
              ' '.join(f"{p['panel_id']}={p['video_time']:.3f}" for p in panels))
    stop,_ = answer_completion(runner,1,lambda _,raw:isinstance(decode(raw),dict),'frame_ids')
    raw,key = response(runner,qwen,OUT/'video56',panels,prompt,True,stop_at_eos=True,stopping_criteria=stop)
    receipt = READ(OUT/'video56/calls'/(key+'.json'))
    assert receipt['vision_grid']==[[28,28,28]] and receipt['panel_ids']==[p['panel_id'] for p in panels]
    choices = decode(raw)
    choices = choices if isinstance(choices,dict) else {}
    selected = {mid:choices[mid] for mid,ids in allowed.items() if isinstance(choices.get(mid),str) and choices[mid] in ids}
    answers = {}
    with TemporaryDirectory() as tmp:
        paths = native_frames(event,set(selected.values()),Path(tmp)) if selected else {}
        for rec in records:
            m = rec['mention']
            mid = m['mention_id']
            if mid not in selected:
                answers[mid] = dict(panel_id=None,arms={},heat_active=False)
                continue
            pid = selected[mid]
            with Image.open(paths[pid]) as im:
                rgb = im.convert('RGB').resize((896,896),Image.Resampling.LANCZOS)
            batch,digest = rgb_inputs(runner,qwen,rgb,target_text(event,m)+TASK)
            field = gaze_field(heats[pid])
            arms = {}
            for arm in ARMS:
                if arm != 'uniform' and not field.any():
                    arms[arm] = dict(point=arms['uniform']['point'],reused='uniform')
                else:
                    arms[arm] = predict(runner,qwen,batch,field,arm,token_gain=True)
            answers[mid] = dict(panel_id=pid,arms=arms,heat_active=bool(field.any()),pixel_sha256=digest)
    save(OUT/'video56/events'/(eid+'.json'),dict(call=key,allowed=allowed,parsed=choices,answers=answers))


def integrate(events, runner, qwen, *, arms=ARMS, joint_video=True):
    for eid in events:
        event = READ(SOURCE/'prepared'/(eid+'.json'))
        for panel in event['panels']:
            fresh = OUT/'frames'/eid/(panel['panel_id']+'.jpg')
            panel.update(frame_path=str(fresh), rgb_sha256=ff.study.sha_file(fresh))
        panels = {p['panel_id']:p for p in event['panels']}
        evidence = READ(OUT/'inputs'/eid/'evidence.json')
        frames = {f['panel_id']:f for f in evidence['frames']}
        if evidence['recovered_clock']:
            with np.load(CLOCK/eid/'gaze.npz') as data:
                recovered = dict(zip(data['panel_ids'].tolist(), data['heat'], strict=True))
        else:
            recovered = None
        samples = gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
        unique = {s['telemetry_time_seconds']:s for s in samples}
        gaze = [unique[t] for t in sorted(unique)]
        merged = {}
        records = READ(OUT/'predictions'/(eid+'.json'))['results']
        heats = {pid:current_heat(p,gaze,recovered) for pid,p in panels.items()}
        for rec in records:
            if not rec['winner']:
                continue
            mid, pid = rec['mention']['mention_id'], rec['winner']['panel_id']
            panel = panels[pid]
            frame = frames[pid]
            heat = heats[pid]
            assert abs(float(heat.sum())-frame['supported_duration']) < 1e-6
            base = tuple(rec['winner']['point'])
            pools = {}
            for arm in arms:
                new = rec['arms'][arm]['point']
                pools[arm] = [base] if new is None else list(dict.fromkeys([base,tuple(new)]))
            points = list(dict.fromkeys(xy for pool in pools.values() for xy in pool))
            pair = views(eid,panel,frame,root=OUT)
            visual = binary_support(runner,qwen,[mark(pair,xy) for xy in points],target_text(event,rec['mention'])+POINT_CHECK)
            scores = {xy:v+gaze_term(candidate_gaze(xy,heat,frame,panel)) for xy,v in zip(points,visual,strict=True)}
            merged[mid] = dict(panel_id=pid,points=points,scores=[scores[p] for p in points],
                               winners={arm:max(pool,key=scores.get) for arm,pool in pools.items()})
        save(OUT/'integration'/(eid+'.json'),merged)
        if joint_video:
            video_grounding(event,records,runner,qwen,heats)
        print('verified',eid,flush=True)


def evaluate(events, include_integration=False, report_dir=None):
    report_dir = OUT if report_dir is None else report_dir
    metadata = [READ(SOURCE/'prepared'/(eid+'.json')) for eid in events]
    with (SOURCE/'evaluation/projected_gt_manifest.csv').open(encoding='utf-8-sig',newline='') as source:
        rows = [r for r in csv.DictReader(source) if r['scene']+'_'+r['row_index'] in events]
    manifest = report_dir/'evaluation/manifest.csv'
    ff.study.write_csv(manifest,rows, list(rows[0]))
    labels, gt = defaultdict(set), {}
    for r in rows:
        eid = r['scene']+'_'+r['row_index']
        labels[eid].add(r['referent_name'])
        if r['projection_valid']=='True':
            gt[eid,r['panel_id'],r['referent_name']] = tuple(float(r[k]) for k in
                                                            ('gt_u_norm','gt_v_norm','image_width','image_height'))
    runs, detail, by_tier = {}, [], {}
    methods = (*METHODS,*('integrated_'+arm for arm in ARMS),*('video56_'+arm for arm in ARMS)) if include_integration else METHODS
    for e in metadata:
        eid = e['id']
        by_tier[eid] = difficulty(e)
        records = READ(OUT/'predictions'/(eid+'.json'))['results']
        merged = READ(OUT/'integration'/(eid+'.json')) if include_integration else {}
        video = READ(OUT/'video56/events'/(eid+'.json'))['answers'] if include_integration else {}
        mapped = identity([r['mention'] for r in records],labels[eid])
        runs[eid] = {arm:[] for arm in methods}
        for rec in records:
            m, winner = rec['mention'], rec['winner']
            mid = m['mention_id']
            row = dict(event=eid,tier=by_tier[eid],mention=m['text'],mention_id=mid,
                       target=mapped.get(mid),heat_active=rec.get('heat_active',False))
            for arm in methods:
                xy = None
                pid = winner['panel_id'] if winner else None
                if arm.startswith('video56_'):
                    pid = video[mid]['panel_id']
                    row['video_heat_active'] = video[mid]['heat_active']
                    xy = video[mid]['arms'][arm.removeprefix('video56_')]['point'] if pid else None
                elif winner and arm.startswith('integrated_'):
                    assert merged[mid]['panel_id'] == winner['panel_id']
                    xy = merged[mid]['winners'][arm.removeprefix('integrated_')]
                elif winner:
                    xy = winner['point'] if arm=='candidate_baseline' else rec['arms'][arm]['point']
                x,y = xy or (None,None)
                pred = dict(mention=m['text'],mention_id=mid,panel_id=pid,
                            x_norm=x,y_norm=y)
                runs[eid][arm].append(pred)
                row[arm] = own_row(pred,row['target'],gt,eid)
            detail.append(row)
    summary = {}
    for arm in methods:
        evaluator(metadata,runs,manifest,report_dir/'evaluation',arm)
        official = ff.study.read_csv(report_dir/'evaluation'/arm/'2d_eval_detail.csv')
        tiers = {}
        for tier in ('all','simple','medium'):
            sub = [r for r in official if tier=='all' or by_tier[r['scene']+'_'+r['row_index']]==tier]
            records = [r for r in detail if tier=='all' or r['tier']==tier]
            tiers[tier] = dict(**ff.point100_totals(sub),mapped=sum(r['target'] is not None for r in records),
                               own_hits=sum(bool(r[arm]['hit100']) for r in records),mentions=len(records),
                               heat_active=sum(r['video_heat_active' if arm.startswith('video56_') else 'heat_active']
                                               for r in records))
        summary[arm]=tiers
    save(report_dir/'summary.json',summary)
    save(report_dir/'occurrences.json',detail)
    save(report_dir/'duplicate_points.json',{eid:{arm:collisions(preds) for arm,preds in methods.items()}
                                      for eid,methods in runs.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-only',action='store_true')
    parser.add_argument('--integrate-only',action='store_true')
    args=parser.parse_args()
    events=sample()
    if not args.score_only:
        runner,qwen = load_model()
    if not args.score_only and not args.integrate_only:
        save(OUT/'protocol.json',dict(seed=SEED,events=events,model='Qwen3-VL-30B-A3B-Instruct',
             sample='one simple and one medium per partition with 56 prepared PTS',methods=METHODS))
        infer(events,runner,qwen)
    if not args.score_only:
        integrate(events,runner,qwen)
    evaluate(events,include_integration=all((OUT/'video56/events'/(eid+'.json')).exists() for eid in events))
