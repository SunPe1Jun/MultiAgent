"""Restore the cue-aware global selector and rank alternate views on unresolved mentions."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from MultiAgent.asr import clock_alignment
from MultiAgent.telemetry import load_telemetry
from tools import run_frame_first_joint_multiframe as joint
from tools import run_joint_multiframe_visual_prompt as cue
from tools import run_frame_first_temporal_proposals as proposals
from tools.frame_first_temporal_evidence import ROOT as PREVIOUS, READ, event_data, event_ids, save
from tools.run_synced_panel_grounding import response, decode
from tools.run_speech_panel_retry import inspect, mention_context


ROOT = PREVIOUS.parent / 'frame_first_restored_56_20261125'
METHODS = ('relative_rgb', 'crop_visual', 'crop_weighted', 'sam_visual', 'sam_weighted')
RETRIES = 2
MIXED = 'crop_weighted_then_visual'


def check_cache_contract():
    """Bind all inference caches in this experiment to their model and selection policy."""
    import torch
    import transformers

    path = ROOT/'cache_contract.json'
    model_dir = Path(joint.ff.study.MODEL)
    contract = {'pipeline':'restored56_relative_v1','model':str(model_dir.resolve()),
                'model_config_sha256':joint.ff.study.sha_file(model_dir/'config.json'),
                'torch':torch.__version__,'transformers':transformers.__version__,
                'dtype':'bfloat16','events':event_ids(),'global_frames':56,'backup_frames':proposals.VIEWS,
                'additional_localizations':RETRIES,'speech_origin':'dataset_audio_to_video',
                'localizer':'single_image_greedy','proposals':'independent_paired_images',
                'relative_visual_weight':.75,'asr_weight':proposals.LAMBDA_ASR,'gaze_weight':proposals.LAMBDA_GAZE}
    if path.exists() and READ(path)!=contract:
        raise ValueError(f'Existing results at {ROOT} use a different inference contract')
    if not path.exists():
        save(path,contract)


def marked_inputs(event):
    eid = event['id']
    dev = PREVIOUS.parent / 'frame_first_joint_multiframe_visual_cues_20261125'
    source = dev if (dev / 'events' / f'{eid}.json').is_file() else PREVIOUS.parent / 'frame_first_joint_multiframe_cue_refinement_20261125'
    archive = READ(source / 'events' / f'{eid}.json')
    spec = READ(source / 'calls' / (archive['joint_call'] + '.json'))
    if source == dev:
        frames = cue.marked_frames({'id':eid}, event, 'development')
    else:
        frames = []
        for panel in event['panels']:
            path = cue.ROOT / 'overlay_inputs' / eid / (panel['panel_id'] + '.png')
            frames.append(dict(panel, frame_path=str(path), rgb_sha256=joint.ff.study.sha_file(path)))
    assert [p['rgb_sha256'] for p in frames] == spec['image_sha256']
    assert spec['panel_ids'] == [p['panel_id'] for p in frames] and len(frames) == 56
    assert f"Instruction: {event['instruction']}\n" in spec['prompt']
    return frames, spec['prompt'], archive['joint_call']


def localize(runner, qwen, event, mention, panel_id, out=ROOT):
    if panel_id is None:
        return dict(mention_id=mention['mention_id'], mention=mention['text'], panel_id=None,
                    x_norm=None, y_norm=None, status='no_selected_frame')
    panel = next(p for p in event['panels'] if p['panel_id']==panel_id)
    result = inspect(runner, qwen, event, mention, panel, mention_context(event, mention), out/'locator')
    return dict(result, mention_id=mention['mention_id'], mention=mention['text'])


def localized(row):
    return row['status'] == 'point'


def primary(runner,qwen,event,out=ROOT,inputs=None,*,stop_at_eos=False,stopping_criteria=None):
    eid = event['id']
    path = out/'primary'/f'{eid}.json'
    if path.exists():
        return READ(path)
    frames, prompt, old_key = inputs if inputs is not None else marked_inputs(event)
    raw, key = response(runner,qwen,out/'selector',frames,prompt,True,512,stop_at_eos=stop_at_eos,
                        stopping_criteria=stopping_criteria)
    receipt = READ(out/'selector'/'calls'/(key+'.json'))
    assert receipt['vision_grid'] == [[28,28,28]]
    ids = [p['panel_id'] for p in frames]
    try:
        selections = joint.parse_referents(raw, event['mentions'], ids)
    except ValueError:
        if not stop_at_eos:
            raise
        selections = joint.parse_referents('[]',event['mentions'],ids)
    by_mid = {m['mention_id']:m for m in event['mentions']}
    refs = [localize(runner,qwen,event,by_mid[s['mention_id']],s.get('panel_id'),out) for s in selections]
    assert len(refs)==len(by_mid) and len({r['mention_id'] for r in refs})==len(by_mid)
    result = dict(event=eid, selection_call=key, historical_request=old_key,
                  selections=selections, referents=refs)
    save(path,result)
    return result


def corrected_evidence(eid, previous=PREVIOUS):
    event = event_data(eid)
    evidence = READ(previous/'inputs'/eid/'evidence.json')
    telemetry = load_telemetry(Path(event['telemetry_path']))
    first = min(telemetry, key=lambda r: r['timestamp'])
    clock = clock_alignment(SimpleNamespace(video_path=event['video_path'], timed_samples=[(0., first)]))
    times = [f['video_time'] for f in evidence['frames']]
    for row in evidence['speech']['mentions'].values():
        audio = row['audio_range']
        span = [t + clock['audio_to_video'] for t in audio] if audio and clock['clock_available'] else None
        row['video_range'] = span if span and span[1] >= times[0] and span[0] <= times[-1] else None
    evidence['speech']['audio_to_video'] = clock['audio_to_video']
    evidence['speech']['source'] = clock['calibration_status']
    return evidence


def candidate_frames(evidence, mid, anchor):
    frames = evidence['frames']
    ids = [r['panel_id'] for r in frames]
    mass, uniform = proposals.speech_mass(frames, evidence['speech']['mentions'].get(mid, {}))
    indices = [ids.index(anchor)] if anchor else []
    preferred = []
    for i in np.argsort(-(mass/uniform), kind='stable'):
        if mass[i]/uniform[i] <= 1.05:
            break
        if i not in indices and all(abs(i - j) >= 5 for j in preferred):
            preferred.append(int(i))
        if len(preferred) == 2:
            break
    indices.extend(preferred)
    # Farthest-in-time coverage fills the remaining slots. Endpoints can compete naturally.
    if not indices:
        indices.append(len(ids)//2)
    while len(indices) < proposals.VIEWS:
        i = max(range(len(ids)), key=lambda i: min(abs(frames[i]['video_time'] - frames[j]['video_time']) for j in indices))
        indices.append(i)
    return [ids[i] for i in sorted(indices)]


def relative_order(runner,qwen,event,mention,marked,ids,out=ROOT,*,stop_at_eos=False,stopping_criteria=None):
    prompt = (mention_context(event, mention) +
              'Compare the eight labeled views together. The cyan ring marks gaze and orange marks the hand ray. '
              'Rank frames by how clearly this specific referent and its relationship to the scene can be seen. '
              f'Return a JSON array of these frame labels in best-to-worst order: {" ".join(ids)}.')
    by_panel = {p['panel_id']: p for p in marked}
    raw, call = response(runner,qwen,out/'backup_selector',[by_panel[p] for p in ids],prompt,True,
                        128,stop_at_eos=stop_at_eos,stopping_criteria=stopping_criteria)
    parsed = decode(raw)
    proposed = list(dict.fromkeys(p for p in parsed if isinstance(p,str) and p in ids)) if isinstance(parsed,list) else []
    return proposed, call


def generate_masks(sam, processor, event, ids, heat, out=ROOT):
    from tools.frame_first_sam_proposals import generate
    folder = out/'sam'/event['id']
    folder.mkdir(parents=True,exist_ok=True)
    for i, panel in enumerate(event['panels']):
        if panel['panel_id'] not in ids:
            continue
        path = folder/f"{panel['panel_id']}.json"
        if path.exists() and path.with_suffix('.npz').exists():
            continue
        with Image.open(panel['frame_path']) as image:
            records, masks, count = generate(sam,processor,image.convert('RGB'),heat[i])
        np.savez_compressed(path.with_suffix('.npz'), masks=masks)
        save(path, {'candidates':records,'before_suppression':count})


def ranked_candidates(rows, order, metric, first):
    # Missing proposals leave the full RGB candidate eligible. Use ordinal cross-view evidence.
    values = []
    for row in rows:
        pid = row['panel_id']
        relative = (len(order)-order.index(pid))/len(order) if pid in order else 0.
        visual = .75*relative + .25*(row['visual_raw']/4 if row['box'] else 0.)
        score = visual + (row['weighted']-row['visual'] if metric=='weighted' else 0.)
        if pid != first:
            values.append((score, relative, pid))
    return [p for _,_,p in sorted(values, reverse=True)]


def add_mixed_retries(record):
    results=[]
    for first in record['predictions']['primary']:
        chosen=first
        if not localized(first):
            trace=record['traces'][first['mention_id']]
            top=trace['ranking']['crop_weighted'][0]
            second=next(p for p in trace['ranking']['crop_visual'] if p!=top)
            trace['ranking'][MIXED]=[top,second]
            trace['attempts'][MIXED]=[]
            for pid in (top,second):
                trace['attempts'][MIXED].append(pid)
                candidate=trace['localizations'][pid]
                if localized(candidate):
                    chosen=candidate
                    break
        results.append(chosen)
    record['predictions'][MIXED]=results
    return record


def recover_event(runner, qwen, sam, processor, event, root=ROOT, previous=PREVIOUS, marked=None, routes=('crop','sam')):
    eid = event['id']
    out = root/'recovery'/f'{eid}.json'
    if out.is_file():
        return READ(out)
    baseline = READ(root/'primary'/out.name)['referents']
    by_mid = {r['mention_id']:r for r in baseline}
    if marked is None:
        marked, _, _ = marked_inputs(event)
    evidence = corrected_evidence(eid,previous)
    with np.load(previous/'inputs'/eid/'density.npz') as archive:
        heat = archive['heat']
    methods=[c for c in METHODS if c=='relative_rgb' or c.split('_',1)[0] in routes]
    runs = {'primary':baseline, **{c:[] for c in methods}}
    traces = {}
    for mention in event['mentions']:
        mid = mention['mention_id']
        first = by_mid[mid]
        if localized(first):
            for c in methods:
                runs[c].append(first)
            continue
        ids = candidate_frames(evidence,mid,first['panel_id'])
        order, call = relative_order(runner,qwen,event,mention,marked,ids,root)
        context = {'views':{mid:ids},'suggestions':{mid:order[:5]}}
        ranked = {'relative_rgb':[p for p in dict.fromkeys(order+ids) if p!=first['panel_id']]}
        details = {}
        for route in routes:
            if route=='sam' and mention['kind']!='object':
                for metric in ('visual','weighted'):
                    ranked[f'sam_{metric}']=ranked[f'crop_{metric}']
                continue
            if route=='sam':
                generate_masks(sam,processor,event,ids,heat,root)
            try:
                proposal = proposals.route_pass(event,mention,route,context,evidence,heat,root)
            except proposals.PendingImageCall as missing:
                proposals.resolve_batch(runner,qwen,{missing.path:missing},paired=True)
                proposal = proposals.route_pass(event,mention,route,context,evidence,heat,root)
            details[route] = proposal['call']
            for metric in ('visual','weighted'):
                ranked[f'{route}_{metric}'] = ranked_candidates(proposal['views'],order,metric,first['panel_id'])
        attempted, resolved = {}, {}
        for method, ordering in ranked.items():
            attempted[method] = []
            final = first
            for pid in ordering[:RETRIES]:
                if pid not in resolved:
                    resolved[pid] = localize(runner,qwen,event,mention,pid,root)
                attempt = resolved[pid]
                attempted[method].append(pid)
                if localized(attempt):
                    final = attempt
                    break
            runs[method].append(final)
        traces[mid] = {'first_frame':first['panel_id'], 'views':ids, 'relative_order':order,
                       'relative_call':call, 'proposal_calls':details, 'ranking':ranked, 'attempts':attempted,
                       'localizations':resolved, 'speech':evidence['speech']['mentions'].get(mid,{})}
    record = {'event':eid,'predictions':runs,'traces':traces,'gt_used_in_inference':False}
    add_mixed_retries(record)
    save(out, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['primary','recovery','mixed'])
    args = parser.parse_args()
    check_cache_contract()
    if args.phase=='mixed':
        for eid in event_ids():
            path=ROOT/'recovery'/f'{eid}.json'
            save(path,add_mixed_retries(READ(path)))
        return
    runner,qwen = joint.model()
    if args.phase=='recovery':
        from transformers import SamModel, SamProcessor
        sam_dir = PREVIOUS.parent.parent/'sam-base'
        processor = SamProcessor.from_pretrained(sam_dir,local_files_only=True)
        sam = SamModel.from_pretrained(sam_dir,local_files_only=True).to('cuda').eval()
    for i,eid in enumerate(event_ids(),1):
        event = event_data(eid)
        if args.phase=='primary':
            refs = primary(runner,qwen,event)['referents']
        else:
            refs = recover_event(runner,qwen,sam,processor,event)['predictions']['sam_weighted']
        print(args.phase, i, eid, dict(Counter(r['status'] for r in refs)), flush=True)


if __name__=='__main__':
    main()
