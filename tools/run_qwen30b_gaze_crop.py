"""Swap the dual-image grounding model on frozen Frame-First inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from difflib import SequenceMatcher

import numpy as np
from PIL import Image

from MultiAgent.qwen_video_compat import ensure_timestamp_video_rope
from tools import run_frame_first_temporal_proposals as proposal
from tools import run_restored_multiframe_grounding as baseline
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.replay_gaze_crop_point_ranking import ROOT as RELATIONS, point_heat_rows
from tools.run_gaze_crop_coordinate_grounding import ROOT as COORDS, proposal_answer, soft_point
from tools.run_gaze_crop_handoff import ROOT as HANDOFF, cohort, corners, joint
from tools.run_region_proposal_iteration import generate_pair

MODEL = Path('/workspace/usr3/Qwen3-VL-30B-A3B-Instruct')
OUT = COORDS.parent/'frame_first_qwen30b_gaze_crop_20261126'
OPEN_OUTPUT = OUT/'open_output'
SPLITS = ('previous12', 'fresh12')
METHODS = ('8b_replay', '30b_fixed', '30b_rerank')


def load_model():
    qwen = joint.ff.study.visual().load_qwen_module(joint.ff.study.TRI)
    runner = qwen.LocalQwen3VLRunner(str(MODEL), 'bfloat16', False, 196, True, 'image', 1, None, None, 'debug')
    runner.load()
    video_compat = ensure_timestamp_video_rope(runner.model)
    param = next(runner.model.parameters())
    assert str(param.dtype) == 'torch.bfloat16'
    device_map = getattr(runner.model, 'hf_device_map', {})
    save(OUT/'runtime.json', {'model': str(MODEL), 'class': type(runner.model).__name__,
                             'model_type':runner.model.config.model_type, 'dtype':str(param.dtype),
                             'device_map':{k:str(v) for k,v in device_map.items()},
                             'transformers':__import__('transformers').__version__,
                             'video_compat':video_compat})
    return runner, qwen


def coordinates(raw, crop, allow_embedded):
    allow_crop = crop != [0,0,SIZE,SIZE]
    box,point = proposal_answer(raw,allow_crop,crop)
    if box[0] or not allow_embedded:
        return box,point
    # Only accept complete arrays that explicitly identify their image and match the original schema.
    decoder = json.JSONDecoder()
    answers = []
    for match in re.finditer(r'\[\s*[1-4]\s*,\s*"[FZ]"\s*,',raw):
        try:
            _,end = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        candidate = proposal_answer(raw[match.start():match.start()+end],allow_crop,crop)
        if candidate[0][0] and candidate not in answers:
            answers.append(candidate)
    return answers[0] if len(answers)==1 else (box,point)


def answer_completion(runner, count, complete, stop_label):
    from transformers import StoppingCriteriaList

    initial_width = None
    reasons = [None]*count
    eos = set(runner.model.generation_config.eos_token_id)

    def finished(input_ids,scores):
        nonlocal initial_width
        if initial_width is None:
            initial_width = input_ids.shape[1]-1
        generated = input_ids.shape[1]-initial_width
        if generated % 16:
            return input_ids.new_zeros((count,),dtype=runner.runtime.torch.bool)
        for i,tokens in enumerate(input_ids[:,initial_width:].tolist()):
            if reasons[i] is not None:
                continue
            if any(token in eos for token in tokens):
                reasons[i] = 'model_eos'
                continue
            raw = runner.processor.tokenizer.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if complete(i,raw):
                reasons[i] = stop_label
                continue
            # A periodic suffix has made no progress across three complete repetitions.
            for period in range(8,min(len(tokens)//3,512)+1):
                if tokens[-period:]==tokens[-2*period:-period]==tokens[-3*period:-2*period]:
                    reasons[i] = 'repeated_cycle'
                    break
            if reasons[i] is None and generated % 64 == 0:
                clauses = [part.strip() for part in re.split(r'(?<=[.!?])\s+|\n+',raw) if len(part.strip())>=40]
                if len(clauses)>=9 and all(any(SequenceMatcher(None,part,old).ratio()>=.9 for old in clauses[-9:-3])
                                          for part in clauses[-3:]):
                    reasons[i] = 'repeated_prose'
        return input_ids.new_tensor([r is not None for r in reasons],dtype=runner.runtime.torch.bool)

    return StoppingCriteriaList([finished]), reasons


def coordinate_completion(runner,crops):
    return answer_completion(runner,len(crops),lambda i,raw:coordinates(raw,crops[i],True)[1] is not None,
                             'coordinate_array')


def proposal_rows(raw, ids, frame_data, heat, trace, mid, allow_embedded=False):
    coords, points = {}, {}
    frames = {f['panel_id']:f for f in frame_data['frames']}
    for pid, txt in zip(ids, raw, strict=True):
        box = frames[pid]['crop_box']
        coords[pid],points[pid] = coordinates(txt,box,allow_embedded)
    rows = proposal.rank_rows('crop', coords, ids, frames, heat, {}, trace['relative_order'][:5],
                              frame_data['speech']['mentions'].get(mid, {}))
    for row in rows:
        row['point'] = points[row['panel_id']] if row['box'] else None
    return rows


def matched_inputs(event,m,batch,archived_ids,ids):
    eid,mid = event['id'],m['mention_id']
    source = READ(COORDS/batch.name/'proposals'/eid/f'{mid}.json')['either']
    registered = READ(HANDOFF/batch.name/'registered'/eid/f'{mid}.json')
    frames = {p['panel_id']:p for p in event['panels']}
    pairs,prompts,hashes = [],[],[]
    for pid in ids:
        i = archived_ids.index(pid)
        frame = frames[pid]
        with Image.open(frame['frame_path']) as image, Image.open(batch.proposals/'zoom'/eid/f'{pid}.png') as zoom:
            full, detail = image.convert('RGB'), zoom.convert('RGB')
        crop = registered['crop_boxes'][pid]
        if crop != [0,0,SIZE,SIZE]:
            corners(full, [v/SIZE for v in crop], (55,233,255))
        assert [hashlib.sha256(im.tobytes()).hexdigest() for im in (detail,full)] == registered['pixel_sha256'][i]
        pairs.append((detail, full))
        prompts.append(source['prompts'][i])
        hashes.append(registered['pixel_sha256'][i])
    return pairs,prompts,hashes


def proposals_30b(runner,qwen,event,m,trace,batch,evidence,heat,folder,token_budget):
    eid,mid = event['id'],m['mention_id']
    path = folder/'proposals'/eid/f'{mid}.json'
    if path.is_file():
        return READ(path)
    ids = trace['views']
    pairs,prompts,hashes = matched_inputs(event,m,batch,ids,ids)
    stopping,reasons = None,None
    if token_budget is None:
        crops = {row['panel_id']:row['crop_box'] for row in evidence['frames']}
        stopping,reasons = coordinate_completion(runner,[crops[pid] for pid in ids])
    raw, grid = generate_pair(runner,qwen,pairs,prompts,max_new_tokens=token_budget,stopping_criteria=stopping)
    if reasons is not None:
        reasons = [reason or 'model_eos' for reason in reasons]
    result = {'views':proposal_rows(raw,ids,evidence,heat,trace,mid,allow_embedded=token_budget is None),
              'raw':raw,'prompts':prompts,'pixel_sha256':hashes,'vision_grid':grid,'max_new_tokens':token_budget,
              'completion':reasons}
    save(path,result)
    return result


def choose(runner,qwen,event,m,first,rows,schedule,panels,folder):
    lookup = {row['panel_id']:row for row in rows}
    chosen = first
    attempts = []
    for pid in schedule:
        row = lookup[pid]
        box, point = row['box'],row['point']
        if point is not None:
            chosen = dict(mention_id=m['mention_id'],mention=m['text'],panel_id=pid,status='point',
                          x_norm=point[0], y_norm=point[1], box=box, used_proposal_point=True)
        elif box:
            chosen = soft_point(runner,qwen,event,m,panels[pid],box,folder)
        else:
            chosen = baseline.localize(runner,qwen,event,m,pid,folder/'rgb_fallback')
        attempts.append(chosen)
        if chosen['status']=='point':
            return chosen, {'schedule':schedule,'attempts':attempts}
    return first, {'schedule':schedule,'attempts':attempts}


def run_event(runner,qwen,batch,event,root,token_budget):
    eid = event['id']
    folder = root/batch.name
    key = f'{eid}.json'
    dest = folder/'events'/key
    if dest.is_file():
        return READ(dest)
    archived = READ(batch.restored/'recovery'/key)
    original = READ(RELATIONS/batch.name/'point_heat'/key)
    runs = {METHODS[0]:original['predictions'], **{m:[] for m in METHODS[1:]}}
    traces = {}
    panels = {p['panel_id']:p for p in event['panels']}
    evidence = baseline.corrected_evidence(eid,batch.evidence)
    with np.load(batch.evidence/'inputs'/eid/'density.npz') as f:
        heat = f['heat']
    heat_by_panel = dict(zip(panels,heat,strict=True))
    for m,first in zip(event['mentions'],archived['predictions']['primary'],strict=True):
        mid = m['mention_id']
        assert first['mention_id']==mid
        trace = archived['traces'].get(mid)
        if trace is None:
            for method in METHODS[1:]:
                runs[method].append(first)
            continue
        record = proposals_30b(runner,qwen,event,m,trace,batch,evidence,heat,folder,token_budget)
        rows = point_heat_rows(record['views'],heat_by_panel,panels)
        weighted = baseline.ranked_candidates(rows,trace['relative_order'],'weighted',first['panel_id'])
        visual = baseline.ranked_candidates(rows,trace['relative_order'],'visual',first['panel_id'])
        choices = (original['traces'][mid]['schedule'],[weighted[0], next(pid for pid in visual if pid!=weighted[0])])
        traces[mid] = {}
        for method,schedule in zip(METHODS[1:],choices,strict=True):
            result,audit = choose(runner,qwen,event,m,first,rows,schedule,panels,folder)
            runs[method].append(result)
            traces[mid][method] = audit
    result = {'event':eid,'predictions':runs,'traces':traces,'gt_used_in_inference':False}
    save(dest,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=SPLITS, action='append')
    parser.add_argument('--replay-72', action='store_true', help='Use the original 72-token model-only comparison')
    args = parser.parse_args()
    batches = [cohort(s) for s in (args.split or SPLITS)]
    root,token_budget = (OUT,72) if args.replay_72 else (OPEN_OUTPUT,None)
    config = {'model':str(MODEL),'config_sha256':joint.ff.study.sha_file(MODEL/'config.json'),
              'weights_index_sha256':joint.ff.study.sha_file(MODEL/'model.safetensors.index.json'),
              'dtype':'bfloat16','generation_tokens':token_budget,'frames':56,'shortlist':8,'retries':2,
              'cohorts':{b.name:b.ids for b in batches},'methods':METHODS,
              'stop_at_complete_array':token_budget is None}
    save(root/'protocol.json',config)
    runner,qwen = load_model()
    for batch in batches:
        for i,eid in enumerate(batch.ids,1):
            result = run_event(runner,qwen,batch,event_data(eid),root,token_budget)
            print(batch.name,i,eid,len(result['traces']),flush=True)


if __name__=='__main__':
    main()
