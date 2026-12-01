"""Use the 30B runner for 56-frame selection, visual ranking, and dual-image grounding."""
import argparse
from dataclasses import replace
import hashlib

import numpy as np
from PIL import Image

from tools import run_restored_multiframe_grounding as baseline
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.prepare_region_proposal_iteration import native_views
from tools.replay_gaze_crop_point_ranking import ROOT as RELATIONS, point_heat_rows
from tools.run_gaze_crop_coordinate_grounding import coordinate_prompt
from tools.run_gaze_crop_handoff import cohort, corners
from tools.run_qwen30b_gaze_crop import OPEN_OUTPUT, answer_completion, choose, coordinate_completion, load_model, proposal_rows
from tools.run_region_proposal_iteration import generate_pair
from tools.run_speech_panel_retry import mention_context
from tools.run_synced_panel_grounding import decode

FOLDER = OPEN_OUTPUT/'end_to_end6'


def batch():
    previous = cohort('fresh12')
    return replace(previous, ids=previous.ids[::2])


def proposal_batch(runner,qwen,event,m,trace,panels,evidence,heat,folder):
    mid = m['mention_id']
    path = folder/'proposals'/event['id']/f'{mid}.json'
    if path.exists():
        return READ(path)
    frames = {f['panel_id']:f for f in evidence['frames']}
    pairs, prompts, hashes = [], [], []
    ids = trace['views']
    for pid in ids:
        with Image.open(panels[pid]['frame_path']) as image, Image.open(folder/'zoom'/event['id']/f'{pid}.png') as zoom:
            full, detail = image.convert('RGB'), zoom.convert('RGB')
        crop = frames[pid]['crop_box']
        if crop != [0,0,SIZE,SIZE]:
            corners(full,[v/SIZE for v in crop],(55,233,255))
        pairs.append((detail,full))
        prompts.append(coordinate_prompt(mention_context(event,m),pid,crop,True))
        hashes.append([hashlib.sha256(im.tobytes()).hexdigest() for im in (detail,full)])
    stopping,reasons = coordinate_completion(runner,[frames[pid]['crop_box'] for pid in ids])
    raw, grid = generate_pair(runner,qwen,pairs,prompts,max_new_tokens=None,stopping_criteria=stopping)
    result = {'rows':proposal_rows(raw,ids,evidence,heat,trace,mid,allow_embedded=True),'prompts':prompts,
              'raw':raw,'vision_grid':grid,'pixel_sha256':hashes,
              'completion':[reason or 'model_eos' for reason in reasons]}
    save(path,result)
    return result


def run_event(runner,qwen,previous,event,folder=FOLDER):
    eid = event['id']
    output = folder/'events'/f'{eid}.json'
    if output.is_file():
        return READ(output)
    key = f'{eid}.json'
    archive = READ(previous.restored/'primary'/key)
    receipt = READ(previous.restored/'selector/calls'/f"{archive['selection_call']}.json")
    # Reuse the previous rendered 56 images and the exact archived primary prompt.
    historical = previous.restored.parent
    marked = []
    for p in event['panels']:
        path = historical/'overlays'/eid/f"{p['panel_id']}.png"
        marked.append(dict(p,frame_path=str(path),rgb_sha256=baseline.joint.ff.study.sha_file(path)))
    assert [p['rgb_sha256'] for p in marked]==receipt['image_sha256']
    selection_stop,_ = answer_completion(runner,1,lambda _,raw:isinstance(decode(raw), (dict,list)),
                                         'selection_json')
    firsts = baseline.primary(runner,qwen,event,out=folder,inputs=(marked,receipt['prompt'],archive['selection_call']),
                              stop_at_eos=True,stopping_criteria=selection_stop)
    old = READ(RELATIONS/previous.name/'point_heat'/key)
    old_stage = READ(previous.restored/'recovery'/key)
    evidence = baseline.corrected_evidence(eid,previous.evidence)
    with np.load(previous.evidence/'inputs'/eid/'density.npz') as data:
        heat = data['heat']
    panels = {p['panel_id']:p for p in event['panels']}
    heat_by_panel = dict(zip(panels,heat,strict=True))
    traces = {}
    for m,first in zip(event['mentions'],firsts['referents'],strict=True):
        if baseline.localized(first):
            continue
        mid = m['mention_id']
        ids = baseline.candidate_frames(evidence,mid,first['panel_id'])
        ranking_stop,_ = answer_completion(runner,1,lambda _,raw:isinstance(decode(raw),list),'ranking_json')
        relative,call = baseline.relative_order(runner,qwen,event,m,marked,ids,folder,stop_at_eos=True,
                                                stopping_criteria=ranking_stop)
        traces[mid] = {'views':ids,'relative_order':relative,'relative_call':call}
    native_views(event,traces,folder,previous.evidence)
    final = []
    for m,first in zip(event['mentions'],firsts['referents'],strict=True):
        mid = m['mention_id']
        trace = traces.get(mid)
        if trace is None:
            final.append(first)
            continue
        proposed = proposal_batch(runner,qwen,event,m,trace,panels,evidence,heat,folder)
        rows = point_heat_rows(proposed['rows'],heat_by_panel,panels)
        weighted = baseline.ranked_candidates(rows,trace['relative_order'],'weighted',first['panel_id'])
        visual = baseline.ranked_candidates(rows,trace['relative_order'],'visual',first['panel_id'])
        schedule = [weighted[0],next(p for p in visual if p!=weighted[0])]
        result,audit = choose(runner,qwen,event,m,first,rows,schedule,panels,folder)
        trace.update(audit)
        final.append(result)
    predictions = {'8b_primary':old_stage['predictions']['primary'],'8b_end_to_end':old['predictions'],
                   '30b_primary':firsts['referents'],'30b_end_to_end':final}
    result = {'event':eid,'predictions':predictions,'traces':traces,'gt_used_in_inference':False}
    save(output,result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    previous = batch()
    save(FOLDER/'protocol.json',{'events':previous.ids,'selection':'first event in each scene partition of fresh12',
                                 'frames':56,'shortlist':8,'retries':2,'generation_tokens':None})
    runner,qwen = load_model()
    for i,eid in enumerate(previous.ids,1):
        result = run_event(runner,qwen,previous,event_data(eid))
        print('end_to_end',i,eid,len(result['traces']),flush=True)


if __name__=='__main__':
    main()
