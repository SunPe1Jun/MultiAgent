"""Ground each spoken span with paired gaze crop and scene context."""
import argparse
import hashlib
import json
import re

import numpy as np
from PIL import Image

from tools import run_frame_first_temporal_proposals as proposals
from tools import run_restored_multiframe_grounding as baseline
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.run_gaze_crop_coordinate_grounding import ROOT as COORDINATES, SPLITS, proposal_answer, soft_point
from tools.run_gaze_crop_handoff import ROOT as HANDOFF, cohort, corners, joint
from tools.run_region_proposal_iteration import generate_pair

ROOT = COORDINATES.parent/'frame_first_gaze_crop_relations_20261125'
PROMPTS = ('span','relation')
METHODS = ('span_fixed','span_rank','relation_fixed','relation_rank')
COORDINATES_SUFFIX = re.compile(r'\[[0-4]\s*,\s*"[FZ]"\s*,[^\[\]]+\]\s*(?:```)?\s*\Z')

BARE_COORDINATES = re.compile(r'(?:^|\n)([1-4])[,\s]+([FZ])((?:[,\s]+[0-9]+(?:\.[0-9]+)?){6})\s*$')
PARSER = 'explicit_view_v2'


def coordinate_answer(raw, mode, crop):
    """Read the coordinate suffix or an unambiguous list without quoting."""
    suffix=COORDINATES_SUFFIX.search(raw) if mode=='relation' else None
    answer=suffix[0].removesuffix('```').strip() if suffix else raw
    box,point=proposal_answer(answer,crop!=[0,0,SIZE,SIZE],crop)
    if box[1] is not None:
        return box,point
    bare=BARE_COORDINATES.search(raw.replace('```json','').replace('```',''))
    if bare:
        nums=re.split(r'[,\s]+',bare[3].lstrip(', \t\n'))
        return proposal_answer(json.dumps([int(bare[1]),bare[2],*[float(v) for v in nums]]),
                               crop!=[0,0,SIZE,SIZE],crop)
    return box,point


def marked_instruction(instruction, mention):
    start, end=mention['span']
    return instruction[:start]+'<target>'+instruction[start:end]+'</target>'+instruction[end:]


def relation_proposals(runner,qwen,event,m,trace,batch,evidence,heat,out):
    eid,mid=event['id'],m['mention_id']
    path=out/'proposals'/eid/f'{mid}.json'
    existing=READ(path) if path.is_file() else None
    if existing and existing.get('parser')==PARSER:
        return existing
    ids=trace['views']
    frames={f['panel_id']:f for f in evidence['frames']}
    panels={p['panel_id']:p for p in event['panels']}
    registered=READ(HANDOFF/batch.name/'registered'/eid/f'{mid}.json')
    pairs=[]
    prompts={name:[] for name in PROMPTS}
    context=(f"Instruction: {marked_instruction(event['instruction'],m)}\n"
             f"Target: {m['text']} ({m['kind']}). ")
    for i,pid in enumerate(ids):
        crop=frames[pid]['crop_box']
        with Image.open(panels[pid]['frame_path']) as original, Image.open(batch.proposals/'zoom'/eid/f'{pid}.png') as zoom:
            full,detail=original.convert('RGB'),zoom.convert('RGB')
        if crop==[0,0,SIZE,SIZE]:
            where='Both images show the full scene. Use F coordinates.'
        else:
            extent=[round(v/SIZE*1000) for v in crop]
            corners(full,[v/SIZE for v in crop],(55,233,255))
            where=(f'Z magnifies the area marked by cyan corners in F at {extent}. '
                   'Use Z coordinates when the intended target is clear there, otherwise use F.')
        assert [hashlib.sha256(im.tobytes()).hexdigest() for im in (detail,full)]==registered['pixel_sha256'][i]
        pairs.append((detail,full))
        stem=context+f'At {pid}, the first image is Z and the second is F. {where} '
        output=('Return [score,"F or Z",left,top,right,bottom,x,y], using the letter F or Z. '
                'The box and point use the same image and its 0–1000 grid. Score the match 1 to 4.')
        prompts['span'].append(stem+'Use the scene and the detail view to locate the marked occurrence. '
                               'Choose a point on the intended target. '+output)
        prompts['relation'].append(stem+'In F, identify which object or region the marked occurrence denotes '
                                   'using its relation to the other objects in the instruction. A nearby object '
                                   'can establish which instance or part is intended. Name the visible target '
                                   'and its distinguishing relationship in at most six words on one line. '
                                   'On the next line, use the clearer view to put a point on that target. '+output)
    arms={}
    for name in PROMPTS:
        if existing:
            assert existing[name]['prompts']==prompts[name]
            raw,grid=existing[name]['raw'],existing[name]['vision_grid']
        else:
            raw,grid=generate_pair(runner,qwen,pairs,prompts[name],max_new_tokens=96)
        coords={}
        points={}
        for pid,value in zip(ids,raw,strict=True):
            coords[pid],points[pid]=coordinate_answer(value,name,frames[pid]['crop_box'])
        rows=proposals.rank_rows('crop',coords,ids,frames,heat,{},trace['relative_order'][:5],
                                 evidence['speech']['mentions'].get(mid,{}))
        for row in rows:
            row['point']=points[row['panel_id']] if row['box'] else None
        arms[name]={'views':rows,'prompts':prompts[name],'raw':raw,'vision_grid':grid}
    arms['parser']=PARSER
    save(path,arms)
    return arms


def run_event(runner,qwen,event,batch,out):
    eid=event['id']
    path=out/'events'/f'{eid}.json'
    if path.is_file():
        existing=READ(path)
        if existing.get('parser')==PARSER:
            return existing
    source=READ(batch.restored/'recovery'/path.name)
    prior=READ(COORDINATES/batch.name/'events'/path.name)
    firsts=source['predictions']['primary']
    panels={p['panel_id']:p for p in event['panels']}
    evidence=baseline.corrected_evidence(eid,batch.evidence)
    with np.load(batch.evidence/'inputs'/eid/'density.npz') as data:
        heat=data['heat']
    traces={}
    runs={name:[] for name in METHODS}
    for m,first in zip(event['mentions'],firsts,strict=True):
        mid=m['mention_id']
        if mid not in source['traces']:
            for result in runs.values():
                result.append(first)
            continue
        previous=source['traces'][mid]
        old=prior['traces'][mid]['either_direct']
        variants=relation_proposals(runner,qwen,event,m,previous,batch,evidence,heat,out)
        traces[mid]={}
        for method in METHODS:
            route,rule=method.split('_')
            rows=variants[route]['views']
            by_panel={row['panel_id']:row for row in rows}
            schedule=old['schedule']
            if rule=='rank':
                weighted=baseline.ranked_candidates(rows,previous['relative_order'],'weighted',first['panel_id'])
                visual=baseline.ranked_candidates(rows,previous['relative_order'],'visual',first['panel_id'])
                schedule=[weighted[0],next(pid for pid in visual if pid!=weighted[0])]
            attempts=[]
            selected=first
            for pid in schedule:
                candidate=by_panel[pid]
                box=candidate['box']
                point=candidate['point']
                if point is not None:
                    attempt=dict(mention_id=mid,mention=m['text'],panel_id=pid,status='point',box=box,
                                 x_norm=point[0],y_norm=point[1],used_proposal_point=True)
                elif box:
                    attempt=soft_point(runner,qwen,event,m,panels[pid],box,out)
                elif pid in previous['localizations']:
                    attempt=previous['localizations'][pid]
                else:
                    attempt=baseline.localize(runner,qwen,event,m,pid,out/'rgb_fallback')
                attempts.append(attempt)
                if baseline.localized(attempt):
                    selected=attempt
                    break
            runs[method].append(selected)
            traces[mid][method]={'schedule':schedule,'attempts':attempts}
    result={'event':eid,'predictions':runs,'traces':traces,'gt_used_in_inference':False,'parser':PARSER}
    save(path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=SPLITS)
    batch=cohort(parser.parse_args().cohort)
    out=ROOT/batch.name
    save(out/'protocol.json',{'events':batch.ids,'global_frames':56,'backup_frames':8,'retries':2,
                              'methods':METHODS,'proposal_token_limit':96})
    runner,qwen=joint.model()
    for i,eid in enumerate(batch.ids,1):
        result=run_event(runner,qwen,event_data(eid),batch,out)
        print(batch.name,i,eid,len(result['traces']),flush=True)


if __name__=='__main__':
    main()
