"""Ground with paired gaze crops and full frames, mapping local proposals geometrically."""
import argparse
import hashlib
import math

import numpy as np
from PIL import Image

from tools import run_frame_first_temporal_proposals as proposals
from tools import run_restored_multiframe_grounding as baseline
from tools import run_synced_panel_grounding as synced
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.run_gaze_crop_handoff import ROOT as HANDOFF, cohort, corners, joint
from tools.run_region_proposal_iteration import generate_pair
from tools.run_speech_panel_retry import mention_context


ROOT = HANDOFF.parent/'frame_first_gaze_crop_coordinates_20261125'
SPLITS = ('development36','previous12','fresh12')
ARMS = ('registered_soft','full_soft','either_soft','either_direct')
PARSER_VERSION = 'singleton_point_2d_v2'


def grid_values(values, size):
    return (isinstance(values,list) and len(values)==size
            and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1000 for v in values))


def project_point(point, window):
    return [(window[i]+value*(window[i+2]-window[i])/1000)/SIZE for i,value in enumerate(point)]


def unwrap_answer(raw):
    value=synced.decode(raw)
    if isinstance(value,list) and len(value)==1 and isinstance(value[0],(dict,list)):
        return value[0]
    return value


def proposal_answer(raw, allow_crop, window):
    value=unwrap_answer(raw)
    if not isinstance(value,list) or len(value) not in (6,8):
        return [0,None],None
    score,view,*coords=value
    if type(score) is not int or not 1<=score<=4 or (view!='F' and (view!='Z' or not allow_crop)):
        return [0,None],None
    box=coords[:4]
    if not grid_values(box,4) or not (box[0]<box[2] and box[1]<box[3]):
        return [0,None],None
    point=coords[4:]
    if grid_values(point,2):
        point=project_point(point,window if view=='Z' else [0,0,SIZE,SIZE])
    else:
        point=None
    return [score,view,*box],point


def coordinate_prompt(context, panel_id, crop, allow_crop):
    if crop==[0,0,SIZE,SIZE]:
        description='Both images show the full scene. Use F.'
    else:
        extent=[round(v/SIZE*1000) for v in crop]
        description=f'Z magnifies the area marked by cyan corners in F at {extent}.'
    choose=('Use Z coordinates if the intended target is clearly visible there; otherwise use F.'
            if allow_crop and crop!=[0,0,SIZE,SIZE] else 'Use F coordinates.')
    return (context+f'At {panel_id}, the first image is Z and the second is F. {description} '
            'Use F for the scene and spatial relationships, and Z for detail. '
            'Locate this specific referent and choose a point on it. '+choose+
            ' Return [score,"F or Z",left,top,right,bottom,x,y]. '
            'Use the letter F or Z. The box and point use the same image and its 0–1000 grid. '
            'Score the match 1 (weak) to 4 (strong).')


def paired_proposals(runner,qwen,event,mention,trace,batch,evidence,heat,folder):
    eid,mid=event['id'],mention['mention_id']
    path=folder/'proposals'/eid/f'{mid}.json'
    existing=READ(path) if path.is_file() else None
    if existing and existing.get('parser')==PARSER_VERSION:
        return existing
    ids=trace['views']
    frames={f['panel_id']:f for f in evidence['frames']}
    panels={p['panel_id']:p for p in event['panels']}
    registered=READ(HANDOFF/batch.name/'registered'/eid/f'{mid}.json')
    pairs=[]
    context=mention_context(event,mention)
    for i,pid in enumerate(ids):
        crop=frames[pid]['crop_box']
        assert crop==registered['crop_boxes'][pid]
        with Image.open(panels[pid]['frame_path']) as original, Image.open(batch.proposals/'zoom'/eid/f'{pid}.png') as zoom:
            full,detail=original.convert('RGB'),zoom.convert('RGB')
        if crop!=[0,0,SIZE,SIZE]:
            corners(full,[v/SIZE for v in crop],(55,233,255))
        hashes=[hashlib.sha256(image.tobytes()).hexdigest() for image in (detail,full)]
        assert hashes==registered['pixel_sha256'][i]
        pairs.append((detail,full))
    results={}
    for name in ('full','either'):
        prompts=[coordinate_prompt(context,pid,frames[pid]['crop_box'],name=='either') for pid in ids]
        if existing:
            assert existing[name]['prompts']==prompts
            raw,grid=existing[name]['raw'],existing[name]['vision_grid']
        else:
            raw,grid=generate_pair(runner,qwen,pairs,prompts,max_new_tokens=72)
        coords={}
        points={}
        for pid,text in zip(ids,raw,strict=True):
            box,point=proposal_answer(text,name=='either' and frames[pid]['crop_box']!=[0,0,SIZE,SIZE],
                                      frames[pid]['crop_box'])
            coords[pid]=box
            points[pid]=point
        rows=proposals.rank_rows('crop',coords,ids,frames,heat,{},trace['relative_order'][:5],
                                 evidence['speech']['mentions'].get(mid,{}))
        for row in rows:
            row['point']=points[row['panel_id']] if row['box'] else None
        results[name]={'views':rows,'raw':raw,'prompts':prompts,'vision_grid':grid}
    results['crop_windows']={pid:frames[pid]['crop_box'] for pid in ids}
    results['parser']=PARSER_VERSION
    save(path,results)
    return results


def point_answer(raw,mention):
    parsed=unwrap_answer(raw)
    if isinstance(parsed,dict):
        parsed=parsed.get('point_2d')
    if grid_values(parsed,2):
        return 'point',parsed[0]/1000,parsed[1]/1000
    return synced.point_response(raw,mention)


def soft_point(runner,qwen,event,mention,panel,box,folder):
    """Ask for a point on RGB, with the proposal as spatial context."""
    x0,y0,x1,y1=box
    extent=[round(v*1000) for v in box]
    prompt=(mention_context(event,mention)+f'The candidate region in this full image is {extent} '
            'in [left,top,right,bottom] order. Use this region to find the intended instance or part, '
            'and adjust to its visible position using the scene and the instruction. '
            'Put one point on the intended target. Return [x,y] in the full image on a 0–1000 grid.')
    raw,call=synced.response(runner,qwen,folder/'locator',[panel],prompt,False)
    status,x,y=point_answer(raw,mention)
    return {'mention_id':mention['mention_id'],'mention':mention['text'],'panel_id':panel['panel_id'],
            'point_call':call,'box':box,'status':status,'x_norm':x,'y_norm':y,
            'outside_box':status=='point' and not (x0<=x<=x1 and y0<=y<=y1)}


def run_event(runner,qwen,event,batch,folder):
    eid=event['id']
    output=folder/'events'/f'{eid}.json'
    if output.is_file():
        cached=READ(output)
        if cached.get('parser')==PARSER_VERSION:
            return cached
    restored=READ(batch.restored/'recovery'/f'{eid}.json')
    old=READ(HANDOFF/batch.name/'events'/f'{eid}.json')
    primary=restored['predictions']['primary']
    predictions={name:[] for name in ARMS}
    traces={}
    panels={p['panel_id']:p for p in event['panels']}
    evidence=baseline.corrected_evidence(eid,batch.evidence)
    with np.load(batch.evidence/'inputs'/eid/'density.npz') as data:
        heat=data['heat']
    for mention,first in zip(event['mentions'],primary,strict=True):
        mid=mention['mention_id']
        assert first['mention_id']==mid
        if baseline.localized(first):
            for rows in predictions.values():
                rows.append(first)
            continue
        trace=restored['traces'][mid]
        records=paired_proposals(runner,qwen,event,mention,trace,batch,evidence,heat,folder)
        records['registered']=READ(HANDOFF/batch.name/'registered'/eid/f'{mid}.json')
        traces[mid]={}
        for method in ARMS:
            route=method.split('_')[0]
            rows=records[route]['views']
            weighted=baseline.ranked_candidates(rows,trace['relative_order'],'weighted',first['panel_id'])
            visual=baseline.ranked_candidates(rows,trace['relative_order'],'visual',first['panel_id'])
            schedule=[weighted[0],next(p for p in visual if p!=weighted[0])]
            if method=='registered_soft':
                assert schedule==old['traces'][mid]['registered_text']['schedule']
            candidates={r['panel_id']:r for r in rows}
            attempts=[]
            chosen=first
            for pid in schedule:
                candidate=candidates[pid]
                box=candidate['box']
                direct=candidate.get('point') if method=='either_direct' else None
                if direct is not None:
                    x,y=direct
                    attempt={'mention_id':mid,'mention':mention['text'],'panel_id':pid,'box':box,'status':'point',
                             'x_norm':x,'y_norm':y,'used_proposal_point':True,
                             'outside_box':not (box[0]<=x<=box[2] and box[1]<=y<=box[3])}
                elif box is not None:
                    attempt=soft_point(runner,qwen,event,mention,panels[pid],box,folder)
                elif pid in trace['localizations']:
                    attempt=trace['localizations'][pid]
                else:
                    attempt=baseline.localize(runner,qwen,event,mention,pid,folder/'rgb_fallback')
                attempts.append(attempt)
                if baseline.localized(attempt):
                    chosen=attempt
                    break
            traces[mid][method]={'schedule':schedule,'attempts':attempts}
            predictions[method].append(chosen)
    result={'event':eid,'predictions':predictions,'traces':traces,'gt_used_in_inference':False,'parser':PARSER_VERSION}
    save(output,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=SPLITS)
    batch=cohort(parser.parse_args().cohort)
    folder=ROOT/batch.name
    save(folder/'protocol.json',{'events':batch.ids,'frames':56,'backup_frames':8,'max_retries':2,'methods':ARMS})
    runner,qwen=joint.model()
    for i,eid in enumerate(batch.ids,1):
        result=run_event(runner,qwen,event_data(eid),batch,folder)
        print(batch.name,i,eid,len(result['traces']),flush=True)


if __name__=='__main__':
    main()
