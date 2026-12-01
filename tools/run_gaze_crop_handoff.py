"""Test explicit crop coordinates and visual candidate boxes in the 56-frame pipeline."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import time
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageDraw

from tools import run_frame_first_temporal_proposals as prop
from tools import run_restored_multiframe_grounding as baseline
from tools import run_synced_panel_grounding as synced
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, event_ids, prepare, save
from tools.prepare_region_proposal_iteration import ROOT as ARCHIVE, PREVIOUS, RESTORED, native_views
from tools.run_region_iteration_holdout import marked_inputs
from tools.run_region_proposal_iteration import generate_pair, propose
from tools.run_speech_panel_retry import mention_context, nearby_support
from tools.verify_restored_region_points import point_in_region


ROOT = ARCHIVE.parent/'frame_first_gaze_crop_handoff_20261125'
METHODS = {
    'native_text': ('native_pair', 'text'),
    'native_visual': ('native_pair', 'visual'),
    'native_local': ('native_pair', 'local'),
    'registered_text': ('registered', 'text'),
    'registered_visual': ('registered', 'visual'),
}
joint = baseline.joint


@dataclass(frozen=True)
class Cohort:
    name: str
    ids: list[str]
    proposals: Path
    restored: Path
    evidence: Path
    skipped: tuple = ()


def cohort(name):
    holdout = ARCHIVE/'holdout12'
    if name == 'development36':
        return Cohort(name,event_ids(),ARCHIVE,RESTORED,PREVIOUS)
    prior = READ(holdout/'protocol.json')['events']
    if name == 'previous12':
        return Cohort(name,prior,holdout,holdout/'restored',holdout/'evidence')
    partitions = defaultdict(list)
    for row in READ(joint.SOURCE/'protocol.json')['events']:
        partitions[row['scene_key']].append(row['id'])
    excluded = set(prior+event_ids())
    ids = []
    skipped = []
    for scene in sorted(partitions):
        ranked = sorted(partitions[scene],key=lambda eid:hashlib.sha256(f'{joint.SAMPLE_SEED}:{eid}'.encode()).digest())
        assert set(ranked[:8]) <= excluded
        eligible = []
        for eid in ranked[8:]:
            prepared = READ(joint.SOURCE/'prepared'/f'{eid}.json')
            if len(prepared['panels']) == 56:
                eligible.append(eid)
                if len(eligible) == 2:
                    break
            else:
                skipped.append({'event':eid,'available_frames':len(prepared['panels'])})
        ids.extend(eligible)
    assert len(ids)==12 and not set(ids)&excluded
    out = ROOT/name
    return Cohort(name,ids,out,out/'restored',out/'evidence',tuple(skipped))


def corners(image, box, color):
    draw = ImageDraw.Draw(image)
    x0,y0,x1,y1 = (min(SIZE-1,max(0,round(t*SIZE))) for t in box)
    length = max(4,min(16,(x1-x0)//3,(y1-y0)//3))
    for x,dx in ((x0,length),(x1,-length)):
        for y,dy in ((y0,length),(y1,-length)):
            draw.line([(x+dx,y),(x,y),(x,y+dy)],fill=(22,23,25),width=5)
            draw.line([(x+dx,y),(x,y),(x,y+dy)],fill=color,width=2)


def anchored_proposals(runner,qwen,event,mention,trace,evidence,heat,upstream,out):
    eid,mid=event['id'],mention['mention_id']
    path=out/'registered'/eid/f'{mid}.json'
    if path.is_file():
        return READ(path)
    frames={f['panel_id']:f for f in evidence['frames']}
    panels={f['panel_id']:f for f in event['panels']}
    ids=trace['views']
    pairs,prompts=[],[]
    marks={}
    context=mention_context(event,mention)
    for pid in ids:
        crop=frames[pid]['crop_box']
        with Image.open(panels[pid]['frame_path']) as source, Image.open(upstream/'zoom'/eid/f'{pid}.png') as zoom:
            full,detail=source.convert('RGB'),zoom.convert('RGB')
        if crop==[0,0,SIZE,SIZE]:
            description='The first image covers the same view as the second image.'
        else:
            norm=[v/SIZE for v in crop]
            corners(full,norm,(55,233,255))
            coordinates=[round(v*1000) for v in norm]
            description=(f'The first image is the crop marked by cyan corners in the second image at '
                         f'{coordinates} in its 0 to 1000 coordinate system.')
        prompts.append(context+f'These are simultaneous images at {pid}. {description} '
                       'Use both images and the spatial relationships in the instruction. '
                       'Locate the referent in the second image. Return [score,left,top,right,bottom] '
                       'in 0 to 1000 coordinates of the second image. Score 1 to 4 is the strength of the match. '
                       'Use [0,null] when the referent cannot be identified.')
        pairs.append((detail,full))
        marks[pid]=crop
    raw,grid=generate_pair(runner,qwen,pairs,prompts)
    parsed={}
    for pid,answer in zip(ids,raw,strict=True):
        value=synced.decode(answer.strip())
        parsed[pid]=[value[0],'F',*value[1:]] if isinstance(value,list) and len(value)==5 else value
    rows=prop.rank_rows('crop',parsed,ids,frames,heat,{},trace['relative_order'][:5],
                       evidence['speech']['mentions'].get(mid,{}))
    result={'views':rows,'crop_boxes':marks,'prompts':prompts,'raw':raw,'vision_grid':grid,
            'pixel_sha256':[[hashlib.sha256(im.tobytes()).hexdigest() for im in pair] for pair in pairs]}
    save(path,result)
    return result


def crop_bounds(box):
    """Expand the candidate to a square so a part can be inspected with local context."""
    x0,y0,x1,y1=box
    side=min(1.,max(.18,1.6*max(x1-x0,y1-y0)))
    left=min(1-side,max(0,(x0+x1-side)/2))
    top=min(1-side,max(0,(y0+y1-side)/2))
    return left,top,left+side,top+side


def visual_point(runner,qwen,event,mention,panel,box,out,mode):
    window=crop_bounds(box) if mode=='local' else (0.,0.,1.,1.)
    x0,y0,x1,y1=window
    relative=[(box[0]-x0)/(x1-x0),(box[1]-y0)/(y1-y0),(box[2]-x0)/(x1-x0),(box[3]-y0)/(y1-y0)]
    asset=hashlib.sha256(json.dumps([panel['rgb_sha256'],box,mode]).encode()).hexdigest()
    image_path=out/'inputs'/(asset+'.png')
    if not image_path.is_file():
        with Image.open(panel['frame_path']) as source:
            image=source.convert('RGB')
        if mode=='local':
            image=image.resize((SIZE,SIZE),Image.Resampling.LANCZOS,tuple(v*SIZE for v in window))
        corners(image,relative,(255,191,62))
        image_path.parent.mkdir(parents=True,exist_ok=True)
        image.save(image_path)
    rendered=dict(panel,frame_path=str(image_path),rgb_sha256=joint.ff.study.sha_file(image_path))
    context=mention_context(event,mention)
    support=nearby_support(event,panel,box)
    view=('Image is a zoomed crop of the frame around the proposed target. '
          if mode=='local' else 'Image shows the full frame. ')
    prompt=(context+view+'Amber corner marks indicate the proposed region. '
            f'Nearby reprojected sensor hits inside the proposal: {json.dumps(support)}. '
            'Verify the proposed target using the image and the instruction, then choose a point on the target. '
            'If the region shows the wrong target or is ambiguous, use null coordinates. '
            'Return {"x_norm":number,"y_norm":number} in normalized coordinates of the image shown, '
            'with (0,0) at its upper left and (1,1) at its lower right, or both null.')
    raw,call=synced.response(runner,qwen,out/'locator',[rendered],prompt,False)
    status,x,y=synced.point_response(raw,mention)
    result={'mention_id':mention['mention_id'],'mention':mention['text'],'panel_id':panel['panel_id'],
            'point_call':call,'box':box,'window':window}
    if status=='point':
        x,y = x0+x*(x1-x0),y0+y*(y1-y0)
        if not (box[0]<=x<=box[2] and box[1]<=y<=box[3]):
            result['raw_point_outside_box']=[x,y]
            status,x,y='point_outside_box',None,None
    return dict(result,status=status,x_norm=x,y_norm=y)


def run_event(runner,qwen,event,batch,out,archived):
    eid=event['id']
    path=out/'events'/f'{eid}.json'
    if path.is_file():
        return READ(path)
    firsts=archived['predictions']['primary']
    predictions={m:[] for m in METHODS}
    traces={}
    panels={p['panel_id']:p for p in event['panels']}
    evidence=baseline.corrected_evidence(eid,batch.evidence)
    with np.load(batch.evidence/'inputs'/eid/'density.npz') as archive:
        heat=archive['heat']
    for mention,first in zip(event['mentions'],firsts,strict=True):
        mid=mention['mention_id']
        assert mid==first['mention_id']
        if baseline.localized(first):
            for rows in predictions.values():
                rows.append(first)
            continue
        trace=archived['traces'][mid]
        native=propose(runner,qwen,event,mention,trace,'native_pair',evidence,heat,batch.proposals,batch.restored)
        registered=anchored_proposals(runner,qwen,event,mention,trace,evidence,heat,batch.proposals,out)
        options={'native_pair':native['views'],'registered':registered['views']}
        traces[mid]={}
        for method,(route,mode) in METHODS.items():
            rows=options[route]
            weighted=baseline.ranked_candidates(rows,trace['relative_order'],'weighted',first['panel_id'])
            visual=baseline.ranked_candidates(rows,trace['relative_order'],'visual',first['panel_id'])
            schedule=[weighted[0],next(p for p in visual if p!=weighted[0])]
            lookup={r['panel_id']:r['box'] for r in rows}
            point=first
            attempts=[]
            for pid in schedule:
                box=lookup[pid]
                if box is None and pid in trace['localizations']:
                    attempt=trace['localizations'][pid]
                elif box is None:
                    attempt=baseline.localize(runner,qwen,event,mention,pid,batch.restored)
                elif mode=='text':
                    attempt=point_in_region(runner,qwen,event,mention,panels[pid],box,batch.restored)
                else:
                    attempt=visual_point(runner,qwen,event,mention,panels[pid],box,out,mode)
                attempts.append(attempt)
                if baseline.localized(attempt):
                    point=attempt
                    break
            predictions[method].append(point)
            traces[mid][method]={'schedule':schedule,'attempts':attempts}
    result={'event':eid,'predictions':predictions,'traces':traces,'gt_used_in_inference':False}
    save(path,result)
    return result


def joint_point(raw, panel_ids):
    """Accept observed output formats only when the frame label is unambiguous."""
    answer=synced.decode(raw)
    if isinstance(answer,dict) and isinstance(answer.get('point_2d'),list):
        answer=[answer.get('label'),*answer['point_2d']]
    if answer is None:
        alternate=re.fullmatch(r'\[\s*(P\d{2})\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]',raw.strip())
        if alternate:
            answer=[alternate[1],float(alternate[2]),float(alternate[3])]
    if (isinstance(answer,list) and len(answer)==3 and answer[0] in panel_ids
            and all(type(v) in (int,float) and 0<=v<=1000 for v in answer[1:])):
        return answer[0],answer[1]/1000,answer[2]/1000
    return None


def compare_retry_frames(runner,qwen,event,batch,out):
    """Use both scheduled boxes in one visual call when both regions are available."""
    eid=event['id']
    path=out/'joint'/f'{eid}.json'
    previous=READ(path) if path.is_file() else None
    if previous and previous.get('output_parser')=='joint_explicit_panel_v2':
        return previous
    archived=READ(out/'events'/f'{eid}.json')
    firsts=READ(batch.restored/'primary'/f'{eid}.json')['referents']
    panels={p['panel_id']:p for p in event['panels']}
    predictions=[]
    traces={}
    for m,first,reference in zip(event['mentions'],firsts,archived['predictions']['native_text'],strict=True):
        mid=m['mention_id']
        if mid not in archived['traces']:
            predictions.append(reference)
            continue
        scheduled=archived['traces'][mid]['native_text']['schedule']
        proposal=READ(batch.proposals/'proposals/native_pair'/eid/f'{mid}.json')
        boxes={r['panel_id']:r['box'] for r in proposal['views']}
        if any(boxes[pid] is None for pid in scheduled):
            predictions.append(reference)
            continue
        # Make image order independent of the score and source-video position.
        ids=sorted(scheduled,key=lambda pid:hashlib.sha256(f'{eid}:{mid}:{pid}'.encode()).digest())
        images=[]
        for pid in ids:
            with Image.open(panels[pid]['frame_path']) as image:
                images.append(image.convert('RGB'))
        context=mention_context(event,m)
        box_text=' '.join(f'{pid}: {[round(v*1000) for v in boxes[pid]]}.' for pid in ids)
        prompt=(context+f'The two full-frame images are {ids[0]} and {ids[1]}, in that order. '
                'Each candidate box is [left,top,right,bottom] on a 0 to 1000 grid in its own image. '
                f'{box_text} Compare the two candidate regions using the instruction. Select the view whose '
                'candidate most clearly matches the intended instance, part or region and choose a point on it. '
                'Return [frame_label,x,y] in 0 to 1000 coordinates of the chosen full image, or null if neither matches.')
        receipt=previous['traces'].get(mid) if previous else None
        if receipt:
            assert receipt['prompt']==prompt and receipt['image_order']==ids
            raw,grid=receipt['raw'],receipt['vision_grid']
        else:
            values,grid=generate_pair(runner,qwen,[tuple(images)],[prompt])
            raw=values[0]
        point=joint_point(raw,ids)
        result=first
        status='abstained_point' if raw.strip()=='null' else 'unusable_point'
        if point:
            pid,x,y=point
            box=boxes[pid]
            status='point_outside_box'
            if box[0]<=x<=box[2] and box[1]<=y<=box[3]:
                status='point'
                result=dict(mention_id=mid,mention=m['text'],panel_id=pid,status='point',x_norm=x,y_norm=y)
        traces[mid]={'schedule':scheduled,'image_order':ids,'vision_grid':grid,'status':status,'raw':raw,
                     'prompt':prompt,'source_rgb_sha256':[panels[p]['rgb_sha256'] for p in ids]}
        predictions.append(result)
    result={'event':eid,'predictions':predictions,'traces':traces,'gt_used_in_inference':False,
            'output_parser':'joint_explicit_panel_v2'}
    save(path,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=('development36','previous12','fresh12'))
    parser.add_argument('--compare-two-frames',action='store_true')
    args=parser.parse_args()
    batch=cohort(args.cohort)
    out=ROOT/batch.name
    if args.compare_two_frames:
        runner=qwen=None
        for i,eid in enumerate(batch.ids,1):
            source=out/'events'/f'{eid}.json'
            wait_until=time.monotonic()+900
            while not source.is_file() and time.monotonic()<wait_until:
                time.sleep(5)
            if not source.is_file():
                raise FileNotFoundError(source)
            if runner is None and not (out/'joint'/f'{eid}.json').is_file():
                runner,qwen=joint.model()
            result=compare_retry_frames(runner,qwen,event_data(eid),batch,out)
            print('compare',batch.name,i,eid,len(result['traces']),flush=True)
        return
    save(out/'protocol.json',{'events':batch.ids,'methods':METHODS,'frames':56,'backup_views':8,'retries':2,
                              'extra_sample_seed':joint.SAMPLE_SEED,'extra_sample_first_rank_index':8,
                              'ineligible_fewer_than_56':batch.skipped})
    if batch.name=='fresh12':
        prepare(batch.ids,batch.evidence)
        example=READ(joint.PREVIOUS_SAMPLE/'events/scene1_55.json')
        template=READ(joint.PREVIOUS_SAMPLE/'calls'/(example['joint_call']+'.json'))['prompt'].splitlines()
    runner,qwen=joint.model()
    for i,eid in enumerate(batch.ids,1):
        event=event_data(eid)
        if batch.name=='fresh12':
            inputs=marked_inputs(event,template,out)
            baseline.primary(runner,qwen,event,out=batch.restored,inputs=inputs)
            archived=baseline.recover_event(runner,qwen,None,None,event,root=batch.restored,previous=batch.evidence,
                                            marked=inputs[0],routes=('crop',))
            native_views(event,archived['traces'],batch.proposals,batch.evidence)
        else:
            archived=READ(batch.restored/'recovery'/f'{eid}.json')
        result=run_event(runner,qwen,event,batch,out,archived)
        print(batch.name,i,eid,len(result['traces']),flush=True)


if __name__=='__main__':
    main()
