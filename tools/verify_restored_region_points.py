"""Test forwarding the proposed region to the point verifier on the same backup frames."""
import json
import time

from tools import run_synced_panel_grounding as synced
from tools import run_frame_first_joint_multiframe as joint
from tools.frame_first_temporal_evidence import READ, event_data, event_ids, save
from tools.run_restored_multiframe_grounding import ROOT, RETRIES, check_cache_contract, localize, localized
from tools.run_speech_panel_retry import mention_context, nearby_support


def allow_point_outside_box(attempt):
    """Keep the model's full-image point when the box is a location cue."""
    if attempt['status']!='point_outside_box':
        return attempt
    x,y=attempt['raw_point_outside_box']
    return dict(attempt,status='point',x_norm=x,y_norm=y,outside_box=True)


def point_in_region(runner,qwen,event,mention,panel,box,out=ROOT,*,clip_to_box=True):
    context=mention_context(event,mention)
    support=nearby_support(event,panel,box)
    # Use the same verifier text, inputs, and acceptance rule as the clean-frame inspect path.
    prompt=(context+f'RGB proposal [left,top,right,bottom]: {box}. Nearby sensor hits reprojected into this '
            f'frame and counted inside the proposal: {json.dumps(support)}. Verify the proposed target against the '
            'original RGB image and instruction. If confirmed, choose a point on the target. If the proposal is '
            'wrong or ambiguous return null coordinates. Missing or differing sensor hits alone do not invalidate '
            'a clear RGB target. Output {"x_norm":number,"y_norm":number} or both null. '
            +synced.COORDS+'\n'+synced.COLUMNS+synced.SENSOR_COLUMNS+'\n'+synced.observation(panel,True))
    raw,call=synced.response(runner,qwen,out/'locator',[panel],prompt,False)
    status,x,y=synced.point_response(raw,mention)
    row={'mention_id':mention['mention_id'],'mention':mention['text'],'panel_id':panel['panel_id'],
         'point_call':call,'box':box,'support':support}
    if status=='point' and not (box[0]<=x<=box[2] and box[1]<=y<=box[3]):
        row['raw_point_outside_box']=[x,y]
        status,x,y='point_outside_box',None,None
    row.update(status=status,x_norm=x,y_norm=y)
    return row if clip_to_box else allow_point_outside_box(row)


def evaluate_event(runner,qwen,event,data):
    eid=event['id']
    panels={p['panel_id']:p for p in event['panels']}
    base=data['predictions']['primary']
    results={'crop_guided':[],'sam_guided':[]}
    details={}
    for m,first in zip(event['mentions'],base,strict=True):
        mid=m['mention_id']
        assert mid==first['mention_id']
        if localized(first):
            for rows in results.values():
                rows.append(first)
            continue
        trace=data['traces'][mid]
        record={}
        for mode in results:
            route='sam' if mode=='sam_guided' and m['kind']=='object' else 'crop'
            # Reuse the exact same antecedent and visual region across shared non-entity controls.
            if route in record:
                results[mode].append(record[route]['result'])
                continue
            rank=READ(ROOT/'rankings_v2'/route/eid/f'{mid}.json')
            boxes={r['panel_id']:r for r in rank['views']}
            attempts=[]; selected=first
            for pid in trace['ranking'][route+'_weighted'][:RETRIES]:
                box=boxes[pid]['box']
                if box:
                    attempt=point_in_region(runner,qwen,event,m,panels[pid],box)
                elif pid in trace['localizations']:
                    attempt=trace['localizations'][pid]
                else:
                    attempt=localize(runner,qwen,event,m,pid)
                attempts.append(dict(attempt,used_candidate_box=bool(box),mask_id=boxes[pid]['mask_id']))
                if localized(attempt):
                    selected=attempt
                    break
            record[route]={'attempts':attempts,'result':selected}
            results[mode].append(selected)
        details[mid]=record
    return {'event':eid,'predictions':results,'traces':details,'gt_used_in_inference':False}


def main():
    check_cache_contract()
    runner,qwen=joint.model()
    for i,eid in enumerate(event_ids(),1):
        path=ROOT/'guided'/f'{eid}.json'
        if path.is_file():
            continue
        upstream=ROOT/'recovery'/path.name
        deadline=time.monotonic()+300
        while not upstream.is_file():
            if time.monotonic()>deadline:
                raise FileNotFoundError(upstream)
            time.sleep(2)
        result=evaluate_event(runner,qwen,event_data(eid),READ(upstream))
        save(path,result)
        print('GUIDED',i,eid,flush=True)


if __name__=='__main__':
    main()
