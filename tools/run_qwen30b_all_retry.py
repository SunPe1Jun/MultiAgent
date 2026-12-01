"""Force a review of each 56-frame primary estimate and choose among actual candidate points."""
import math
import numpy as np
from PIL import Image, ImageDraw

from tools.audit_qwen_frozen_grounding import embedded_point
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.prepare_region_proposal_iteration import native_views
from tools.replay_gaze_crop_point_ranking import gaze_term
from tools.run_frame_first_temporal_proposals import EPS, LAMBDA_ASR, NEUTRAL_GAZE, speech_mass
from tools.run_gaze_crop_handoff import corners
from tools.run_qwen30b_gaze_crop import OUT as OLD, answer_completion, baseline, load_model
from tools.run_region_proposal_iteration import generate_pair, pair_inputs

OUT = OLD.parent/'frame_first_qwen30b_all_retry_20261127'
POINT_TASK = ('\nThe first image is the full frame. The second is another view of the same instant. '
              'Point to the bracketed target in the FIRST image. '
              'Return {"point_2d":[x,y]} on the full-frame 0 to 1000 coordinate grid.')
VISIBLE_TASK = ('\nThe first image shows the scene, the second a detail from that same frame. '
                'Can you visually identify the specific target in brackets in this scene? Answer Yes or No.')
POINT_CHECK = ('\nThe magenta ring in the full frame marks a proposed point. The second image shows '
               'a detail of the same scene. Does the center of the ring land on the specific target '
               'in brackets? Answer Yes or No.')


def binary_support(runner,qwen,pairs,prompt):
    batch,_ = pair_inputs(runner,qwen,pairs,[prompt]*len(pairs),system='Answer the visual question.')
    batch = qwen.move_batch_to_device(batch,runner.device)
    tok = runner.processor.tokenizer
    indexes = [tok.encode(word,add_special_tokens=False) for word in ('Yes','No')]
    assert all(len(ids)==1 for ids in indexes)
    with runner.runtime.torch.inference_mode():
        scores = runner.model(**batch,logits_to_keep=1,use_cache=False).logits[:,-1,:]
        probs = scores[:,[ids[0] for ids in indexes]].float().softmax(dim=-1)
    return probs[:,0].tolist()


def panel_pair(eid,panel,frame):
    pid=panel['panel_id']
    with Image.open(panel['frame_path']) as image, Image.open(OUT/'zoom'/eid/f'{pid}.png') as detail:
        full,zoom=image.convert('RGB'),detail.convert('RGB')
    crop=frame['crop_box']
    if crop!=[0,0,SIZE,SIZE]:
        corners(full,[v/SIZE for v in crop],(55,233,255))
    return full,zoom


def mark(pair,point):
    full,detail=pair
    image=full.copy()
    x,y=[round(v*(SIZE-1)) for v in point]
    ImageDraw.Draw(image).ellipse((x-7,y-7,x+7,y+7),outline=(255,0,192),width=2)
    return image,detail


def candidate_gaze(point,heat,frame,panel):
    if heat.sum()<=0 or frame['supported_duration']<=0:
        return NEUTRAL_GAZE
    h,w=heat.shape
    yy,xx=np.ogrid[:h,:w]
    dx=((xx+.5)/w-point[0])*panel['image_width']
    dy=((yy+.5)/h-point[1])*panel['image_height']
    mass=float(heat[dx*dx+dy*dy<=100**2].sum()/heat.sum())
    support=min(1.,frame['supported_duration']/.2)
    return support*mass+(1-support)*NEUTRAL_GAZE


def run_mention(runner,qwen,event,m,first,views,evidence,heats,panels):
    eid,mid=event['id'],m['mention_id']
    path=OUT/'calls'/eid/f'{mid}.json'
    if path.exists():
        return READ(path)
    anchor=first['panel_id']
    assert first['status']=='point' and anchor in views and len(set(views))==8
    others=[pid for pid in views if pid!=anchor]
    frames={r['panel_id']:r for r in evidence['frames']}
    pairs={pid:panel_pair(eid,panels[pid],frames[pid]) for pid in views}
    context=target_text(event,m)
    speech,uniform=speech_mass(evidence['frames'],evidence['speech']['mentions'].get(mid,{}))
    asr={pid:LAMBDA_ASR*math.log((s+EPS)/(u+EPS)) for pid,s,u in zip(frames,speech,uniform,strict=True)}
    visibility=dict(zip(others,binary_support(runner,qwen,[pairs[p] for p in others],context+VISIBLE_TASK),strict=True))
    best=max(others,key=lambda p:visibility[p]+asr[p])
    second=max((p for p in others if p!=best),key=visibility.get)
    stop,_=answer_completion(runner,len(others),lambda _,s:embedded_point(s) is not None,'point')
    raw,grid=generate_pair(runner,qwen,[pairs[p] for p in others],[context+POINT_TASK]*len(others),
                           max_new_tokens=None,stopping_criteria=stop)
    assert len(grid)==2*len(others)
    points={anchor:[first['x_norm'],first['y_norm']]}
    points.update({pid:embedded_point(answer) for pid,answer in zip(others,raw,strict=True)})
    valid=[pid for pid in points if points[pid] is not None]
    check=dict(zip(valid,binary_support(runner,qwen,[mark(pairs[p],points[p]) for p in valid],context+POINT_CHECK),
                   strict=True))
    candidates={}
    for pid,point in points.items():
        row={'panel_id':pid,'mention_id':mid,'mention':m['text'],'status':'point' if point else 'invalid_point',
             'x_norm':point[0] if point else None,'y_norm':point[1] if point else None,'asr_term':asr[pid],
             'visual':check.get(pid),'fused':None}
        if point:
            g=candidate_gaze(point,heats[pid],frames[pid],panels[pid])
            row.update(gaze_mass=g,fused=check[pid]+asr[pid]+gaze_term(g))
        candidates[pid]=row
    result={'anchor':anchor,'views':views,'schedule':[best,second],'visibility':visibility,'candidates':candidates,
            'raw':dict(zip(others,raw,strict=True)),'gt_used':False}
    save(path,result)
    return result


def select(trace,pool,metric):
    valid=[trace['candidates'][p] for p in pool if trace['candidates'][p]['status']=='point']
    return max(valid,key=lambda row:row[metric])


def main():
    runner,qwen=load_model()
    for rep in (False,True):
        group,_,archive=split_config(rep)
        for eid in group.ids:
            dest=OUT/'events'/f'{eid}.json'
            if dest.exists():
                continue
            event=event_data(eid)
            panels={p['panel_id']:p for p in event['panels']}
            assert len(panels)==56
            key=f'{eid}.json'
            original=READ(archive/'primary'/key)
            receipt=READ(archive/'selector/calls'/f"{original['selection_call']}.json")
            assert receipt['panel_ids']==list(panels) and receipt['vision_grid']==[[28,28,28]]
            firsts=original['referents']
            historic=READ(archive/'events'/key)['predictions']['30b_end_to_end']
            assert firsts==historic
            evidence=baseline.corrected_evidence(eid,group.evidence)
            traces={r['mention_id']:{'views':baseline.candidate_frames(evidence,r['mention_id'],r['panel_id'])} for r in firsts}
            native_views(event,traces,OUT,group.evidence)
            with np.load(group.evidence/'inputs'/eid/'density.npz') as data:
                heats=dict(zip(panels,data['heat'],strict=True))
            predictions={'primary':historic,'first_valid':[],'visual3':[],'fused3':[],'visual8':[],'fused8':[]}
            for m,first in zip(event['mentions'],firsts,strict=True):
                mid=m['mention_id']
                assert first['mention_id']==mid
                t=run_mention(runner,qwen,event,m,first,traces[mid]['views'],evidence,heats,panels)
                anchor=t['anchor']
                predictions['first_valid'].append(next((t['candidates'][p] for p in t['schedule']
                                                        if t['candidates'][p]['status']=='point'),first))
                for n,pool in [(3,[anchor,*t['schedule']]),(8,[anchor,*[p for p in t['views'] if p!=anchor]])]:
                    for metric in ('visual','fused'):
                        predictions[f'{metric}{n}'].append(select(t,pool,metric))
            save(dest,{'predictions':predictions,'gt_used':False})
            print(eid,len(firsts),flush=True)


if __name__=='__main__':
    main()
