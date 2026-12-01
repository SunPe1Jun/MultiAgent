"""Cross two frozen frame-selection policies with two Qwen checkpoints on identical requests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from PIL import Image

from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.iterate_qwen30b_frame_selection import read_uv_rows, split_config, target_text
from tools.prepare_region_proposal_iteration import native_views
from tools.probe_qwen30b_paired_point import parsed_point
from tools.run_gaze_crop_handoff import corners
from tools.run_qwen30b_gaze_crop import OPEN_OUTPUT, OUT as PREVIOUS, answer_completion, joint
from tools.run_region_proposal_iteration import generate_pair
from tools.score_frame_first_temporal_proposals import evaluator, own_row
from tools.score_gaze_crop_handoff import ff, ground_truth

OUT=PREVIOUS.parent/'frame_first_qwen_frozen_crossover_20261127'
CHECKPOINTS={'8B':Path('/workspace/usr3/Qwen3-VL-8B-Instruct'),
             '30B':Path('/workspace/usr3/Qwen3-VL-30B-A3B-Instruct')}
SELECTORS={'8b_frames':'8b','30b_frames':'sheets'}


def load_checkpoint(name):
    import transformers
    module=joint.ff.study.visual().load_qwen_module(joint.ff.study.TRI)
    path=CHECKPOINTS[name]
    runner=module.LocalQwen3VLRunner(str(path),'bfloat16',False,196,True,'image',1,None,None,'debug')
    runner.load()
    model=runner.model
    assert type(model).__name__ in READ(path/'config.json')['architectures']
    assert not model.training
    assert all(p.device.type=='cuda' for p in model.parameters())
    assert all(p.dtype==runner.runtime.torch.bfloat16 for p in model.parameters() if p.is_floating_point())
    save(OUT/name/'runtime.json',dict(model=str(path),model_class=type(model).__name__,dtype='bfloat16',
         gpu=runner.runtime.torch.cuda.get_device_name(),transformers=transformers.__version__,
         template_sha256=hashlib.sha256(runner.processor.chat_template.encode()).hexdigest(),
         eos=model.generation_config.eos_token_id,do_sample=False))
    return runner,module


def embedded_point(text):
    strict=parsed_point(text)
    if strict is not None:
        return strict
    points=[]
    for match in re.finditer(r'"point_2d"\s*:\s*',text):
        try:
            coords,_=json.JSONDecoder().raw_decode(text[match.end():])
        except ValueError:
            continue
        point=parsed_point(json.dumps({'point_2d':coords}))
        if point is not None and point not in points:
            points.append(point)
    return points[0] if len(points)==1 else None


def infer_event(runner,module,name,group,previous,event):
    eid=event['id']
    dst=OUT/name/'calls'/f'{eid}.json'
    if dst.exists():
        return
    prior=READ(previous/'events'/dst.name)['predictions']
    selections={policy:[row['panel_id'] for row in prior[key]] for policy,key in SELECTORS.items()}
    needed={pid for ids in selections.values() for pid in ids if pid}
    native_views(event,{'cross':{'views':needed}},OUT,group.evidence)
    zoom=OUT/'zoom'/eid
    crops=READ(zoom/'frames.json')
    assert set(crops)==needed
    panels={r['panel_id']:r for r in event['panels']}
    runs={}
    for selector,ids in selections.items():
        pairs,prompts,mids,pids=[],[],[],[]
        for m,pid in zip(event['mentions'],ids,strict=True):
            if pid is None:
                continue
            with Image.open(panels[pid]['frame_path']) as image:
                full=image.convert('RGB')
            with Image.open(zoom/f'{pid}.png') as image:
                detail=image.convert('RGB')
            crop=crops[pid]['crop_box']
            if crop!=[0,0,SIZE,SIZE]:
                corners(full,[v/SIZE for v in crop],(55,233,255))
            pairs.append((full,detail))
            prompts.append(target_text(event,m)+'\nThe first image is the full frame. The second is another view '
                           'of the same instant. Point to the bracketed target in the FIRST image. '
                           'Return {"point_2d":[x,y]} on the full-frame 0 to 1000 coordinate grid.')
            mids.append(m['mention_id'])
            pids.append(pid)
        receipt={}
        stop,_=answer_completion(runner,len(pairs),lambda _,s:parsed_point(s) is not None,'point')
        raw,grid=generate_pair(runner,module,pairs,prompts,max_new_tokens=None,stopping_criteria=stop,input_receipt=receipt)
        runs[selector]=dict(mentions=mids,panels=pids,prompts=prompts,raw=raw,grid=grid,inputs=receipt,selection=ids)
    save(dst,runs)


def as_predictions(event,call,parser):
    outputs=dict(zip(call['mentions'],call['raw'],strict=True))
    rows=[]
    for m,pid in zip(event['mentions'],call['selection'],strict=True):
        xy=parser(outputs.get(m['mention_id'],''))
        rows.append(dict(mention_id=m['mention_id'],mention=m['text'],panel_id=pid,
                         x_norm=xy[0] if xy else None,y_norm=xy[1] if xy else None,
                         status='point' if xy else 'no_point'))
    return rows


def replay_stages():
    counts={'8B':Counter(),'30B':Counter()}
    replay=Counter()
    for replication in (False,True):
        group,previous,archive=split_config(replication)
        dest=OUT/('replication' if replication else 'original')/'archived'
        events=[event_data(eid) for eid in group.ids]
        manifest=ground_truth(group,events,dest)
        cases={}
        for event in events:
            eid=event['id']
            filename=f'{eid}.json'
            controls=READ(previous/'events'/filename)['predictions']
            runs=cases[eid]={}
            for name,root,final in [('8B',group.restored,'8b'),('30B',archive,'baseline')]:
                primary=READ(root/'primary'/filename)
                receipt=READ(root/'selector/calls'/f"{primary['selection_call']}.json")
                rows=read_uv_rows(receipt['prompt'])
                for p in primary['selections']:
                    xy=[p['x_norm'],p['y_norm']]
                    counts[name]['copied']+=any(r[j]==xy for r in rows for j in (5,6))
                    counts[name]['p01']+=p['panel_id']=='P01'
                counts[name]['retries']+=sum(r['status']!='point' for r in primary['referents'])
                runs[name+'_primary']=primary['referents']
                runs[name+'_final']=controls[final]
            backup=READ(OPEN_OUTPUT/group.name/'events'/filename)
            assert backup['gt_used_in_inference'] is False
            accepted=[]
            for before,original in zip(runs['8B_primary'],runs['30B_primary'],strict=True):
                mid=before['mention_id']
                assert mid==original['mention_id']
                review=mid in backup['traces']
                assert review==(before['status']!='point')
                attempts=backup['traces'][mid]['30b_fixed']['attempts'] if review else []
                replacement=next((a for a in attempts if a['status']=='point'),None)
                replay['accepted']+=replacement is not None
                accepted.append(replacement if replacement is not None else original)
            runs['matched_review']=accepted
        for name in next(iter(cases.values())):
            result=evaluator(events,cases,manifest,dest,name)
            for metric in ('tp','fn','fp'):
                if name=='matched_review':
                    replay[metric]+=result[metric]
                else:
                    model,stage=name.split('_')
                    counts[model][stage+'_'+metric]+=result[metric]
    save(OUT/'archived.json',dict(models=counts,matched_review=replay))


def score():
    replay_stages()
    totals={}
    receipts=0
    changed_panels=0
    audits=[]
    for replication in (False,True):
        group,previous,_=split_config(replication)
        dest=OUT/('replication' if replication else 'original')
        events=[event_data(eid) for eid in group.ids]
        manifest=ground_truth(group,events,dest)
        gt={(f"{r['scene']}_{r['row_index']}",r['panel_id'],r['referent_name']):
            tuple(float(r[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height'))
            for r in ff.study.read_csv(manifest) if r['projection_valid']=='True'}
        targets={(r['event'],r['mention']):r['target'] for r in READ(previous/'evaluation/occurrences.json')}
        cases={}
        for event in events:
            eid=event['id']
            cases[eid]={}
            records={k:READ(OUT/k/'calls'/f'{eid}.json') for k in CHECKPOINTS}
            old=READ(previous/'paired_point/events'/f'{eid}.json')
            for selector in SELECTORS:
                a=records['8B'][selector]; b=records['30B'][selector]
                for key in ('mentions','panels','prompts','grid','inputs','selection'):
                    assert a[key]==b[key],(eid,selector,key)
                receipts+=len(a['raw'])
                if selector=='30b_frames':
                    assert b['prompts']==old['calls']['gaze_detail']['prompts']
                for name in CHECKPOINTS:
                    call=records[name][selector]
                    for fmt,parser in [('strict',parsed_point),('embedded',embedded_point)]:
                        key=f'{selector}_{name}_{fmt}'
                        predictions=as_predictions(event,call,parser)
                        cases[eid][key]=predictions
                        for p in predictions:
                            target=targets[eid,p['mention_id']]
                            audits.append(dict(event=eid,method=key,mention=p['mention_id'],target=target,
                                               valid=p['status']=='point',**own_row(p,target,gt,eid)))
            changed_panels+=sum(a!=b for a,b in zip(records['8B']['8b_frames']['selection'],
                                                    records['8B']['30b_frames']['selection'],strict=True))
        for key in next(iter(cases.values())):
            result=evaluator(events,cases,manifest,dest,key)
            sums=totals.setdefault(key,Counter())
            for metric in ('tp','fp','fn'):
                sums[metric]+=result[metric]
    for key,row in totals.items():
        relevant=[r for r in audits if r['method']==key]
        row['own_hits']=sum(bool(r['hit100']) for r in relevant)
        row['mapped']=sum(bool(r['target']) for r in relevant)
        row['points']=sum(r['valid'] for r in relevant)
        row['f1']=2*row['tp']/(2*row['tp']+row['fp']+row['fn'])
        print(key,dict(row))
    save(OUT/'occurrences.json',audits)
    save(OUT/'summary.json',dict(receipts=receipts,changed_panels=changed_panels,methods=totals))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=(*CHECKPOINTS,'score'))
    action=parser.parse_args().action
    if action=='score':
        score()
        return
    runner,module=load_checkpoint(action)
    for replication in (False,True):
        group,previous,_=split_config(replication)
        for eid in group.ids:
            infer_event(runner,module,action,group,previous,event_data(eid))
            print(action,eid,flush=True)


if __name__=='__main__':
    main()
