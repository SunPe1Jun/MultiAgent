"""Compare a program-localized gaze crop with an identical full-view control on frozen frames."""
from PIL import Image

from tools.iterate_qwen30b_frame_selection import answer_completion, load_model, split_config, target_text
from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.run_gaze_crop_handoff import corners
from tools.run_region_proposal_iteration import generate_pair
from tools.run_synced_panel_grounding import decode
from tools.score_frame_first_temporal_proposals import evaluator, own_row
from tools.score_gaze_crop_handoff import ff, ground_truth


def parsed_point(raw):
    obj=decode(raw)
    if isinstance(obj,list) and len(obj)==1 and isinstance(obj[0],dict):
        obj=obj[0]
    point=obj.get('point_2d') if isinstance(obj,dict) else obj
    if isinstance(point,list) and len(point)==2 and all(type(v) in (int,float) and 0<=v<=1000 for v in point):
        return [v/1000 for v in point]


def predict(runner,qwen,event,root):
    eid=event['id']
    directory=root/'paired_point'
    path=directory/'events'/f'{eid}.json'
    if path.exists():
        return READ(path)
    frozen=READ(root/'events'/path.name)['predictions']['sheets']
    receipts=READ(root/'zoom'/eid/'frames.json')
    panels={p['panel_id']:p for p in event['panels']}
    predictions={'sheets':frozen}
    calls={}
    for method in ('full_twice','gaze_detail'):
        pairs,prompts,indices=[],[],[]
        result=[]
        for i,(m,prior) in enumerate(zip(event['mentions'],frozen,strict=True)):
            pid=prior['panel_id']
            result.append(dict(mention_id=m['mention_id'],mention=m['text'],panel_id=pid,
                               x_norm=None,y_norm=None,status='no_selected_frame' if pid is None else 'invalid_point'))
            if not pid:
                continue
            with Image.open(panels[pid]['frame_path']) as im:
                full=im.convert('RGB')
            with Image.open(root/'zoom'/eid/f'{pid}.png') as im:
                zoom=im.convert('RGB')
            window=receipts[pid]['crop_box']
            detail=full.copy() if method=='full_twice' else zoom
            if window!=[0,0,448,448]:
                corners(full,[v/448 for v in window],(55,233,255))
            pairs.append((full,detail))
            indices.append(i)
            prompts.append(target_text(event,m)+'\nThe first image is the full frame. The second is another view '
                           'of the same instant. Point to the bracketed target in the FIRST image. '
                           'Return {"point_2d":[x,y]} on the full-frame 0 to 1000 coordinate grid.')
        if pairs:
            stop,_=answer_completion(runner,len(pairs),lambda _,s:parsed_point(s) is not None,'point')
            raw,grid=generate_pair(runner,qwen,pairs,prompts,max_new_tokens=None,stopping_criteria=stop)
            calls[method]=dict(raw=raw,grid=grid,prompts=prompts,indices=indices)
            for i,answer in zip(indices,raw,strict=True):
                point=parsed_point(answer)
                if point is not None:
                    result[i].update(status='point',x_norm=point[0],y_norm=point[1])
        predictions[method]=result
    output={'calls':calls,'predictions':predictions}
    save(path,output)
    return output


def main():
    runner,qwen=load_model()
    for replication in (False,True):
        group,root,_=split_config(replication)
        events=[event_data(e) for e in group.ids]
        cases={}
        for e in events:
            cases[e['id']]=predict(runner,qwen,e,root)['predictions']
            print('paired_point',e['id'],flush=True)
        dest=root/'paired_point/evaluation'
        manifest=ground_truth(group,events,dest)
        gt={(f"{r['scene']}_{r['row_index']}",r['panel_id'],r['referent_name']):
            tuple(float(r[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height'))
            for r in ff.study.read_csv(manifest) if r['projection_valid']=='True'}
        targets={(r['event'],r['mention']):r['target'] for r in READ(root/'evaluation/occurrences.json')}
        metrics,occurrences={},[]
        for method in next(iter(cases.values())):
            result=evaluator(events,cases,manifest,dest,method)
            hits=valid=0
            for eid,runs in cases.items():
                for p,ref in zip(runs[method],runs['sheets'],strict=True):
                    assert p['panel_id']==ref['panel_id'] and p['mention_id']==ref['mention_id']
                    mid=p['mention_id']; target=targets[eid,mid]
                    row=own_row(p,target,gt,eid)
                    hits+=bool(row['hit100'])
                    valid+=p['status']=='point'
                    occurrences.append(dict(event=eid,mention=mid,target=target,method=method,**row))
            metrics[method]=dict(result,own_hits=hits,valid_points=valid)
            print('score',replication,method,result['f1'],hits,valid,flush=True)
        save(root/'paired_point/summary.json',metrics)
        save(dest/'occurrences.json',occurrences)


if __name__=='__main__':
    main()
