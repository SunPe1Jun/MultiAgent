"""Ablate numeric UV copying, then compare alternate views per occurrence."""
import argparse
from dataclasses import replace
import hashlib
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.prepare_region_proposal_iteration import native_views
from tools.replay_gaze_crop_point_ranking import point_heat_rows
from tools.run_qwen30b_gaze_crop_end_to_end import FOLDER, batch, cohort, run_event
from tools.run_qwen30b_gaze_crop import answer_completion, baseline, load_model
from tools.run_synced_panel_grounding import SYSTEM, decode, generation_limits, response

OUT = FOLDER.parent/'selection_iteration'


def read_uv_rows(prompt):
    return [json.loads(line) for line in prompt.splitlines() if line.startswith('["P')]


def masked_uv(prompt):
    rows = read_uv_rows(prompt)
    assert len(rows)==56 and all(len(row)==7 for row in rows)
    lines = iter([json.dumps([*r[:5],None,None],separators=(',',':')) for r in rows])
    return '\n'.join(next(lines) if line.startswith('["P') else line for line in prompt.split('\n'))


def target_text(event, mention):
    start,end = mention['span']
    instruction = event['instruction']
    assert instruction[start:end].casefold()==mention['text'].casefold()
    text = instruction[:start]+'['+instruction[start:end]+']'+instruction[end:]
    interpretation = mention.get('interpretation')
    if interpretation:
        text += '\nTarget interpretation: ' + interpretation
    return text


def video_request(runner,qwen,frames,prompt,root):
    stop,_ = answer_completion(runner,1,lambda _,s:isinstance(decode(s),(dict,list)),'json')
    raw,key = response(runner,qwen,root/'selector',frames,prompt,True,stop_at_eos=True,stopping_criteria=stop)
    receipt=READ(root/'selector/calls'/f'{key}.json')
    assert receipt['vision_grid']==[[28,28,28]]
    return raw,key


def make_sheets(event,mid,traces,panels,root):
    ids = sorted(traces[mid]['views'],key=lambda pid:hashlib.sha256(f"{event['id']}/{mid}/{pid}".encode()).digest())
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
    sheets=[Image.new('RGB',(896,448)) for _ in range(2)]
    for i,pid in enumerate(ids):
        letter=chr(65+i)
        for sheet,path in zip(sheets,[panels[pid]['frame_path'],root/'zoom'/event['id']/f'{pid}.png'],strict=True):
            with Image.open(path) as im:
                tile=im.convert('RGB').resize((224,224),Image.Resampling.LANCZOS)
            draw=ImageDraw.Draw(tile)
            draw.rectangle((0,0,25,25),fill='black')
            draw.text((4,0),letter,font=font,fill='white')
            sheet.paste(tile,((i%4)*224,(i//4)*224))
    return sheets,ids


def choose_view(runner,qwen,event,m,traces,panels,root):
    path=root/'sheets'/event['id']/m['mention_id']
    path.mkdir(parents=True,exist_ok=True)
    if (path/'call.json').exists():
        return READ(path/'call.json')
    sheets,ids=make_sheets(event,m['mention_id'],traces,panels,root)
    for name,im in zip(('full','gaze'),sheets,strict=True):
        im.save(path/f'{name}.jpg',quality=92)
    prompt=(target_text(event,m)+'\nWhich view best shows the bracketed target in this instruction? '
            'The first image shows eight full views; the second shows gaze detail at the matching letters. '
            'Return {"view":"letter"} using A through H.')
    msg=qwen.build_messages(SYSTEM,prompt,'image')
    parts=msg[-1]['content']
    index=next(i for i,v in enumerate(parts) if v['type']=='image')
    parts.insert(index,dict(parts[index]))
    chat=runner.processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
    inputs=runner.processor(text=[chat],images=sheets,return_tensors='pt',images_kwargs={'do_resize':False})
    grid=inputs['image_grid_thw'].tolist()
    assert grid==[[1,28,56]]*2
    inputs=qwen.move_batch_to_device(inputs,runner.device)
    stop,_=answer_completion(runner,1,lambda _,s:isinstance(decode(s),dict),'json')
    with runner.runtime.torch.inference_mode():
        generated=runner.model.generate(**inputs,do_sample=False,use_cache=True,stopping_criteria=stop,
                                        **generation_limits(runner.model,None))
    raw=qwen.decode_response(runner.processor,qwen.trim_generated_ids(inputs,generated)).strip()
    obj=decode(raw)
    letter=obj.get('view') if isinstance(obj,dict) else None
    pid=ids[ord(letter)-65] if isinstance(letter,str) and letter in tuple('ABCDEFGH') else None
    result=dict(raw=raw,panel_id=pid,labels=ids,prompt=prompt,grid=grid)
    save(path/'call.json',result)
    return result


def fused(first,alternate,evidence,heat,mid,panels):
    # Compare both localized boxes with equal visual prior. The global choice wins ties.
    unique={r['panel_id']:r for r in (alternate,first) if r['status']=='point'}
    if len(unique)<2:
        return next(iter(unique.values()),first),[]
    frames={r['panel_id']:r for r in evidence['frames']}
    ids=[first['panel_id'],alternate['panel_id']]
    boxes={pid:[4,'F',*[round(v*1000) for v in unique[pid]['box']]] for pid in ids}
    rows=baseline.proposals.rank_rows('crop',boxes,ids,frames,heat,{},[],evidence['speech']['mentions'].get(mid,{}))
    for r in rows:
        p=unique[r['panel_id']]
        r['point']=[p['x_norm'],p['y_norm']]
    rows=point_heat_rows(rows,dict(zip(panels,heat,strict=True)),panels)
    return unique[max(rows,key=lambda r:r['weighted'])['panel_id']],rows


def run(runner,qwen,eid,group,root,archive):
    dest=root/'events'/f'{eid}.json'
    if dest.exists():
        return
    event=event_data(eid)
    p=READ(archive/'primary'/f'{eid}.json')
    receipt=READ(archive/'selector/calls'/f"{p['selection_call']}.json")
    marked=[]
    for f in event['panels']:
        path=group.restored.parent/'overlays'/eid/f"{f['panel_id']}.png"
        marked.append(dict(f,frame_path=str(path),rgb_sha256=baseline.joint.ff.study.sha_file(path)))
    assert [x['rgb_sha256'] for x in marked]==receipt['image_sha256']
    panels={x['panel_id']:x for x in event['panels']}
    raw,mask_call=video_request(runner,qwen,marked,masked_uv(receipt['prompt']),root)
    masked=baseline.joint.parse_referents(raw if decode(raw) is not None else '[]',event['mentions'],list(panels))
    evidence=baseline.corrected_evidence(eid,group.evidence)
    with np.load(group.evidence/'inputs'/eid/'density.npz') as data:
        heat=data['heat']
    traces={}
    prev=READ(archive/'events'/f'{eid}.json')['predictions']
    runs={'baseline':prev['30b_end_to_end'],'8b':prev['8b_end_to_end'],
          'masked':[],'individual':[],'sheets':[],'fusion':[]}
    timeline=' '.join(f"{p['panel_id']}={p['video_time']:.2f}" for p in marked)
    for m,sel in zip(event['mentions'],masked,strict=True):
        mid=m['mention_id']
        assert mid==sel['mention_id']
        runs['masked'].append(baseline.localize(runner,qwen,event,m,sel.get('panel_id'),root/'locator_runs'))
        prompt=(target_text(event,m)+'\nChoose the video frame where the bracketed target is most clearly visible. '
                'Cyan marks gaze and orange marks pointing. Frame labels and video times in seconds: '+timeline+
                '\nReturn {"panel_id":"Pxx"}.')
        raw,call=video_request(runner,qwen,marked,prompt,root)
        obj=decode(raw)
        pid=obj.get('panel_id') if isinstance(obj,dict) else None
        pid=pid if isinstance(pid,str) and pid in panels else None
        traces[mid]={'individual_call':call,'individual_id':pid,'views':baseline.candidate_frames(evidence,mid,pid)}
        runs['individual'].append(baseline.localize(runner,qwen,event,m,pid,root/'locator_runs'))
    native_views(event,traces,root,group.evidence)
    for m,first in zip(event['mentions'],runs['individual'],strict=True):
        mid=m['mention_id']
        call=choose_view(runner,qwen,event,m,traces,panels,root)
        other=baseline.localize(runner,qwen,event,m,call['panel_id'],root/'locator_runs')
        runs['sheets'].append(other)
        chosen,rows=fused(first,other,evidence,heat,mid,panels)
        runs['fusion'].append(chosen)
        traces[mid].update(sheet_id=call['panel_id'],scores=rows)
    save(dest,dict(mask_call=mask_call,masked_selection=masked,traces=traces,predictions=runs))


def split_config(replication):
    if not replication:
        return batch(),OUT,FOLDER
    previous=cohort('fresh12')
    root=OUT/'replication'
    return replace(previous,ids=previous.ids[1::2]),root,root/'baseline'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replication',action='store_true')
    group,root,archive=split_config(parser.parse_args().replication)
    save(root/'protocol.json',{'ids':group.ids,'model':'Qwen3-VL-30B-A3B-Instruct','frames':56,
                              'shortlist':8,'max_compared_points':2,'default_frame':None})
    runner,qwen=load_model()
    for eid in group.ids:
        if not (archive/'events'/f'{eid}.json').exists():
            run_event(runner,qwen,group,event_data(eid),folder=archive)
        run(runner,qwen,eid,group,root,archive)
        print(eid,flush=True)


if __name__=='__main__':
    main()
