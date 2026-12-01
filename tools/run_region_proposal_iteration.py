"""Compare candidate changes on identical global choices, backup frames, and retry budgets."""
import hashlib

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt

from tools.prepare_region_proposal_iteration import ROOT, RESTORED, PREVIOUS
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, event_ids, save
from tools import run_frame_first_temporal_proposals as prop
from tools import run_synced_panel_grounding as synced
from tools.run_restored_multiframe_grounding import joint, corrected_evidence, localized, localize, ranked_candidates
from tools.verify_restored_region_points import point_in_region
from tools.run_speech_panel_retry import mention_context

PROPOSALS=('native_card','native_pair','text_sam')
PATHS=('old_crop','old_sam',*PROPOSALS)
MODES=('rerank','verify')


def mask_map(full, specs, masks):
    """Show the same mask IDs in their original positions with an unmarked reference image."""
    rgb = np.array(full)
    colors = [(255,146,45),(57,217,255),(252,96,169),(105,235,106),(230,211,61),(184,141,255)]
    labels = []
    occupied = np.zeros(rgb.shape[:2], dtype=bool)
    for spec, low, color in zip(specs, masks, colors):
        mask = np.asarray(Image.fromarray(low).resize(full.size, Image.Resampling.NEAREST), dtype=bool)
        if not mask.any():
            continue
        rgb[mask & ~binary_erosion(mask, iterations=2)] = color
        interior = distance_transform_edt(mask)
        if (mask & ~occupied).any():
            interior[occupied] = 0
        y, x = np.unravel_index(interior.argmax(), interior.shape)
        x = min(max(0,int(x)-8), full.width-18)
        y = min(max(0,int(y)-6), full.height-14)
        occupied[max(0,y-6):y+20,max(0,x-8):x+26] = True
        labels.append((x,y,spec['id'],color))
    annotated = Image.fromarray(rgb)
    draw = ImageDraw.Draw(annotated)
    for x, y, label, color in labels:
        draw.rectangle((x,y,x+17,y+13), fill=(15,15,15), outline=color)
        draw.text((x+2,y), label, fill='white')
    return annotated


def pair_inputs(runner,qwen,pairs,prompts,system=synced.SYSTEM):
    """Each sequence contains two independent 448x448 image grids and one text query."""
    chats=[]
    for prompt in prompts:
        messages=qwen.build_messages(system,prompt,'image')
        content=messages[-1]['content']
        media=next(i for i,part in enumerate(content) if part['type']=='image')
        content.insert(media,dict(content[media]))
        chats.append(runner.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
    tokenizer=runner.processor.tokenizer
    side=tokenizer.padding_side
    tokenizer.padding_side='left'
    try:
        batch=runner.processor(text=chats,images=[im for pair in pairs for im in pair],padding=True,
                               return_tensors='pt',images_kwargs={'do_resize':False})
    finally:
        tokenizer.padding_side=side
    grid=batch['image_grid_thw'].tolist()
    assert grid==[[1,SIZE//16,SIZE//16]]*(2*len(pairs))
    return batch,grid


def generate_pair(runner,qwen,pairs,prompts,max_new_tokens=48,stopping_criteria=None,input_receipt=None):
    batch,grid=pair_inputs(runner,qwen,pairs,prompts)
    if input_receipt is not None:
        for name,tensor in batch.items():
            array=tensor.detach().cpu().contiguous().numpy()
            input_receipt[name]={'shape':list(array.shape),'dtype':str(array.dtype),
                                 'sha256':hashlib.sha256(array.tobytes()).hexdigest()}
    batch=qwen.move_batch_to_device(batch,runner.device)
    options=synced.generation_limits(runner.model,max_new_tokens)
    if stopping_criteria is not None:
        options['stopping_criteria']=stopping_criteria
    with runner.runtime.torch.inference_mode():
        generated=runner.model.generate(**batch,do_sample=False,use_cache=True,**options)
    raw=runner.processor.batch_decode(qwen.trim_generated_ids(batch,generated),skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
    return raw,grid


def propose(runner,qwen,event,mention,trace,method,evidence,heat,root=ROOT,restored=RESTORED):
    eid,mid=event['id'],mention['mention_id']
    folder=root/'proposals'/method/eid
    path=folder/f'{mid}.json'
    if path.is_file():
        return READ(path)
    ids=trace['views']
    frames={r['panel_id']:r for r in evidence['frames']}
    panels={p['panel_id']:p for p in event['panels']}
    route='sam' if method in ('text_sam','sam_scene') else 'crop'
    old=READ(restored/'paired_calls_v2'/f"{trace['proposal_calls'][route]}.json")
    assert old['view_ids']==ids
    prompts=old['prompts']
    cards=[]; masks={}; hashes=[]
    for pid in ids:
        with Image.open(panels[pid]['frame_path']) as source:
            full=source.convert('RGB')
        if route=='sam':
            mp=root/'semantic'/eid/mid/f'{pid}.json'
            masks[pid]=READ(mp)['candidates']
            with np.load(mp.with_suffix('.npz')) as archive:
                if method=='sam_scene':
                    card=(full,mask_map(full,masks[pid],archive['masks']))
                else:
                    card=prop.sam_card(full,frames[pid],masks[pid],archive['masks'])
        else:
            if method in ('thumb_pair','gaze_neutral','center_neutral'):
                box=frames[pid]['crop_box']
                if method=='center_neutral':
                    width,height=box[2]-box[0],box[3]-box[1]
                    left,top=(SIZE-width)//2,(SIZE-height)//2
                    box=(left,top,left+width,top+height)
                zoom=full.crop(box).resize((SIZE,SIZE),Image.Resampling.LANCZOS)
            else:
                with Image.open(root/'zoom'/eid/f'{pid}.png') as source:
                    zoom=source.convert('RGB')
            if method=='native_card':
                card=Image.new('RGB',(2*SIZE,SIZE))
                card.paste(full,(0,0)); card.paste(zoom,(SIZE,0))
                prop.labelled(card,f'{pid} F'); prop.labelled(card,'Z',(SIZE+4,4))
            else:
                card=(zoom,full)
        cards.append(card)
        imgs=card if isinstance(card,tuple) else (card,)
        hashes.append([hashlib.sha256(im.tobytes()).hexdigest() for im in imgs])
    if method=='sam_scene':
        context=mention_context(event,mention)
        prompts=[context+f'These are simultaneous views at {pid}. The first shows the original scene. '
                 'The second outlines and labels candidate objects at their original positions. Identify the '
                 'mask that corresponds to the referent in this instruction. Return [score,"mask ID"] where '
                 'score is match strength from 1 to 4, or [0,null] if no mask matches.' for pid in ids]
        raw,grid=generate_pair(runner,qwen,cards,prompts)
        parsed={pid:synced.decode(answer.strip()) for pid,answer in zip(ids,raw,strict=True)}
    elif method in ('native_pair','thumb_pair','gaze_neutral','center_neutral'):
        context=mention_context(event,mention)
        description='a detail view' if method.endswith('_neutral') else 'a detail view near gaze'
        prompts=[context+f'These are simultaneous images at {pid}. The first is {description}. '
                 'The second shows the full scene. Locate the referent in the second image, using both images '
                 'and the spatial relationships in the instruction. Return [score,left,top,right,bottom] in '
                 '0 to 1000 coordinates of the second image. Score 1 to 4 is the strength of the match. '
                 'Use [0,null] when the referent cannot be identified.' for pid in ids]
        raw,grid=generate_pair(runner,qwen,cards,prompts)
        values=[synced.decode(answer.strip()) for answer in raw]
        parsed={pid:[row[0],'F',*row[1:]] if isinstance(row,list) and len(row)==5 else row
                for pid,row in zip(ids,values,strict=True)}
    else:
        raw,grid,_=prop.image_batch(runner,qwen,cards,prompts,2*SIZE,48)
        parsed={p:synced.decode(a.strip()) for p,a in zip(ids,raw,strict=True)}
    rows=prop.rank_rows(route,parsed,ids,frames,heat,masks,trace['relative_order'][:5],
                        evidence['speech']['mentions'].get(mid,{}))
    result={'event':eid,'mention':mid,'views':rows,'input_ids':ids,'pix_sha256':hashes,
            'raw':raw,'prompts':prompts,'vision_grid':grid,'parsed':parsed,'proposal_method':method}
    save(path,result)
    return result


def infer(runner,qwen,event,root=ROOT,restored=RESTORED,previous=PREVIOUS,supplement=False,spatial=False):
    folder='spatial' if spatial else ('supplement' if supplement else 'events')
    eid=event['id']; path=root/folder/f'{eid}.json'
    if path.is_file():
        return READ(path)
    archive=READ(restored/'recovery'/path.name)
    primary=archive['predictions']['primary']
    evidence=corrected_evidence(eid,previous)
    with np.load(previous/'inputs'/eid/'density.npz') as f:
        heat=f['heat']
    paths=('thumb_pair','sam_scene') if supplement else PATHS
    if spatial:
        paths=('gaze_neutral','center_neutral')
    modes=('verify',) if spatial else MODES
    runs={f'{p}_{mode}':[] for p in paths for mode in modes}
    traces={}
    panels={p['panel_id']:p for p in event['panels']}
    for mention,first in zip(event['mentions'],primary,strict=True):
        mid=mention['mention_id']
        assert mid==first['mention_id']
        if localized(first):
            for rows in runs.values():
                rows.append(first)
            continue
        tr=archive['traces'][mid]
        proposals={}
        for method in paths:
            route=method
            if mention['kind']!='object' and method in ('old_sam','text_sam','sam_scene'):
                route='native_pair' if method=='sam_scene' else 'old_crop'
            if route.startswith('old_'):
                proposals[method]=READ(restored/'rankings_v2'/route[4:]/eid/f'{mid}.json')
            else:
                proposals[method]=propose(runner,qwen,event,mention,tr,route,evidence,heat,root,restored)
        details={}
        for method,record in proposals.items():
            rows=record['views']
            lookup={r['panel_id']:r for r in rows}
            weighted=ranked_candidates(rows,tr['relative_order'],'weighted',first['panel_id'])
            visual=ranked_candidates(rows,tr['relative_order'],'visual',first['panel_id'])
            schedule=[weighted[0],next(p for p in visual if p!=weighted[0])]
            for mode in modes:
                output=first
                attempts=[]
                for pid in schedule:
                    box=lookup[pid]['box']
                    if mode=='verify' and box:
                        attempt=point_in_region(runner,qwen,event,mention,panels[pid],box,restored)
                    elif pid in tr['localizations']:
                        attempt=tr['localizations'][pid]
                    else:
                        attempt=localize(runner,qwen,event,mention,pid,restored)
                    attempts.append(attempt)
                    if localized(attempt):
                        output=attempt
                        break
                name=f'{method}_{mode}'
                runs[name].append(output)
                details[name]={'schedule':schedule,'attempts':attempts}
        traces[mid]=details
    result={'event':eid,'predictions':runs,'traces':traces,'gt_used_in_inference':False}
    save(path,result)
    return result


def main():
    runner,qwen=joint.model()
    for i,eid in enumerate(event_ids(),1):
        r=infer(runner,qwen,event_data(eid))
        print('ITERATE',i,eid,len(r['traces']),flush=True)


if __name__=='__main__':
    main()
