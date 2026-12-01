"""Prepare native-camera gaze crops and mention-conditioned SAM masks on frozen retry frames."""
import argparse
from collections import Counter
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from tools.frame_first_sam_proposals import mask_overlap
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, event_ids, save
from tools.run_restored_multiframe_grounding import ROOT as RESTORED, PREVIOUS
from tools.run_frame_first_joint_multiframe import ff

ROOT = RESTORED.parent / 'frame_first_region_iteration_20261125'


def native_views(event, traces, root=ROOT, previous=PREVIOUS):
    eid=event['id']
    folder=root/'zoom'/eid
    receipt=folder/'frames.json'
    if receipt.is_file() or not traces:
        return
    ids={p for trace in traces.values() for p in trace['views']}
    evidence=READ(previous/'inputs'/eid/'evidence.json')
    boxes={p['panel_id']:p['crop_box'] for p in evidence['frames']}
    panels=[p for p in event['panels'] if p['panel_id'] in ids]
    folder.mkdir(parents=True,exist_ok=True)
    select='+'.join(f"eq(n\\,{p['source_frame_index']})" for p in panels)
    result={}
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        base=Path(tmp)
        subprocess.run([str(ff.FFMPEG),'-hide_banner','-loglevel','error','-threads','4','-i',event['video_path'],
                        '-vf',f"select='{select}'",'-vsync','0','-threads','2',str(base/'%03d.png')],check=True)
        decoded=sorted(base.glob('*.png'))
        assert len(decoded)==len(panels)
        for source,p in zip(decoded,panels):
            pid=p['panel_id']; box=boxes[pid]
            with Image.open(source) as image, Image.open(p['frame_path']) as original:
                w,h=image.size
                assert (w,h)==(p['image_width'],p['image_height'])
                rgb=image.convert('RGB')
                # Compare the decoded full frame against its archived thumbnail, allowing encoder differences.
                preview=np.array(rgb.resize((SIZE,SIZE),Image.Resampling.BOX),dtype=float)
                discrepancy=float(np.abs(preview-np.array(original.convert('RGB'))).mean())
                if discrepancy>10:
                    raise ValueError(f'{eid} {pid}: native/thumbnail disagreement {discrepancy}')
                native_box=[box[0]*w/SIZE,box[1]*h/SIZE,box[2]*w/SIZE,box[3]*h/SIZE]
                # Use a fractional source rectangle to preserve exactly the crop-to-full coordinate transform.
                if box==[0,0,SIZE,SIZE]:
                    zoom=original.convert('RGB')
                else:
                    zoom=rgb.resize((SIZE,SIZE), Image.Resampling.LANCZOS,box=tuple(native_box))
                path=folder/f'{pid}.png'
                zoom.save(path)
                result[pid]={'source_frame_index':p['source_frame_index'],'video_time':p['video_time'],'crop_box':box,
                             'native_box':native_box,'full_thumbnail_mae':discrepancy,'image_sha256':ff.study.sha_file(path)}
    save(receipt,result)


def semantic_masks(segmenter, image, label, heat, generic_dir, pid):
    torch=segmenter.torch
    proc=segmenter.detector_processor
    query=label.strip().casefold().rstrip('.')+'.'
    inputs=proc(images=image,text=query,return_tensors='pt').to(segmenter.device)
    with torch.inference_mode():
        outputs=segmenter.detector(**inputs)
    found=proc.post_process_grounded_object_detection(outputs,inputs.input_ids,threshold=.25,text_threshold=.20,
                                                       target_sizes=[image.size[::-1]])[0]
    order=found['scores'].argsort(descending=True)[:6].tolist()
    boxes=[found['boxes'][i].detach().cpu().tolist() for i in order]
    proposed=[]
    if boxes:
        sp=segmenter.sam_processor
        args=sp(images=image,input_boxes=[boxes],return_tensors='pt').to(segmenter.device)
        with torch.inference_mode():
            outputs=segmenter.sam(**args)
            best=outputs.iou_scores[0].argmax(-1)
            indices=torch.arange(len(boxes),device=best.device)
            logits=outputs.pred_masks[0,indices,best][:,None].float()
            masks=(torch.nn.functional.interpolate(logits,size=heat.shape,mode='bilinear',align_corners=False)[:,0]>0).cpu().numpy()
        for i,mask in enumerate(masks):
            if not .001<=mask.mean()<=.90:
                continue
            ys,xs=np.nonzero(mask);h,w=mask.shape
            row={'source':'text_box_sam','label':label,'detector_score':float(found['scores'][order[i]]),
                 'sam_iou':float(outputs.iou_scores[0,i,best[i]]),'area':float(mask.mean()),'g_raw':mask_overlap(mask,heat),
                 'box':[xs.min()/w,ys.min()/h,(xs.max()+1)/w,(ys.max()+1)/h]}
            proposed.append((mask,row))
    old=READ(generic_dir/f'{pid}.json')['candidates']
    with np.load(generic_dir/f'{pid}.npz') as archive:
        generic=list(zip(archive['masks'],old))
    kept=[]; records=[]
    # At most three text-conditioned slots, the rest retain the original gaze/quality proposal order.
    for mask,row in proposed+[(mask,dict(row,source='grid_sam')) for mask,row in generic]:
        if row['source']=='text_box_sam' and len(kept)>=3:
            continue
        if any((mask & other).sum()/(mask | other).sum()>=.72 for other in kept):
            continue
        kept.append(mask)
        records.append(dict(row,id=f'M{len(kept)}'))
        if len(kept)==6:
            break
    return records,np.array(kept,dtype=bool).reshape((-1,*heat.shape)),len(boxes)


def prepare_sam(event,traces,segmenter,root=ROOT,restored=RESTORED,previous=PREVIOUS):
    eid=event['id']
    panels={p['panel_id']:p for p in event['panels']}
    with np.load(previous/'inputs'/eid/'density.npz') as f:
        heat=dict(zip(panels,f['heat']))
    for m in event['mentions']:
        mid=m['mention_id']
        if mid not in traces or m['kind']!='object':
            continue
        folder=root/'semantic'/eid/mid
        folder.mkdir(parents=True,exist_ok=True)
        for pid in traces[mid]['views']:
            path=folder/f'{pid}.json'
            if path.is_file() and path.with_suffix('.npz').is_file():
                continue
            with Image.open(panels[pid]['frame_path']) as source:
                records,masks,count=semantic_masks(segmenter,source.convert('RGB'),m['object_type'],heat[pid],restored/'sam'/eid,pid)
            np.savez_compressed(path.with_suffix('.npz'),masks=masks)
            save(path,{'event':eid,'mention_id':mid,'panel_id':pid,'input_label':m['object_type'],
                       'detected_boxes':count,'candidates':records})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['native','sam'])
    stage=parser.parse_args().stage
    if stage=='sam':
        from MultiAgent.regions import SceneRegionSegmenter
        segmenter=SceneRegionSegmenter()
    for i,eid in enumerate(event_ids(),1):
        traces=READ(RESTORED/'recovery'/f'{eid}.json')['traces']
        if traces:
            event=event_data(eid)
            if stage=='native':
                native_views(event,traces)
            else:
                prepare_sam(event,traces,segmenter)
        print(stage,i,eid,len(traces),flush=True)


if __name__=='__main__':
    main()
