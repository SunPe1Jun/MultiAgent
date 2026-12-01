"""Generate frame-specific gaze evidence for newly motion-supported clocks, with an offset sensitivity check."""
import argparse
from collections import Counter
from itertools import combinations
from types import SimpleNamespace
from math import dist

import numpy as np

from MultiAgent.attention_volume import build_volume
from MultiAgent.gaze_evidence import gaze_records
from tools.recover_gaze_clock import OUT,SOURCE,READ,save,timeline


def export(row):
    eid=row['event']
    event=READ(SOURCE/'prepared'/f'{eid}.json')
    poses=timeline(event)
    records=gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
    unique={r['telemetry_time_seconds']:r for r in records}
    records=[unique[t] for t in sorted(unique)]
    lo,hi=row['sensitivity_range']
    offsets=sorted(set([*np.linspace(lo,hi,5).tolist(),row['offset_seconds']]))
    evidence,heat=[],[]
    width,height=event['panels'][0]['image_width'],event['panels'][0]['image_height']
    map_height=112
    map_width=max(1,round(map_height*width/height))
    for p in event['panels']:
        if (p['image_width'],p['image_height'])!=(width,height):
            raise ValueError(f'Frame dimensions changed within {eid}')
        peaks=[]
        density=None
        nominal_support=None
        for offset in offsets:
            time=p['video_time']-offset
            pose=poses.pose_at(time)
            if pose['status']!='POSE_AVAILABLE':
                continue
            maps,_=build_volume(records,query=time,pose=pose,image_size=(map_width,map_height),
                                clock_supported=True,history=.60)
            image=maps.sum(axis=0)
            if offset==row['offset_seconds']:
                density=image
                nominal_support=float(image.sum())
            if image.sum()>0:
                y,x=np.unravel_index(image.argmax(),image.shape)
                peaks.append(((float(x)+.5)*width/map_width,(float(y)+.5)*height/map_height))
        complete=len(peaks)==len(offsets)
        diameter=max((dist(a,b) for a,b in combinations(peaks,2)),default=0.) if complete else None
        status=('insufficient_pose_or_gaze' if not complete else
                'sensitive_to_clock' if diameter>100 else 'clock_stable_at_100px')
        evidence.append(dict(panel_id=p['panel_id'],source_frame_index=p['source_frame_index'],
                             video_pts=p['video_time'],nominal_telemetry_s=p['video_time']-row['offset_seconds'],
                             supported_seconds=nominal_support,peak_diameter_px=diameter,status=status))
        heat.append(density if status=='clock_stable_at_100px' else np.zeros((map_height,map_width),dtype=np.float32))
    dest=OUT/eid
    temp=dest/'gaze.tmp.npz'
    np.savez_compressed(temp,heat=np.stack(heat),panel_ids=np.array([r['panel_id'] for r in evidence]))
    temp.replace(dest/'gaze.npz')
    counts=dict(Counter(r['status'] for r in evidence))
    save(dest/'gaze.json',dict(offsets_tested=offsets, sensitivity_px=100,frames=evidence,counts=counts))
    return counts


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events',nargs='*')
    parser.add_argument('--transfer',action='store_true')
    args=parser.parse_args()
    rows=([READ(OUT/eid/'clock.json') for eid in args.events] if args.events else
          READ(OUT/('transfer.json' if args.transfer else 'pilot.json')))
    for row in rows:
        if row['previous_status']=='CLOCK_UNCERTAIN' and row['status']=='motion_supported':
            if row.get('wrong_telemetry_control',{}).get('status')=='motion_supported':
                print(row['event'],'ambiguous match to a different recording',flush=True)
                continue
            print(row['event'],export(row),flush=True)
