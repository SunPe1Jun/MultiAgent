"""Replay dual-image detections with frame scoring centered on the reported point."""
import argparse
import math

import numpy as np

from tools import run_frame_first_temporal_proposals as proposal
from tools import run_restored_multiframe_grounding as baseline
from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.run_gaze_crop_relations import COORDINATES, ROOT, SPLITS, cohort

METHOD = 'point_heat'


def gaze_term(value):
    return proposal.LAMBDA_GAZE*math.log((value+proposal.EPS)/(proposal.NEUTRAL_GAZE+proposal.EPS))


def point_heat_rows(rows,heats,panels):
    result=[]
    height,width=next(iter(heats.values())).shape
    yy,xx=np.ogrid[:height,:width]
    for r in rows:
        pid=r['panel_id']
        panel,heat=panels[pid],heats[pid]
        point=r['point']
        supported=r['g_support']
        if point is None or not supported:
            result.append(dict(r,point_gaze=None))
            continue
        # Use a fixed footprint in original image pixels.
        dx=((xx+.5)/width-point[0])*panel['image_width']
        dy=((yy+.5)/height-point[1])*panel['image_height']
        disk=dx*dx+dy*dy<=100**2
        overlap=float(heat[disk].sum()/heat.sum())
        adjusted=(1-supported)*proposal.NEUTRAL_GAZE+supported*overlap
        weighted=r['weighted']+.5*(gaze_term(adjusted)-gaze_term(r['g_adjusted']))
        result.append(dict(r,weighted=weighted,point_gaze=overlap))
    return result


def replay(batch,event):
    eid=event['id']
    name=f'{eid}.json'
    archived=READ(COORDINATES/batch.name/'events'/name)
    base=READ(batch.restored/'recovery'/name)
    panels={p['panel_id']:p for p in event['panels']}
    evidence_file=batch.evidence/'inputs'/eid/'density.npz'
    with np.load(evidence_file) as data:
        heats=dict(zip(panels,data['heat'],strict=True))
    points=[]
    traces={}
    for first in base['predictions']['primary']:
        mid=first['mention_id']
        earlier=archived['traces'].get(mid)
        if not earlier:
            points.append(first)
            continue
        original=READ(COORDINATES/batch.name/'proposals'/eid/f'{mid}.json')['either']['views']
        trace=base['traces'][mid]
        rows=point_heat_rows(original,heats,panels)
        weighted=baseline.ranked_candidates(rows,trace['relative_order'],'weighted',first['panel_id'])
        visual=baseline.ranked_candidates(rows,trace['relative_order'],'visual',first['panel_id'])
        schedule=[weighted[0],next(p for p in visual if p!=weighted[0])]
        lookup={r['panel_id']:r for r in rows}
        selected=first
        attempts=[]
        for pid in schedule:
            candidate=lookup[pid]
            if candidate['point'] is not None:
                x,y=candidate['point']
                selected=dict(mention_id=mid,mention=first['mention'],panel_id=pid,status='point',
                              box=candidate['box'],x_norm=x,y_norm=y,used_proposal_point=True)
                attempts.append(selected)
                break
            attempts.append(dict(mention_id=mid,mention=first['mention'],panel_id=pid,status='no_dual_point',
                                 x_norm=None,y_norm=None))
        traces[mid]={'schedule':schedule,'attempts':attempts}
        points.append(selected)
    save(ROOT/batch.name/METHOD/name,{'event':eid,'predictions':points,'traces':traces,'gt_used_in_inference':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=SPLITS)
    batch=cohort(parser.parse_args().cohort)
    for eid in batch.ids:
        replay(batch,event_data(eid))


if __name__=='__main__':
    main()
