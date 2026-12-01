"""Recheck a constant video/telemetry offset with dense, temporally disjoint motion evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from MultiAgent.baseline import module
from MultiAgent.camera_geometry import CameraPoseTimeline
from MultiAgent.frame_pose_alignment import DEFAULT_CONFIG, MotionScorer, fit_offset, track_pts_features
from MultiAgent.head_motion_diagnostics import camera_records
from MultiAgent.projected2d_attention_study import sha_file
from MultiAgent.telemetry import load_telemetry
from tools.frame_first_temporal_evidence import READ, SOURCE, save
from tools.iterate_qwen30b_frame_selection import split_config
from tools.run_200_frame_first_grounding import FFMPEG, FFPROBE

OUT = SOURCE.parent/'gaze_clock_recovery_20261127'
CONFIG = dict(DEFAULT_CONFIG, anchor_step_seconds=.08, pair_lags_seconds=[.08,.20],
              block_seconds=.80, block_guard_seconds=.04)
FOLDS = ('fit','check','holdout')


def partition(pairs):
    used = {fold:set() for fold in FOLDS}
    for p in pairs:
        block = int(p['time_a']//CONFIG['block_seconds'])
        start = block*CONFIG['block_seconds']
        p['fold'] = 'guard'
        if (p['time_a'] >= start + CONFIG['block_guard_seconds'] and
                p['time_b'] <= start + CONFIG['block_seconds'] - CONFIG['block_guard_seconds']):
            p['fold'] = FOLDS[block%3]
            used[p['fold']].update(p['source_frame_indices'])
    assert not any(used[a] & used[b] for i,a in enumerate(FOLDS) for b in FOLDS[i+1:])


def timeline(event):
    samples = module('api').collect_timed_samples(load_telemetry(Path(event['telemetry_path'])))
    return CameraPoseTimeline(camera_records(SimpleNamespace(timed_samples=samples)), CONFIG['max_pose_gap_seconds'])


def tracks_for(event, folder):
    path = folder/'tracks.json'
    if path.exists():
        cache = READ(path)
        if (cache.get('config') == CONFIG and cache['video'] == event['video_path']
                and cache.get('video_sha256') == sha_file(Path(event['video_path']))):
            return cache
    tracks = track_pts_features(event['video_path'],str(FFMPEG),str(FFPROBE),CONFIG)
    tracks['config'] = CONFIG
    save(path, tracks)
    return tracks


def balanced_partition(pairs):
    """Allocate whole blocks by informative RGB track count before looking at any candidate offset."""
    blocks = defaultdict(list)
    for p in pairs:
        if p['fold'] != 'guard':
            blocks[int(p['time_a']//CONFIG['block_seconds'])].append(p)
    counts = [0,0]
    groups = [[],[]]
    for block, items in sorted(blocks.items(),key=lambda kv: (-sum(
            p['median_observed_displacement_px'] >= CONFIG['minimum_motion_px'] for p in kv[1]),kv[0])):
        fold = min(range(2),key=lambda i:(counts[i],len(groups[i]),i))
        groups[fold].append(block)
        counts[fold] += sum(p['median_observed_displacement_px'] >= CONFIG['minimum_motion_px'] for p in items)
        for p in items:
            p['fold'] = ('fit','holdout')[fold]
    sets = [{i for p in pairs if p['fold']==fold for i in p['source_frame_indices']}
            for fold in ('fit','holdout')]
    assert not sets[0] & sets[1]
    return groups


def fit_check(pairs, poses, original, folds=FOLDS):
    if not pairs:
        return dict(status='unresolved', reasons=['no background correspondences'], fits={})
    scorer = MotionScorer(pairs, poses)
    fits = {}
    for fold in folds:
        f = fit_offset(scorer,fold,CONFIG)
        fits[fold] = {k:v for k,v in f.items() if k not in ('profile','fine_profile')}
    candidate = fits['fit'].get('offset_seconds')
    if candidate is None:
        return dict(status='unresolved', reasons=['insufficient motion for fit'], fits=fits)
    lo, hi = CONFIG['offset_bounds_seconds']
    reasons = []
    validation = {}
    for fold, f in fits.items():
        if f.get('failure'):
            reasons.append(f'{fold}: too few informative pairs')
            continue
        if f['profile_width_seconds'] > CONFIG['maximum_profile_width_seconds']:
            reasons.append(f'{fold}: ambiguous offset')
        if min(f['offset_seconds'] - lo, hi - f['offset_seconds']) <= CONFIG['offset_grid_seconds']:
            reasons.append(f'{fold}: optimum at search boundary')
        if abs(f['offset_seconds'] - candidate) > CONFIG['maximum_reverse_fit_difference_seconds']:
            reasons.append(f'{fold}: inconsistent offset')
        informative = (scorer.folds==fold) & (scorer.motion>=CONFIG['minimum_motion_px'])
        residual = scorer.errors(candidate)
        valid = informative & np.isfinite(residual)
        n = int(valid.sum())
        coverage = n / int(informative.sum()) if informative.any() else 0.
        med = float(np.median(residual[valid])) if n else None
        before = scorer.errors(original)
        common = valid & np.isfinite(before)
        validation[fold] = dict(pairs=n,coverage=coverage,median_px=med,common=int(common.sum()),
                                prior_common_px=float(np.median(before[common])) if common.any() else None,
                                fit_common_px=float(np.median(residual[common])) if common.any() else None)
        if n < CONFIG['minimum_pairs'] or coverage < CONFIG['minimum_coverage']:
            reasons.append(f'{fold}: insufficient support at fit offset')
        if med is None or med > CONFIG['maximum_validation_error_px']:
            reasons.append(f'{fold}: high rotation residual')
    profile_ranges = [f['profile_near_optimal_range_seconds'] for f in fits.values() if not f.get('failure')]
    return dict(status='unresolved' if reasons else 'motion_supported',offset_candidate=candidate,
                offset_seconds=None if reasons else candidate, reasons=reasons, fits=fits,validation=validation,
                sensitivity_range=[min(v[0] for v in profile_ranges),max(v[1] for v in profile_ranges)])


def cohort_events(pilot):
    """Two prior-supported and two prior-uncertain recordings per scene, blind to new-fit results."""
    strata = defaultdict(list)
    for folder in sorted((SOURCE/'alignment').iterdir()):
        if not folder.is_dir():
            continue
        candidates = sorted(folder.glob('*/clock_fit.json'),key=lambda f:
                            sha256(('sync-transfer-1/'+str(f.relative_to(SOURCE/'alignment'))).encode()).digest())
        for f in candidates:
            eid=folder.name+'_'+f.parent.name
            if eid in pilot or not (SOURCE/'prepared'/f'{eid}.json').exists():
                continue
            clock=READ(f)['clock']
            if clock['status'] not in ('CLOCK_UNCERTAIN','VALIDATED_CANDIDATE'):
                continue
            group=strata[folder.name,clock['status']]
            if len(group)<2:
                group.append(eid)
            if all(len(strata[folder.name,s])==2 for s in ('CLOCK_UNCERTAIN','VALIDATED_CANDIDATE')):
                break
    return [eid for group in strata.values() for eid in group]


def validate_motion(pairs, poses, original):
    partition(pairs)
    threefold=fit_check(pairs,poses,original)
    groups=balanced_partition(pairs)
    result=fit_check(pairs,poses,original,('fit','holdout'))
    if (result['status']=='motion_supported' and threefold['status']=='motion_supported' and
        abs(result['offset_seconds']-threefold['offset_seconds'])>CONFIG['maximum_reverse_fit_difference_seconds']):
        result.update(status='unresolved',offset_seconds=None)
        result['reasons'].append('temporal partitions disagree')
    result.update(threefold=threefold,blocks=groups)
    return result


def audit(arg):
    eid,negative_id=arg
    folder=OUT/eid
    event=READ(SOURCE/'prepared'/f'{eid}.json')
    pairs=tracks_for(event,folder)['pairs']
    archived=READ(SOURCE/'alignment'/event['scene']/str(event['row_index'])/'clock_fit.json')['clock']
    result=validate_motion(pairs,timeline(event),archived['original_offset_seconds'])
    if negative_id:
        other=READ(SOURCE/'prepared'/f'{negative_id}.json')
        negative=validate_motion(pairs,timeline(other),archived['original_offset_seconds'])
        result['wrong_telemetry_control']=dict(event=negative_id,status=negative['status'],reasons=negative['reasons'])
    result.update(event=eid,previous_status=archived['status'],previous_candidate=archived.get('offset_seconds'),
                  previous_reasons=archived['rejection_reasons'],original_offset=archived['original_offset_seconds'])
    save(folder/'clock.json',result)
    print(eid,result['status'],result.get('offset_candidate'),result['reasons'],flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('events',nargs='*')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--transfer',action='store_true')
    args=parser.parse_args()
    pilot=[eid for rep in (False,True) for eid in split_config(rep)[0].ids]
    events=args.events or (cohort_events(pilot) if args.transfer else pilot)
    # Swap with the nearest-length different recording from the same cohort for a negative control.
    durations={eid:READ(SOURCE/'prepared'/f'{eid}.json')['trim_duration'] for eid in events}
    partners=[min((other for other in events if other!=eid),
                  key=lambda other:(abs(durations[eid]-durations[other]),other),default=None) for eid in events]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(audit,zip(events,partners)))
    if not args.events:
        save(OUT/('transfer.json' if args.transfer else 'pilot.json'),results)
