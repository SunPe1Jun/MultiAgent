"""Compare word-aligned gaze proposals for deictic destinations on 56-frame recordings."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np

from MultiAgent.attention_volume import build_volume
from tools import run_fresh_gaze_grounding as fresh
from tools.run_frame_first_temporal_proposals import EPS, LAMBDA_ASR, speech_mass
from tools.run_implicit_reference_grounding import BASELINE
from tools.run_mention_temporal_retry import mention_window, shortlist, views
from tools.run_qwen30b_all_retry import binary_support, mark


OUT = BASELINE.with_name('deictic_destination_iteration_20261130')
DEVELOPMENT = ('scene2_121', 'scene2_148', 'scene2_264', 'scene2_548')
DEICTIC = re.compile(r'\b(?:here|there)\b', re.IGNORECASE)
TASK = (
    '\nThe bracketed word refers to the destination indicated by the speaker. The first image '
    'shows a possible destination marked by a magenta ring. The second image shows a detail '
    'from the same frame. Does the ring mark a plausible place for the instructed movement? '
    'Answer Yes or No.'
)


def sample():
    excluded = set(fresh.READ(BASELINE/'protocol.json')['events'])
    eligible = []
    for path in sorted((fresh.SOURCE/'prepared').glob('scene2_*.json')):
        if path.stem in excluded:
            continue
        event = fresh.READ(path)
        if len(event['panels']) != 56 or len(DEICTIC.findall(event['instruction'])) != 1:
            continue
        if all(panel['clock_source'] in fresh.CLOCKS for panel in event['panels']):
            eligible.append(path.stem)
    return sorted(eligible, key=lambda eid: sha256(('destination-v2/'+eid).encode()).digest())[:12]


def destination_mention(event):
    match, = DEICTIC.finditer(event['instruction'])
    return dict(mention_id='destination', text=match.group(), span=list(match.span()))


def aligned_gaze(event, speech, *, archived_frames=None):
    """Weight each part of a frame's gaze history by its closeness to the spoken destination."""
    samples = fresh.gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
    unique = {sample['telemetry_time_seconds']: sample for sample in samples}
    ordered = [unique[t] for t in sorted(unique)]
    span = speech['video_range']
    rows = {}
    for panel in event['panels']:
        pid = panel['panel_id']
        if panel['clock_source'] not in fresh.CLOCKS and archived_frames is not None:
            archived = archived_frames[pid]
            rows[pid] = dict(point=archived['hotspot_uv'], support=archived['supported_duration'],
                             peak=None, weights=[])
            continue
        time = panel['telemetry_time']
        maps, stats = build_volume(
            ordered, query=time, pose=dict(panel['camera'], telemetry_time_seconds=time),
            image_size=(112, 112), clock_supported=panel['clock_source'] in fresh.CLOCKS, history=.60,
        )
        weights = np.ones(len(maps))
        if span:
            offset = panel['video_time'] - time
            anticipation = .35
            width = .35 if speech['source'] == 'anchored_words' else .75
            for i, period in enumerate(stats['bins']):
                center = sum(period['window']) / 2 + offset
                distance = max(span[0] - anticipation - center, center - span[1], 0.)
                weights[i] = math.exp(-.5*(distance/width)**2)
        density = np.sum(maps * weights[:, None, None], axis=0)
        y, x = np.unravel_index(density.argmax(), density.shape)
        point = [(x+.5)/density.shape[1], (y+.5)/density.shape[0]] if density.any() else None
        rows[pid] = dict(point=point, support=float(density.sum()), peak=float(density.max()),
                         weights=weights.tolist())
    return rows


def prepare(eid, asr, out):
    if eid in DEVELOPMENT:
        event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
        evidence = fresh.READ(BASELINE/'inputs'/eid/'evidence.json')
        for panel in event['panels']:
            panel['frame_path'] = str(BASELINE/'frames'/eid/f"{panel['panel_id']}.jpg")
    else:
        event, _, evidence = fresh.event_inputs(eid, asr)
    mention = destination_mention(event)
    speech = fresh.word_intervals(event['instruction'], [mention], evidence['speech']['transcript'])['destination']
    offset = evidence['speech']['audio_to_video']
    span = speech['audio_range']
    video = [t+offset for t in span] if span and offset is not None else None
    first, last = (evidence['frames'][i]['video_time'] for i in (0, -1))
    speech.update(video_range=video if video and video[0] <= last and video[1] >= first else None,
                  deictic=True)
    frames = evidence['frames']
    window = mention_window(frames, speech)
    evidence['destination'] = dict(mention=mention, speech=speech, window=window, gaze=aligned_gaze(event, speech))
    fresh.save(out/'inputs'/eid/'evidence.json', evidence)
    return event, evidence


def review(runner, qwen, event, evidence, out, *, ids=None):
    eid = event['id']
    location = evidence['destination']
    speech = location['speech']
    gaze = location['gaze']
    frames = {frame['panel_id']: frame for frame in evidence['frames']}
    panels = {panel['panel_id']: panel for panel in event['panels']}
    mass, uniform = speech_mass(evidence['frames'], speech)
    time = {pid: LAMBDA_ASR*math.log((m+EPS)/(u+EPS)) for pid, m, u in zip(frames, mass, uniform, strict=True)}
    spoken = speech['video_range'] if speech['source'] == 'anchored_words' else None
    if ids is None:
        ids = shortlist(evidence['frames'], location['window'], spoken_range=spoken)
    fresh.native_views(event, {'destination': dict(views=ids)}, out, out)
    pairs = {pid: views(eid, panels[pid], frames[pid], root=out) for pid in ids}
    point_groups = [
        (pid, point) for pid in ids
        for point in (frames[pid]['hotspot_uv'], gaze[pid]['point']) if point is not None
    ]
    keys = list(dict.fromkeys((pid, tuple(point)) for pid, point in point_groups))
    prompt = fresh.target_text(event, location['mention']) + TASK
    visual = {}
    for start in range(0, len(keys), 6):
        group = keys[start:start+6]
        scores = binary_support(runner, qwen, [mark(pairs[pid], xy) for pid, xy in group], prompt)
        visual.update(zip(group, scores, strict=True))

    plain, aligned = [], []
    for pid in ids:
        for collection, point in ((plain, frames[pid]['hotspot_uv']), (aligned, gaze[pid]['point'])):
            if point is not None and (collection is plain or gaze[pid]['peak'] is not None):
                collection.append(dict(panel_id=pid, point=point, time=time[pid],
                                       visual=visual[pid, tuple(point)], peak=gaze[pid]['peak']))
    winners = dict(
        visual_time=max(plain, key=lambda p: p['visual']+p['time'], default=None),
        time_only=max(plain, key=lambda p: p['time'], default=None),
        aligned_gaze=max(aligned, key=lambda p: p['peak'], default=None),
        aligned_gaze_visual=max(aligned, key=lambda p: p['peak']*(.5+.5*p['visual']), default=None),
    )
    return dict(prompt=prompt, frames=ids, speech=speech, plain=plain, aligned=aligned, winners=winners)


def run(out):
    protocol = dict(development=list(DEVELOPMENT), heldout=sample(), frames=56, candidate_budget=8,
                    model='Qwen3-VL-30B-A3B-Instruct',
                    sample='Seeded scene2 recordings outside the 100, with one deictic word and supported clocks')
    protocol_path = out/'protocol.json'
    if protocol_path.exists():
        assert fresh.READ(protocol_path) == protocol
    else:
        fresh.save(protocol_path, protocol)
    events = protocol['development'] + protocol['heldout']
    pending = [eid for eid in events if not (out/'predictions'/f'{eid}.json').exists()]
    if not pending:
        return
    fresh.OUT = out
    asr = fresh.OfflineASR(fresh.SOURCE.parent.parent/'ASR/faster-whisper-small.en', device='cpu', compute_type='int8')
    runner, qwen = fresh.load_model()
    for eid in pending:
        event, evidence = prepare(eid, asr, out)
        result = review(runner, qwen, event, evidence, out)
        fresh.save(out/'predictions'/f'{eid}.json', result)
        print(eid, result['speech'], {key: row['panel_id'] if row else None
                                     for key, row in result['winners'].items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    run(parser.parse_args().out)
