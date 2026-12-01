"""Prepare ASR and gaze evidence for the fixed 56-frame sample."""
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from MultiAgent.asr import OfflineASR, TOKEN_RE, _parse_dt, locate_audio
from MultiAgent.attention_volume import build_volume
from MultiAgent.gaze_evidence import gaze_records
from tools import run_frame_first_joint_multiframe as joint


SOURCE = joint.SOURCE
ROOT = SOURCE.parent / 'frame_first_temporal_proposals_20261125'
READ = joint.read
SIZE = 448
CLOCKS = {'VALIDATED_CANDIDATE', 'VALIDATED_CANDIDATE_NO_ORIGINAL_CLOCK', 'ORIGINAL_CLOCK_SUPPORTED'}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def event_ids():
    return READ(SOURCE.parent / 'frame_first_joint_multiframe_eightframe_fixed_20261125/protocol.json')['events']


def event_data(event_id):
    name = event_id + '.json'
    event = READ(SOURCE / 'prepared' / name)
    event['mentions'] = READ(SOURCE / 'events' / name)['mentions']
    assert len(event['panels']) == 56
    assert all(a['video_time'] < b['video_time'] for a, b in zip(event['panels'], event['panels'][1:]))
    return event


def word_intervals(instruction, mentions, transcript):
    """Use ordered transcript anchors even when the target word was mistranscribed."""
    tokens = list(TOKEN_RE.finditer(instruction.lower()))
    reference = [t.group() for t in tokens]
    spoken = [(t, w) for w in transcript['words'] for t in TOKEN_RE.findall(w['word'].lower())]
    matcher = SequenceMatcher(None, reference, [t for t, _ in spoken], autojunk=False)
    anchors = {a + k: b + k for a, b, n in matcher.get_matching_blocks() for k in range(n)}
    stop = {'a', 'an', 'the', 'this', 'that', 'these', 'those', 'of', 'on', 'to', 'and', 'it'}
    speech = [transcript['segments'][0]['start'], transcript['segments'][-1]['end']] if spoken else None
    result = {}
    for mention in mentions:
        lo, hi = mention['span']
        positions = [i for i, t in enumerate(tokens) if lo <= t.start() and t.end() <= hi]
        inside = [i for i in positions if i in anchors]
        content = [i for i in inside if reference[i] not in stop]
        if content:
            span = [spoken[anchors[inside[0]]][1]['start'], spoken[anchors[inside[-1]]][1]['end']]
            source = 'anchored_words'
        elif speech and positions:
            before = [i for i in anchors if i < positions[0] and reference[i] not in stop]
            after = [i for i in anchors if i > positions[-1] and reference[i] not in stop]
            if before or after or inside:
                near = [spoken[anchors[i]][1] for i in inside]
                left = spoken[anchors[max(before)]][1]['end'] if before else speech[0]
                right = spoken[anchors[min(after)]][1]['start'] if after else speech[1]
                within = [s for s in transcript['segments'] if s['start'] <= right and s['end'] >= left]
                if near:
                    within = [s for s in within if s['start'] <= near[-1]['end'] and s['end'] >= near[0]['start']]
                if len(within) == 1:
                    left, right = max(left, within[0]['start']), min(right, within[0]['end'])
                span = [min(left, right), max(left, right)]
                source = 'neighbor_anchors'
            else:
                span, source = speech, 'utterance'
        else:
            span, source = speech, 'utterance' if speech else 'unavailable'
        result[mention['mention_id']] = {'audio_range': span, 'source': source}
    return result


def speech_evidence(event, gaze, asr):
    audio = locate_audio(event['video_path'])
    metadata_path = audio.with_name(audio.stem.replace('voice_', 'metadata_') + '.json') if audio else None
    metadata = _parse_dt(READ(metadata_path).get('timestamp')) if metadata_path and metadata_path.is_file() else None
    first = _parse_dt(gaze[0]['timestamp']) if gaze else None
    if not (audio and metadata and first):
        return {'source': 'unavailable', 'mentions': {}, 'audio_to_video': None}
    offset = (metadata - first).total_seconds() + event['offset']
    transcript = asr.transcribe(audio)
    aligned = word_intervals(event['instruction'], event['mentions'], transcript)
    for row in aligned.values():
        span = row['audio_range']
        row['video_range'] = [t + offset for t in span] if span else None
    return {'source': 'voice_metadata_plus_existing_telemetry_video_offset', 'audio_to_video': offset,
            'transcript': transcript, 'mentions': aligned}


def anchor_box(uv):
    if uv is None:
        return [0, 0, SIZE, SIZE]
    side = round(SIZE * .36)
    x, y = (min(SIZE - side, max(0, round(c * SIZE - side / 2))) for c in uv)
    return [x, y, x + side, y + side]


def prepare(ids=None, out=ROOT):
    ids = event_ids() if ids is None else ids
    asr = OfflineASR(SOURCE.parent.parent / 'ASR/faster-whisper-small.en', out / 'asr_cache', 'cpu', 'int8')
    for index, event_id in enumerate(ids, 1):
        folder = out / 'inputs' / event_id
        path = folder / 'evidence.json'
        if path.is_file():
            continue
        event = event_data(event_id)
        raw = gaze_records(SimpleNamespace(json_path=event['telemetry_path']))
        unique = {row['telemetry_time_seconds']: row for row in raw}
        gaze = [unique[t] for t in sorted(unique)]
        speech = speech_evidence(event, gaze, asr)
        rows, densities = [], []
        folder.mkdir(parents=True, exist_ok=True)
        for panel in event['panels']:
            panel_id = panel['panel_id']
            supported = panel['clock_source'] in CLOCKS
            time = panel['telemetry_time']
            pose = dict(panel['camera'], telemetry_time_seconds=time)
            # Work in the candidate frame's camera before comparing any spatial evidence.
            maps, stats = build_volume(gaze, query=time, pose=pose, image_size=(112, 112),
                                       clock_supported=supported, history=.60)
            density = maps.sum(axis=0)
            densities.append(density)
            mode = max(stats['bins'], key=lambda b: b['duration'])
            peak = None
            if density.any():
                y, x = np.unravel_index(density.argmax(), density.shape)
                peak = [(x + .5) / density.shape[1], (y + .5) / density.shape[0]]
            region = anchor_box(peak or (panel['gaze']['uv'] if supported else None))
            labelled = folder / f'{panel_id}.jpg'
            with Image.open(panel['frame_path']) as source:
                image = source.convert('RGB')
            if image.size != (SIZE, SIZE):
                raise ValueError(f'Unexpected view size {image.size}')
            draw = ImageDraw.Draw(image)
            draw.rectangle((2, 2, 144, 22), fill='black')
            draw.text((7, 5), f"{panel_id}  {panel['video_time']:.3f}s", fill='white')
            image.save(labelled, quality=94)
            rows.append({'panel_id': panel_id, 'video_time': panel['video_time'],
                         'clock_source': panel['clock_source'], 'supported_duration': float(density.sum()),
                         'crop_box': region, 'hotspot_uv': peak, 'dominant_bin_duration': mode['duration'],
                         'frame_path': str(labelled), 'rgb_sha256': joint.ff.study.sha_file(labelled)})
        np.savez_compressed(folder / 'density.npz', heat=np.array(densities))
        save(path, {'event': event_id, 'speech': speech, 'frames': rows, 'duplicate_gaze_times': len(raw) - len(gaze)})
        print(f"PREPARE {index}/{len(ids)} {event_id} speech={dict(Counter(m['source'] for m in speech['mentions'].values()))} "
              f"heat={sum(row['supported_duration'] > 0 for row in rows)}/56", flush=True)


if __name__ == '__main__':
    prepare()
