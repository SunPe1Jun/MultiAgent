"""Ground each spoken mention on its own evidence window and retry alternate full frames."""
from difflib import SequenceMatcher
import json
import math
from pathlib import Path
from MultiAgent.asr import TOKEN_RE, _parse_dt
from MultiAgent.camera_geometry import project_world
from MultiAgent.qwen_video_compat import ensure_timestamp_video_rope
from MultiAgent.telemetry import load_telemetry
from tools.run_synced_panel_grounding import (
    COLUMNS, SENSOR_COLUMNS, COORDS, DEFAULT, decode, load, observation, point_response, response, study,
)

OUT = study.ROOT / '.local-sync/speech_panel_retry_20261119'
ASR = study.ROOT / '.local-sync/mention_speech_probe_20261119/asr'
STOP = set('the a an that this these those on of to near beneath toward'.split())


def spoken_routes(event, src, asr_dir=ASR):
    path = asr_dir / (event['id'] + '.json')
    if not path.is_file():
        return [dict(mention=m, center=None, source='whole_event', panels=event['panels'])
                for m in event['mentions']]
    transcript = load(path)
    audio = Path(transcript['file'])
    assert audio.parent.resolve() == Path(src['telemetry_path']).parent.resolve()
    meta = load(audio.with_name(audio.name.replace('voice_', 'metadata_')).with_suffix('.json'))
    first = min(_parse_dt(r['timestamp']) for r in load_telemetry(Path(src['telemetry_path'])))
    offset = event['offset'] + (_parse_dt(meta['timestamp']) - first).total_seconds()
    tokens = list(TOKEN_RE.finditer(event['instruction'].lower()))
    reference = [t.group() for t in tokens]
    words, times = [], []
    for chunk in transcript['chunks']:
        for w in TOKEN_RE.findall(chunk['text'].lower()):
            words.append(w)
            times.append(chunk['timestamp'][0])
    alignment = SequenceMatcher(None, reference, words, autojunk=False)
    matched = {b.a+i: b.b+i for b in alignment.get_matching_blocks() for i in range(b.size)}
    routes = []
    for m in event['mentions']:
        left, right = m['span']
        assert event['instruction'][left:right].casefold() == m['text'].casefold()
        indices = [i for i,t in enumerate(tokens) if left <= t.start() and t.end() <= right and t.group() not in STOP]
        heads = [i for i in indices if reference[i] == m['object_type'].lower()] or indices[-1:]
        center = None
        if heads and alignment.ratio() >= .65:
            i = heads[-1]
            if i in matched and reference.count(reference[i]) == words.count(reference[i]):
                onset = times[matched[i]]
                if onset is not None and math.isfinite(onset):
                    center = onset + offset
        panels = [p for p in event['panels'] if center is not None and center-2 <= p['video_time'] <= center+.5]
        use_window = len(panels) >= 2
        routes.append(dict(mention=m, center=center, source='speech' if use_window else 'whole_event',
                           panels=panels if use_window else event['panels']))
    return routes


def mention_context(event, mention):
    group = mention.get('coreference_id')
    prior = [m['text'] for m in event['mentions'] if m['span'][1] <= mention['span'][0] and group and
             (m['mention_id'] == group or m['coreference_id'] == group)]
    hint = ''
    if prior and any(t in {'it', 'its', 'there', 'them'} for t in mention['text'].lower().split()):
        hint = f" Possible earlier reference: {prior[-1]}."
    return f"Instruction: {event['instruction']}\nTarget occurrence: {json.dumps(mention)}.{hint}\n"


def rank_frames(runner, qwen, route, context, out=OUT):
    panels = route['panels']
    prompt = (context + 'Rank up to three different listed frames for inspecting this target. Prefer RGB views where '
              'the described instance or region and its relationship are discernible. Consider how gaze and hand '
              'change across adjacent frames. Return JSON {"panels":["P..."]} in best-first order. '
              + COORDS + '\n' + COLUMNS + SENSOR_COLUMNS + '\n' + '\n'.join(observation(p, True) for p in panels))
    raw, key = response(runner,qwen,out,panels,prompt,True)
    obj = decode(raw)
    ids = obj.get('panels', []) if isinstance(obj,dict) else obj
    lookup = {p['panel_id']:p for p in panels}
    ranked = []
    for pid in ids if isinstance(ids,list) else []:
        if isinstance(pid,str) and pid in lookup and pid not in ranked:
            ranked.append(pid)
    ranked = ranked[:3]
    model_count = len(ranked)
    # Inspect distinct temporal views if the selector proposed fewer than three.
    center = route['center']
    if center is None:
        center = (panels[0]['video_time'] + panels[-1]['video_time'])/2
    while len(ranked) < min(3,len(panels)):
        rest = [p for p in panels if p['panel_id'] not in ranked]
        if ranked:
            choice = max(rest,key=lambda p:min(abs(p['video_time']-lookup[k]['video_time']) for k in ranked))
        else:
            choice = min(rest,key=lambda p:abs(p['video_time']-center))
        ranked.append(choice['panel_id'])
    return ranked,model_count,key


def nearby_support(event, panel, box):
    result = {}
    for channel in ('gaze','hand'):
        inside = total = 0
        for p in event['panels']:
            if abs(p['video_time']-panel['video_time']) > .4:
                continue
            world = p[channel].get('xyz')
            if world is None:
                continue
            uv = project_world(world,panel['camera'],448,448)
            if uv['in_frustum']:
                u,v = uv['normalized_uv_unclipped']
                inside += int(box[0]<=u<=box[2] and box[1]<=v<=box[3])
                total += 1
        result[channel] = {'inside':inside,'in_frame':total}
    return result


def inspect(runner,qwen,event,mention,panel,context,out=OUT):
    prompt = (context + 'Inspect the full RGB image. Propose a tight bounding rectangle around the visible intended '
              'instance, part or region. Return {"box":[left,top,right,bottom]} in normalized 0 to 1 full-image '
              'coordinates, or {"box":null} if you cannot identify it.')
    raw,key = response(runner,qwen,out,[panel],prompt,False)
    obj = decode(raw)
    box = obj.get('box') if isinstance(obj,dict) else obj
    attempt = dict(panel_id=panel['panel_id'],box_call=key,box=None,status='no_box',x_norm=None,y_norm=None)
    def valid_box(values, scale):
        return (isinstance(values,list) and len(values)==4
                and all(type(v) in (float,int) and 0<=v<=scale for v in values)
                and values[0]<values[2] and values[1]<values[3])

    if not valid_box(box,1):
        if raw.strip()=='null' or (isinstance(obj,dict) and 'box' in obj and box is None):
            return attempt
        # Ask for an explicit integer space; never guess units from the magnitudes.
        repair = (context + 'Inspect the full RGB image and locate this instance, part or region. Use the '
                  'integer coordinate grid 0 to 1000 for the full image (left/top 0, right/bottom 1000). '
                  'Return {"box_1000":[left,top,right,bottom]} with integers or {"box_1000":null} if unknown.')
        raw,key = response(runner,qwen,out,[panel],repair,False)
        obj = decode(raw)
        native = obj.get('box_1000') if isinstance(obj,dict) else None
        attempt['format_retry_call'] = key
        if valid_box(native,1000) and all(type(v) is int for v in native):
            box = [v/1000 for v in native]
        else:
            attempt['status'] = ('no_box' if isinstance(obj,dict) and 'box_1000' in obj and native is None
                                 else 'invalid_box')
            return attempt
    support = nearby_support(event,panel,box)
    prompt = (context + f'RGB proposal [left,top,right,bottom]: {box}. Nearby sensor hits reprojected into this '
              f'frame and counted inside the proposal: {json.dumps(support)}. Verify the proposed target against the '
              'original RGB image and instruction. If confirmed, choose a point on the target. If the proposal is '
              'wrong or ambiguous return null coordinates. Missing or differing sensor hits alone do not invalidate '
              'a clear RGB target. Output {"x_norm":number,"y_norm":number} or both null. '
              + COORDS + '\n' + COLUMNS + SENSOR_COLUMNS + '\n' + observation(panel,True))
    raw,key = response(runner,qwen,out,[panel],prompt,False)
    status,x,y = point_response(raw,mention)
    if status=='point' and not (box[0]<=x<=box[2] and box[1]<=y<=box[3]):
        attempt['raw_point_outside_box'] = [x,y]
        status,x,y = 'point_outside_box',None,None
    attempt.update(box=box,support=support,point_call=key,status=status,x_norm=x,y_norm=y)
    return attempt


def main():
    from tools.probe_dense_video_panels import PRIOR
    events = load(DEFAULT/'observations.json')
    prior = {e['id']:e for e in load(PRIOR)['events']}
    qwen = study.visual().load_qwen_module(study.TRI)
    runner = qwen.LocalQwen3VLRunner(str(study.MODEL),'bfloat16',False,196,True,'image',1,None,None,'debug')
    runner.load()
    ensure_timestamp_video_rope(runner.model)
    for event in events:
        records = []
        panels = {p['panel_id']:p for p in event['panels']}
        for route in spoken_routes(event,prior[event['id']]):
            mention = route['mention']
            context = mention_context(event,mention)
            ranked,count,key = rank_frames(runner,qwen,route,context)
            attempts = []
            for pid in ranked:
                attempts.append(inspect(runner,qwen,event,mention,panels[pid],context))
                if attempts[-1]['status']=='point':
                    break
            records.append(dict(mention_id=mention['mention_id'],mention=mention['text'],source=route['source'],
                                center=route['center'],candidate_ids=[p['panel_id'] for p in route['panels']],
                                ranked=ranked,model_ranked=count,ranking_call=key,attempts=attempts))
        study.save_json(OUT/'events'/(event['id']+'.json'),records)
        print(event['id'], [r['attempts'][-1]['status'] for r in records],flush=True)


if __name__ == '__main__':
    main()
