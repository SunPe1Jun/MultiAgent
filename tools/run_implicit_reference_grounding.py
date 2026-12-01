"""Re-localize selected occurrences with coreference, head nouns and timed destinations."""
import argparse
from functools import partial
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tools import run_fresh_gaze_grounding as fresh
from tools.run_frame_first_temporal_proposals import EPS, LAMBDA_ASR, speech_mass
from tools.run_mention_temporal_retry import process, shortlist, views
from tools.run_qwen30b_all_retry import POINT_CHECK, binary_support, mark
from tools.run_synced_panel_grounding import generation_limits


BASELINE = fresh.OUT.with_name('fresh56_postselection_gaze_100')
OUT = BASELINE.with_name('implicit_reference_grounding_20261130')
PROMPT = """Interpret the listed occurrences in the complete instruction.
For each occurrence return a JSON object keyed by its occurrence ID with these fields:
- head: the base noun for a visible entity or its part, or null.
- antecedent: the ID of an earlier occurrence of the same entity, or null. Use the action and sentence meaning to resolve pronouns.
- role: entity, part, destination, region, or direction. A place like 'there' with no named antecedent is a destination for this motion.
- description: a short target description that preserves the relevant spatial modifiers, relations, or action role. For an unresolved destination describe the place the speaker indicates for this action.
Use only the instruction. A destination can be indicated by the speaker even without a noun for its scene anchor.
"""


def interpret(runner, qwen, event, mentions, *, task=PROMPT, extra_fields=()):
    prompt = task + json.dumps(dict(instruction=event['instruction'], occurrences=mentions))
    chat = runner.processor.apply_chat_template([dict(role='user', content=prompt)],
                                                tokenize=False, add_generation_prompt=True)
    batch = qwen.move_batch_to_device(runner.processor(text=[chat], return_tensors='pt'), runner.device)
    stop, _ = fresh.answer_completion(runner, 1, lambda _, text: isinstance(fresh.decode(text), dict),
                                     'interpretations')
    with runner.runtime.torch.inference_mode():
        generated = runner.model.generate(**batch, do_sample=False, stopping_criteria=stop,
                                          **generation_limits(runner.model, None))
    raw = qwen.decode_response(runner.processor, qwen.trim_generated_ids(batch, generated))
    return dict(prompt=prompt, raw=raw, mentions=interpretation_rows(raw, mentions, extra_fields))


def interpretation_rows(raw, mentions, extra_fields=()):
    parsed = fresh.decode(raw)
    parsed = parsed if isinstance(parsed, dict) else {}
    if isinstance(parsed.get('occurrences'), dict):
        parsed = parsed['occurrences']
    prior = {}
    result = []
    for mention in mentions:
        mid = mention['mention_id']
        fields = parsed.get(mid)
        fields = fields if isinstance(fields, dict) else {}
        antecedent = fields.get('antecedent')
        earlier = prior.get(antecedent) if isinstance(antecedent, str) else None
        role = fields.get('role')
        head = fields.get('head')
        description = fields.get('description')
        description = description.strip() if isinstance(description, str) else ''
        if earlier and role == 'entity':
            description = 'The same entity as the earlier expression "' + earlier['text'] + '". ' + description
        resolved = dict(mention, head=head if isinstance(head, str) else None,
                        antecedent=earlier['mention_id'] if earlier else None,
                        role=role if isinstance(role, str) else None, interpretation=description.strip())
        for field in extra_fields:
            value = fields.get(field)
            resolved[field] = value.strip() if isinstance(value, str) else None
        result.append(resolved)
        prior[mid] = resolved
    return result


def run_event(runner, qwen, eid, mids, source, out):
    event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
    evidence = fresh.READ(source/'inputs'/eid/'evidence.json')
    fields = {frame['panel_id']:frame for frame in evidence['frames']}
    panels = {panel['panel_id']:panel for panel in event['panels']}
    for pid, panel in panels.items():
        panel['frame_path'] = str(source/'frames'/eid/f'{pid}.jpg')
    mentions = fresh.READ(source/'language'/f'{eid}.json')['mentions']
    language = out/'language'/f'{eid}.json'
    if not language.exists():
        fresh.save(language, interpret(runner, qwen, event, mentions))
    resolved = {m['mention_id']:m for m in fresh.READ(language)['mentions']}
    allocation = fresh.READ(source/'allocation'/f'{eid}.json')['assignments']
    recovered = None
    if evidence['recovered_clock']:
        with np.load(fresh.CLOCK/eid/'gaze.npz') as archive:
            recovered = dict(zip(archive['panel_ids'].tolist(), archive['heat'], strict=True))
    samples = {row['telemetry_time_seconds']:row for row in
               fresh.gaze_records(SimpleNamespace(json_path=event['telemetry_path']))}
    gaze = [samples[t] for t in sorted(samples)]
    heat = {pid:fresh.current_heat(panel, gaze, recovered) for pid,panel in panels.items()}
    for pid, density in heat.items():
        assert abs(float(density.sum()) - fields[pid]['supported_duration']) < 1e-6

    plans = {}
    for mid in mids:
        assigned = allocation[mid]
        speech = evidence['speech']['mentions'][mid]
        mention = resolved[mid]
        is_deictic = mention['role'] in ('destination', 'region') and not mention['head'] and not mention['antecedent']
        speech['deictic'] = is_deictic
        spoken_range = speech['video_range'] if is_deictic and speech['source'] == 'anchored_words' else None
        views_in_window = shortlist(evidence['frames'], assigned['window'], spoken_range=spoken_range)
        plans[mid] = dict(assigned, speech=speech, views=views_in_window)
    union = {mid:dict(plan, views=sorted(set(plan['views'] + allocation[mid]['views'])))
             for mid, plan in plans.items()}
    fresh.native_views(event, union, out, source)
    crops = fresh.READ(out/'zoom'/eid/'frames.json')
    load_views = partial(views, root=out)
    results = {}
    for mid in mids:
        mention = resolved[mid]
        plan = plans[mid]
        window = process(runner, qwen, event, mention, plan, evidence, heat, panels, crops,
                         load_views=load_views, allow_empty=True)
        episodes = process(runner, qwen, event, mention, allocation[mid], evidence, heat, panels, crops,
                           load_views=load_views, refine_count=None, allow_empty=True)
        anchor = max(window['candidates'], key=lambda pid:window['candidates'][pid]['fused'], default=None)
        candidates = [c for c in window['detailed']['candidates'] if c['panel_id'] == anchor]
        candidates.extend(c for c in episodes['detailed']['candidates']
                          if c['panel_id'] != anchor and not allocation[mid]['fallback'])
        scores = {**window['candidates'], **episodes['candidates']}

        def gaze_score(pid, xy):
            return fresh.gaze_term(fresh.candidate_gaze(xy, heat[pid], fields[pid], panels[pid]))

        def fused(candidate):
            pid = candidate['panel_id']
            return candidate['visual'] + scores[pid]['asr_term'] + gaze_score(pid, candidate['point'])

        winner = max(candidates, key=fused, default=None)
        result = dict(mention=mention, window=window, episodes=episodes, winner=winner, reviewed=None)
        if winner:
            pid = winner['panel_id']
            context = fresh.target_text(event, mention)
            with TemporaryDirectory() as tmp:
                paths = fresh.native_frames(event, {pid}, Path(tmp))
                with Image.open(paths[pid]) as img:
                    rgb = img.convert('RGB').resize((896,896), Image.Resampling.LANCZOS)
            batch, digest = fresh.rgb_inputs(runner, qwen, rgb, context + fresh.TASK)
            direct = fresh.predict(runner, qwen, batch, fresh.gaze_field(heat[pid]), 'aligned', token_gain=True)
            points = [tuple(winner['point'])]
            if direct['point'] is not None:
                points = list(dict.fromkeys([*points, tuple(direct['point'])]))
            pair = load_views(eid, panels[pid], fields[pid])
            visual = binary_support(runner, qwen, [mark(pair, xy) for xy in points], context + POINT_CHECK)
            review = [dict(point=point, visual=p, gaze=gaze_score(pid, point))
                      for point, p in zip(points, visual, strict=True)]
            best = max(review, key=lambda row:row['visual'] + row['gaze'])
            result.update(direct=direct, pixel_sha256=digest, review=review,
                          reviewed=dict(panel_id=pid, point=best['point']))
        results[mid] = result
        print(eid, mid, mention['role'], mention['antecedent'], result['reviewed'], flush=True)
    fresh.save(out/'predictions'/f'{eid}.json', results)


def review_destinations(runner, qwen, eid, source, out):
    results = fresh.READ(out/'predictions'/f'{eid}.json')
    destinations = {mid: result for mid, result in results.items()
                    if result['window']['speech'].get('deictic')}
    if not destinations:
        return
    event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
    evidence = fresh.READ(source/'inputs'/eid/'evidence.json')
    frames = {frame['panel_id']: frame for frame in evidence['frames']}
    panels = {panel['panel_id']: panel for panel in event['panels']}
    for pid, panel in panels.items():
        panel['frame_path'] = str(source/'frames'/eid/f'{pid}.jpg')

    output = {}
    for mid, result in destinations.items():
        window = result['window']
        speech = window['speech']
        mass, uniform = speech_mass(evidence['frames'], speech)
        time_scores = {pid: LAMBDA_ASR * math.log((a + EPS) / (b + EPS))
                       for pid, a, b in zip(frames, mass, uniform, strict=True)}
        evidence_points = [
            dict(panel_id=pid, point=frames[pid]['hotspot_uv'], source='gaze_peak')
            for pid in dict.fromkeys(window['views'] + result['episodes']['views'])
            if frames[pid]['hotspot_uv'] is not None
        ]
        candidates = list(evidence_points)
        if result['reviewed']:
            candidates.append(dict(result['reviewed'], source='model'))
        supported = []
        context = fresh.target_text(event, result['mention'])
        for start in range(0, len(candidates), 6):
            group = candidates[start:start + 6]
            pairs = [mark(views(eid, panels[row['panel_id']], frames[row['panel_id']], root=out),
                          row['point']) for row in group]
            visual_scores = binary_support(runner, qwen, pairs, context + (
                '\nThe ring marks a possible destination in the full frame. The second image shows '
                'the gaze neighborhood at that time. Could the ring mark the indicated place for '
                'the action in the instruction? Answer Yes or No.'
            ))
            for row, visual in zip(group, visual_scores, strict=True):
                pid = row['panel_id']
                supported.append(dict(row, visual=visual, time=time_scores[pid],
                                      score=visual + time_scores[pid]))
        output[mid] = dict(candidates=supported, winner=max(supported, key=lambda r:r['score'], default=None))
        print(eid, mid, 'destination review', output[mid]['winner'], flush=True)
    fresh.save(out/'destinations'/f'{eid}.json', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('occurrences', nargs='+', help='Recording ID and mention ID, separated by a colon')
    parser.add_argument('--source', type=Path, default=BASELINE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--review-destinations', action='store_true')
    args = parser.parse_args()
    events = {}
    for item in args.occurrences:
        eid, mid = item.split(':', 1)
        events.setdefault(eid, []).append(mid)
    protocol_path = args.out/'protocol.json'
    protocol = dict(events=events, source=str(args.source), frames=56, model='Qwen3-VL-30B-A3B-Instruct')
    if protocol_path.exists():
        if fresh.READ(protocol_path) != protocol:
            parser.error(f'Use a different output directory for a different sample than {protocol_path}')
    else:
        fresh.save(protocol_path, protocol)
    runner, qwen = fresh.load_model()
    for eid, mids in events.items():
        if not (args.out/'predictions'/f'{eid}.json').exists():
            run_event(runner, qwen, eid, mids, args.source, args.out)
        if args.review_destinations and not (args.out/'destinations'/f'{eid}.json').exists():
            review_destinations(runner, qwen, eid, args.source, args.out)


if __name__ == '__main__':
    main()
