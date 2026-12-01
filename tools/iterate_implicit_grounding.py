"""Compare type-specific proposals on the original per-occurrence frame shortlist."""
import argparse
from collections import defaultdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tools.audit_qwen_frozen_grounding import embedded_point
from tools import iterate_destination_grounding as destination
from tools import run_fresh_gaze_grounding as fresh
from tools.frame_first_temporal_evidence import SIZE
from tools.refine_qwen30b_retry_points import generate, parse_box
from tools.run_gaze_crop_coordinate_grounding import grid_values
from tools.run_gaze_crop_handoff import corners
from tools.run_implicit_reference_grounding import BASELINE, interpret
from tools.run_mention_temporal_retry import views
from tools.run_qwen30b_all_retry import POINT_CHECK, binary_support, mark


OUT = BASELINE.with_name('implicit_reference_iteration_20261130')


def recovered_boxes(raw):
    """Read complete coordinate arrays from the response even if the wrapper is malformed."""
    _, sep, coordinates = raw.partition('"boxes_2d"')
    if not sep:
        box = parse_box(raw)
        return [box] if box else []
    arrays = re.findall(r'\[\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\]', coordinates)
    boxes = [list(map(int, re.findall(r'\d+', array))) for array in arrays]
    return list(dict.fromkeys(tuple(v/1000 for v in b) for b in boxes
                              if grid_values(b, 4) and b[0] < b[2] and b[1] < b[3]))


def frame_heat(event, evidence):
    recovered = None
    if evidence['recovered_clock']:
        with np.load(fresh.CLOCK/event['id']/'gaze.npz') as archive:
            recovered = dict(zip(archive['panel_ids'].tolist(), archive['heat'], strict=True))
    unique = {r['telemetry_time_seconds']: r for r in
              fresh.gaze_records(SimpleNamespace(json_path=event['telemetry_path']))}
    samples = [unique[t] for t in sorted(unique)]
    return {p['panel_id']: fresh.current_heat(p, samples, recovered) for p in event['panels']}


def replay_event(runner, qwen, eid, cases, out, *, source=BASELINE):
    event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
    evidence = fresh.READ(source/'inputs'/eid/'evidence.json')
    panels = {p['panel_id']: p for p in event['panels']}
    for pid, panel in panels.items():
        panel['frame_path'] = str(source/'frames'/eid/f'{pid}.jpg')
    frames = {p['panel_id']: p for p in evidence['frames']}
    records = fresh.READ(source/'predictions'/f'{eid}.json')['results']
    mentions = [record['mention'] for record in records]
    integrated = fresh.READ(source/'integration'/f'{eid}.json')
    language_path = out/'language'/f'{eid}.json'
    if not language_path.exists():
        fresh.save(language_path, interpret(runner, qwen, event, mentions))
    interpreted = {m['mention_id']: m for m in fresh.READ(language_path)['mentions']}

    heat = frame_heat(event, evidence)

    results = {}
    for case in cases:
        mid, kind = case['mention_id'], case['kind']
        mention = interpreted[mid]
        trace = fresh.READ(source/'selection'/eid/f'{mid}.json')
        window, episode = trace['window'], trace['episodes']
        ids = list(dict.fromkeys(window['views'] + episode['views']))
        old = integrated.get(mid)
        reference = integrated.get(mention['antecedent'])
        before = dict(panel_id=old['panel_id'], point=old['winners']['aligned']) if old else None

        if kind == 'destination':
            speech = dict(window['speech'], deictic=True)
            evidence['destination'] = dict(
                mention=mention, speech=speech, window=window['window'],
                gaze=destination.aligned_gaze(event, speech, archived_frames=frames),
            )
            comparison = destination.review(runner, qwen, event, evidence, source, ids=ids)
            result = dict(mention=mention, comparison=comparison, before=before,
                          selected=comparison['winners']['aligned_gaze_visual'] or before)
        else:
            pairs = {pid: views(eid, panels[pid], frames[pid], root=source) for pid in ids}
            context = fresh.target_text(event, mention)
            proposals = []
            raw = {}
            if kind == 'pronoun' and reference:
                with Image.open(panels[reference['panel_id']]['frame_path']) as image:
                    rgb = image.convert('RGB')
                witness, _ = mark((rgb, rgb), reference['winners']['aligned'])
                prompt = context + (
                    '\nImage 1 is the frame to localize. The marked point in Image 2 shows the earlier '
                    'reference. Find that same instance in Image 1. Return {"point_2d":[x,y]} '
                    'in Image 1 coordinates from 0 to 1000.'
                )
                prompts = {pid: (pair[0], witness) for pid, pair in pairs.items()}
                points = {}
                for start in range(0, len(ids), 4):
                    group = {pid: prompts[pid] for pid in ids[start:start+4]}
                    detected, responses = generate(runner, qwen, group, prompt, embedded_point)
                    points.update(detected)
                    raw.update(responses)
                proposals = [dict(panel_id=pid, point=point, source='antecedent')
                             for pid, point in points.items() if point is not None]
            if kind == 'modifier' and mention['head']:
                prompt = (
                    'Locate a visible ' + mention['head'] + '. Image 1 is the full frame '
                    'and image 2 is a gaze detail from the same frame. Use the detail to guide '
                    'which instance to propose. Return {"bbox_2d":[left,top,right,bottom]} '
                    'in image 1 coordinates from 0 to 1000, or null if the category is absent.'
                )
                boxes = {}
                for start in range(0, len(ids), 4):
                    group = {pid: pairs[pid] for pid in ids[start:start+4]}
                    detected, responses = generate(runner, qwen, group, prompt, parse_box)
                    boxes.update(detected)
                    raw.update(responses)
                proposals = [dict(panel_id=pid, point=[(box[i]+box[i+2])/2 for i in (0, 1)], source='head_noun')
                             for pid, box in boxes.items() if box is not None]
            if before:
                proposals.append(dict(before, source='baseline'))
            frame_scores = {**window['candidates'], **episode['candidates']}
            ordered = []
            for start in range(0, len(proposals), 6):
                group = proposals[start:start+6]
                rendered = [mark(pairs[row['panel_id']], row['point']) for row in group]
                scores = binary_support(runner, qwen, rendered, context + POINT_CHECK)
                for row, visual in zip(group, scores, strict=True):
                    pid = row['panel_id']
                    gaze = fresh.candidate_gaze(row['point'], heat[pid], frames[pid], panels[pid])
                    asr = frame_scores.get(pid, {}).get('asr_term', 0.)
                    ordered.append(dict(row, visual=visual, gaze=gaze, asr=asr,
                                        score=visual + asr + fresh.gaze_term(gaze)))
            result = dict(mention=mention, frames=ids, before=before, raw=raw, candidates=ordered,
                          antecedent=reference, selected=max(ordered, key=lambda row:row['score'], default=None))
        results[mid] = result
        print(eid, mid, kind, result['selected'], flush=True)
    fresh.save(out/'predictions'/f'{eid}.json', results)


def run(protocol, out, *, with_reviews=False):
    cases = fresh.READ(protocol)
    events = defaultdict(list)
    for case in cases:
        events[case['event']].append(case)
    pending = [eid for eid in events if not (out/'predictions'/f'{eid}.json').exists()]
    if not pending and not with_reviews:
        return
    runner, qwen = fresh.load_model()
    for eid in pending:
        replay_event(runner, qwen, eid, events[eid], out)
    if with_reviews:
        review_antecedents(runner, qwen, cases, out)
        review_modifiers(runner, qwen, cases, out)


def review_antecedents(runner, qwen, cases, out, *, source=BASELINE, action_roles=False):
    """Re-score the same proposals by visually comparing them with their antecedent."""
    pending = []
    for case in cases:
        if case['kind'] != 'pronoun':
            continue
        eid, mid = case['event'], case['mention_id']
        path = out/'antecedent_review'/eid/f'{mid}.json'
        if not path.exists():
            pending.append((eid, mid, path))
    for eid, mid, path in pending:
        row = fresh.READ(out/'predictions'/f'{eid}.json')[mid]
        reference = row['antecedent']
        candidates = row['candidates']
        if not reference or not candidates:
            keys = ['identity', 'identity_gaze']
            if action_roles:
                keys.extend(['action_role', 'action_role_original_gaze'])
            fresh.save(path, dict(candidates=candidates,
                                  winners={key: row['selected'] for key in keys}))
            continue
        event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
        panels = {p['panel_id']: p for p in event['panels']}
        for pid, panel in panels.items():
            panel['frame_path'] = str(source/'frames'/eid/f'{pid}.jpg')
        pid = reference['panel_id']
        point = reference['winners']['aligned']
        left, top, right, bottom = fresh.anchor_box(point)
        with TemporaryDirectory() as temp:
            frames = fresh.native_frames(event, {pid}, Path(temp))
            with Image.open(frames[pid]) as image:
                native_box = [left*image.width/SIZE, top*image.height/SIZE,
                              right*image.width/SIZE, bottom*image.height/SIZE]
                crop = image.convert('RGB').resize((SIZE, SIZE), Image.Resampling.LANCZOS, box=native_box)
        local_point = [(point[0]*SIZE-left)/(right-left), (point[1]*SIZE-top)/(bottom-top)]
        witness, _ = mark((crop, crop), local_point)
        prompt = fresh.target_text(event, row['mention']) + (
            '\nImage 1 shows a proposed location for the bracketed expression. '
            'Image 2 is a detail from the earlier reference. Do the centers of the two magenta '
            'rings indicate the same physical instance of the target? Answer Yes or No.'
        )
        mention = row['mention']
        if action_roles:
            action = mention.get('action_role') or mention['interpretation']
            landmark = mention.get('landmark')
            role_prompt = (
                fresh.target_text(event, mention) + f'\nThe bracketed phrase identifies {action}. '
                'Image 1 marks a proposal in the current view. Image 2 marks the earlier referent. '
            )
            if landmark:
                role_prompt += f'The separate landmark in this action is {landmark}. '
            role_prompt += (
                'Do the centers of the rings mark the same entity that plays the bracketed role in '
                'the instruction? Answer Yes or No.'
            )
        images = {}
        for panel_id in {c['panel_id'] for c in candidates}:
            with Image.open(panels[panel_id]['frame_path']) as image:
                images[panel_id] = image.convert('RGB')
        reviewed = []
        for start in range(0, len(candidates), 6):
            group = candidates[start:start+6]
            pairs = [mark((images[c['panel_id']], witness), c['point']) for c in group]
            scores = binary_support(runner, qwen, pairs, prompt)
            rows = [dict(candidate, identity=score) for candidate, score in zip(group, scores, strict=True)]
            if action_roles:
                role_scores = binary_support(runner, qwen, pairs, role_prompt)
                for candidate, score in zip(rows, role_scores, strict=True):
                    candidate['action_role'] = score
                    gaze = max(0., candidate['gaze']-.12)
                    candidate['action_score'] = score + candidate['asr'] + .25 * score * gaze
            reviewed.extend(rows)
        winners = dict(
            identity=max(reviewed, key=lambda c: c['identity'] + c['asr']),
            identity_gaze=max(reviewed, key=lambda c: c['identity'] + c['asr'] + fresh.gaze_term(c['gaze'])),
        )
        if action_roles:
            winners['action_role'] = max(reviewed, key=lambda c: c['action_score'])
            winners['action_role_original_gaze'] = max(
                reviewed, key=lambda c: c['action_role'] + c['asr'] + fresh.gaze_term(c['gaze']),
            )
        fresh.save(path, dict(candidates=reviewed, winners=winners, reference_panel=pid, reference_crop=native_box))
        print(eid, mid, winners, flush=True)


def review_modifiers(runner, qwen, cases, out, *, source=BASELINE):
    """Rank candidate regions by modifier compatibility and gaze overlap."""
    for case in cases:
        if case['kind'] != 'modifier':
            continue
        eid, mid = case['event'], case['mention_id']
        path = out/'modifier_review'/eid/f'{mid}.json'
        if path.exists():
            continue
        row = fresh.READ(out/'predictions'/f'{eid}.json')[mid]
        event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
        evidence = fresh.READ(source/'inputs'/eid/'evidence.json')
        trace = fresh.READ(source/'selection'/eid/f'{mid}.json')
        frame_scores = {**trace['window']['candidates'], **trace['episodes']['candidates']}
        frames = {f['panel_id']: f for f in evidence['frames']}
        panels = {p['panel_id']: p for p in event['panels']}
        heat = frame_heat(event, evidence)
        for pid, panel in panels.items():
            panel['frame_path'] = str(source/'frames'/eid/f'{pid}.jpg')
        candidates = []
        rendered = []
        for pid, raw in row['raw'].items():
            boxes = recovered_boxes(raw)
            if not boxes:
                continue
            full, crop = views(eid, panels[pid], frames[pid], root=source)
            density = heat[pid]
            height, width = density.shape
            yy, xx = np.ogrid[:height, :width]
            u, v = (xx+.5)/width, (yy+.5)/height
            for box in boxes:
                left, top, right, bottom = box
                mask = (u >= left) & (u <= right) & (v >= top) & (v <= bottom)
                within = density * mask
                region_mass = float(within.sum() / density.sum()) if density.any() else None
                center = [(left+right)/2, (top+bottom)/2]
                peak = center
                if within.any():
                    y, x = np.unravel_index(within.argmax(), within.shape)
                    peak = [(x+.5)/width, (y+.5)/height]
                marked = full.copy()
                corners(marked, box, (255, 0, 192))
                rendered.append((marked, crop))
                candidates.append(dict(panel_id=pid, box=box, center=center, peak=peak, region_mass=region_mass,
                                       asr=frame_scores.get(pid, {}).get('asr_term', 0.)))
        prompt = fresh.target_text(event, row['mention']) + (
            '\nThe magenta box in image 1 marks one proposed entity. Image 2 is a detail from '
            'the same frame. Is the entity in that box the specific target in brackets? Answer Yes or No.'
        )
        for start in range(0, len(candidates), 6):
            group = candidates[start:start+6]
            visual = binary_support(runner, qwen, rendered[start:start+6], prompt)
            for candidate, score in zip(group, visual, strict=True):
                mass = candidate['region_mass']
                candidate['visual'] = score
                candidate['score'] = score + candidate['asr'] + (fresh.gaze_term(mass) if mass is not None else 0.)
        best = max(candidates, key=lambda c: c['score'], default=None)
        winners = {f'region_{key}': dict(panel_id=best['panel_id'], point=best[key]) if best else row['before']
                   for key in ('center', 'peak')}
        fresh.save(path, dict(candidates=candidates, winners=winners))
        print(eid, mid, winners, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--with-reviews', action='store_true')
    args = parser.parse_args()
    run(args.protocol, args.out, with_reviews=args.with_reviews)
