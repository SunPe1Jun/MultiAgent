"""Compare crop and SAM proposals with matched view selection and refinement."""
import argparse
from collections import Counter
import hashlib
import json
import math
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.special import ndtr
from scipy.ndimage import binary_erosion

from tools import run_speech_panel_retry as retry
from tools.frame_first_temporal_evidence import ROOT, READ, SIZE, event_data, event_ids, save
from tools.run_frame_first_fixed_points import model
from tools.run_speech_panel_retry import mention_context
from tools.run_synced_panel_grounding import SYSTEM, decode, response


VIEWS = 8
EPS = .001
LAMBDA_ASR = .18
LAMBDA_GAZE = .20
NEUTRAL_GAZE = .12
CONDITIONS = ('crop_visual', 'crop_weighted', 'sam_visual', 'sam_weighted')
ABLATIONS = ('crop_speech', 'crop_gaze', 'sam_speech', 'sam_gaze')
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 16)
BATCH_SIZE = 24


def evidence_for(event_id):
    return READ(ROOT / 'inputs' / event_id / 'evidence.json')


def speech_mass(frames, evidence):
    """Integrate the soft mention window over all 56 frame time cells."""
    times = np.array([row['video_time'] for row in frames])
    bounds = np.r_[times[0], (times[:-1] + times[1:]) / 2, times[-1]]
    uniform = np.diff(bounds) / (bounds[-1] - bounds[0])
    span = evidence.get('video_range')
    if not span or span[1] < times[0] - 1.5 or span[0] > times[-1] + 1.5:
        return uniform, uniform
    centers = np.linspace(span[0] - .35, span[1], num=9)
    spread = .75 if evidence['source'] == 'anchored_words' else 1.1
    if evidence.get('deictic') and evidence['source'] == 'anchored_words':
        spread = max(span[1] - span[0], float(np.median(np.diff(times))))
    cdf = ndtr((bounds[:, None] - centers) / spread).mean(axis=1)
    mass = np.diff(cdf)
    strength = {'anchored_words': .65, 'neighbor_anchors': .45, 'utterance': .25}.get(evidence['source'], 0)
    if mass.sum() <= 1e-9:
        return uniform, uniform
    return (1 - strength) * uniform + strength * mass / mass.sum(), uniform


def shortlist(selected, frame_ids, relative_speech):
    # The proposal budget is shared by both routes and both scoring conditions.
    chosen = [frame_ids[i] for i in (9, 27, 46)]
    speech_frames = []
    for index in np.argsort(-relative_speech, kind='stable'):
        if relative_speech[index] <= 1.05:
            break
        if frame_ids[index] not in chosen and all(abs(index - i) >= 3 for i in speech_frames):
            speech_frames.append(int(index))
        if len(speech_frames) == 2:
            break
    for panel_id in [*(frame_ids[i] for i in speech_frames), *selected,
                     *(frame_ids[i] for i in (0, 55, 18, 37, 5, 50, 32, 14))]:
        if panel_id in frame_ids and panel_id not in chosen:
            chosen.append(panel_id)
        if len(chosen) == VIEWS:
            break
    return sorted(chosen)


def global_pass(runner, qwen, event):
    event_id = event['id']
    path = ROOT / 'global_v2' / f'{event_id}.json'
    if path.exists():
        return READ(path)
    evidence = evidence_for(event_id)
    frames = evidence['frames']
    ids = [row['panel_id'] for row in frames]
    targets = {m['mention_id']: m['text'] for m in event['mentions']}
    prompt = (f"Instruction: {event['instruction']}\nTarget occurrences in order: {json.dumps(targets)}\n"
              'Review the 56 labeled views as one video. For each target occurrence, list up to five visible '
              'frame IDs ranked by how clearly that occurrence can be grounded in the scene. Consider viewpoint, '
              'hand gestures, and the relationships specified in the instruction. Return a JSON object mapping '
              'each occurrence ID to an array of quoted P-prefixed frame labels, best first. '
              'Example output format: {"m9":["P27","P38"]}. '
              f'The valid labels, in video order, are {" ".join(ids)}.')
    raw, call = response(runner, qwen, ROOT, frames, prompt, True, 384)
    parsed = decode(raw)
    views, suggestions = {}, {}
    for mention_id in targets:
        suggestions[mention_id] = []
        proposed = parsed.get(mention_id) if isinstance(parsed, dict) else None
        if isinstance(proposed, list):
            suggestions[mention_id] = [p for p in proposed if isinstance(p, str) and p in ids][:5]
        mass, uniform = speech_mass(frames, evidence['speech']['mentions'].get(mention_id, {}))
        views[mention_id] = shortlist(suggestions[mention_id], ids, mass / uniform)
    result = {'event': event_id, 'call': call, 'input_frames': ids, 'suggestions': suggestions, 'views': views}
    save(path, result)
    return result


def labelled(image, text, corner=(4, 4)):
    draw = ImageDraw.Draw(image)
    x, y = corner
    draw.rectangle((x, y, x + 7 + draw.textlength(text, font=FONT), y + 23), fill='black')
    draw.text((x + 3, y + 1), text, font=FONT, fill='white')


def crop_card(image, frame):
    card = Image.new('RGB', (2 * SIZE, SIZE))
    card.paste(image, (0, 0))
    zoom = image.crop(frame['crop_box']).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    card.paste(zoom, (SIZE, 0))
    labelled(card, f"{frame['panel_id']} F")
    labelled(card, 'Z', (SIZE + 4, 4))
    return card


def sam_card(image, frame, records, masks):
    card = Image.new('RGB', (2 * SIZE, SIZE), (26, 26, 26))
    card.paste(image, (0, 0))
    labelled(card, f"{frame['panel_id']} RGB")
    for index, (record, mask) in enumerate(zip(records, masks)):
        width, height = SIZE // 3, SIZE // 2
        x, y = SIZE + (index % 3) * width, (index // 3) * height
        box = [round(t * SIZE) for t in record['box']]
        roi = (max(0, box[0] - 20), max(0, box[1] - 20), min(SIZE, box[2] + 20), min(SIZE, box[3] + 20))
        mask_image = Image.fromarray((mask * 255).astype(np.uint8)).resize((SIZE, SIZE), Image.Resampling.NEAREST)
        local_mask = np.asarray(mask_image.crop(roi)) > 0
        patch = np.array(image.crop(roi), dtype=np.float32)
        patch[~local_mask] *= .52
        patch[local_mask & ~binary_erosion(local_mask, iterations=2)] = [40, 235, 180]
        view = Image.fromarray(patch.astype(np.uint8))
        view.thumbnail((width - 3, height - 25), Image.Resampling.LANCZOS)
        card.paste(view, (x + (width - view.width) // 2, y + 24 + (height - 25 - view.height) // 2))
        labelled(card, record['id'], (x + 2, y + 1))
    return card


def image_batch(runner, qwen, images, prompts, width, max_new_tokens):
    chats = [runner.processor.apply_chat_template(qwen.build_messages(SYSTEM, prompt, 'image'),
                                                 tokenize=False, add_generation_prompt=True) for prompt in prompts]
    tokenizer = runner.processor.tokenizer
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = 'left'
    try:
        batch = runner.processor(text=chats, images=images, padding=True, return_tensors='pt',
                                 images_kwargs={'do_resize': False})
    finally:
        tokenizer.padding_side = padding_side
    grid = batch['image_grid_thw'].tolist()
    if grid != [[1, SIZE // 16, width // 16]] * len(images):
        raise ValueError(f'Unexpected image budget: {grid}')
    batch = qwen.move_batch_to_device(batch, runner.device)
    with runner.runtime.torch.inference_mode():
        generated = runner.model.generate(**batch, do_sample=False, use_cache=True, max_new_tokens=max_new_tokens)
    raw = runner.processor.batch_decode(qwen.trim_generated_ids(batch, generated), skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)
    return raw, grid, batch['attention_mask'].sum(dim=1).tolist()


class PendingImageCall(Exception):
    def __init__(self, path, info, images, prompts):
        super().__init__(path.name)
        self.path = path
        self.info = info
        self.images = images
        self.prompts = prompts


def paired_response(images, event_id, view_ids, route, context, task, out=ROOT):
    hashes = [hashlib.sha256(image.tobytes()).hexdigest() for image in images]
    key = hashlib.sha256(json.dumps([SYSTEM, context, task, hashes, 'independent_pairs_v2']).encode()).hexdigest()
    path = out / 'paired_calls_v2' / f'{key}.json'
    if path.exists():
        return READ(path)['parsed'], key
    prompts = [context + f'Examine the two views of frame {p} for this occurrence. '
               'Rate the best visible proposal from 1 (weak fit) to 4 (clear intended referent), '
               'using 0 if none. ' + task for p in view_ids]
    raise PendingImageCall(path, dict(event=event_id, route=route, view_ids=view_ids, image_sha256=hashes),
                           images, prompts)


def resolve_batch(runner, qwen, pending, paired):
    count_per_call = VIEWS if paired else 1
    step = BATCH_SIZE // count_per_call
    calls = list(pending.values())
    for start in range(0, len(calls), step):
        group = calls[start:start + step]
        images = [image for call in group for image in call.images]
        prompts = [prompt for call in group for prompt in call.prompts]
        raw, grids, tokens = image_batch(runner, qwen, images, prompts,
                                         2 * SIZE if paired else SIZE, 48 if paired else 80)
        for index, call in enumerate(group):
            left, right = index * count_per_call, (index + 1) * count_per_call
            fields = dict(call.info, vision_grid=grids[left:right])
            if paired:
                answers = raw[left:right]
                fields.update(prompts=call.prompts, raw=answers, input_tokens=tokens[left:right],
                              parsed=dict(zip(fields['view_ids'], map(decode, answers))))
            else:
                fields.update(prompt=call.prompts[0], raw=raw[left].strip(), input_tokens=tokens[left])
            save(call.path, fields)


def defer_inspection(runner, qwen, out, panels, prompt, movie, max_new_tokens=None):
    assert not movie and max_new_tokens is None and len(panels) == 1
    panel = panels[0]
    hashes = [panel['rgb_sha256']]
    key = hashlib.sha256(json.dumps([SYSTEM, prompt, False, hashes]).encode()).hexdigest()
    path = out / 'calls' / f'{key}.json'
    if path.exists():
        return READ(path)['raw'], key
    with Image.open(panel['frame_path']) as source:
        image = source.convert('RGB')
    raise PendingImageCall(path, dict(system=SYSTEM, panel_ids=[panel['panel_id']], image_sha256=hashes,
                                      max_new_tokens=80), [image], [prompt])


def refine(runner, qwen, event, panels, selections):
    pending_targets = dict(selections)
    resolved = {}
    original_response = retry.response
    retry.response = defer_inspection
    try:
        while pending_targets:
            pending = {}
            for (mid, panel_id), mention in list(pending_targets.items()):
                context = mention_context(event, mention)
                try:
                    resolved[mid, panel_id] = retry.inspect(None, qwen, event, mention, panels[panel_id], context, ROOT)
                except PendingImageCall as call:
                    pending[call.path] = call
                    continue
                del pending_targets[mid, panel_id]
            resolve_batch(runner, qwen, pending, paired=False)
    finally:
        retry.response = original_response
    return resolved


def rectangle(value, view, frame, heat):
    if (view not in ('F', 'Z') or len(value) != 4 or
            not all(type(n) in (int, float) and 0 <= n <= 1000 for n in value) or
            not (value[0] < value[2] and value[1] < value[3])):
        return None, None
    left, top, right, bottom = frame['crop_box'] if view == 'Z' else (0, 0, SIZE, SIZE)
    x0, y0, x1, y1 = ((left + value[0] * (right - left) / 1000) / SIZE,
                      (top + value[1] * (bottom - top) / 1000) / SIZE,
                      (left + value[2] * (right - left) / 1000) / SIZE,
                      (top + value[3] * (bottom - top) / 1000) / SIZE)
    h, w = heat.shape
    inside = heat[math.floor(y0 * h):math.ceil(y1 * h), math.floor(x0 * w):math.ceil(x1 * w)]
    total = float(heat.sum())
    return [x0, y0, x1, y1], float(inside.sum() / total) if total else None


def rank_rows(route, obj, view_ids, frames, heats, masks_by_frame, ranking, speech):
    mass, uniform = speech_mass(list(frames.values()), speech)
    frame_indices = {p: i for i, p in enumerate(frames)}
    rows = []
    for panel_id in view_ids:
        index = frame_indices[panel_id]
        frame, heat = frames[panel_id], heats[index]
        value = obj.get(panel_id) if isinstance(obj, dict) else None
        valid = isinstance(value, list) and len(value) >= 2 and type(value[0]) is int and 0 <= value[0] <= 4
        box, overlap, mask_id, native = None, None, None, None
        if valid and route == 'crop':
            box, overlap = rectangle(value[2:], value[1], frame, heat)
            native = value[1:]
        if valid and route == 'sam':
            match = next((r for r in masks_by_frame[panel_id] if value[1] == r['id']), None)
            if match:
                box, overlap, mask_id = match['box'], match['g_raw'], match['id']
        rgb_prior = 1 - ranking.index(panel_id) / 5 if panel_id in ranking else 0.
        visual = .85 * value[0] / 4 + .15 * rgb_prior if valid and box else .15 * rgb_prior
        support = min(1., frame['supported_duration'] / .20) if overlap is not None else 0.
        adjusted = (1 - support) * NEUTRAL_GAZE + support * (overlap or 0.)
        weighted = (visual + LAMBDA_ASR * math.log((mass[index] + EPS) / (uniform[index] + EPS))
                    + LAMBDA_GAZE * math.log((adjusted + EPS) / (NEUTRAL_GAZE + EPS)))
        rows.append({'panel_id': panel_id, 'visual_raw': value[0] if valid else None, 'box': box, 'mask_id': mask_id,
                     'box_native': native, 'a': float(mass[index]), 'a_uniform': float(uniform[index]),
                     'g': overlap, 'g_adjusted': adjusted, 'g_support': support, 'visual': visual, 'weighted': weighted})
    return rows


def route_pass(event, mention, route, global_result, evidence, heats, out=ROOT):
    event_id, mention_id = event['id'], mention['mention_id']
    path = out / 'rankings_v2' / route / event_id / f'{mention_id}.json'
    if path.exists():
        return READ(path)
    view_ids = global_result['views'][mention_id]
    frames = {frame['panel_id']: frame for frame in evidence['frames']}
    panels = {p['panel_id']: p for p in event['panels']}
    images, candidates = [], {}
    for panel_id in view_ids:
        with Image.open(panels[panel_id]['frame_path']) as source:
            original = source.convert('RGB')
        if route == 'crop':
            images.append(crop_card(original, frames[panel_id]))
        else:
            path_sam = out / 'sam' / event_id / f'{panel_id}.json'
            candidates[panel_id] = READ(path_sam)['candidates']
            with np.load(path_sam.with_suffix('.npz')) as archive:
                images.append(sam_card(original, frames[panel_id], candidates[panel_id], archive['masks']))
    context = mention_context(event, mention)
    if route == 'crop':
        task = ('Left F is the entire frame with spatial context. Right Z zooms in near the recorded gaze. '
                'Use either half to outline the intended entity or region with a tight rectangle. '
                'Return a JSON array [score, "F" or "Z", left, top, right, bottom] using integer '
                'coordinates 0 to 1000 relative to the chosen half, or [0, null].')
    else:
        task = ('Left is the entire frame. Right shows labeled mask proposals from that frame with the '
                'segmented region highlighted. Pick the mask for the intended entity using the complete view '
                'and the instruction. Return a JSON array [score, "M1"] with the chosen mask ID, or [0, null].')
    parsed, call = paired_response(images, event_id, view_ids, route, context, task, out)
    rows = rank_rows(route, parsed, view_ids, frames, heats, candidates, global_result['suggestions'][mention_id],
                     evidence['speech']['mentions'].get(mention_id, {}))
    result = {'route': route, 'call': call, 'parsed_views': sum(isinstance(p, list) for p in parsed.values()), 'views': rows}
    save(path, result)
    return result


def wait_for(path):
    deadline = time.monotonic() + 300
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f'Upstream stage stalled before {path}')
        time.sleep(2)


def ranking_score(row, metric):
    if metric == 'speech':
        return row['visual'] + LAMBDA_ASR * math.log((row['a'] + EPS) / (row['a_uniform'] + EPS))
    if metric == 'gaze':
        return row['visual'] + LAMBDA_GAZE * math.log((row['g_adjusted'] + EPS) / (NEUTRAL_GAZE + EPS))
    return row[metric]


def run_event(runner, qwen, event, phase):
    event_id = event['id']
    final_stage = phase in ('localize', 'ablate')
    conditions = ABLATIONS if phase == 'ablate' else CONDITIONS
    path = ROOT / ('ablation_events' if phase == 'ablate' else 'events_v2') / f'{event_id}.json'
    if final_stage and path.exists():
        return READ(path)
    global_path = ROOT / 'global_v2' / f'{event_id}.json'
    wait_for(global_path)
    global_result, evidence = READ(global_path), evidence_for(event_id)
    panels = {panel['panel_id']: panel for panel in event['panels']}
    with np.load(ROOT / 'inputs' / event_id / 'density.npz') as archive:
        heats = archive['heat']
    pending = {}
    work, ranked_routes = {}, {}
    for mention in event['mentions']:
        for route in ('crop', 'sam') if final_stage else (phase,):
            used = 'crop' if route == 'sam' and mention['kind'] != 'object' else route
            if used == 'sam':
                wait_for(ROOT / 'sam' / event_id / 'complete.json')
            work[mention['mention_id'], used] = mention
    for (mid, used), mention in work.items():
        try:
            ranked_routes[mid, used] = route_pass(event, mention, used, global_result, evidence, heats)
        except PendingImageCall as call:
            pending[call.path] = call
    resolve_batch(runner, qwen, pending, paired=True)
    for (mid, used), mention in work.items():
        if (mid, used) not in ranked_routes:
            ranked_routes[mid, used] = route_pass(event, mention, used, global_result, evidence, heats)
    outputs = {condition: [] for condition in conditions}
    if not final_stage:
        return {'predictions': outputs}
    selected_targets = {}
    for mention in event['mentions']:
        mid = mention['mention_id']
        for condition in conditions:
            route, metric = condition.split('_')
            used = 'crop' if route == 'sam' and mention['kind'] != 'object' else route
            result = ranked_routes[mid, used]
            ranked = result['views']
            # If no candidate parsed, the original RGB locator can still try the best-priority frame.
            valid = [row for row in ranked if row['box']]
            selected = max(valid or ranked, key=lambda row: (ranking_score(row, metric), row['visual']))
            panel_id = selected['panel_id']
            selected_targets[mid, panel_id] = mention
            outputs[condition].append(dict(panel_id=panel_id, mention_id=mid, mention=mention['text'],
                                           kind=mention['kind'], proposal_route=used, candidate=selected,
                                           candidates_present=len(valid), proposal_call=result['call']))
    resolved = refine(runner, qwen, event, panels, selected_targets)
    for rows in outputs.values():
        for row in rows:
            row.update(resolved[row['mention_id'], row['panel_id']])
    result = {'event': event_id, 'mentions': event['mentions'], 'predictions': outputs, 'gt_used_in_inference': False}
    save(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['global', 'crop', 'sam', 'localize', 'ablate'])
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    runner, qwen = model()
    for number, event_id in enumerate(event_ids()[:args.limit], 1):
        event = event_data(event_id)
        if args.phase == 'global':
            result = global_pass(runner, qwen, event)
            print('GLOBAL', number, event_id, result['suggestions'], flush=True)
            continue
        result = run_event(runner, qwen, event, args.phase)
        print(args.phase.upper(), number, event_id, {c: dict(Counter(r['status'] for r in rows))
              for c, rows in result['predictions'].items()} if args.phase in ('localize', 'ablate') else '', flush=True)


if __name__ == '__main__':
    main()
