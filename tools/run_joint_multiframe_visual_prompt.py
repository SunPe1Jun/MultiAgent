"""Compare two ways of presenting sensor cues for joint 56-frame referring."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw

from tools import run_frame_first_joint_multiframe as joint
from tools.run_joint_video_gaze_overlay import LEGEND, OUT as CUE_ROOT, draw_hit
from tools.run_speech_panel_retry import mention_context
from tools.run_synced_panel_grounding import response

ROOT = joint.PREVIOUS_SAMPLE.parent / 'joint56_temporal_cues_20261125'
SPLITS = {'development': slice(0, 4), 'fresh': slice(4, 6)}
CONDITIONS = ('original', 'overlay_visual_v2', 'overlay_visual_v3')
ARCHIVES = {'original': joint.PREVIOUS_SAMPLE}


def cohort():
    by_scene = defaultdict(list)
    for event in joint.read(joint.SOURCE / 'protocol.json')['events']:
        by_scene[event['scene_key']].append(event)
    splits = {name: [] for name in SPLITS}
    for scene in sorted(by_scene):
        events = sorted(by_scene[scene], key=lambda e: hashlib.sha256(
            f"{joint.SAMPLE_SEED}:{e['id']}".encode()).digest())
        for name, positions in SPLITS.items():
            splits[name].extend(events[positions])
    original_ids = [s['id'] for s in joint.read(joint.PREVIOUS_SAMPLE / 'protocol.json')['events']]
    assert original_ids == [s['id'] for s in splits['development']]
    return splits


def table_prompt(event, panels, mentions, template):
    target_event = dict(event, mentions=mentions)
    occurrences = [dict(mention_id=m['mention_id'], occurrence=m['text'],
                        context=mention_context(target_event, m)) for m in mentions]
    return '\n'.join([f"Instruction: {event['instruction']}",
                      'Target occurrences: ' + json.dumps(occurrences, ensure_ascii=False),
                      *template[2:5], *[table_observation(p) for p in panels], template[-1]])


def table_observation(panel):
    camera = panel['camera']
    row = [panel['panel_id'], round(panel['video_time'], 4),
           [round(v, 4) for v in camera['position_world']],
           [round(v, 4) for v in camera['rotation_xyzw']],
           round(camera['fov_vertical_degrees'], 3),
           panel['gaze']['uv'], panel['hand']['uv']]
    return json.dumps(row, separators=(',', ':'))


def visual_prompt(event, mentions):
    targets = [{'mention_id': m['mention_id'], 'text': m['text'], 'kind': m['kind'],
                'role': m['role'], 'coreference_id': m.get('coreference_id')} for m in mentions]
    ids = ', '.join(f'P{i:02}' for i in range(1, 57))
    return (LEGEND + f"Instruction: {event['instruction']}\nTarget occurrences in speech order: "
            f"{json.dumps(targets, ensure_ascii=False)}\n"
            "Use the labeled 56-frame video to ground every occurrence. Compare the views and use the view "
            "that makes the named instance or part easiest to identify. The cyan ring shows gaze and the "
            "orange ring shows the right index-finger ray hit. Treat both as visual clues to the intended "
            "referent, then verify the object against the instruction. Return one point on the referent, "
            "not on a cue ring when that ring falls on another object.\n"
            f"For each record, mention_id must exactly match one of these IDs: "
            f"{', '.join(m['mention_id'] for m in mentions)}. panel_id must exactly copy one visible panel "
            f"label from this list: {ids}. Do not use a coreference ID, frame index, or timestamp as panel_id. "
            "Return exactly this JSON shape with one record per occurrence: "
            '{"referents":[{"mention_id":"m0","panel_id":"P01","x_norm":0.5,"y_norm":0.5}]}. '
            "Coordinates are normalized 0 to 1 on the selected full frame, origin at top left. If unlocatable, "
            "use null for panel_id, x_norm and y_norm.")


def visual_prompt_v3(event, mentions):
    occurrences = [{'mention_id': m['mention_id'], 'occurrence': m['text'],
                    'context': mention_context(dict(event, mentions=mentions), m)} for m in mentions]
    ids = ', '.join(f'P{i:02}' for i in range(1, 57))
    return (LEGEND + f"Instruction: {event['instruction']}\nTarget occurrences: "
            f"{json.dumps(occurrences, ensure_ascii=False)}\n"
            "The supplied input is one ordered video containing 56 labeled full-frame views. For each target "
            "occurrence, inspect all views and use the cyan gaze ring and orange right index-finger-ray ring "
            "as direct visual clues about the intended location. The ring can be slightly offset, so point at "
            "the object or part it indicates. Select the view where the indicated referent is clearest.\n"
            f"Return exactly one JSON object with key referents. It must contain {len(mentions)} records, in the "
            "same order as the target occurrences. Each record has exactly these keys: mention_id, panel_id, "
            "x_norm, y_norm. Copy the mention_id exactly from its target record. Copy panel_id exactly from "
            f"the visible label. Valid panel IDs are {ids}. x_norm and y_norm are numbers from 0 to 1, "
            "measured on the selected full frame from the top left. If the target cannot be located, set "
            'panel_id, x_norm and y_norm to null. Example format only: '
            '{"referents":[{"mention_id":"m0","panel_id":"P01","x_norm":0.51,"y_norm":0.42}]}')


def marked_frames(seed, event, split):
    if split == 'development':
        folder = CUE_ROOT / 'inputs' / seed['id']
        frozen = joint.read(CUE_ROOT / 'protocol.json')['labeled_panel_sha256'][seed['id']]
        frames = []
        for panel, digest in zip(event['panels'], frozen, strict=True):
            path = folder / (panel['panel_id'] + '.png')
            assert joint.ff.study.sha_file(path) == digest
            frames.append(dict(panel, frame_path=str(path), rgb_sha256=digest))
        return frames
    frames = []
    for labeled in joint.labeled_panels(seed, event):
        path = ROOT / 'overlay_inputs' / seed['id'] / (labeled['panel_id'] + '.png')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(labeled['frame_path']) as pic:
                draw = ImageDraw.Draw(pic)
                draw_hit(draw, pic.size, labeled['gaze']['uv'], 'cyan')
                draw_hit(draw, pic.size, labeled['hand']['uv'], 'orange')
                pic.save(path)
        frames.append(dict(labeled, frame_path=str(path), rgb_sha256=joint.ff.study.sha_file(path)))
    return frames


def run():
    splits = cohort()
    joint.ROOT = ROOT / 'frame_labels'
    joint.save(ROOT / 'protocol.json', dict(events=splits, seed=joint.SAMPLE_SEED, sample_slice_per_partition={
        'development': [0, 4], 'fresh': [4, 6]}, frames=56, conditions=CONDITIONS,
        model=str(joint.ff.study.MODEL), max_new_tokens=512, code_sha256=joint.ff.study.sha_file(Path(__file__))))
    example = joint.read(joint.PREVIOUS_SAMPLE / 'events' / (splits['development'][0]['id'] + '.json'))
    template = joint.read(joint.PREVIOUS_SAMPLE / 'calls' / (example['joint_call'] + '.json'))['prompt'].splitlines()
    runner, qwen = joint.model()
    for split, seeds in splits.items():
        for number, seed in enumerate(seeds, 1):
            name = seed['id'] + '.json'
            event = joint.read(joint.SOURCE / 'prepared' / name)
            panels = event['panels']
            ids = [p['panel_id'] for p in panels]
            assert ids == [f'P{i:02}' for i in range(1, 57)]
            mentions = joint.read(joint.SOURCE / 'events' / name)['mentions']
            table = table_prompt(event, panels, mentions, template)
            if split == 'development':
                before = joint.read(joint.PREVIOUS_SAMPLE / 'events' / name)
                assert table == joint.read(joint.PREVIOUS_SAMPLE / 'calls' / (before['joint_call'] + '.json'))['prompt']
            marked = marked_frames(seed, event, split)
            for mode in CONDITIONS:
                folder = ROOT / split / mode
                target = folder / 'events' / name
                if split == 'development' and mode in ARCHIVES:
                    data = joint.read(ARCHIVES[mode] / 'events' / name)
                    joint.save(target, dict(data, call_dir=str(ARCHIVES[mode] / 'calls')))
                    continue
                if target.is_file():
                    continue
                prompt = {'original': table,
                          'overlay_visual_v2': visual_prompt(event, mentions),
                          'overlay_visual_v3': visual_prompt_v3(event, mentions)}[mode]
                inputs = panels if mode == 'original' else marked
                raw, key = response(runner, qwen, folder, inputs, prompt, True, 512)
                receipt = joint.read(folder / 'calls' / (key + '.json'))
                assert receipt['vision_grid'] == [[28, 28, 28]] and receipt['panel_ids'] == ids
                try:
                    refs = joint.parse_referents(raw, mentions, ids)
                except ValueError as exc:
                    refs = [dict(mention_id=m['mention_id'], mention=m['text'], panel_id=None,
                                 x_norm=None, y_norm=None, status='invalid_output') for m in mentions]
                    error = str(exc)
                else:
                    error = None
                joint.save(target, dict(event=seed['id'], mentions=mentions, referents=refs, joint_call=key,
                                        call_dir=str(folder / 'calls'), parse_error=error, input_frame_count=len(ids)))
            print(split, number, '/', len(seeds), seed['id'], flush=True)
        score(split, seeds)


def score(split, seeds):
    ff = joint.ff
    events = [joint.read(joint.SOURCE / 'prepared' / (seed['id'] + '.json')) for seed in seeds]
    gt = {f"{r['scene']}_{int(r['row_index'])}": json.loads(r['gt_points_json'])
          for r in ff.study.read_csv(ff.GT_SOURCE) if r['gt_mapping_status'] == 'valid'}
    manifest_rows = ff.build_projected_manifest(events, gt)
    manifest = ROOT / split / 'projected_gt_manifest.csv'
    ff.study.write_csv(manifest, manifest_rows, list(manifest_rows[0]))
    for mode in CONDITIONS:
        folder = ROOT / split / mode
        rows = []
        for e in events:
            data = joint.read(folder / 'events' / (e['id'] + '.json'))
            refs = data['referents']
            rows.append(dict(scene=e['scene'], row_index=e['row_index'], event_id=e['event_id'],
                             instruction=e['instruction'], parse_ok=str(not data['parse_error']).lower(),
                             error_message=data['parse_error'] or '', prediction_count=len(refs),
                             parsed_json=json.dumps(dict(referents=refs))))
        predictions = folder / 'evaluation/predictions.csv'
        ff.study.write_csv(predictions, rows, ff.study.CSV_COLUMNS)
        subprocess.run([sys.executable, str(ff.EVALUATOR), '--manifest', str(manifest), '--pred_csv',
                        str(predictions), '--coordinate_mode', 'panel', '--output_dir', str(predictions.parent)],
                       check=True)


if __name__ == '__main__':
    run()
