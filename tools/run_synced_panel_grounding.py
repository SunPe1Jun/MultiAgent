"""Replay dense video selection and per-mention grounding with frame-synchronized evidence."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image

from MultiAgent.camera_geometry import project_world
from MultiAgent.telemetry import load_telemetry
from tools import iterate_original2d_visual as study

SIZE = 448


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

DENSE = study.ROOT / '.local-sync/dense_video56_all32_20261118'
DEFAULT = study.ROOT / '.local-sync/synced_panel_grounding_20261118'
SYSTEM = 'Select or localize the specified referents using the supplied observations. Return JSON only.'
COLUMNS = 'Panel ID, video time (seconds)'
SENSOR_COLUMNS = ', camera world XYZ, camera quaternion XYZW, vertical FOV (degrees), gaze UV, right index-finger ray hit UV'
COORDS = ('UV are normalized on the full frame, origin top left, x right and y down. '
          'Gaze and the right index-finger ray are observations and may fall on other objects. '
          'A missing in-frame observation is null.')


def cue(builder, raw, tracked, camera):
    if not tracked:
        return dict(status='untracked', uv=None)
    xyz = builder.point3(raw)
    if xyz is None or not all(math.isfinite(x) for x in xyz) or not builder.is_nonzero_point(xyz):
        return dict(status='missing_hit', uv=None)
    hit = project_world(xyz, camera, SIZE, SIZE)
    return dict(status=hit['status'], xyz=xyz, uv=hit['normalized_uv_unclipped'] if hit['in_frustum'] else None)


def prepare(out):
    from tools.probe_dense_video_panels import LANGUAGE, PRIOR
    prior = {e['id']: e for e in load(PRIOR)['events']}
    language = {e['id']: e for e in load(LANGUAGE)['events']}
    builder = study.load_module('synced_panel_builder', study.TRI / 'exam2/build_2d_eval_manifest.py')
    events = []
    for e in load(DENSE / 'panels.json'):
        src = prior[e['id']]
        clock = src['clock_status']
        if clock['candidate_clock_status'] != 'VALIDATED_CANDIDATE':
            continue
        directory = study.ROOT / '.local-sync/referent_rgb_expansion32_20261109/pose_alignment' / src['event']
        timeline = study.read_csv(directory / 'video_frame_pose_timeline.csv')
        samples = builder.collect_timed_samples(load_telemetry(Path(src['telemetry_path'])))
        panels = []
        skipped = Counter()
        for p in e['panels']:
            idx, t = p['source_frame_index'], p['video_time']
            row = timeline[idx]
            assert int(row['source_frame_index']) == idx and abs(float(row['container_pts_seconds']) - t) < 1e-6
            if not e['trim_window'][0] <= t <= e['trim_window'][1]:
                skipped['outside_trim'] += 1
                continue
            if row['diagnostic_pose_status'] != 'POSE_AVAILABLE':
                skipped['pose_unavailable'] += 1
                continue
            assert row['clock_status'] == 'VALIDATED_CANDIDATE'
            q = t - clock['candidate_offset_seconds']
            left, right = json.loads(row['diagnostic_pose_source_times'])
            assert left - 1e-6 <= q <= right + 1e-6 and right - left <= .250001
            pose = dict(position_world=json.loads(row['diagnostic_position_world']),
                        rotation_xyzw=json.loads(row['diagnostic_rotation_xyzw']),
                        fov_vertical_degrees=float(row['diagnostic_fov_vertical_degrees']))
            st, sample = builder.nearest_sample(samples, q)
            assert abs(st - q) <= .125001
            eye, hand = sample.get('eyeGaze') or {}, sample.get('handData') or {}
            panels.append(dict(panel_id=p['panel_id'], source_frame_index=idx, video_time=t,
                               frame_path=p['path'], rgb_sha256=study.sha_file(Path(p['path'])), telemetry_time=q,
                               sensor_time=st, pose_source_times=[left, right], camera=pose,
                               gaze=cue(builder, eye.get('gazePoint'), eye.get('isEyeOpen') is True, pose),
                               hand=cue(builder, hand.get('rightIndexFingerRayHitPoint'),
                                        hand.get('isRightHandTracked') is True, pose)))
        mentions = [{k: m[k] for k in ('mention_id', 'text', 'span', 'role', 'kind', 'object_type', 'coreference_id')}
                    for m in language[e['id']]['mentions']]
        events.append(dict(id=e['id'], scene=e['scene'], row_index=e['row_index'], event_id=e['event_id'],
                           instruction=e['instruction'], mentions=mentions, panels=panels, skipped=skipped,
                           offset=clock['candidate_offset_seconds']))
    study.save_json(out / 'observations.json', events)
    return events


def observation(p, sensors):
    row = [p['panel_id'], round(p['video_time'], 4)]
    if sensors:
        c = p['camera']
        for values in (c['position_world'], c['rotation_xyzw']):
            row.append([round(v, 4) for v in values])
        row.append(round(c['fov_vertical_degrees'], 3))
        for field in ('gaze', 'hand'):
            uv = p[field]['uv']
            row.append([round(v, 4) for v in uv] if uv is not None else None)
    return json.dumps(row, separators=(',', ':'))


def decode(raw):
    stripped = re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$', '', raw.strip())
    try:
        return json.loads(stripped)
    except ValueError:
        return None


def point_response(raw, mention):
    obj = decode(raw)
    null_output = raw.strip() == 'null' or re.fullmatch(r'```(?:json)?\s*null\s*```', raw.strip())
    if isinstance(obj, dict) and len(obj) == 1:
        key, value = next(iter(obj.items()))
        if key in (mention['mention_id'], mention['coreference_id'], mention['text']):
            obj, null_output = value, value is None
    if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
        obj = obj[0]
    if isinstance(obj, list) and len(obj) == 2:
        obj = dict(zip(('x_norm', 'y_norm'), obj))
    if isinstance(obj, dict) and all(k in obj for k in ('x_norm', 'y_norm')):
        x, y = obj['x_norm'], obj['y_norm']
        if all(type(v) in (int, float) and 0 <= v <= 1 for v in (x, y)):
            return 'point', x, y
        null_output = x is None and y is None
    return ('abstained_point' if null_output else 'invalid_point'), None, None


def generation_limits(model,max_new_tokens):
    if max_new_tokens is not None:
        return {'max_new_tokens':max_new_tokens}
    if model.generation_config.eos_token_id is None:
        raise ValueError('Model EOS token is required for generation without a per-response token limit')
    # Use the model's context capacity in place of the generic 20-token default.
    return {'max_new_tokens':None,'max_length':model.config.get_text_config().max_position_embeddings}


def response(runner, qwen, out, panels, prompt, movie, max_new_tokens=None, *, stop_at_eos=False,
             stopping_criteria=None):
    request = [SYSTEM, prompt, movie, [p['rgb_sha256'] for p in panels]]
    if stop_at_eos:
        request.append('model_eos')
    elif max_new_tokens is not None:
        request.append(max_new_tokens)
    key = hashlib.sha256(json.dumps(request).encode()).hexdigest()
    path = out / 'calls' / (key + '.json')
    if path.exists():
        return load(path)['raw'], key
    if runner is None:
        raise FileNotFoundError(f'Missing cached model response {path}')
    images = []
    for p in panels:
        with Image.open(p['frame_path']) as im:
            assert im.size == (SIZE, SIZE)
            images.append(im.convert('RGB'))
    if movie:
        try:
            from tools.probe_dense_video_panels import video_inputs
        except ModuleNotFoundError as exc:
            if exc.name != 'tools.probe_dense_video_panels':
                raise
            batch = frame_first_video(runner, qwen, images, panels, prompt)
        else:
            batch = video_inputs(runner, None, qwen, images, panels, prompt, system_prompt=SYSTEM)
    else:
        messages = qwen.build_messages(SYSTEM, prompt, 'image')
        chat = runner.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = runner.processor(text=[chat], images=images, return_tensors='pt')
        assert batch['image_grid_thw'].tolist() == [[1, SIZE // 16, SIZE // 16]]
    for im in images:
        im.close()
    batch = qwen.move_batch_to_device(batch, runner.device)
    token_limit = None if stop_at_eos else (max_new_tokens if max_new_tokens is not None else (196 if movie else 80))
    options = generation_limits(runner.model,token_limit)
    if stopping_criteria is not None:
        options['stopping_criteria'] = stopping_criteria
    with runner.runtime.torch.inference_mode():
        generated = runner.model.generate(**batch, do_sample=False, use_cache=True, **options)
    raw = qwen.decode_response(runner.processor, qwen.trim_generated_ids(batch, generated)).strip()
    grid = batch['video_grid_thw' if movie else 'image_grid_thw'].tolist()
    study.save_json(path, dict(system=SYSTEM, prompt=prompt, raw=raw, vision_grid=grid, panel_ids=[p['panel_id'] for p in panels],
                               image_sha256=[p['rgb_sha256'] for p in panels],
                               input_tokens=int(batch['input_ids'].shape[-1]),
                               max_new_tokens=token_limit))
    return raw, key


def frame_first_video(runner, qwen, images, panels, prompt):
    """Encode all supplied 448px frames and bind video tokens to their source PTS."""
    from transformers.video_utils import VideoMetadata

    ticks = [round(1_000_000 * p['video_time']) for p in panels]
    if any(a >= b for a, b in zip(ticks, ticks[1:])):
        raise ValueError('Video panels must be in chronological order')
    metadata = VideoMetadata(total_num_frames=ticks[-1] + 1, fps=1_000_000.,
                             frames_indices=ticks, width=SIZE, height=SIZE)
    chat = runner.processor.apply_chat_template(qwen.build_messages(SYSTEM, prompt, 'video'),
                                                tokenize=False, add_generation_prompt=True)
    batch = runner.processor(text=[chat], videos=[images], return_tensors='pt',
                             videos_kwargs={'video_metadata': [metadata], 'do_sample_frames': False,
                                            'do_resize': False})
    if batch['video_grid_thw'].tolist() != [[(len(images) + 1) // 2, SIZE // 16, SIZE // 16]]:
        raise ValueError('Processor changed the supplied video frame count or resolution')
    return batch


def infer_event(runner, qwen, out, e, sensors):
    panels = e['panels']
    candidates = {p['panel_id']: p for p in panels}
    fields = COLUMNS + (SENSOR_COLUMNS if sensors else '')
    context = COORDS if sensors else 'Only RGB observations are supplied.'
    hints = json.dumps(e['mentions'])
    prompt = (f"Instruction: {e['instruction']}\nLanguage mentions: {hints}\n"
              "Choose the best panel for grounding each individual mention in context. Use visibility and "
              "evidence relevant to the mention. Several mentions can choose the same panel. "
              "Return a JSON object mapping each mention_id to its panel ID, or null if no suitable frame. "
              f"The ordered full-frame video corresponds to these rows. {context}\n{fields}\n"
              + '\n'.join(observation(p, sensors) for p in panels))
    raw, key = response(runner, qwen, out, panels, prompt, True)
    selections = decode(raw)
    refs = []
    for m in e['mentions']:
        mid = m['mention_id']
        pid = selections.get(mid) if isinstance(selections, dict) else None
        r = dict(mention_id=mid, mention=m['text'], panel_id=None, x_norm=None, y_norm=None)
        if isinstance(pid, str) and pid in candidates:
            p = candidates[pid]
            r['panel_id'] = pid
            prompt = (f"Instruction: {e['instruction']}\nTarget mention: {json.dumps(m)}\n"
                      "Localize only this occurrence in this full RGB image. Use the described visible instance, "
                      "part or region and its spatial relationships. Return one JSON object with x_norm and "
                      "y_norm, normalized on the full RGB frame, x right and y down. Return null for both "
                      f"coordinates if the target cannot be reliably located. {context}\n{fields}\n"
                      + observation(p, sensors))
            raw_point, r['localization_call'] = response(runner, qwen, out, [p], prompt, False)
            r['status'], r['x_norm'], r['y_norm'] = point_response(raw_point, m)
        else:
            r['status'] = ('abstained_frame' if isinstance(selections, dict) and mid in selections and pid is None
                           else 'invalid_frame')
        refs.append(r)
    return dict(selection_call=key, referents=refs)


def run(out, conditions, cached_only=False):
    events = load(out / 'observations.json') if cached_only else prepare(out)
    runner = qwen = None
    if not cached_only:
        qwen = study.visual().load_qwen_module(study.TRI)
        runner = qwen.LocalQwen3VLRunner(str(study.MODEL), 'bfloat16', False, 196, True, 'image', 1, None, None, 'debug')
        runner.load()
        from MultiAgent.qwen_video_compat import ensure_timestamp_video_rope
        ensure_timestamp_video_rope(runner.model)
    for condition in conditions:
        rows = []
        for e in events:
            result = infer_event(runner, qwen, out, e, condition == 'multimodal')
            study.save_json(out / condition / (e['id'] + '.json'), result)
            rows.append(dict(scene=e['scene'], row_index=e['row_index'], event_id=e['event_id'],
                             instruction=e['instruction'], parsed_json=json.dumps({'referents': result['referents']})))
            print(condition, e['id'], len(e['panels']), [r['panel_id'] for r in result['referents']], flush=True)
        pred = out / condition / 'predictions.csv'
        study.write_csv(pred, rows, study.CSV_COLUMNS)
        subprocess.run([sys.executable, study.TRI / 'exam2/evaluate_2d_point_grounding.py',
                        '--manifest', DENSE / 'evaluation/common_projected_manifest.csv', '--pred_csv', pred,
                        '--coordinate_mode', 'panel', '--output_dir', out / condition / 'evaluation'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--conditions', nargs='+', choices=('multimodal', 'rgb'), default=['multimodal', 'rgb'])
    parser.add_argument('--cached-only', action='store_true', help='Re-decode and score saved raw calls on CPU')
    args = parser.parse_args()
    run(args.out.resolve(), args.conditions, args.cached_only)
