"""Ground every mention with one joint multi-frame video input."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

from tools import run_200_frame_first_grounding as ff
from tools import run_frame_first_full_scenes as full_baseline
from tools.run_frame_first_fixed_points import model
from tools import run_synced_panel_grounding as synced
from tools.run_synced_panel_grounding import (
    decode,
    response,
)


SOURCE = ff.study.ROOT.parent / 'experiments/frame_first_full_scenes_20261124'
PREVIOUS_SAMPLE = ff.study.ROOT.parent / 'experiments/frame_first_joint_multiframe_sample_20261125'
ROOT = ff.study.ROOT.parent / 'experiments/frame_first_joint_multiframe_frame_labels_20261125'
EXPECTED_EVENTS = 2400
SAMPLES_PER_PARTITION = 4
SAMPLE_SEED = 'joint-multiframe-sample-20261125'
MAX_NEW_TOKENS = 512
LABEL_FONT = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf')


def read(path):
    return ff.read_json(path)


def save(path, value):
    ff.save_json(path, value)


def source_events():
    protocol = read(SOURCE / 'protocol.json')
    if protocol.get('event_count') != EXPECTED_EVENTS:
        raise ValueError('The source full-scene cohort is incomplete')
    events = []
    for seed in protocol['events']:
        prepared = read(SOURCE / 'prepared' / f"{seed['id']}.json")
        result_path = SOURCE / 'events' / f"{seed['id']}.json"
        result = read(result_path)
        if result.get('event') != seed['id'] or result.get('instruction') != seed['instruction']:
            raise ValueError(f"Source event identity mismatch for {seed['id']}")
        if not isinstance(result.get('mentions'), list):
            raise ValueError(f"Missing frozen mentions for {seed['id']}")
        events.append(dict(seed=seed, prepared=prepared, source_result=result,
                           source_event_sha256=ff.study.sha_file(result_path)))
    return events


def stratified_sample(events):
    partitions = {}
    for event in events:
        partitions.setdefault(event['seed']['scene_key'], []).append(event)
    selected = []
    for partition in sorted(partitions):
        ordered = sorted(partitions[partition], key=lambda item: hashlib.sha256(
            f'{SAMPLE_SEED}:{item["seed"]["id"]}'.encode()).digest())
        selected.extend(ordered[:SAMPLES_PER_PARTITION])
    if len(selected) != SAMPLES_PER_PARTITION * len(partitions):
        raise ValueError('Stratified joint sample is incomplete')
    return selected


def labeled_panels(seed, prepared, out=None):
    panels = sorted(prepared['panels'], key=lambda p: p['video_time'])
    result = []
    font = ImageFont.truetype(str(LABEL_FONT), 14) if LABEL_FONT.is_file() else ImageFont.load_default()
    for panel in panels:
        source_path = Path(panel['frame_path'])
        if ff.study.sha_file(source_path) != panel['rgb_sha256']:
            raise ValueError(f"Source RGB changed for {seed['id']} {panel['panel_id']}")
        target = (out if out is not None else ROOT) / 'inputs' / seed['id'] / f"{panel['panel_id']}.png"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source_path) as source:
                image = source.convert('RGB')
                draw = ImageDraw.Draw(image)
                label = f"{panel['panel_id']}  {panel['video_time']:.2f}s"
                bounds = draw.textbbox((0, 0), label, font=font)
                draw.rounded_rectangle((4, 4, bounds[2] + 14, bounds[3] + 12), radius=3,
                                       fill=(24, 24, 24))
                draw.text((9, 7), label, font=font, fill=(255, 255, 255))
                image.save(target, format='PNG')
                image.close()
        result.append({**panel, 'source_rgb_sha256': panel['rgb_sha256'],
                       'frame_path': str(target), 'rgb_sha256': ff.study.sha_file(target)})
    return result


def freeze():
    ROOT.mkdir(parents=True, exist_ok=True)
    source = source_events()
    sample = stratified_sample(source)
    source_files = [Path(__file__).resolve(), Path(synced.__file__).resolve(),
                   Path(full_baseline.__file__).resolve(), Path(ff.__file__).resolve(),
                   Path(ff.EVALUATOR).resolve(), Path(ff.study.MODEL) / 'config.json',
                   Path('/workspace/usr3/models/baseline_expansion_20261116/runtime_457/transformers/models/qwen3_vl/modeling_qwen3_vl.py')]
    source_files = {str(p): ff.study.sha_file(p) for p in source_files}
    spec = dict(
        version='frame_first_joint_multiframe_v1',
        source_root=str(SOURCE),
        sampling=dict(method=f'{SAMPLES_PER_PARTITION} events per scene partition by SHA256 rank',
                      seed=SAMPLE_SEED,
                      partitions={key: sum(item['seed']['scene_key'] == key for item in sample)
                                  for key in sorted({item['seed']['scene_key'] for item in sample})}),
        source_event_count=len(source),
        events=[x['seed'] for x in sample],
        event_count=len(sample),
        requested_frames_per_event=56,
        input_contract='one ordered video tensor containing every available synchronized panel with a visible panel/time label',
        output_contract='one JSON referent record per frozen mention with panel_id and panel-local normalized point',
        mention_source='frozen mentions from the completed full-scene run, reused only to isolate visual grounding',
        model_call='one joint multi-frame grounding call per event, with no three-frame candidate inspection or format retry',
        temporal_policy='free choice among all frames; replay original joint prompt and decoding budget',
        source_sha256=source_files,
        source_protocol_sha256=ff.study.sha_file(SOURCE / 'protocol.json'),
        source_result_sha256={x['seed']['id']: x['source_event_sha256'] for x in sample},
        prepared_event_sha256={x['seed']['id']: ff.study.sha_file(SOURCE / 'prepared' / f"{x['seed']['id']}.json")
                               for x in sample},
        available_panel_counts={x['seed']['id']: len(x['prepared']['panels']) for x in sample},
        labeled_panel_sha256={x['seed']['id']:
                              [p['rgb_sha256'] for p in labeled_panels(x['seed'], x['prepared'])]
                              for x in sample},
    )
    path = ROOT / 'protocol.json'
    if path.is_file() and read(path) != spec:
        raise ValueError('Joint multi-frame protocol changed after freezing')
    save(path, spec)


def panels_for(event):
    panels = labeled_panels(event['seed'], event['prepared'])
    if not panels:
        raise ValueError(f"No synchronized panels for {event['seed']['id']}")
    return panels


def joint_prompt(event, panels):
    # Pair the intervention to the exact request made in the original 24-event study.
    name = event['seed']['id'] + '.json'
    baseline = read(PREVIOUS_SAMPLE / 'events' / name)
    receipt = read(PREVIOUS_SAMPLE / 'calls' / (baseline['joint_call'] + '.json'))
    if receipt['panel_ids'] != [p['panel_id'] for p in panels]:
        raise ValueError(f'Frame order differs from original request for {name}')
    if receipt['image_sha256'] != [p['source_rgb_sha256'] for p in panels]:
        raise ValueError(f'Base RGB differs from original request for {name}')
    return receipt['prompt']


def parse_referents(raw, mentions, panel_ids):
    payload = decode(raw)
    if isinstance(payload, dict) and isinstance(payload.get('referents'), list):
        records = payload['referents']
    elif isinstance(payload, list):
        records = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            nested = item.get('referents')
            if isinstance(nested, list):
                records.extend(nested)
            elif 'mention_id' in item:
                records.append(item)
    elif isinstance(payload, dict):
        records = [dict(value, mention_id=key) for key, value in payload.items()
                   if isinstance(value, dict)]
    else:
        raise ValueError('Output is not a JSON object')
    by_id = {m['mention_id']: m for m in mentions}
    parsed_by_id = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        mention_id = record.get('mention_id')
        if mention_id not in by_id or mention_id in parsed_by_id:
            continue
        panel_id = record.get('panel_id')
        x_norm, y_norm = record.get('x_norm'), record.get('y_norm')
        if panel_id is None and x_norm is None and y_norm is None:
            parsed_by_id[mention_id] = dict(mention_id=mention_id, mention=by_id[mention_id]['text'],
                                            panel_id=None, x_norm=None, y_norm=None, status='abstained')
            continue
        if (not isinstance(panel_id, str) or panel_id not in panel_ids
                or type(x_norm) not in (int, float) or type(y_norm) not in (int, float)
                or not 0 <= x_norm <= 1 or not 0 <= y_norm <= 1):
            parsed_by_id[mention_id] = dict(mention_id=mention_id, mention=by_id[mention_id]['text'],
                                            panel_id=None, x_norm=None, y_norm=None, status='invalid_output')
            continue
        parsed_by_id[mention_id] = dict(mention_id=mention_id, mention=by_id[mention_id]['text'],
                                        panel_id=panel_id, x_norm=float(x_norm), y_norm=float(y_norm),
                                        status='point')
    return [parsed_by_id.get(m['mention_id'], dict(mention_id=m['mention_id'], mention=m['text'],
                 panel_id=None, x_norm=None, y_norm=None, status='invalid_output')) for m in mentions]


def infer(limit=None, scenes=None):
    freeze()
    spec = read(ROOT / 'protocol.json')
    selected_events = [event for event in spec['events']
                       if not scenes or event['scene_key'] in scenes]
    if limit is not None:
        selected_events = selected_events[:limit]
    runner, qwen = model()
    totals = Counter()
    for number, seed in enumerate(selected_events, 1):
        target = ROOT / 'events' / f"{seed['id']}.json"
        if target.is_file():
            continue
        source_result = read(SOURCE / 'events' / f"{seed['id']}.json")
        prepared = read(SOURCE / 'prepared' / f"{seed['id']}.json")
        event = dict(seed=seed, prepared=prepared, source_result=source_result)
        panels = panels_for(event)
        panel_ids = [p['panel_id'] for p in panels]
        prompt = joint_prompt(event, panels)
        raw, call_id = response(runner, qwen, ROOT, panels, prompt, True, MAX_NEW_TOKENS)
        try:
            referents = parse_referents(raw, source_result['mentions'], panel_ids)
        except ValueError as exc:
            referents = [dict(mention_id=m['mention_id'], mention=m['text'],
                              panel_id=None, x_norm=None, y_norm=None, status='invalid_output')
                         for m in source_result['mentions']]
            parse_error = str(exc)
        else:
            parse_error = None
        totals.update(r['status'] for r in referents)
        save(target, dict(event=seed['id'], instruction=seed['instruction'],
                          mentions=source_result['mentions'], referents=referents,
                          language_error=source_result.get('language_error'),
                          input_panel_ids=panel_ids, input_frame_count=len(panels),
                          requested_frame_count=56, input_mode='single_ordered_video_tensor',
                          joint_call=call_id, repair_call=None, parse_error=parse_error,
                          gt_used_in_inference=False))
        if number % 10 == 0 or number == len(spec['events']):
            save(ROOT / 'infer_progress.json', dict(done=sum((ROOT / 'events' / f"{s['id']}.json").is_file()
                                                              for s in selected_events),
                                                    total=len(selected_events), statuses=dict(totals)))
            print(f'INFER {number}/{len(selected_events)} {seed["id"]} frames={len(panels)} '
                  f'mentions={len(referents)} statuses={dict(totals)}', flush=True)


def prediction_rows(events):
    rows = []
    for event in events:
        result = read(ROOT / 'events' / f"{event['id']}.json")
        error = result.get('language_error') or result.get('parse_error')
        rows.append(dict(scene=event['scene'], row_index=event['row_index'], event_id=event['event_id'],
                         instruction=event['instruction'], parse_ok='false' if error else 'true',
                         error_message=error or '', prediction_count=len(result['referents']),
                         parsed_json=json.dumps({'referents': result['referents']}, ensure_ascii=False)))
    return rows


def score():
    spec = read(ROOT / 'protocol.json')
    expected_sample_size = SAMPLES_PER_PARTITION * len(spec['sampling']['partitions'])
    if len(spec['events']) != expected_sample_size:
        raise ValueError('Joint sample differs from its frozen stratified protocol')
    missing = [s['id'] for s in spec['events'] if not (ROOT / 'events' / f"{s['id']}.json").is_file()]
    if missing:
        raise ValueError(f'Missing joint predictions for {len(missing)} events')
    events = [read(SOURCE / 'prepared' / f"{s['id']}.json") for s in spec['events']]
    gt_rows = ff.study.read_csv(ff.GT_SOURCE)
    gt = {f"{r['scene']}_{int(r['row_index'])}": json.loads(r['gt_points_json'])
          for r in gt_rows if r['gt_mapping_status'] == 'valid'}
    manifest_rows = ff.build_projected_manifest(events, gt)
    manifest = ROOT / 'evaluation/projected_gt_manifest.csv'
    ff.study.write_csv(manifest, manifest_rows, list(manifest_rows[0]))
    rows = prediction_rows(events)
    folder = ROOT / 'evaluation'
    csv_path = folder / 'predictions.csv'
    ff.study.write_csv(csv_path, rows, ff.study.CSV_COLUMNS)
    subprocess.run([sys.executable, str(ff.EVALUATOR), '--manifest', str(manifest),
                    '--pred_csv', str(csv_path), '--coordinate_mode', 'panel',
                    '--output_dir', str(folder)], check=True)
    detail = ff.study.read_csv(folder / '2d_eval_detail.csv')
    sample_keys = {(event['scene'], int(event['row_index'])) for event in events}
    status_counts = Counter()
    selected_panels = Counter()
    verified_calls = 0
    for seed in spec['events']:
        result = read(ROOT / 'events' / f"{seed['id']}.json")
        receipt = read(ROOT / 'calls' / f"{result['joint_call']}.json")
        event = dict(seed=seed, prepared=read(SOURCE / 'prepared' / f"{seed['id']}.json"))
        panel_hashes = [panel['rgb_sha256'] for panel in panels_for(event)]
        if (receipt.get('panel_ids') != result['input_panel_ids']
                or receipt.get('image_sha256') != panel_hashes
                or len(receipt.get('panel_ids', [])) != result['input_frame_count']):
            raise ValueError(f"Joint call input differs from frozen event for {seed['id']}")
        verified_calls += 1
        status_counts.update(r['status'] for r in result['referents'])
        selected_panels.update(r['panel_id'] for r in result['referents'] if r['panel_id'])
    comparison = {}
    baseline_modes = {'first': 'first', 'retry': 'retry', 'three_frame': 'optimized'}
    for mode, baseline_mode in baseline_modes.items():
        base_detail = ff.study.read_csv(SOURCE / 'evaluation' / baseline_mode / '2d_eval_detail.csv')
        base_detail = [r for r in base_detail if (r['scene'], int(r['row_index'])) in sample_keys]
        if [(r['scene'], int(r['row_index'])) for r in base_detail] != [
                (r['scene'], int(r['row_index'])) for r in detail]:
            raise ValueError('Joint and baseline evaluation cohorts differ')
        comparison[mode] = ff.point100_totals(base_detail)
    comparison['joint_multiframe'] = ff.point100_totals(detail)
    previous_joint = ff.study.read_csv(PREVIOUS_SAMPLE / 'evaluation' / '2d_eval_detail.csv')
    previous_joint = [r for r in previous_joint if (r['scene'], int(r['row_index'])) in sample_keys]
    if [(r['scene'], int(r['row_index'])) for r in previous_joint] != [
            (r['scene'], int(r['row_index'])) for r in detail]:
        raise ValueError('Labeled and original joint-video samples differ')
    comparison['joint_multiframe_unlabeled'] = ff.point100_totals(previous_joint)
    summary = {'events': len(events), 'source_events': spec['source_event_count'],
               'sampling': spec['sampling'], 'input_mode': spec['input_contract'],
               'temporal_policy': spec['temporal_policy'],
               'frames_per_event_requested': 56,
               'available_panel_count': Counter(read(SOURCE / 'prepared' / f"{s['id']}.json")['panels'].__len__()
                                               for s in spec['events']),
               'overall': ff.point100_totals(detail),
               'by_scene': {scene: ff.point100_totals([r for r in detail if r['scene'] == scene])
                            for scene in ('scene1', 'scene2', 'scene4_room1', 'scene4_room2',
                                          'scene4_room3', 'scene4_room4')},
               'parse_errors': sum(bool(read(ROOT / 'events' / f"{s['id']}.json").get('language_error')
                                      or read(ROOT / 'events' / f"{s['id']}.json").get('parse_error'))
                                for s in spec['events']),
               'output_contract': spec['output_contract'],
               'selected_panel_counts': dict(selected_panels),
               'valid_points': status_counts['point'],
               'valid_points_on_first_panel': selected_panels['P01'],
               'model_calls_verified': verified_calls,
               'referent_status_counts': dict(status_counts),
               'comparison': comparison}
    save(ROOT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'infer', 'score'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--scenes', nargs='*')
    args = parser.parse_args()
    if args.stage == 'infer':
        infer(args.limit, args.scenes)
    else:
        {'freeze': freeze, 'score': score}[args.stage]()


if __name__ == '__main__':
    main()
