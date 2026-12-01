"""Compare localization methods on the same final Frame-First view for each mention."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from MultiAgent.camera_geometry import project_world
from MultiAgent.telemetry import load_telemetry
from MultiAgent.qwen_video_compat import ensure_timestamp_video_rope
from tools import run_200_frame_first_grounding as ff
from tools.audit_synced_panel_grounding import identity
from tools.run_speech_panel_retry import inspect, mention_context, rank_frames
from tools.run_synced_panel_grounding import COLUMNS, SENSOR_COLUMNS, COORDS, decode, observation, point_response, response

study = ff.study
SEED_MANIFEST = (study.ROOT / 'artifacts/projected2d_progress_20261109/snapshot/MultiAgent/.local-sync'
                 / 'referent_frame_choice_audit_20261109/input_manifest.json')


def prepare_seed(out, seed, builder):
    scene, row = seed['scene_key'], seed['row_index']
    source = study.read_csv(study.TRI / 'data' / f'{scene}_api_input.csv')[row]
    if (source['event_id'], source['instruction_text']) != (seed['event_id'], seed['instruction']):
        raise ValueError(f"Benchmark row differs from frozen instruction for {seed['id']}")
    folder = ff.sample_folder(scene, row)
    video = folder / Path(source['video_path']).name
    telemetry = folder / 'multimodal_data.json'
    offset, origin = builder.effective_video_time_offset(
        telemetry, video, load_telemetry(telemetry), 0., True, 'hybrid')
    start = float(source['t_start']) + offset
    end = float(source['t_end']) + offset
    event = dict(id=seed['id'], scene=scene, row_index=row, event_id=seed['event_id'],
                 instruction=seed['instruction'], mentions=seed['mentions'], video_path=str(video),
                 telemetry_path=str(telemetry), trim_start=start, trim_duration=end-start,
                 original_offset_seconds=offset, original_offset_source=origin)
    pts, width, height = ff.probe_video(video)
    panels, audit, extraction = ff.extract_panels(event, pts, width, height, out)
    event.update(panels=panels, frame_audit=extraction, source_resolution=[width, height])
    ff.save_json(out / 'clockfit/inputs' / scene / str(row) / 'input_audit.json', {'panels': audit})
    aligned, health = ff.align_event(out, event)
    if health['fit_error']:
        raise RuntimeError(f"Clock fitter failed for {seed['id']}: {health['fit_error']}")
    return aligned, health


def prepare_dev(out):
    seeds = ff.read_json(SEED_MANIFEST)['events']
    builder = study.load_module('fixed_points_manifest_builder', study.TRI / 'exam2/build_2d_eval_manifest.py')
    events = []
    for seed in seeds:
        aligned, health = prepare_seed(out, seed, builder)
        events.append(aligned)
        print('PREPARED', seed['id'], health, flush=True)
    ff.save_json(out / 'observations.json', events)
    ff.save_json(out / 'dev_cohort.json', {'seed_sha256': study.sha_file(SEED_MANIFEST),
                'events': [e['id'] for e in events], 'route': 'whole_event',
                'description': 'All 10 archived development interactions. Language occurrences from the frozen parser.'})


def model():
    qwen = study.visual().load_qwen_module(study.TRI)
    runner = qwen.LocalQwen3VLRunner(str(study.MODEL), 'bfloat16', False, 196, True, 'image', 1, None, None, 'debug')
    runner.load()
    ensure_timestamp_video_rope(runner.model)
    return runner, qwen


def baseline(out, events, runner, qwen):
    """Produce the local pilot's ranking and retry baseline, then freeze its final frames."""
    for event in events:
        panels = {p['panel_id']: p for p in event['panels']}
        records = []
        for mention in event['mentions']:
            context = mention_context(event, mention)
            route = dict(center=None, panels=event['panels'])
            ranked, model_count, key = (rank_frames(runner, qwen, route, context, out)
                                         if panels else ([], 0, None))
            attempts = []
            for pid in ranked:
                attempts.append(inspect(runner, qwen, event, mention, panels[pid], context, out))
                if attempts[-1]['status'] == 'point':
                    break
            records.append(dict(mention_id=mention['mention_id'], mention=mention['text'],
                                coreference_id=mention.get('coreference_id'), route='whole_event',
                                speech_center=None, ranked=ranked, model_ranked_count=model_count,
                                ranking_call=key, attempts=attempts))
        ff.save_json(out / 'events' / (event['id'] + '.json'), dict(
            event=event['id'], instruction=event['instruction'], mentions=event['mentions'], occurrences=records))
        print('BASELINE', event['id'], [r['ranked'] for r in records], flush=True)


def frozen_rows(source, events):
    rows = []
    for event in events:
        prior = ff.read_json(source / 'events' / (event['id'] + '.json'))
        if prior['event'] != event['id'] or prior.get('instruction', event['instruction']) != event['instruction']:
            raise ValueError('Frozen event identity mismatch')
        mentions = {m['mention_id']: m for m in prior['mentions']}
        occurrences = prior['occurrences']
        if (len(mentions) != len(prior['mentions']) or [o['mention_id'] for o in occurrences] != list(mentions)):
            raise ValueError('Frozen occurrence coverage mismatch')
        panels = {p['panel_id']: p for p in event['panels']}
        for occ in occurrences:
            seq = occ['attempts']
            if [a['panel_id'] for a in seq] != occ['ranked'][:len(seq)]:
                raise ValueError('Frozen attempt order differs from ranking')
            attempt = seq[-1] if seq else dict(panel_id=None, status='no_candidate_frame', x_norm=None, y_norm=None)
            panel = panels[attempt['panel_id']] if seq else None
            if panel:
                receipt = ff.read_json(source / 'calls' / (attempt['box_call'] + '.json'))
                if receipt['panel_ids'] != [panel['panel_id']] or receipt['image_sha256'] != [panel['rgb_sha256']]:
                    raise ValueError('Frozen box call does not identify the chosen frame')
                local = source / 'frames' / event['id'] / (panel['panel_id'] + '.jpg')
                image = local if local.exists() else Path(panel['frame_path'])
                if study.sha_file(image) != panel['rgb_sha256']:
                    raise ValueError(f'Changed input RGB: {image}')
                panel = dict(panel, frame_path=str(image))
            rows.append(dict(event=event['id'], mention=mentions[occ['mention_id']], panel=panel,
                             box_then_point=attempt))
    return rows


def compare(source, out, events, runner, qwen, rgb_only=False, pixel_grid=False):
    rows = frozen_rows(source, events)
    contract = dict(source=str(source), event_ids=[e['id'] for e in events],
                    direct_input='rgb_only' if rgb_only else 'rgb_and_observations',
                    output_grid=1000 if pixel_grid else 1, model=str(study.MODEL), frame_size=ff.FRAME_SIZE)
    contract_path = out / 'comparison_protocol.json'
    if contract_path.is_file() and ff.read_json(contract_path) != contract:
        raise ValueError('The output directory already contains a different comparison')
    ff.save_json(contract_path, contract)
    ff.save_json(out / 'frozen_frames.json', rows)
    by_event = {e['id']: dict(e, mentions=ff.read_json(source / 'events' / (e['id']+'.json'))['mentions'])
                for e in events}
    for row in rows:
        event, mention, panel = by_event[row['event']], row['mention'], row['panel']
        record = dict(panel_id=None, status='no_candidate_frame', x_norm=None, y_norm=None)
        if panel:
            evidence = ('UV are normalized on the full frame, origin top left, x right and y down.'
                        if rgb_only else COORDS + '\n' + COLUMNS + SENSOR_COLUMNS + '\n' + observation(panel, True))
            request = ('Return JSON {"x_norm":number,"y_norm":number} for a point on the target, '
                       'or null for both coordinates if the target is ambiguous or cannot be seen. ')
            if pixel_grid:
                request = ('Give a point on the target using the full image integer grid from 0 to 1000 '
                           'on both axes, origin top left, x right and y down. Return JSON '
                           '{"x_1000":integer,"y_1000":integer} or null for both when unclear. ')
                if rgb_only:
                    evidence = ''
            prompt = (mention_context(event, mention)
                      + 'Localize the specified instance, part or region on this full RGB frame. ' + request + evidence)
            raw, key = response(runner, qwen, out, [panel], prompt, False)
            if pixel_grid:
                value = decode(raw)
                x = y = None
                status = 'invalid_point'
                if isinstance(value, dict) and {'x_1000', 'y_1000'} <= value.keys():
                    coords = (value['x_1000'], value['y_1000'])
                    if all(type(v) is int and 0 <= v <= 1000 for v in coords):
                        x, y = (v / 1000 for v in coords)
                        status = 'point'
                    elif coords == (None, None):
                        status = 'abstained_point'
                elif raw.strip() == 'null':
                    status = 'abstained_point'
            else:
                status, x, y = point_response(raw, mention)
            record = dict(panel_id=panel['panel_id'], x_norm=x, y_norm=y, status=status, point_call=key)
        row['direct_point'] = record
    ff.save_json(out / 'paired_predictions.json', rows)
    print('PREDICTIONS FROZEN', len(rows), flush=True)


def box_center(source, out, events):
    rows = frozen_rows(source, events)
    ff.save_json(out / 'frozen_frames.json', rows)
    for row in rows:
        attempt = row['box_then_point']
        box = attempt.get('box')
        x = y = None
        if box is not None:
            left, top, right, bottom = box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError('Invalid saved box')
            x, y = (left + right) / 2, (top + bottom) / 2
        row['box_center'] = dict(panel_id=attempt['panel_id'], x_norm=x, y_norm=y,
                                 status='point' if box is not None else attempt['status'])
    ff.save_json(out / 'paired_predictions.json', rows)


def gaze_in_box(source, out, events):
    """Use the median of nearby gaze hits only when a majority supports the predicted box."""
    rows = frozen_rows(source, events)
    ff.save_json(out / 'frozen_frames.json', rows)
    by_event = {event['id']: event for event in events}
    for row in rows:
        base, panel = row['box_then_point'], row['panel']
        point = {k:base[k] for k in ('panel_id', 'status', 'x_norm', 'y_norm')}
        hits, valid = [], 0
        if panel and base['status'] == 'point' and base.get('box'):
            left, top, right, bottom = base['box']
            for neighbor in by_event[row['event']]['panels']:
                world = neighbor['gaze'].get('xyz')
                if world is None or abs(neighbor['video_time'] - panel['video_time']) > 0.4:
                    continue
                hit = project_world(world, panel['camera'], panel['image_width'], panel['image_height'])
                if hit['in_frustum']:
                    valid += 1
                    u, v = hit['normalized_uv_unclipped']
                    if left <= u <= right and top <= v <= bottom:
                        hits.append((u, v))
            if len(hits) >= 2 and 2 * len(hits) > valid:
                point.update(x_norm=median(u for u, v in hits), y_norm=median(v for u, v in hits))
        point.update(in_box=len(hits), in_frame=valid, used_gaze=len(hits) >= 2 and 2 * len(hits) > valid)
        row['gaze_in_box'] = point
    ff.save_json(out / 'paired_predictions.json', rows)


def evaluate(events, out):
    rows = ff.read_json(out / 'paired_predictions.json')
    frozen = ff.read_json(out / 'frozen_frames.json')
    alternative, = rows[0].keys() - frozen[0].keys() if rows else ('direct_point',)
    if [{k:v for k,v in row.items() if k != alternative} for row in rows] != frozen:
        raise ValueError('Paired predictions differ from the frozen inputs')
    gt_rows = {(r['scene'], int(r['row_index']), r['event_id']): json.loads(r['gt_points_json'])
               for r in study.read_csv(ff.GT_SOURCE)}
    gt = {e['id']: gt_rows[e['scene'], e['row_index'], e['event_id']] for e in events}
    manifest = ff.build_projected_manifest(events, gt)
    manifest_path = out / 'evaluation/projected_gt_manifest.csv'
    study.write_csv(manifest_path, manifest, manifest[0].keys())
    summary = {}
    for condition in ('box_then_point', alternative):
        predictions, diagnostics = [], []
        for event in events:
            erows = [row for row in rows if row['event'] == event['id']]
            anchors = {p['id']: p['point'] for p in gt[event['id']]}
            identities = identity([row['mention'] for row in erows], anchors)
            refs = []
            for row in erows:
                pred, panel = row[condition], row['panel']
                mid = row['mention']['mention_id']
                if pred['panel_id'] != (panel['panel_id'] if panel else None):
                    raise ValueError('Condition changed the frozen frame')
                if panel and condition == 'direct_point':
                    call = ff.read_json(out / 'calls' / (pred['point_call'] + '.json'))
                    if call['panel_ids'] != [pred['panel_id']] or call['image_sha256'] != [panel['rgb_sha256']]:
                        raise ValueError('Direct-point model saw a different image')
                refs.append(dict(mention_id=mid, mention=row['mention']['text'],
                                 **{k:pred[k] for k in ('panel_id','x_norm','y_norm')}))
                target = identities.get(mid)
                proj = (project_world(anchors[target], panel['camera'], panel['image_width'], panel['image_height'])
                        if target and panel else {})
                distance = None
                if proj.get('in_frustum') and pred['status'] == 'point':
                    u, v = proj['normalized_uv_unclipped']
                    distance = math.hypot((pred['x_norm']-u)*panel['image_width'],
                                          (pred['y_norm']-v)*panel['image_height'])
                diagnostics.append(dict(event=event['id'], mention_id=mid, panel=pred['panel_id'], status=pred['status'],
                                        target=target, in_frame=bool(proj.get('in_frustum')), distance_px=distance))
            predictions.append(dict(scene=event['scene'], row_index=event['row_index'], event_id=event['event_id'],
                                    instruction=event['instruction'], parse_ok='true', prediction_count=len(refs),
                                    parsed_json=json.dumps({'referents': refs})))
        folder = out / 'evaluation' / condition
        pred_csv = folder / 'predictions.csv'
        study.write_csv(pred_csv, predictions, study.CSV_COLUMNS)
        subprocess.run([sys.executable, str(ff.EVALUATOR), '--manifest', str(manifest_path), '--pred_csv', str(pred_csv),
                        '--coordinate_mode', 'panel', '--output_dir', str(folder)], check=True, capture_output=True)
        totals = ff.point100_totals(study.read_csv(folder / '2d_eval_detail.csv'))
        totals.update(occurrences=len(rows), statuses=dict(Counter(r['status'] for r in diagnostics)),
                      unique_target=sum(bool(r['target']) for r in diagnostics),
                      unique_in_frame=sum(r['in_frame'] for r in diagnostics),
                      unique_valid_point=sum(r['distance_px'] is not None for r in diagnostics),
                      unique_hits=sum(r['distance_px'] is not None and r['distance_px'] <= 100 for r in diagnostics))
        ff.save_json(folder / 'occurrences.json', diagnostics)
        summary[condition] = totals
    ff.save_json(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare-dev', 'infer-dev', 'compare', 'box-center', 'gaze-in-box', 'score'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--source', type=Path, help='Existing Frame-First source for fixed-frame comparison')
    p.add_argument('--rgb-only', action='store_true', help='Omit numeric observations during direct localization')
    p.add_argument('--integer-grid', action='store_true', help='Request explicit integer coordinates from 0 to 1000')
    args = p.parse_args()
    out = args.out.resolve()
    source = args.source.resolve() if args.source else out
    if args.stage == 'prepare-dev':
        prepare_dev(out)
    else:
        events = ff.read_json(source / 'observations.json')
        if args.stage == 'score':
            evaluate(events, out)
        elif args.stage == 'box-center':
            box_center(source, out, events)
            evaluate(events, out)
        elif args.stage == 'gaze-in-box':
            gaze_in_box(source, out, events)
            evaluate(events, out)
        else:
            runner, qwen = model()
            if args.stage == 'infer-dev':
                if source != out or [e['id'] for e in events] != ff.read_json(out / 'dev_cohort.json')['events']:
                    raise ValueError('infer-dev requires the locally prepared cohort')
                baseline(out, events, runner, qwen)
            compare(source, out, events, runner, qwen, rgb_only=args.rgb_only, pixel_grid=args.integer_grid)
