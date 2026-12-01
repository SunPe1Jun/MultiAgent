"""Score projected points and review every repeated-point group in the paired cohort."""
from collections import Counter, defaultdict
import json
import math
import subprocess
import sys

from tools.frame_first_temporal_evidence import ROOT, READ, SOURCE, event_data, event_ids, save
from tools.run_frame_first_joint_multiframe import PREVIOUS_SAMPLE, ff
from tools.run_frame_first_temporal_proposals import ABLATIONS, CONDITIONS, VIEWS, speech_mass


FIXED = ROOT.parent / 'frame_first_joint_multiframe_eightframe_fixed_20261125'
FRESH = ROOT.parent / 'joint56_temporal_cues_20261125/fresh/original/events'
PREDICTION_FIELDS = ('mention', 'mention_id', 'panel_id', 'x_norm', 'y_norm')


def key(row):
    if row and row.get('panel_id') and row.get('x_norm') is not None and row.get('y_norm') is not None:
        return row['panel_id'], row['x_norm'], row['y_norm']
    return None


def collisions(predictions):
    points = defaultdict(list)
    for row in predictions:
        point = key(row)
        if point:
            points[point].append(row['mention_id'])
    return [(point, ids) for point, ids in points.items() if len(ids) > 1]


def distance(prediction, target, projections, event_id):
    point = key(prediction)
    gt = projections.get((event_id, point[0], target)) if point and target else None
    if gt is None:
        return None
    x, y, width, height = gt
    return math.hypot((point[1] - x) * width, (point[2] - y) * height)


def own_row(prediction, target, projections, event_id):
    d = distance(prediction, target, projections, event_id)
    return {'panel_id': prediction.get('panel_id') if prediction else None, 'point': key(prediction),
            'distance_px': d, 'hit100': d is not None and d <= 100 if target else None}


def evaluator(events, runs, manifest, folder, condition):
    rows = []
    for event in events:
        refs = [{field: ref.get(field) for field in PREDICTION_FIELDS} for ref in runs[event['id']][condition]]
        rows.append(dict(scene=event['scene'], row_index=event['row_index'], event_id=event['event_id'],
                         instruction=event['instruction'], parse_ok='true', error_message='',
                         prediction_count=len(refs), parsed_json=json.dumps({'referents': refs}, ensure_ascii=False)))
    preds = folder / condition / 'predictions.csv'
    ff.study.write_csv(preds, rows, ff.study.CSV_COLUMNS)
    subprocess.run([sys.executable, str(ff.EVALUATOR), '--manifest', str(manifest), '--pred_csv', str(preds),
                    '--coordinate_mode', 'panel', '--output_dir', str(preds.parent)], check=True, capture_output=True)
    rows = ff.study.read_csv(preds.parent / '2d_eval_detail.csv')
    assert len(rows) == len(events)
    result = ff.point100_totals(rows)
    result['by_scene'] = {scene: ff.point100_totals([row for row in rows if row['scene'] == scene])
                          for scene in sorted({row['scene'] for row in rows})}
    result['f1_by_radius'] = {}
    for radius in (50, 100, 150, 200):
        tp, fp, fn = (sum(int(row[f'point_{metric}_{radius}']) for row in rows) for metric in ('tp', 'fp', 'fn'))
        result['f1_by_radius'][radius] = 2 * tp / (2 * tp + fp + fn)
    return result


def compare_switches(ids, identifier, by_mention, runs):
    visual, weighted = (f'{identifier}_{name}' for name in ('visual', 'weighted'))
    counts = Counter()
    shifts = []
    for event_id in ids:
        for before, after in zip(runs[event_id][visual], runs[event_id][weighted]):
            mid = before['mention_id']
            assert mid == after['mention_id']
            moved = before['panel_id'] != after['panel_id']
            counts['observations'] += 1
            counts['changed_frames'] += moved
            if not moved:
                continue
            src, dst = before['candidate'], after['candidate']
            counts['moves_toward_speech'] += dst['a'] / dst['a_uniform'] > src['a'] / src['a_uniform'] + 1e-9
            counts['moves_toward_gaze'] += dst['g_adjusted'] > src['g_adjusted'] + 1e-9
            counts['moves_off_p01'] += before['panel_id'] == 'P01'
            counts['moves_onto_p01'] += after['panel_id'] == 'P01'
            label = by_mention[event_id, mid]
            left = label['predictions'][visual]['hit100']
            right = label['predictions'][weighted]['hit100']
            if label['target']:
                counts['mapped_switches'] += 1
                counts['own_gains'] += not left and right
                counts['own_losses'] += left and not right
            shifts.append({'event': event_id, 'mention_id': mid, 'target': label['target'], 'before': src,
                           'after': dst, 'own_hit_before': left, 'own_hit_after': right})
    return dict(counts), shifts


def main():
    ids = event_ids()
    events = [event_data(event_id) for event_id in ids]
    event_by_id = {event['id']: event for event in events}
    runs = {event_id: READ(ROOT / 'events_v2' / f'{event_id}.json')['predictions'] for event_id in ids}
    conditions = CONDITIONS
    ablation = ROOT / 'ablation_events'
    if all((ablation / f'{event_id}.json').is_file() for event_id in ids):
        conditions += ABLATIONS
        for event_id in ids:
            runs[event_id].update(READ(ablation / f'{event_id}.json')['predictions'])
    previous = {}
    for event_id in ids:
        name = f'{event_id}.json'
        old = PREVIOUS_SAMPLE / 'events' / name
        previous[event_id] = READ(old if old.is_file() else FRESH / name)['referents']
        assert all(len(runs[event_id][c]) == len(event_by_id[event_id]['mentions']) for c in conditions)

    manifest = FIXED / 'evaluation' / 'projected_gt_manifest.csv'
    manifest_rows = ff.study.read_csv(manifest)
    projections = {(f'{r["scene"]}_{r["row_index"]}', r['panel_id'], r['referent_name']):
                   tuple(float(r[k]) for k in ('gt_u_norm', 'gt_v_norm', 'image_width', 'image_height'))
                   for r in manifest_rows if r['projection_valid'] == 'True'}
    targets = {(r['event'], r['mention_id']): r['target'] for r in READ(SOURCE / 'evaluation' / 'occurrences.json')
               if r['event'] in event_by_id and r['target']}
    folder = ROOT / 'evaluation'
    combined = ('plain56_direct', *conditions)
    by_mention = {}
    diagnostics = {}
    repeat_groups = []
    coverage = Counter()
    for event_id in ids:
        event = event_by_id[event_id]
        global_evidence = READ(ROOT / 'global_v2' / f'{event_id}.json')
        evidence = READ(ROOT / 'inputs' / event_id / 'evidence.json')
        assert len(global_evidence['input_frames']) == 56
        coverage['heat_frames'] += sum(f['supported_duration'] > 0 for f in evidence['frames'])
        coverage['events_with_heat'] += any(f['supported_duration'] > 0 for f in evidence['frames'])
        outputs = {'plain56_direct': previous[event_id], **runs[event_id]}
        indexed = {c: {r['mention_id']: r for r in rows} for c, rows in outputs.items()}
        for mention in event['mentions']:
            mid = mention['mention_id']
            scheduled = global_evidence['views'][mid]
            assert len(set(scheduled)) == VIEWS
            row = evidence['speech']['mentions'].get(mid, {})
            mass, flat = speech_mass(evidence['frames'], row)
            coverage[f"speech_{row.get('source', 'unavailable')}"] += 1
            coverage['speech_informative'] += bool((mass / flat).max() > 1.05)
            coverage['global_p01_top'] += global_evidence['suggestions'][mid][:1] == ['P01']
            coverage['global_p01_to_p05_top'] += (global_evidence['suggestions'][mid][:1] in
                                                  [[f'P{i:02}'] for i in range(1, 6)])
            target = targets.get((event_id, mid))
            if target:
                coverage['mapped_in_any_56'] += any((event_id, p, target) in projections
                                                    for p in global_evidence['input_frames'])
                coverage['mapped_in_any_8'] += any((event_id, p, target) in projections for p in scheduled)
            predictions = {c: own_row(indexed[c].get(mid), target, projections, event_id) for c in combined}
            by_mention[event_id, mid] = {'event': event_id, 'mention_id': mid, 'text': mention['text'],
                                        'kind': mention['kind'], 'target': target, 'predictions': predictions}
        for point, group in collisions(previous[event_id]):
            group_targets = {targets[event_id, mid] for mid in group if (event_id, mid) in targets}
            review = {'event': event_id, 'original_point': point, 'known_distinct_targets': sorted(group_targets),
                      'mentions': [by_mention[event_id, mid] for mid in group], 'conditions': {}}
            for condition in combined:
                labelled = [m for m in review['mentions'] if m['target']]
                hit_targets = {m['target'] for m in labelled if m['predictions'][condition]['hit100']}
                by_target = defaultdict(set)
                for m in labelled:
                    predicted_point = m['predictions'][condition]['point']
                    if predicted_point:
                        by_target[m['target']].add(predicted_point)
                distinct_reporting = all(by_target[t] for t in group_targets) and all(
                    not by_target[a].intersection(by_target[b]) for a in group_targets for b in group_targets if a < b)
                review['conditions'][condition] = {'targets_hit': sorted(hit_targets),
                    'known_mentions_hit': sum(m['predictions'][condition]['hit100'] for m in labelled),
                    'known_mentions': len(labelled), 'separate_points_for_known_targets': distinct_reporting,
                    'all_distinct_targets_hit': len(group_targets) > 1 and hit_targets == group_targets}
            repeat_groups.append(review)

    occurrence_rows = list(by_mention.values())
    for condition in combined:
        predictions = {e: previous[e] if condition == 'plain56_direct' else runs[e][condition] for e in ids}
        flattened = [r for e in ids for r in predictions[e]]
        matched = [m for m in occurrence_rows if m['target']]
        entity = [m for m in matched if m['kind'] == 'object']
        repeats = [g for g in repeat_groups if len(g['known_distinct_targets']) > 1]
        diagnostics[condition] = {'valid_points': sum(key(r) is not None for r in flattened),
            'valid_points_p01': sum(bool(key(r)) and r['panel_id'] == 'P01' for r in flattened),
            'selected_p01': sum(r.get('panel_id') == 'P01' for r in flattened),
            'selected_p01_to_p05': sum(r.get('panel_id') in {f'P{i:02}' for i in range(1, 6)} for r in flattened),
            'selected_frame_counts': dict(Counter(r.get('panel_id') for r in flattened)),
            'occurrence_hits': sum(m['predictions'][condition]['hit100'] for m in matched),
            'occurrence_total': len(matched), 'entity_hits': sum(m['predictions'][condition]['hit100'] for m in entity),
            'entity_total': len(entity), 'duplicate_groups': sum(len(collisions(predictions[e])) for e in ids),
            'selected_frame_projects_own_target': sum((m['event'], m['predictions'][condition]['panel_id'],
                                                       m['target']) in projections for m in matched),
            'distinct_old_groups': len(repeats),
            'distinct_old_groups_separated': sum(g['conditions'][condition]['separate_points_for_known_targets'] for g in repeats),
            'distinct_old_groups_all_hit': sum(g['conditions'][condition]['all_distinct_targets_hit'] for g in repeats),
            'old_groups_known_mentions_hit': sum(g['conditions'][condition]['known_mentions_hit'] for g in repeat_groups),
            'old_groups_known_mentions': sum(g['conditions'][condition]['known_mentions'] for g in repeat_groups)}
        if condition != 'plain56_direct':
            diagnostics[condition]['no_proposal_mentions'] = sum(r['candidates_present'] == 0 for r in flattened)
            diagnostics[condition]['candidate_frames'] = sum(r['candidates_present'] for r in flattened)
            diagnostics[condition]['proposal_statuses'] = dict(Counter(r['status'] for r in flattened))

    comparisons = {c: evaluator(events, runs, manifest, folder, c) for c in conditions}
    control = READ(FIXED / 'summary.json')['comparison']
    comparisons.update({c: control[c] for c in ('plain56_direct', 'full56_refined', 'eight_frame_refined', 'three_frame')})
    shifts = {r: compare_switches(ids, r, by_mention, runs) for r in ('crop', 'sam')}
    proposal_stats = {}
    for route in ('crop', 'sam'):
        records = [READ(path) for event_id in ids
                   for path in (ROOT / 'rankings_v2' / route / event_id).glob('*.json')]
        rows = [row for record in records for row in record['views']]
        proposed = [r for r in rows if r['box']]
        proposal_stats[route] = {'mentions': len(records), 'views': len(rows), 'parsed_views':
            sum(r['parsed_views'] for r in records), 'views_with_proposal': len(proposed),
            'visual_rating_counts': dict(Counter(r['visual_raw'] for r in rows)),
            'gaze_crop_coordinate_views': sum(bool(r['box_native']) and r['box_native'][0] == 'Z' for r in proposed)}
    save(folder / 'frame_changes.json', {r: rows for r, (_, rows) in shifts.items()})
    save(folder / 'occurrences.json', occurrence_rows)
    save(folder / 'duplicate_audit.json', repeat_groups)
    repeat_rows = []
    for group_id, group in enumerate(repeat_groups, 1):
        original_panel, original_x, original_y = group['original_point']
        for mention in group['mentions']:
            for condition in ('plain56_direct', *CONDITIONS):
                point = mention['predictions'][condition]
                _, x, y = point['point'] or (None, None, None)
                repeat_rows.append({'group': group_id, 'event': group['event'], 'mention_id': mention['mention_id'],
                    'mention': mention['text'], 'target': mention['target'], 'condition': condition,
                    'original_panel': original_panel, 'original_x': original_x, 'original_y': original_y,
                    'panel': point['panel_id'], 'x': x, 'y': y, 'own_target_distance_px': point['distance_px'],
                    'own_target_hit100': point['hit100']})
    ff.study.write_csv(folder / 'duplicate_audit.csv', repeat_rows, list(repeat_rows[0]))
    summary = {'events': len(ids), 'mentions': len(occurrence_rows), 'coverage': dict(coverage),
               'comparisons': comparisons, 'diagnostics': diagnostics, 'proposal_stats': proposal_stats,
               'frame_changes': {r: s for r, (s, _) in shifts.items()}}
    save(ROOT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
