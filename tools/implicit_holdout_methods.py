"""Route mentions and score paired predictions on the independent 100-recording cohort."""
from collections import Counter, defaultdict
import csv
import re

from tools import iterate_implicit_grounding as branches
from tools import run_fresh_gaze_grounding as fresh
from tools.run_implicit_reference_grounding import PROMPT, interpret, interpretation_rows


STRATEGIES = ['baseline', 'implicit_previous', 'implicit_action_role']
GAZE_CONTROL = 'action_role_original_gaze'
ROLE_FIELDS = ('kind', 'action_role', 'landmark')
ROLE_PROMPT = PROMPT + """
Also return the following fields for each occurrence.
- kind: pronoun, destination, modifier, or ordinary. Use pronoun for an anaphoric
  pronoun referring to an earlier physical entity. Use destination for deictic places
  such as here and there. Use modifier for a named entity qualified by appearance,
  size, or a spatial phrase, such as 'the yellow rack' or 'the rear building'.
- action_role: the role of the target in its current action, with the action named.
  For 'rinse it in the sink', describe 'it' as the object being rinsed. For 'put it
  beside the detergent bottle', describe 'it' as the object being placed.
- landmark: a separate reference point or destination in that action, if named, or null.
"""


def route(runner, qwen, event, mentions, root):
    path = root/'language'/f"{event['id']}.json"
    if path.exists():
        language = fresh.READ(path)
        language['mentions'] = interpretation_rows(language['raw'], mentions, ROLE_FIELDS)
    else:
        language = interpret(runner, qwen, event, mentions, task=ROLE_PROMPT, extra_fields=ROLE_FIELDS)
    for mention in language['mentions']:
        bare = re.sub(r'^(the|a|an|this|that|these|those)\s+', '', mention['text'].casefold())
        head = (mention['head'] or '').casefold()
        if mention['kind'] == 'pronoun' and not mention['antecedent']:
            mention['kind'] = 'unresolved_pronoun'
        if mention['kind'] == 'modifier' and (not head or bare == head):
            mention['kind'] = 'ordinary'
    fresh.save(path, language)
    return language


def predict_event(runner, qwen, eid, out):
    path = out/'paired'/f'{eid}.json'
    if path.exists():
        return
    event = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
    records = fresh.READ(out/'predictions'/f'{eid}.json')['results']
    integrated = fresh.READ(out/'integration'/f'{eid}.json')
    root = out/'branches'
    language = route(runner, qwen, event, [r['mention'] for r in records], root)
    cases = [
        dict(event=eid, mention_id=m['mention_id'], kind=m['kind'])
        for m in language['mentions'] if m['kind'] in ('pronoun', 'destination', 'modifier')
    ]
    if cases and not (root/'predictions'/f'{eid}.json').exists():
        branches.replay_event(runner, qwen, eid, cases, root, source=out)
    if cases:
        branches.review_antecedents(runner, qwen, cases, root, source=out, action_roles=True)
        branches.review_modifiers(runner, qwen, cases, root, source=out)
    result = []
    for m in language['mentions']:
        mid, kind = m['mention_id'], m['kind']
        old = integrated.get(mid)
        base = dict(panel_id=old['panel_id'], point=old['winners']['aligned']) if old else None
        previous = action = role_same_gaze = base
        if kind == 'destination':
            comparison = fresh.READ(root/'predictions'/f'{eid}.json')[mid]['comparison']
            previous = action = comparison['winners']['time_only'] or base
        elif kind == 'modifier':
            review = fresh.READ(root/'modifier_review'/eid/f'{mid}.json')
            previous = action = review['winners']['region_peak'] or base
        elif kind == 'pronoun':
            review = fresh.READ(root/'antecedent_review'/eid/f'{mid}.json')
            previous = review['winners']['identity_gaze'] or base
            action = review['winners']['action_role'] or base
            role_same_gaze = review['winners']['action_role_original_gaze'] or base
        result.append(dict(
            mention=m, baseline=base, implicit_previous=previous, implicit_action_role=action,
            action_role_original_gaze=role_same_gaze,
        ))
    fresh.save(path, dict(event=eid, results=result))


def output_for_evaluator(mention, point):
    x, y = point['point'] if point else (None, None)
    return dict(mention=mention['text'], mention_id=mention['mention_id'],
                panel_id=point['panel_id'] if point else None, x_norm=x, y_norm=y)


def evaluate(out):
    requested = fresh.READ(out/'protocol.json')['events']
    available = [eid for eid in requested if (out/'paired'/f'{eid}.json').exists()]
    if not available:
        return
    event_set = set(available)
    events = [fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json') for eid in available]
    by_tier = {event['id']: fresh.difficulty(event) for event in events}
    eval_root = out/'evaluation'
    manifest = eval_root/'manifest.csv'
    labels, gt, projections = defaultdict(set), {}, []
    with (fresh.SOURCE/'evaluation/projected_gt_manifest.csv').open(encoding='utf-8-sig', newline='') as source:
        for row in csv.DictReader(source):
            eid = row['scene'] + '_' + row['row_index']
            if eid not in event_set:
                continue
            projections.append(row)
            labels[eid].add(row['referent_name'])
            if row['projection_valid'] == 'True':
                gt[eid, row['panel_id'], row['referent_name']] = tuple(
                    float(row[k]) for k in ('gt_u_norm','gt_v_norm','image_width','image_height')
                )
    fresh.ff.study.write_csv(manifest, projections, list(projections[0]))

    runs, routed, collisions = {}, Counter(), {}
    records_by_event = {}
    arms = [*STRATEGIES, GAZE_CONTROL]
    for eid in available:
        records = fresh.READ(out/'paired'/f'{eid}.json')['results']
        records_by_event[eid] = records
        routed.update(row['mention']['kind'] or 'unclassified' for row in records)
        runs[eid] = {arm: [output_for_evaluator(row['mention'], row[arm]) for row in records] for arm in STRATEGIES}
        runs[eid][GAZE_CONTROL] = [
            output_for_evaluator(row['mention'], row[GAZE_CONTROL] if row['mention']['kind'] == 'pronoun'
                                 else row['implicit_action_role'])
            for row in records
        ]
        collisions[eid] = {arm: fresh.collisions(preds) for arm, preds in runs[eid].items()}
    metrics = {}
    for arm in arms:
        metrics[arm] = fresh.evaluator(events, runs, manifest, eval_root, arm)
        detail = fresh.ff.study.read_csv(eval_root/arm/'2d_eval_detail.csv')
        tiers = defaultdict(list)
        for row in detail:
            eid = row['scene'] + '_' + row['row_index']
            tiers[by_tier[eid]].append(row)
        metrics[arm]['by_tier'] = {tier: fresh.ff.point100_totals(rows) for tier, rows in tiers.items()}

    audit = out/'reference_annotations.json'
    checked = fresh.READ(audit) if audit.exists() else {}
    own = []
    for event in events:
        eid = event['id']
        records = records_by_event[eid]
        known = fresh.identity([row['mention'] for row in records], labels[eid])
        expected = []
        for label in checked.get(eid, []):
            left, right = label['span']
            assert event['instruction'][left:right] == label['text'] and label['target'] in labels[eid]
            matching = [row for row in records if row['mention']['span'] == [left, right]]
            expected.append((label, matching[0] if matching else None))
        for row in records:
            m = row['mention']
            target = known.get(m['mention_id'])
            if target and m['kind'] == 'modifier':
                expected.append((dict(kind='modifier', span=m['span'], text=m['text'], target=target), row))
        for label, row in expected:
            audit_arms = arms if label['kind'] == 'pronoun' else STRATEGIES
            result = {}
            for arm in audit_arms:
                pred = output_for_evaluator(row['mention'], row[arm]) if row else None
                result[arm] = fresh.own_row(pred, label['target'], gt, eid)
            own.append(dict(label, event=eid, tier=by_tier[eid], routed_as=row['mention']['kind'] if row else None,
                            antecedent=row['mention']['antecedent'] if row else None, outcomes=result))
    groups = defaultdict(Counter)
    for row in own:
        counts = groups[row['kind']]
        counts.update(total=1, parsed=int(row['routed_as'] is not None))
        counts.update({name: int(value['hit100']) for name, value in row['outcomes'].items()})
    fresh.save(out/'duplicate_points.json', collisions)
    fresh.save(out/'reference_audit.json', own)
    fresh.save(out/'summary.json', dict(events=len(available), requested=len(requested),
                                        routes=dict(routed), point100=metrics, reference_audit=groups))
    print(f'scored {len(available)}/{len(requested)}', flush=True)
