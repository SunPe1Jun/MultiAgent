"""Run a fresh 100-recording paired comparison with automatic reference routing."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re

from tools import export_recovered_clock_gaze, recover_gaze_clock
from tools import implicit_holdout_methods
from tools import run_fresh_gaze_grounding as fresh
from tools.run_fresh_gaze_100 import ensure_clock
from tools.run_implicit_reference_grounding import BASELINE
from tools.run_gaze_crop_handoff import cohort


OUT = BASELINE.with_name('implicit_reference_holdout_100')
SEED = 'implicit-holdout-100-v1'
PRONOUN = re.compile(r'\b(it|them|him|her|its|their|his|hers|theirs)\b', re.I)
DESTINATION = re.compile(r'\b(here|there)\b', re.I)


def rank(event_id):
    return sha256(f'{SEED}/{event_id}'.encode()).digest()


def sampling_group(instruction):
    if DESTINATION.search(instruction):
        return 'location_word'
    if PRONOUN.search(instruction):
        return 'pronoun_word'
    return 'other'


def sample(out):
    excluded = set(fresh.READ(BASELINE/'protocol.json')['events'])
    excluded.update(fresh.event_ids() + cohort('previous12').ids + cohort('fresh12').ids)
    excluded.update(r['event'] for r in fresh.READ(fresh.CLOCK/'transfer.json'))
    focused = fresh.READ(OUT.with_name('deictic_destination_iteration_20261130')/'protocol.json')
    excluded.update(focused['development'] + focused['heldout'])
    bins = defaultdict(list)
    events = fresh.READ(fresh.SOURCE/'protocol.json')['events']
    for row in sorted(events, key=lambda row: rank(row['id'])):
        eid = row['id']
        if eid in excluded:
            continue
        scene = row['scene_key']
        tier = fresh.difficulty(dict(row, scene=scene))
        group = sampling_group(row['instruction'])
        limit = {'pronoun_word': 4, 'location_word': 6, 'other': 9}[group]
        key = scene, tier, group
        if len(bins[key]) >= limit:
            continue
        prepared = fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')
        if len(prepared['panels']) == 56:
            bins[key].append(eid)

    strata = []
    for scene in sorted({row['scene_key'] for row in events}):
        for tier in ('simple', 'medium'):
            size = 9 if scene in ('scene1', 'scene2') else 8
            slots = [('location_word', 6), ('pronoun_word', 2)] if scene == 'scene2' else [('pronoun_word', 4)]
            picked = []
            for group, count in slots:
                picked.extend(bins[scene, tier, group][:count])
            picked.extend(bins[scene, tier, 'other'][:size-len(picked)])
            if len(picked) != size:
                raise ValueError(f'Insufficient eligible recordings in {scene}/{tier}')
            strata.append([(eid, scene, tier) for eid in picked])
    selected = [stratum[index] for index in range(9) for stratum in strata if index < len(stratum)]
    assert len(set(eid for eid, _, _ in selected)) == 100
    selected_ids = [eid for eid, _, _ in selected]
    selected_set = set(selected_ids)
    spec = dict(
        events=selected_ids, seed=SEED,
        strata=dict(Counter(f'{scene}/{tier}' for _, scene, tier in selected)),
        lexical_groups=dict(Counter(sampling_group(row['instruction']) for row in events
                                    if row['id'] in selected_set)),
        model='Qwen3-VL-30B-A3B-Instruct', frames=56, localization_size=896,
        methods=implicit_holdout_methods.STRATEGIES,
        evaluation='official Point@100 F1 and named occurrence audit',
    )
    fresh.save(out/'protocol.json', spec)
    return spec


def run(out, *, score_only):
    path = out/'protocol.json'
    spec = fresh.READ(path) if path.exists() else sample(out)
    events = spec['events']
    if score_only:
        implicit_holdout_methods.evaluate(out)
        return
    fresh.OUT = out
    fresh.CLOCK = out/'clock'
    recover_gaze_clock.OUT = fresh.CLOCK
    export_recovered_clock_gaze.OUT = fresh.CLOCK
    durations = {eid: fresh.READ(fresh.SOURCE/'prepared'/f'{eid}.json')['trim_duration'] for eid in events}
    runner, qwen = fresh.load_model()
    asr = fresh.OfflineASR(fresh.SOURCE.parent.parent/'ASR/faster-whisper-small.en', device='cpu', compute_type='int8')
    for index, eid in enumerate(events, 1):
        integrated = out/'integration'/f'{eid}.json'
        if not integrated.exists():
            ensure_clock(eid, durations)
            fresh.infer([eid], runner, qwen, arms=('aligned',), asr=asr)
            fresh.integrate([eid], runner, qwen, arms=('aligned',), joint_video=False)
        print(f'baseline {index}/{len(events)} {eid}', flush=True)
        implicit_holdout_methods.predict_event(runner, qwen, eid, out)
        print(f'paired {index}/{len(events)} {eid}', flush=True)
        if index == 1 or index % 10 == 0:
            implicit_holdout_methods.evaluate(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--score-only', action='store_true')
    args = parser.parse_args()
    run(args.out, score_only=args.score_only)
