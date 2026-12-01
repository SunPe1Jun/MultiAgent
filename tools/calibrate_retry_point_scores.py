"""Measure a frame-specific point verifier reference using four fixed quadrant centers."""
from math import log
from statistics import median

from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.refine_qwen30b_retry_points import OUT, PRIOR
from tools.run_qwen30b_all_retry import POINT_CHECK, binary_support, mark, panel_pair
from tools.run_qwen30b_gaze_crop import load_model


def log_odds(p):
    p = min(1 - 1e-7, max(1e-7, p))
    return log(p / (1 - p))


def main():
    runner, qwen = load_model()
    controls = [(x, y) for y in (.25, .75) for x in (.25, .75)]
    for replication in (False, True):
        cohort, _, _ = split_config(replication)
        for eid in cohort.ids:
            event = event_data(eid)
            panels = {p['panel_id']: p for p in event['panels']}
            frames = READ(PRIOR / 'zoom' / eid / 'frames.json')
            for mention in event['mentions']:
                mid = mention['mention_id']
                dest = OUT / 'controls' / eid / f'{mid}.json'
                if dest.exists():
                    continue
                order = READ(OUT / 'calls' / eid / f'{mid}.json')['panels']
                queries = []
                for pid in order:
                    views = panel_pair(eid, panels[pid], frames[pid])
                    queries.extend(mark(views, xy) for xy in controls)
                scores = []
                for start in range(0, len(queries), 6):
                    scores.extend(binary_support(runner, qwen, queries[start:start + 6],
                                                 target_text(event, mention) + POINT_CHECK))
                result = {}
                for i, pid in enumerate(order):
                    raw = scores[i * len(controls):(i + 1) * len(controls)]
                    result[pid] = dict(points=controls, scores=raw, reference=median(map(log_odds, raw)))
                save(dest, result)
            print(eid, flush=True)


if __name__ == '__main__':
    main()
