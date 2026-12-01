"""Compare RGB resolution and gaze-weight granularity on the same frozen physical frames."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.refine_qwen30b_retry_points import native_frames
from tools.run_fixed_rgb_gaze_encoder import (
    ARMS, LANGUAGE, OUT as FIXED, TASK, heat_for_event, load_model, predict, rgb_inputs, score,
)


OUT = FIXED / 'grid_comparison'
SIZES = (448, 896)


def mean_pool(square, side):
    h, w = square.shape
    if h != w or h % side:
        raise ValueError(f'Cannot pool {square.shape} to {side} x {side}')
    return square.reshape(side, h // side, side, w // side).mean(axis=(1, 3))


def gaze_field(heat):
    # Smooth once in frame coordinates so both grids sample the same physical field.
    density = mean_pool(gaussian_filter(heat.astype(np.float32), sigma=3.), 56)
    peak = density.max()
    if peak > 0:
        density *= min(1., float(heat.sum()) / .2) / peak
    return density


def run():
    runner, qwen = load_model()
    for rep in (False, True):
        group = split_config(rep)[0]
        for eid in group.ids:
            event = event_data(eid)
            mentions = READ(LANGUAGE / 'language' / f'{eid}.json')['mentions']
            archive = {m['mention_id']: READ(FIXED / 'token_gain/calls' / eid / (m['mention_id'] + '.json'))
                       for m in mentions}
            panels = {p['panel_id']: p for p in event['panels']}
            maps, source = heat_for_event(eid, group)
            with TemporaryDirectory() as tmp:
                paths = native_frames(event, {r['panel_id'] for r in archive.values()}, Path(tmp))
                for m in mentions:
                    mid = m['mention_id']
                    prior = archive[mid]
                    pid = prior['panel_id']
                    prompt = target_text(event, m) + TASK
                    assert prompt == prior['prompt'] and panels[pid]['source_frame_index'] == prior['source_frame']
                    heat = maps[pid]
                    fine = gaze_field(heat)
                    coarse = mean_pool(fine, 28)
                    for size in SIZES:
                        folder = OUT / str(size)
                        dest = folder / 'calls' / eid / (mid + '.json')
                        with Image.open(paths[pid]) as native:
                            rgb = native.convert('RGB').resize((size, size), Image.Resampling.LANCZOS)
                        batch, digest = rgb_inputs(runner, qwen, rgb, prompt)
                        density = fine if size == 896 else coarse
                        conditions = {arm: (arm, density) for arm in ARMS}
                        if size == 896:
                            # Deliver exactly one constant gain per 14 x 14 coarse cell within the 28 x 28 token lattice.
                            coarse_token = mean_pool(fine, 14)
                            conditions['coarse_aligned'] = ('aligned', np.repeat(np.repeat(coarse_token, 4, axis=0),
                                                                                 4, axis=1))
                        results = {}
                        for name, (arm, field) in conditions.items():
                            if arm != 'uniform' and not field.any():
                                results[name] = dict(point=results['uniform']['point'], reused='uniform')
                            else:
                                results[name] = predict(runner, qwen, batch, field, arm, token_gain=True)
                        save(dest, dict(panel_id=pid, source_frame=prior['source_frame'], mention=m['text'],
                                        prompt=prompt, pixel_values_sha256=digest, heat_source=source,
                                        heat_active=bool(fine.any()), heat_seconds=float(heat.sum()),
                                        rgb_size=size, token_side=size//32, arms=results))
            print(eid, len(mentions), flush=True)
    score(OUT / '448')
    score(OUT / '896', (*ARMS, 'coarse_aligned'))


if __name__ == '__main__':
    run()
