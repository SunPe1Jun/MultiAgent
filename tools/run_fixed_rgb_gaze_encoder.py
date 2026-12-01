"""Localize each frozen mention on one RGB image with spatial gaze bias inside the ViT."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager

import numpy as np
from PIL import Image
import torch

from tools.audit_qwen_frozen_grounding import embedded_point
from tools.frame_first_temporal_evidence import READ, SIZE, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.recover_gaze_clock import OUT as CLOCK
from tools.reparse_gaze_episode_grounding import ROOT as LANGUAGE
from tools.run_gaze_weighted_encoder import ARMS, OUT as OLD, PRIOR, encode, key_bias, patch_density
from tools.run_qwen30b_gaze_crop import answer_completion, load_model
from tools.run_synced_panel_grounding import SYSTEM, generation_limits
from tools.score_frame_first_temporal_proposals import evaluator, own_row
from tools.score_gaze_crop_handoff import ff
from tools.score_retry_refinement import PRIOR as PROJECTIONS


OUT = OLD.with_name('frame_first_fixed_rgb_gaze_encoder_20261127')
TASK = ('\nPoint to the center of the bracketed referent in this image. '
        'Return {"point_2d":[x,y]} in image coordinates from 0 to 1000.')


def heat_for_event(eid, group):
    folder = group.evidence / 'inputs' / eid
    if (CLOCK / eid / 'gaze.json').is_file():
        folder = CLOCK / eid
        frames = READ(folder / 'gaze.json')['frames']
        with np.load(folder / 'gaze.npz') as data:
            assert list(data['panel_ids']) == [f['panel_id'] for f in frames]
            maps = data['heat']
        source = 'recovered'
    else:
        frames = READ(folder / 'evidence.json')['frames']
        with np.load(folder / 'density.npz') as data:
            maps = data['heat']
        source = 'previous'
    return {frame['panel_id']: heat for frame, heat in zip(frames, maps, strict=True)}, source


def rgb_inputs(runner, qwen, rgb, prompt):
    chat = runner.processor.apply_chat_template(qwen.build_messages(SYSTEM, prompt, 'image'),
                                               tokenize=False, add_generation_prompt=True)
    batch = runner.processor(text=[chat], images=[rgb], images_kwargs={'do_resize': False}, return_tensors='pt')
    assert batch['image_grid_thw'].tolist() == [[1, rgb.height // 16, rgb.width // 16]]
    digest = hashlib.sha256(batch['pixel_values'].contiguous().numpy().tobytes()).hexdigest()
    return qwen.move_batch_to_device(batch, runner.device), digest


def inputs(runner, qwen, panel, prompt):
    with Image.open(panel['frame_path']) as image:
        assert image.size == (SIZE, SIZE)
        return rgb_inputs(runner, qwen, image.convert('RGB'), prompt)


@contextmanager
def scale_output_tokens(visual, bias, receipts):
    # Each successive group of merge_size² packed ViT patches becomes one LLM image token.
    weights = bias.expm1().reshape(-1, visual.spatial_merge_size ** 2).mean(dim=1) + 1
    calls = []

    def scale(module, args, tokens):
        if tokens.ndim != 2 or tokens.shape[0] != len(weights):
            raise ValueError(f'Unexpected visual merger output {tokens.shape}')
        calls.append(len(tokens))
        return tokens * weights.to(tokens)[:, None]

    with ExitStack() as stack:
        for merger in [visual.merger, *visual.deepstack_merger_list]:
            stack.enter_context(merger.register_forward_hook(scale))
        yield
    assert calls == [len(weights)] * (1 + len(visual.deepstack_merger_list))
    receipts.append(dict(token_counts=calls, gain_max=float(weights.max()), gain_min=float(weights.min())))


def predict(runner, qwen, batch, density, arm, token_gain):
    visual = runner.model.model.visual
    bias = key_bias(density, arm, visual.spatial_merge_size, next(visual.parameters()).device)
    stop, _ = answer_completion(runner, 1, lambda _, text: embedded_point(text) is not None, 'coordinates')
    receipts = []
    intervention = (scale_output_tokens(visual, bias, receipts) if token_gain else
                    encode(visual, bias, full_index=None, receipts=receipts))
    with torch.inference_mode(), intervention:
        result = runner.model.generate(**batch, do_sample=False, use_cache=True, stopping_criteria=stop,
                                       **generation_limits(runner.model, None))
    if not token_gain:
        assert len(receipts) == 1 and receipts[0]['image_counts'] == [1] * 4
    raw = runner.processor.batch_decode(qwen.trim_generated_ids(batch, result), skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
    return dict(point=embedded_point(raw), raw=raw, bias_max=float(bias.max()), encoder_calls=receipts)


def run(out, token_gain):
    runner, qwen = load_model()
    for rep in (False, True):
        split = 'replication' if rep else 'original'
        group = split_config(rep)[0]
        frozen_rows = ff.study.read_csv(PRIOR / split / 'evaluation/reparsed_fused_episodes/predictions.csv')
        frozen = {r['scene'] + '_' + r['row_index']: json.loads(r['parsed_json'])['referents'] for r in frozen_rows}
        for eid in group.ids:
            event = event_data(eid)
            panels = {p['panel_id']: p for p in event['panels']}
            maps, source = heat_for_event(eid, group)
            assert list(maps) == list(panels)
            mentions = READ(LANGUAGE / 'language' / f'{eid}.json')['mentions']
            for m, selection in zip(mentions, frozen[eid], strict=True):
                pid, mid = selection['panel_id'], m['mention_id']
                assert mid == selection['mention_id'] and m['text'] == selection['mention']
                point_frame = panels[pid]
                heat = maps[pid]
                density = patch_density(heat, float(heat.sum()))
                prompt = target_text(event, m) + TASK
                batch, pixels = inputs(runner, qwen, point_frame, prompt)
                arms = {}
                for arm in ARMS:
                    if arm != 'uniform' and not density.any():
                        arms[arm] = dict(point=arms['uniform']['point'], reused='uniform')
                    else:
                        arms[arm] = predict(runner, qwen, batch, density, arm, token_gain)
                save(out / 'calls' / eid / f'{mid}.json',
                     dict(panel_id=pid, source_frame=point_frame['source_frame_index'], mention=m['text'],
                          prompt=prompt, pixel_values_sha256=pixels, heat_source=source, heat_active=bool(density.any()),
                          heat_seconds=float(heat.sum()), arms=arms))
            print(eid, len(mentions), flush=True)


def score(out, arms=ARMS):
    occurrences = READ(OLD / 'occurrences.json')
    totals = defaultdict(Counter)
    details = []
    for rep in (False, True):
        split = 'replication' if rep else 'original'
        events = [event_data(eid) for eid in split_config(rep)[0].ids]
        manifest = PROJECTIONS / split / 'evaluation/projected_gt_manifest.csv'
        gt = {}
        for r in ff.study.read_csv(manifest):
            if r['projection_valid'] == 'True':
                gt[r['scene'] + '_' + r['row_index'], r['panel_id'], r['referent_name']] = tuple(
                    float(r[k]) for k in ('gt_u_norm', 'gt_v_norm', 'image_width', 'image_height'))
        predictions = defaultdict(lambda: defaultdict(list))
        tier = {}
        for e in events:
            eid = e['id']
            for ref in (r for r in occurrences if r['event'] == eid):
                mid = ref['mention_id']
                record = READ(out / 'calls' / eid / f'{mid}.json')
                assert record['panel_id'] == ref['panel_id'] and record['source_frame'] == ref['source_frame']
                tier[eid] = ref['tier']
                detail = {k: ref[k] for k in ('event', 'mention_id', 'text', 'target', 'panel_id', 'tier')}
                detail.update(heat_active=record['heat_active'], heat_source=record['heat_source'])
                for arm in arms:
                    xy = record['arms'][arm]['point']
                    x, y = xy if xy is not None else (None, None)
                    pred = dict(mention=ref['text'], mention_id=mid, panel_id=record['panel_id'], x_norm=x, y_norm=y)
                    predictions[eid][arm].append(pred)
                    detail[arm] = own_row(pred, ref['target'], gt, eid)
                details.append(detail)
        folder = out / split / 'evaluation'
        for arm in arms:
            evaluator(events, predictions, manifest, folder, arm)
            for r in ff.study.read_csv(folder / arm / '2d_eval_detail.csv'):
                counts = {k: int(r[f'point_{k}_100']) for k in ('tp', 'fp', 'fn')}
                for label in ('all', tier[r['scene'] + '_' + r['row_index']]):
                    totals[arm, label].update(counts)
    summary = defaultdict(dict)
    for (arm, label), c in totals.items():
        sub = [r for r in details if label == 'all' or r['tier'] == label]
        summary[arm][label] = dict(c, f1=2*c['tp']/(2*c['tp']+c['fp']+c['fn']),
                                   own_hits=sum(bool(r[arm]['hit100']) for r in sub),
                                   mapped=sum(r['target'] is not None for r in sub))
    save(out / 'summary.json', summary)
    save(out / 'occurrences.json', details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token-gain', action='store_true', help='Scale the RGB embeddings entering the language model')
    args = parser.parse_args()
    output = OUT / 'token_gain' if args.token_gain else OUT
    run(output, args.token_gain)
    score(output)
