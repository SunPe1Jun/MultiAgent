"""Apply a spatial key prior inside the vision encoder after freezing each mention's frame."""
from contextlib import contextmanager, ExitStack
from functools import partial
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import apply_rotary_pos_emb_vision
from transformers.vision_utils import get_vision_position_ids

from tools.frame_first_temporal_evidence import READ, event_data, save
from tools.iterate_qwen30b_frame_selection import split_config, target_text
from tools.refine_qwen30b_retry_points import embedded_point, generate, native_frames, refine
from tools.reparse_gaze_episode_grounding import ROOT
from tools.replay_gaze_crop_point_ranking import gaze_term
from tools.run_mention_temporal_retry import views
from tools.run_qwen30b_all_retry import POINT_CHECK, POINT_TASK, binary_support, candidate_gaze, mark
from tools.run_qwen30b_gaze_crop import load_model
from tools.score_gaze_crop_handoff import ff

PRIOR = ROOT.parent
OUT = PRIOR.with_name('frame_first_gaze_encoder_20261127')
ARMS = ('uniform', 'aligned', 'shifted')


def patch_density(heat, duration):
    # 112 x 112 in original-frame coordinates, pooled to the 28 x 28 ViT grid.
    mass = np.asarray(heat, dtype=np.float32).reshape(28, 4, 28, 4).sum(axis=(1, 3))
    density = gaussian_filter(mass, sigma=.75)
    if density.max() > 0 and duration > 0:
        return density / density.max() * min(1., duration / .2)
    return np.zeros_like(density)


def key_bias(density, arm, merge_size, device):
    height, width = density.shape
    if arm == 'uniform':
        density = np.zeros_like(density)
    elif arm == 'shifted':
        density = np.roll(density, (height // 2, width // 2), axis=(0, 1))
    elif arm != 'aligned':
        raise ValueError(arm)
    coordinates = get_vision_position_ids(torch.tensor([[1, height, width]]), merge_size)
    raster = torch.from_numpy(np.log1p(density))
    return raster[coordinates[:, 0], coordinates[:, 1]].to(device)


def biased_attention(module, hidden_states, cu_seqlens, position_embeddings, *, bias, full_index, calls, **kwargs):
    # Split packed images exactly as the native vision attention does. The mask
    # broadcasts over heads and queries so it acts only on the key position.
    lengths = cu_seqlens.diff().tolist()
    if ((full_index is None and len(lengths) != 1) or (full_index is not None and len(lengths) % 2)
            or any(n != bias.numel() for n in lengths)):
        raise ValueError(f'Unexpected full/detail patch layout: {lengths}')
    n = hidden_states.shape[0]
    q, k, v = module.qkv(hidden_states).reshape(n, 3, module.num_heads, -1).unbind(1)
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    bias = bias.to(q.dtype)
    masks = (bias, torch.zeros_like(bias)) if full_index == 0 else (torch.zeros_like(bias), bias)
    if full_index is None:
        masks = (bias,)
    outputs = []
    for i, (qi, ki, vi) in enumerate(zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)):
        out = scaled_dot_product_attention(qi.transpose(0,1)[None], ki.transpose(0,1)[None],
                                           vi.transpose(0,1)[None], attn_mask=masks[i % len(masks)][None,None,None,:],
                                           scale=module.scaling, dropout_p=0., is_causal=False)
        outputs.append(out[0].transpose(0,1).reshape(lengths[i], -1))
    calls.append(len(lengths))
    return module.proj(torch.cat(outputs, dim=0))


@contextmanager
def encode(visual, bias, full_index, *, receipts):
    calls = []
    with ExitStack() as stack:
        for block in visual.blocks[-4:]:
            attention = block.attn
            stack.enter_context(patch.object(attention, 'forward', partial(biased_attention, attention,
                                             full_index=full_index, bias=bias, calls=calls)))
        yield
    if calls:
        assert len(calls) % 4 == 0
        receipts.append(dict(full_image_index=full_index, image_counts=calls))


def run_arm(runner, qwen, event, m, pid, panel, frame, native, load_pair, heat, density, arm):
    visual = runner.model.model.visual
    receipts = []
    bias = key_bias(density, arm, visual.spatial_merge_size, next(visual.parameters()).device)
    encoding = partial(encode, visual, bias, receipts=receipts)
    eid = event['id']
    pair = load_pair(eid, panel, frame)
    prompt = target_text(event,m)
    with encoding(0):
        points, raw = generate(runner, qwen, {pid:pair}, prompt + POINT_TASK, embedded_point)
    point = points[pid]
    original = dict(status='invalid_point')
    if point is not None:
        with encoding(0):
            score = binary_support(runner, qwen, [mark(pair,point)], prompt + POINT_CHECK)[0]
        original = dict(status='point', x_norm=point[0], y_norm=point[1], visual=score)
    trace = dict(anchor=pid, schedule=[], views=[pid], candidates={pid:original})
    detail = refine(runner,qwen,event,m,trace,native,{pid:panel},{pid:frame},load_pair=load_pair,encoding=encoding)
    for c in detail['candidates']:
        g = candidate_gaze(c['point'],heat,frame,panel)
        # Within one frozen frame the speech term is common to every point.
        c.update(gaze_mass=g, fused=c['visual'] + gaze_term(g))
    assert len(receipts) >= 3 and all(len(c['image_counts']) == 4 for c in receipts)
    return dict(panel_id=pid, direct_raw=raw[pid], detailed=detail, receipts=receipts,
                bias_min=float(bias.min()), bias_max=float(bias.max()), gt_used=False)


def main():
    runner,qwen = load_model()
    for rep in (False,True):
        group,_,_ = split_config(rep)
        split = 'replication' if rep else 'original'
        rows = ff.study.read_csv(PRIOR/split/'evaluation/reparsed_fused_episodes/predictions.csv')
        frozen = {r['scene']+'_'+r['row_index']: json.loads(r['parsed_json'])['referents'] for r in rows}
        for eid in group.ids:
            event = event_data(eid)
            mentions = READ(ROOT/'language'/f'{eid}.json')['mentions']
            panels = {p['panel_id']:p for p in event['panels']}
            inputs = group.evidence/'inputs'/eid
            frames = {f['panel_id']:f for f in READ(inputs/'evidence.json')['frames']}
            assert list(frames) == list(panels)
            with np.load(inputs/'density.npz') as data:
                heats = dict(zip(frames, data['heat'], strict=True))
            pending = [(m,p) for m,p in zip(mentions,frozen[eid],strict=True)
                       if not (OUT/'calls'/eid/f"{m['mention_id']}.json").exists()]
            if not pending:
                continue
            with tempfile.TemporaryDirectory() as tmp:
                native = native_frames(event, {p['panel_id'] for _,p in pending}, Path(tmp))
                for m,p in pending:
                    mid,pid = m['mention_id'],p['panel_id']
                    assert m['text']==p['mention'] and mid==p['mention_id']
                    root = ROOT if (ROOT/'zoom'/eid/f'{pid}.png').exists() else ROOT/'window_control'
                    load_pair = partial(views,root=root)
                    density = patch_density(heats[pid],frames[pid]['supported_duration'])
                    arms = {}
                    for arm in ARMS:
                        if arm != 'uniform' and not density.any():
                            arms[arm] = dict(reused='uniform')
                        else:
                            arms[arm] = run_arm(runner,qwen,event,m,pid,panels[pid],frames[pid],native,load_pair,
                                               heats[pid],density,arm)
                    save(OUT/'calls'/eid/f'{mid}.json',dict(arms=arms, panel_id=pid, archived=p,
                         heat_active=bool(density.any()), video_time=panels[pid]['video_time'],
                         heat_duration=frames[pid]['supported_duration'], source_frame=panels[pid]['source_frame_index']))
            print(eid, len(pending), flush=True)


if __name__=='__main__':
    main()
