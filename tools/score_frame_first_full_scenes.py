"""Tune the selector on Scenes 1/2, verify on Scene 4, and report paired Point@100."""
from collections import Counter
from itertools import product
import hashlib
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

from tools.audit_synced_panel_grounding import identity
from tools.run_frame_first_full_scenes import ROOT, SCENES, choose_prediction, ff, study


TRAIN = ('scene1', 'scene2')
HOLDOUT = SCENES[2:]
GROUPS = {'Scene 1': TRAIN[:1], 'Scene 2': TRAIN[1:], 'Scene 4': HOLDOUT, '全量': SCENES}
MODES = ('first', 'retry', 'confirm_three', 'optimized')
CONTROLS = ('latest_valid', 'random_valid')
PARAMS = SimpleNamespace(panel_width=512, panel_height=384, columns=3, gutter=12,
                         label_height=34, coordinate_mode='panel')


def optimized_choice(occ, config):
    alpha, min_hits, margin = config
    points = [a for a in occ['attempts'] if a['status'] == 'point']
    if len(points) < 2:
        return choose_prediction(occ, 'retry')

    def evidence(a):
        gaze = a['support']['gaze']
        if not gaze['in_frame']:
            return 0.
        left, top, right, bottom = a['box']
        return (gaze['inside'] + 1) / (gaze['in_frame'] + 2) - alpha * (right-left) * (bottom-top)

    first = points[0]
    eligible = [a for a in points if a['support']['gaze']['inside'] >= min_hits]
    best = max(eligible, key=evidence, default=first)
    return best if evidence(best) - evidence(first) >= margin else first


def prediction_row(event, rec, points):
    refs = [dict(mention=o['mention'], mention_id=o['mention_id'], panel_id=p['panel_id'],
                 x_norm=p['x_norm'], y_norm=p['y_norm']) for o, p in zip(rec['occurrences'], points, strict=True)]
    return dict(scene=event['scene'], row_index=event['row_index'], event_id=event['event_id'],
                instruction=event['instruction'], parse_ok='false' if rec.get('language_error') else 'true',
                error_message=rec.get('language_error') or '', prediction_count=len(refs),
                parsed_json=json.dumps({'referents': refs}, ensure_ascii=False))


def read_event(seed):
    event = ff.read_json(ROOT/'prepared'/(seed['id']+'.json'))
    rec = ff.read_json(ROOT/'events'/(seed['id']+'.json'))
    if (event['event_id'], rec['instruction'], rec['event']) != (seed['event_id'], seed['instruction'], seed['id']):
        raise ValueError(f"Input or prediction identity mismatch for {seed['id']}")
    if [m['mention_id'] for m in rec['mentions']] != [o['mention_id'] for o in rec['occurrences']]:
        raise ValueError(f"Occurrence coverage differs for {seed['id']}")
    for occ in rec['occurrences']:
        if occ['ranked'] != [a['panel_id'] for a in occ['attempts']]:
            raise ValueError(f"Candidate order differs for {seed['id']}")
        if choose_prediction(occ, 'confirm_three')['panel_id'] != occ['selected_panel_id']:
            raise ValueError(f"Frozen and replayed selection differ for {seed['id']}")
    return event, rec


def metrics(rows, scenes):
    return ff.point100_totals([r for r in rows if r['scene'] in scenes])


def tune(seeds, gt, grid, evaluator):
    configs = list(product(grid['area_penalty'], grid['minimum_in_box_hits'], grid['switch_margin']))
    totals = Counter()
    denominators = Counter()
    for seed in seeds:
        if seed['scene_key'] not in TRAIN:
            continue
        event, rec = read_event(seed)
        rows = ff.build_projected_manifest([event], gt)
        layout = evaluator.build_layout(rows, PARAMS)
        targets = evaluator.gt_points(rows, layout, PARAMS)
        cache = {}
        for config in configs:
            choices = [optimized_choice(o, config) for o in rec['occurrences']]
            key = tuple(a['panel_id'] for a in choices)
            if key not in cache:
                predictions = evaluator.parse_predictions(prediction_row(event, rec, choices))
                cache[key] = evaluator.greedy_point_match(predictions, targets, layout, PARAMS, 100, False)[:3]
            tp, fp, fn = cache[key]
            totals[config] += 2 * tp
            denominators[config] += 2 * tp + fp + fn
    scores = {c: totals[c]/max(1, denominators[c]) for c in configs}
    # Ties favor one gaze hit and an area penalty of one, then the smallest switch margin.
    best = min(configs, key=lambda c: (-scores[c], c[1] != 1, abs(c[0]-1.), c[2]))
    return dict(config=best, train_f1=scores[best], train_events=sum(s['scene_key'] in TRAIN for s in seeds),
                grid=[dict(config=c, train_f1=scores[c]) for c in configs])


def distances(points, projections, target):
    result = {}
    for a in points:
        gt = projections.get((a['panel_id'], target))
        if gt and a['status'] == 'point':
            result[a['panel_id']] = math.hypot((a['x_norm']-gt['gt_u_norm'])*gt['image_width'],
                                              (a['y_norm']-gt['gt_v_norm'])*gt['image_height'])
    return result


def evaluate(seeds, gt, config, out, evaluator):
    modes = MODES + CONTROLS
    mode_rows = {m: [] for m in modes}
    audits, manifest, health = [], [], Counter()
    for seed in seeds:
        event, rec = read_event(seed)
        mrows = ff.build_projected_manifest([event], gt)
        manifest.extend(mrows)
        targets = evaluator.gt_points(mrows, evaluator.build_layout(mrows, PARAMS), PARAMS)
        projections = {(t['panel_id'], t['referent']): t for t in targets}
        labels = identity(rec['mentions'], [t['id'] for t in gt[event['id']]])
        choices = {m: [] for m in modes}
        health['candidate_frames'] += event['prepare_health']['candidate_frames']
        health['synchronized_frames'] += len(event['panels'])
        health['language_failures'] += bool(rec.get('language_error'))
        for occ in rec['occurrences']:
            selected = {m: choose_prediction(occ, m) for m in MODES[:-1]}
            selected['optimized'] = optimized_choice(occ, config)
            valid = [a for a in occ['attempts'] if a['status'] == 'point']
            seeded = lambda a: hashlib.sha256(
                f"20261124:{event['id']}:{occ['mention_id']}:{a['panel_id']}".encode()).digest()
            selected['random_valid'] = min(valid, key=seeded, default=selected['retry'])
            selected['latest_valid'] = max(valid, key=lambda a: a['panel_id'], default=selected['retry'])
            target = labels.get(occ['mention_id'])
            distance = distances(occ['attempts'], projections, target)
            hits = [p for p, d in distance.items() if d <= 100]
            audit = dict(event=event['id'], scene=event['scene'], mention_id=occ['mention_id'],
                         mention=occ['mention'], target=target, model_ranked_count=occ['model_ranked_count'],
                         ranked=occ['ranked'], candidate_own_hits=hits)
            for mode, choice in selected.items():
                choices[mode].append(choice)
                panel = choice['panel_id']
                audit[mode] = dict(panel=panel, valid=choice['status']=='point', own_hit=panel in hits,
                                   own_distance=distance.get(panel))
            audits.append(audit)
        for m in modes:
            mode_rows[m].append(prediction_row(event, rec, choices[m]))
    manifest_path = out/'evaluation/projected_gt_manifest.csv'
    study.write_csv(manifest_path, manifest, list(manifest[0]))
    del manifest
    detail = {}
    for m in modes:
        folder = out/'evaluation'/m
        path = folder/'predictions.csv'
        study.write_csv(path, mode_rows[m], study.CSV_COLUMNS)
        subprocess.run([sys.executable, str(ff.EVALUATOR), '--manifest', str(manifest_path),
                        '--pred_csv', str(path), '--coordinate_mode', 'panel', '--output_dir', str(folder)], check=True)
        detail[m] = study.read_csv(folder/'2d_eval_detail.csv')
        if [(r['scene'], int(r['row_index'])) for r in detail[m]] != [(s['scene_key'], s['row_index']) for s in seeds]:
            raise ValueError(f'Official evaluator coverage or ordering differs for {m}')
    ff.save_json(out/'evaluation/occurrences.json', audits)
    return detail, audits, health


def paired(before, after, scenes):
    rows = [(a,b) for a,b in zip(before, after, strict=True) if a['scene'] in scenes]
    if not rows:
        return {}
    delta = np.array([int(b['point_tp_100']) - int(a['point_tp_100']) for a,b in rows])
    rng = np.random.default_rng(20261124)
    groups = []
    for scene in scenes:
        group = [(a,b) for a,b in rows if a['scene']==scene]
        if group:
            groups.append(np.array([[int(r['point_'+k+'_100']) for r in (a,b) for k in ('tp','fp','fn')]
                                    for a,b in group]))
    samples = []
    for _ in range(80):
        counts = sum(g[rng.integers(len(g), size=(250,len(g)))].sum(axis=1) for g in groups)
        rates = [2*tp/np.maximum(1,2*tp+fp+fn) for tp,fp,fn in (counts[:,:3].T, counts[:,3:].T)]
        samples.extend(100*(rates[1]-rates[0]))
    return dict(delta_pp=100*(metrics(after, scenes)['f1']-metrics(before, scenes)['f1']),
                ci_pp=np.quantile(samples,[.025,.975]).tolist(), better=int((delta>0).sum()), worse=int((delta<0).sum()))


def attribution(audits, before, after, scenes):
    result = Counter()
    for row in audits:
        if row['scene'] not in scenes:
            continue
        a, b = row[before], row[after]
        result['occurrences'] += 1
        result['ranked_P01'] += bool(row['ranked'] and row['ranked'][0]=='P01')
        result['P01_before'] += a['panel']=='P01'
        result['P01_after'] += b['panel']=='P01'
        result['valid_before'] += a['valid']
        result['valid_after'] += b['valid']
        result['model_ranked_under_three'] += row['model_ranked_count'] < 3
        result['switched'] += a['panel'] != b['panel']
        if a['panel'] != b['panel'] and b['panel']:
            result['switched_to_temporal_fill'] += row['ranked'].index(b['panel']) >= row['model_ranked_count']
        result['later'] += bool(a['panel'] and b['panel'] and b['panel'] > a['panel'])
        if row['target']:
            result['unique'] += 1
            result['own_before'] += a['own_hit']
            result['own_after'] += b['own_hit']
            result['recovered'] += b['own_hit'] and not a['own_hit']
            result['lost'] += a['own_hit'] and not b['own_hit']
            result['any_candidate_hit'] += bool(row['candidate_own_hits'])
            result['later_opportunity'] += bool(not a['own_hit'] and a['panel'] and any(p>a['panel'] for p in row['candidate_own_hits']))
    return dict(result)


def report(summary, path):
    names = {'first':'只用首选帧','retry':'首个有效点','confirm_three':'当前三帧注视重排','optimized':'调参后三帧重排'}
    lines = ['# Scene 1、2、4 全量多帧二维定位', '',
             f"共 {summary['events']} 条交互，Qwen3-VL-8B 为每处指代排序最多 56 个同步视图，检查前三个候选并先框后点。"
             '原始视频中的 P01 与模型的首选候选分别统计。Point@100 F1 按源图像中距标注锚点投影 100 像素以内的集合匹配计算。', '',
             '| 场景 | 交互 | 只用首选帧 F1 | 首个有效点 F1 | 当前三帧 F1 | 调参后三帧 F1 | 调参后 TP / FP / FN |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for group, metrics_by_mode in summary['groups'].items():
        o = metrics_by_mode['optimized']
        scores = ' | '.join(f"{metrics_by_mode[m]['f1']:.2%}" for m in names)
        lines.append(f"| {group} | {o['events']} | {scores} | {o['tp']} / {o['fp']} / {o['fn']} |")
    area, hits, margin = summary['selection']['config']
    lines += ['', '## 选帧收益与验证', '',
              f'在 Scene 1/2 的 1,600 条上按集合 F1 选取面积惩罚 {area:g}，最低框内注视数 {hits}，'
              f'换帧分差 {margin:g}。Scene 4 的四个房间共 800 条，仅用于检验所选配置。']
    for comparison, sets in summary['paired'].items():
        for group in ('全量','Scene 4'):
            x, a = sets[group]['performance'], sets[group]['attribution']
            lines += ['',f"{comparison}，{group}的 F1 变化为 {x['delta_pp']:+.2f} 个百分点，分层配对重采样 95% 区间 "
                      f"[{x['ci_pp'][0]:+.2f}, {x['ci_pp'][1]:+.2f}]。{x['better']} 条交互多命中目标，{x['worse']} 条少命中。"
                      f"{a['occurrences']} 处指代中有 {a['switched']} 处换帧，其中 {a['later']} 处换到更晚时刻。"
                      f"P01 选择由 {a['P01_before']} 变为 {a['P01_after']}，有效点由 {a['valid_before']} 变为 {a['valid_after']}。"
                      f"{a.get('unique',0)} 处唯一可对应标注的指代中，自身命中由 {a.get('own_before',0)} 变为 {a.get('own_after',0)}，"
                      f"挽回 {a.get('recovered',0)} 处、丢失 {a.get('lost',0)} 处。三帧中至少一帧自身命中的共有 {a.get('any_candidate_hit',0)} 处。"]
    baseline = summary['paired']['当前三帧相对首个有效点']['全量']['attribution']
    lines += ['', f"模型为 {baseline['model_ranked_under_three']} / {baseline['occurrences']} 处指代返回不足三帧，"
              f"这些指代沿用时间间隔补帧。三帧重排相对原重试改选了 {baseline['switched']} 次，"
              f"其中 {baseline.get('switched_to_temporal_fill',0)} 次选中了补入的帧。"]
    if 'controls' in summary:
        lines += ['', '作为选帧对照，同一候选池也分别尝试了永远取最晚有效点、用固定种子均匀取一个有效点。'
                  ' 保留时间顺序和注视重排各自的效果可在下表直接比较。', '',
                  '| 场景 | 最晚有效点 F1 | 随机有效点 F1 | 当前三帧注视重排 F1 |',
                  '|---|---:|---:|---:|']
        for g, controls in summary['controls'].items():
            lines.append(f"| {g} | {controls['latest_valid']['f1']:.2%} | {controls['random_valid']['f1']:.2%} | "
                         f"{summary['groups'][g]['confirm_three']['f1']:.2%} |")
    if 'opening_review' in summary:
        opening = summary['opening_review']
        lines += ['', f"按三个场景各抽 8 条，逐张查看截取窗口的 P01。{opening['visible_scene']} / {opening['count']} 张已显示场景，"
                  f"{opening['visible_loading_screens']} 张仍处于加载画面。同 24 条的原始录像第零帧中，"
                  f"{opening['source_loading_screens']} 张是 Unity 加载页。具体目标是否可辨认仍取决于指代和视角。"
                  ' [原始第零帧与输入 P01 对照](../../experiments/frame_first_full_scenes_20261124/source_vs_candidate.jpg)']
    if 'known_prior_overlap' in summary:
        overlap = summary['known_prior_overlap']
        lines += ['', f"本轮在参数选择时留出 Scene 4。剔除先前 24 条扩样和 10 条开发清单中已知重叠的 "
                  f"{overlap['excluded']} 条后，Scene 4 的三帧原规则 F1 为 {overlap['confirm_three']['f1']:.2%}，"
                  f"所选配置为 {overlap['optimized']['f1']:.2%}。"]
    health = summary['health']
    lines += ['', f"实际提取 {health['candidate_frames']:,} 帧，其中 {health['synchronized_frames']:,} 帧有配套的姿态和传感器观测。"
              f"指代解析失败 {health['language_failures']} 条。这些交互均保留在评估清单中。唯一指代审计覆盖可按名称匹配的子集，跨场景验证仅覆盖本次所选场景。",
              '', '[指标与配对区间](../../experiments/frame_first_full_scenes_20261124/summary.json) · '
              '[逐指代候选与命中](../../experiments/frame_first_full_scenes_20261124/evaluation/occurrences.json)']
    tmp = path.with_suffix('.tmp')
    tmp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    tmp.replace(path)


def score():
    spec = ff.read_json(ROOT/'protocol.json')
    seeds = spec['events']
    if len(seeds) != 2400 or any(not (ROOT/'events'/(s['id']+'.json')).is_file() for s in seeds):
        raise ValueError('Full cohort has pending predictions')
    gt = {f"{r['scene']}_{int(r['row_index'])}":json.loads(r['gt_points_json']) for r in study.read_csv(ff.GT_SOURCE)}
    evaluator = study.load_module('full_scenes_official_evaluator', ff.EVALUATOR)
    selection = tune(seeds, gt, spec['optimization_grid'], evaluator)
    ff.save_json(ROOT/'selection_before_holdout.json', selection)
    detail, audits, health = evaluate(seeds, gt, selection['config'], ROOT, evaluator)
    if abs(metrics(detail['optimized'],TRAIN)['f1']-selection['train_f1']) > 1e-12:
        raise ValueError('Training replay differs from official evaluator')
    groups = {g:{m:metrics(detail[m],scenes) for m in MODES} for g,scenes in GROUPS.items()}
    changes = {}
    for a,b,label in [('retry','confirm_three','当前三帧相对首个有效点'),('confirm_three','optimized','调参相对当前三帧')]:
        changes[label] = {g:dict(performance=paired(detail[a],detail[b],scenes),
                                 attribution=attribution(audits,a,b,scenes)) for g,scenes in GROUPS.items()}
    summary = dict(events=len(seeds), groups=groups, selection=selection, paired=changes, health=dict(health),
                   by_partition={s:{m:metrics(detail[m],(s,)) for m in MODES} for s in SCENES})
    summary['controls'] = {g:{m:metrics(detail[m], scenes) for m in CONTROLS} for g,scenes in GROUPS.items()}
    from tools.run_frame_first_fixed_points import SEED_MANIFEST
    prior = set()
    for path, field in [(SEED_MANIFEST,'events'),(ROOT.parent/'frame_first_expansion24_20261124/protocol.json','seeds')]:
        if path.is_file():
            prior.update(s['id'] for s in ff.read_json(path)[field])
    strict = {m:[r for r in detail[m] if r['scene'] in HOLDOUT and f"{r['scene']}_{r['row_index']}" not in prior] for m in MODES}
    summary['known_prior_overlap'] = {'excluded':groups['Scene 4']['optimized']['events']-len(strict['optimized']),
                                      **{m:ff.point100_totals(rows) for m,rows in strict.items()}}
    if (ROOT/'opening_audit.json').is_file():
        review = ff.read_json(ROOT/'opening_audit.json')
        summary['opening_review'] = {k:review[k] for k in ('count','visible_scene','visible_loading_screens','source_loading_screens')}
    ff.save_json(ROOT/'summary.json', summary)
    report(summary, study.ROOT/'docs/FRAME_FIRST_FULL_SCENES_20261124_zh.md')


if __name__ == '__main__':
    score()
