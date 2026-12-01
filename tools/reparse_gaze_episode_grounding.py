"""Run a text-only instruction decomposition before gaze-episode allocation."""
from functools import partial
import re

import numpy as np

from tools.frame_first_temporal_evidence import READ, event_data, save, word_intervals
from tools.iterate_qwen30b_frame_selection import split_config
from tools.prepare_region_proposal_iteration import native_views
from tools.run_gaze_episode_grounding import OUT, allocate
from tools.run_mention_temporal_retry import process, views
from tools.run_qwen30b_gaze_crop import baseline, load_model
from tools.run_synced_panel_grounding import decode, generation_limits

ROOT = OUT/'reparsed'


def parse(runner, qwen, event, *, root=ROOT, reuse=True):
    path = root/'language'/f"{event['id']}.json"
    if reuse and path.exists():
        return READ(path)['mentions']
    instruction = event['instruction']
    prompt = ('List the referring expressions for things, parts, and places in this instruction, in '
              'order of occurrence. Copy each noun phrase or referring pronoun verbatim. Keep the '
              'determiner and modifiers with the noun. Give a separate phrase for a spatial landmark '
              'when it is separately named. Include each occurrence of a repeated reference. '
              'Return a JSON array of strings.\nInstruction: ' + instruction)
    chat = runner.processor.apply_chat_template([dict(role='user', content=prompt)], tokenize=False,
                                                add_generation_prompt=True)
    inputs = qwen.move_batch_to_device(runner.processor(text=[chat], return_tensors='pt'), runner.device)
    with runner.runtime.torch.inference_mode():
        generated = runner.model.generate(**inputs, do_sample=False, **generation_limits(runner.model, None))
    raw = qwen.decode_response(runner.processor, qwen.trim_generated_ids(inputs, generated)).strip()
    phrases = decode(raw)
    if not isinstance(phrases, list) or not all(isinstance(p, str) and p for p in phrases):
        raise ValueError((event['id'], raw))
    mentions, skipped = [], []
    cursor = 0
    normalized = instruction.lower().replace('’', "'")
    for phrase in phrases:
        literal = re.escape(phrase.lower().replace('’', "'"))
        match = re.compile(r'(?<!\w)' + literal + r'(?!\w)').search(normalized, cursor)
        if match is None:
            skipped.append(phrase)
            continue
        start, cursor = match.span()
        mentions.append(dict(mention_id=f'm{len(mentions)}', text=instruction[start:cursor], span=[start, cursor]))
    save(path, dict(prompt=prompt, raw=raw, mentions=mentions, unmatched_phrases=skipped))
    return mentions


def main():
    runner, qwen = load_model()
    for rep in (False, True):
        cohort, _, _ = split_config(rep)
        for eid in cohort.ids:
            event = event_data(eid)
            old_mentions = event['mentions']
            event['mentions'] = parse(runner, qwen, event)
            evidence = baseline.corrected_evidence(eid, cohort.evidence)
            speech = evidence['speech']
            times = [p['video_time'] for p in event['panels']]
            aligned = word_intervals(event['instruction'], event['mentions'], speech['transcript'])
            for a in aligned.values():
                offset = speech['audio_to_video']
                span = [t+offset for t in a['audio_range']] if offset is not None and a['audio_range'] else None
                a['video_range'] = span if span and span[1] >= times[0] and span[0] <= times[-1] else None
            speech['mentions'] = aligned
            plan = allocate(event, evidence)
            save(ROOT/'allocation'/f'{eid}.json', plan)
            traces = plan['assignments']
            if not traces:
                continue
            native_views(event, traces, ROOT, cohort.evidence)
            frames = READ(ROOT/'zoom'/eid/'frames.json')
            panels = {p['panel_id']: p for p in event['panels']}
            with np.load(cohort.evidence/'inputs'/eid/'density.npz') as archive:
                heat = dict(zip(panels, archive['heat'], strict=True))
            for m in event['mentions']:
                mid = m['mention_id']
                dest = ROOT/'calls'/eid/f'{mid}.json'
                if dest.exists():
                    continue
                same = next((old for old in old_mentions if old['span'] == m['span']), None)
                old = READ(OUT/'calls'/eid/f"{same['mention_id']}.json") if same else None
                if old and all(old[k] == traces[mid][k] for k in ('speech','window','views')):
                    result = dict(old, mention_id=mid, reused_from=same['mention_id'])
                    for c in result['candidates'].values():
                        c['mention_id'] = mid
                else:
                    result = process(runner, qwen, event, m, traces[mid], evidence, heat, panels, frames,
                                     load_views=partial(views, root=ROOT), refine_count=None)
                save(dest, result)
            print(eid, len(old_mentions), len(event['mentions']), flush=True)


if __name__ == '__main__':
    main()
