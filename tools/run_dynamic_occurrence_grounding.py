#!/usr/bin/env python3
"""Language-first, occurrence-preserving grounding on variable real-time panels.

No coordinate de-duplication, forced panel assignment, or GT candidate tables.
Every occurrence is independently grounded; identity links remain hypotheses.
"""
import argparse
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from MultiAgent.projected2d_attention_study import save_json, sha_file
from MultiAgent.visual_input_trace import tensor_record
from MultiAgent.referent_rgb_selection import temporal_search
from tools import iterate_original2d_visual as study

PRIOR = study.ROOT / '.local-sync/referent_rgb_expansion32_20261109_repaired/manifest.json'
LANGUAGE_FIELDS = ('mention_id', 'text', 'span', 'object_type', 'kind', 'role', 'component',
                   'parent_text', 'anchor_text', 'coreference_id', 'coreference_note', 'relation')
PRONOUN = re.compile(r'\b(it|its|they|them|their|he|she|him|her|his|here|there)\b', re.I)


def parse_json(text):
    value = text.strip().removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def validate_language(instruction, mentions):
    if not mentions or len({m['mention_id'] for m in mentions}) != len(mentions):
        raise ValueError('Missing language targets or duplicate occurrence IDs')
    for m in mentions:
        a, b = m['span']
        if instruction[a:b].casefold() != m['text'].casefold():
            raise ValueError('Expression does not match literal span: ' + m['text'])
    missing = [match.group() for match in PRONOUN.finditer(instruction)
               if not any(m['span'][0] <= match.start() and match.end() <= m['span'][1] for m in mentions)]
    if missing:
        raise ValueError('Unrepresented pronouns/deictics: ' + str(missing))


def plan_frames(frames, spec):
    """Grow a phase pool on time coverage and spatial gaze diversity, no GT."""
    lo, hi = spec['primary_range']
    local = [f for f in frames if lo <= f['time_seconds'] <= hi]
    empty = not local
    if empty:
        local = [min(frames, key=lambda f: abs(f['time_seconds'] - (lo + hi) / 2))]
    selected, reasons = {}, {}
    def add(frame, reason):
        selected[frame['frame_id']] = frame
        reasons.setdefault(frame['frame_id'], []).append(reason)
    for q in (.15, .5, .85):
        target = lo + (hi-lo)*q
        add(min(local, key=lambda f: abs(f['time_seconds']-target)), 'soft_phase_time_coverage')
    centers = []
    for frame in local:
        slots = frame['routing']['GAZE_RGB']['slots']
        supported = [s for s in slots if s['phase_support_seconds'] >= .1 and not s.get('fallback_reason')]
        if not supported:
            continue
        slot = supported[-1]
        x0, y0, x1, y1 = slot['bbox_source_xyxy']; w, h = frame['source_size']
        center = ((x0+x1)/(2*w), (y0+y1)/(2*h))
        if all(np.hypot(center[0]-x, center[1]-y) >= .15 for x,y in centers):
            add(frame, 'additional_supported_gaze_region'); centers.append(center)
    return sorted(selected.values(), key=lambda f:f['time_seconds']), {
        'range': [lo,hi], 'empty_soft_phase': empty, 'frame_reasons': reasons,
        'selection': 'phase quantile coverage plus distinct supported gaze-detail regions; no target labels'}


def prepare(out):
    out.mkdir(exist_ok=False)
    events = []
    for old in json.loads(PRIOR.read_text())['events']:
        mentions = [{k:m.get(k) for k in LANGUAGE_FIELDS} for m in old['referential']['mentions']]
        try:
            validate_language(old['instruction'], mentions); repair_language = False
        except (KeyError, TypeError, ValueError):
            repair_language = True
        frames = []
        for f in old['frames']:
            path = Path(f['source_path']); assert sha_file(path) == f['source_sha256']
            frames.append({k:copy.deepcopy(f[k]) for k in ('frame_id','time_seconds','source_path',
                'source_sha256','source_size','routing','geometry')})
        event = {'id':old['id'], 'scene':old['scene_key'], 'row_index':old['row_index'],
            'event_id':old['event_id'], 'instruction':old['instruction'], 'mentions':mentions,
            'language_needs_repair':repair_language, 'frames':frames,
            'temporal_search':copy.deepcopy(old['temporal_search']),
            'language_source':'Frozen instruction-only extraction; scene IDs/positions and candidate mappings stripped.'}
        events.append(event)
    save_json(out/'seed_manifest.json', {'events':events, 'source_sha256':sha_file(PRIOR),
        'selection_gt_used':False, 'frame_pool':'12 frozen full-event RGB frames per event; all eligible output frames',
        'source_note':'Language coreference is a hypothesis, never a rule to merge frame choices or coordinates.'})
    dependencies = [Path(__file__).resolve(), out/'seed_manifest.json',
        study.ROOT/'tools/run_original2d_temporal_collision.py',
        study.ROOT/'MultiAgent/visual_input_trace.py', study.ROOT/'MultiAgent/referent_rgb_selection.py',
        study.ROOT/'MultiAgent/temporal_focus.py', study.ROOT/'MultiAgent/preprocess.py',
        study.TRI/'exam2/run_qwen3vl_2d_point_grounding.py',
        study.TRI/'scripts/grounding/run_qwen3vl_local_keyframe_grounding.py',study.MODEL/'config.json']
    save_json(out/'protocol_lock.json', {'files':{str(p):sha_file(p) for p in dependencies}})
    print('PREPARED',len(events),'events',sum(e['language_needs_repair'] for e in events),'language repairs',flush=True)


def language_repair(runner,q,event,path):
    if path.exists():
        data=json.loads(path.read_text()); validate_language(event['instruction'],data['mentions']); return data['mentions']
    prompt=('Extract EVERY referring expression occurrence from this instruction, including actors, objects, parts, '
        'containers, destinations, spatial regions, and EVERY pronoun such as it/its/them. Repeated expressions '
        'are separate occurrences. Keep coreference as a hypothesis using shared coreference_id; for uncertain '
        'antecedents leave coreference_id null. Do not name dataset objects or infer visual locations. '
        'Return JSON only with mentions array. Each row: mention_id (m0,m1,...), text (exact literal expression), '
        'span ([start,end] character indices, end exclusive), object_type, kind (object|part|location|pronoun), '
        'role, coreference_id, anchor_text (literal antecedent or empty), component, parent_text. '
        'The span must match the expression exactly. Instruction:\n'+event['instruction'])
    messages=[{'role':'system','content':'You extract language references; you do not select visual instances.'},
              {'role':'user','content':prompt}]
    text=runner.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    inputs=runner.processor(text=[text],return_tensors='pt');record=tensor_record(inputs['input_ids'])
    inputs=q.move_batch_to_device(inputs,runner.device)
    with runner.runtime.torch.inference_mode():
        generated=runner.model.generate(**inputs,max_new_tokens=2048,do_sample=False,use_cache=True)
    raw=q.decode_response(runner.processor,q.trim_generated_ids(inputs,generated)).strip()
    parsed=parse_json(raw) or {}; mentions=parsed.get('mentions',[])
    # Derive spans from exact phrases, never guess target identity.
    seen={}
    for index,m in enumerate(mentions):
        phrase=m['text']; matches=list(re.finditer(re.escape(phrase),event['instruction'],re.I))
        occurrence=seen.get(phrase.casefold(),0); seen[phrase.casefold()]=occurrence+1
        if occurrence>=len(matches):raise ValueError('Nonliteral language repair')
        match=matches[occurrence]; m['span']=[match.start(),match.end()];m['mention_id']=f'm{index}'
    validate_language(event['instruction'],mentions)
    save_json(path,{'mentions':mentions,'raw_response':raw,'prompt':prompt,'input_ids':record})
    return mentions


def render(out,event,frame):
    folder=out/'images'/event['id'];folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(frame['frame_id']+'.jpg')
    slots=frame['routing']['GAZE_RGB']['slots']
    supported=[s for s in slots if s['phase_support_seconds']>=.1 and not s.get('fallback_reason')]
    slot=supported[-1] if supported else None
    with Image.open(frame['source_path']) as opened:
        img=opened.convert('RGB'); w,h=img.size
        bbox=slot['bbox_source_xyxy'] if slot else [0,0,w,h]
        normalized=[bbox[0]/w,bbox[1]/h,bbox[2]/w,bbox[3]/h]
        if not dest.exists():
            full=img.resize((448,448),Image.Resampling.LANCZOS)
            crop=img.crop(bbox).resize((448,448),Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',(896,448)); canvas.paste(full,(0,0));canvas.paste(crop,(448,0));canvas.save(dest,quality=94)
    return {'path':str(dest),'sha256':sha_file(dest)}, {
        'panel_id':frame['frame_id'],'image_role':'LEFT full RGB; RIGHT time-matched gaze-guided detail',
        'video_frame_time':str(frame['time_seconds']),'crop_bbox_norm':normalized,
        'attention_supported':bool(slot),'attention_fallback':'full RGB repeated when gaze support absent' if not slot else None,
        'source_frame_path':frame['source_path'],'source_sha256':frame['source_sha256']}


def validate_decision(decision,mention,metas):
    errors=[]; row=None
    if not isinstance(decision,dict):return None,['invalid_json']
    if decision.get('mention_id')!=mention['mention_id']:errors.append('wrong_occurrence_id')
    if decision.get('status') not in ('localized','uncertain','not_visible'):errors.append('invalid_status')
    point=decision.get('point'); fid=decision.get('frame_id'); meta=next((m for m in metas if m['panel_id']==fid),None)
    if decision.get('status')=='localized':
        if not meta:errors.append('unsupplied_frame')
        if not isinstance(point,dict) or point.get('space') not in ('full','detail'):errors.append('invalid_point_space')
        elif any(type(point.get(k)) not in (int,float) or not 0<=point[k]<=1 for k in ('x','y')):errors.append('invalid_coordinates')
        if not decision.get('visible_evidence'):errors.append('missing_visible_evidence')
        if not errors:
            x,y=point['x'],point['y']
            if point['space']=='detail':
                a,b,c,d=meta['crop_bbox_norm']; x,y=a+x*(c-a),b+y*(d-b)
            row={'mention':mention['text'],'mention_id':mention['mention_id'],'panel_id':fid,
                'x_norm':x,'y_norm':y,'raw_point':point,'video_time_seconds':float(meta['video_frame_time'])}
    elif point is not None:
        errors.append('unresolved_must_have_null_point')
    return row,errors


def infer(out):
    from tools.run_original2d_temporal_collision import ask
    study.check(out)
    wrapper=study.visual(); q=wrapper.load_qwen_module(study.TRI)
    runner=q.LocalQwen3VLRunner(str(study.MODEL),'bfloat16',False,1024,True,'image',1,None,None,'debug');runner.load()
    seed=json.loads((out/'seed_manifest.json').read_text()); frozen=[]
    for ei,event in enumerate(seed['events'],1):
        if event['language_needs_repair']:
            event['mentions']=language_repair(runner,q,event,out/'language'/f'{event["id"]}.json')
            event['temporal_search']=temporal_search({'instruction':event['instruction'],
                'frames':event['frames'],'mention_hints':event['mentions']})
        validate_language(event['instruction'],event['mentions'])
        results=[]; event_frame_ids=set()
        for m in event['mentions']:
            spec=event['temporal_search']['mentions'][m['mention_id']]
            selected,plan=plan_frames(event['frames'],spec)
            base={'instruction':event['instruction'],'current_expression':m,
                'other_occurrences':event['mentions'], 'action_context':spec['action_context'],
                'soft_phase_video_seconds':spec['primary_range'],
                'time_source':spec['time_source']}
            attempts=[]; accepted=None
            for stage in ('local','expanded'):
                frames=selected if stage=='local' else event['frames']
                if stage=='expanded' and len(frames)==len(selected):break
                rendered=[render(out,event,f) for f in frames]
                specs=[x[0] for x in rendered];metas=[x[1] for x in rendered]
                event_frame_ids.update(f['frame_id'] for f in frames)
                prompt=('Locate ONLY the exact CURRENT expression occurrence in the complete instruction. '
                    'Every supplied image is one REAL video time: LEFT half is the full RGB frame, RIGHT half is '
                    'a gaze-guided detail crop of THAT SAME frame. Frame IDs and times are captioned. '
                    'Different expressions are processed independently; the same frame and the same point are allowed '
                    'when they really refer to the same target. Never force different frames or points. '
                    'A pronoun is an explicit task: infer its antecedent from the complete language and visual evidence. '
                    'coreference_id and anchor_text are language-only hypotheses; if unsupported say uncertain. '
                    'Repeated occurrences may need different evidence times. Parts and placement regions are distinct '
                    'from their parent/placed objects. Locate the requested visible part/region itself. '
                    'Use gaze-guided details as noisy attention evidence, not a location to copy. '
                    'The phase window comes from clause order, NOT measured speech timing; compare all provided frames. '
                    'Do not invent the commanded action as already performed. '
                    'Choose ANY supplied real frame ID (including late times) and a point on the actual visible instance. '
                    'Point coordinates are 0..1 within the named HALF: space=full for LEFT image; detail for RIGHT. '
                    'Never use whole paired-canvas coordinates. If target/antecedent/region cannot be located reliably, '
                    'return uncertain or not_visible with point=null. '
                    'Return JSON with fields mention_id (EXACT current mention_id), status (localized|uncertain|not_visible), '
                    'frame_id (actual supplied ID or null), point (null OR object with space=full|detail and numerical x,y), '
                    'antecedent_mention_id (supported earlier mention_id or null), visible_evidence (short visual observation), '
                    'temporal_evidence (why this actual time supports THIS expression, or equivalent/missing evidence). '
                    'Do not copy coordinate examples; none are provided.\n'+json.dumps({**base,'stage':stage,
                        'supplied_frames':metas},ensure_ascii=False))
                path=out/'calls'/f'{event["id"]}_{m["mention_id"]}_{stage}.json'
                call=ask(runner,q,wrapper,specs,metas,prompt,path)
                decision=call['decision'];row,errors=validate_decision(decision,m,metas)
                attempt={'stage':stage,'path':str(path),'frame_ids':[f['frame_id'] for f in frames],
                    'decision':decision,'validation_errors':errors,'point':row}
                attempts.append(attempt)
                if row is not None and not errors:accepted=row;break
            results.append({'mention':m,'phase_spec':spec,'panel_plan':plan,'attempts':attempts,
                'prediction':accepted,'status':'localized' if accepted else 'unresolved'})
            print('OCCURRENCE',ei,'/32',event['id'],m['mention_id'],repr(m['text']),
                'initial_panels',len(selected),'attempts',len(attempts),'status',results[-1]['status'],flush=True)
        response={'event':event['id'],'instruction':event['instruction'],'occurrences':results,
            'distinct_panels_consumed':sorted(event_frame_ids), 'language_mentions':event['mentions'],
            'gt_used_in_inference':False,'coordinate_conflict_filtering':False}
        save_json(out/'responses'/f'{event["id"]}.json',response);frozen.append(event)
        save_json(out/'runtime_manifest.json',{'events':frozen,'status':'RUNNING' if ei<len(seed['events']) else 'COMPLETE'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();(prepare if a.stage=='prepare' else infer)(a.output.resolve())
