"""Evaluate the frozen candidate variants on the next two events per scene partition."""
from collections import defaultdict
import hashlib

from PIL import Image, ImageDraw

from MultiAgent.regions import SceneRegionSegmenter
from tools import run_frame_first_joint_multiframe as joint
from tools import run_joint_multiframe_visual_prompt as cue
from tools import run_restored_multiframe_grounding as baseline
from tools.frame_first_temporal_evidence import READ, event_data, event_ids, prepare, save
from tools.prepare_region_proposal_iteration import ROOT, native_views, prepare_sam
from tools.run_region_proposal_iteration import PATHS, MODES, infer


HOLDOUT = ROOT / 'holdout12'


def freeze():
    partitions = defaultdict(list)
    for item in READ(joint.SOURCE / 'protocol.json')['events']:
        partitions[item['scene_key']].append(item['id'])
    ids = []
    for scene in sorted(partitions):
        ranked = sorted(partitions[scene], key=lambda eid: hashlib.sha256(f'{joint.SAMPLE_SEED}:{eid}'.encode()).digest())
        assert set(ranked[:6]).issubset(event_ids())
        ids.extend(ranked[6:8])
    assert len(ids) == 12 and not set(ids).intersection(event_ids())
    contract = {'seed': joint.SAMPLE_SEED, 'per_partition_indices': [6, 7], 'events': ids,
                'global_frames': 56, 'backup_views': 8, 'max_retries': 2, 'routes': PATHS, 'modes': MODES}
    path = HOLDOUT / 'protocol.json'
    if path.exists():
        previous = READ(path)
        assert previous['events'] == ids and previous['routes'] == list(PATHS) and previous['modes'] == list(MODES)
    else:
        save(path, contract)
    return ids


def marked_inputs(event, template, out=HOLDOUT):
    eid = event['id']
    frames = []
    for panel in joint.labeled_panels({'id': eid}, event, out=out/'labels'):
        path = out/'overlays'/eid/(panel['panel_id']+'.png')
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(panel['frame_path']) as image:
                draw = ImageDraw.Draw(image)
                cue.draw_hit(draw, image.size, panel['gaze']['uv'], 'cyan')
                cue.draw_hit(draw, image.size, panel['hand']['uv'], 'orange')
                image.save(path)
        frames.append(dict(panel, frame_path=str(path), rgb_sha256=joint.ff.study.sha_file(path)))
    prompt = cue.LEGEND + cue.table_prompt(event, event['panels'], event['mentions'], template)
    return frames, prompt, None


def main():
    ids = freeze()
    evidence, restored = HOLDOUT/'evidence', HOLDOUT/'restored'
    prepare(ids, evidence)
    example = READ(joint.PREVIOUS_SAMPLE/'events/scene1_55.json')
    template = READ(joint.PREVIOUS_SAMPLE/'calls'/(example['joint_call']+'.json'))['prompt'].splitlines()
    runner, qwen = joint.model()
    segmenter = SceneRegionSegmenter()
    for i, eid in enumerate(ids, 1):
        event = event_data(eid)
        if (HOLDOUT/'events'/(eid+'.json')).is_file():
            continue
        inputs = marked_inputs(event, template)
        baseline.primary(runner, qwen, event, out=restored, inputs=inputs)
        recovered = baseline.recover_event(runner, qwen, segmenter.sam, segmenter.sam_processor, event,
                                           root=restored, previous=evidence, marked=inputs[0])
        traces = recovered['traces']
        if traces:
            native_views(event, traces, HOLDOUT, evidence)
            prepare_sam(event, traces, segmenter, HOLDOUT, restored, evidence)
        infer(runner, qwen, event, HOLDOUT, restored, evidence)
        print('HOLDOUT', i, eid, len(traces), flush=True)


if __name__ == '__main__':
    main()
