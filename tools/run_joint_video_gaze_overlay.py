"""Show the synchronized gaze and hand hits on the labeled 56-frame video."""
from pathlib import Path

from PIL import Image, ImageDraw

from tools import run_frame_first_joint_multiframe as joint


OUT = joint.ROOT.parent / 'frame_first_joint_multiframe_visual_cues_20261125'
LEGEND = 'The cyan ring marks gaze. The orange ring marks the right index finger ray hit.\n'


def draw_hit(draw, image_size, uv, color):
    if uv is None:
        return
    x, y = (round(v * (size - 1)) for v, size in zip(uv, image_size))
    draw.ellipse((x-7, y-7, x+7, y+7), outline='black', width=3)
    draw.ellipse((x-6, y-6, x+6, y+6), outline=color, width=2)


def run():
    parent = joint.ROOT
    previous_prompt = joint.joint_prompt
    original = joint.read(parent / 'protocol.json')

    def cue_panels(seed, prepared):
        panels = []
        for panel, sha in zip(sorted(prepared['panels'], key=lambda p:p['video_time']),
                              original['labeled_panel_sha256'][seed['id']], strict=True):
            labeled = parent / 'inputs' / seed['id'] / (panel['panel_id'] + '.png')
            if joint.ff.study.sha_file(labeled) != sha:
                raise ValueError(f'Changed frame {labeled}')
            target = OUT / 'inputs' / seed['id'] / labeled.name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(labeled) as image:
                    draw = ImageDraw.Draw(image)
                    draw_hit(draw, image.size, panel['gaze'].get('uv'), 'cyan')
                    draw_hit(draw, image.size, panel['hand'].get('uv'), 'orange')
                    image.save(target)
            panels.append(dict(panel, source_rgb_sha256=panel['rgb_sha256'],
                               frame_path=str(target), rgb_sha256=joint.ff.study.sha_file(target)))
        return panels

    def freeze():
        spec = dict(original)
        spec['input_contract'] += ' and color-coded gaze and hand hits'
        spec['prompt_legend'] = LEGEND
        spec['source_sha256'] = dict(spec['source_sha256'], **{str(Path(__file__).resolve()): joint.ff.study.sha_file(Path(__file__).resolve())})
        spec['labeled_panel_sha256'] = {}
        for seed in spec['events']:
            event = joint.read(joint.SOURCE/'prepared'/f"{seed['id']}.json")
            spec['labeled_panel_sha256'][seed['id']] = [p['rgb_sha256'] for p in cue_panels(seed,event)]
        path=OUT/'protocol.json'
        if path.exists() and joint.read(path)!=spec:
            raise ValueError('Visual cue protocol differs from the frozen run')
        joint.save(path,spec)

    joint.ROOT=OUT
    joint.labeled_panels=cue_panels
    joint.joint_prompt=lambda event, panels: LEGEND+previous_prompt(event,panels)
    joint.freeze=freeze
    joint.infer()
    joint.score()


if __name__=='__main__':
    run()
