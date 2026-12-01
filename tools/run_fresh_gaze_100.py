"""Extend the 12-event end-to-end gaze benchmark to 100 stratified recordings."""
import argparse
from collections import Counter
from pathlib import Path

from tools import run_fresh_gaze_grounding as fresh
from tools.recover_gaze_clock import audit


PILOT = fresh.OUT
OUT = PILOT.with_name('fresh56_postselection_gaze_100')


def protocol():
    pilot = fresh.READ(PILOT/'protocol.json')['events']
    assert pilot == fresh.sample()
    events = fresh.sample(expanded=True)
    assert len(set(events)) == 100 and set(pilot) <= set(events)
    added = [eid for eid in events if eid not in pilot]
    events = pilot + added
    counts = Counter()
    for eid in events:
        obs = fresh.READ(fresh.SOURCE/'prepared'/(eid+'.json'))
        counts[obs['scene']+'/'+fresh.difficulty(obs)] += 1
    spec = dict(events=events, pilot=pilot, added=added, strata=dict(counts), seed=fresh.SEED,
                model='Qwen3-VL-30B-A3B-Instruct',frames=56,localization_size=896,
                methods=[*fresh.METHODS,*('integrated_'+arm for arm in fresh.ARMS),
                         *('video56_'+arm for arm in fresh.ARMS)])
    path = OUT/'protocol.json'
    if path.exists():
        assert fresh.READ(path) == spec
    else:
        fresh.save(path,spec)
    return spec


def import_pilot(events):
    for eid in events:
        video = fresh.READ(PILOT/'video56/events'/(eid+'.json'))
        paths = [Path(kind)/(eid+'.json') for kind in ('predictions','integration','allocation','language','video56/events')]
        paths.append(Path('video56/calls')/(video['call']+'.json'))
        paths.extend(Path(kind)/eid for kind in ('frames','selection','zoom','inputs'))
        for path in paths:
            dest,source = OUT/path,PILOT/path
            assert source.exists()
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                dest.symlink_to(source,target_is_directory=source.is_dir())
            elif dest.resolve()!=source.resolve():
                raise ValueError(f'Pilot provenance mismatch: {dest}')


def ensure_clock(eid,durations):
    event = fresh.READ(fresh.SOURCE/'prepared'/(eid+'.json'))
    if any(p['clock_source'] in fresh.CLOCKS for p in event['panels']):
        return
    partner = min((j for j in durations if j!=eid),key=lambda j:(abs(durations[eid]-durations[j]),j))
    path = fresh.CLOCK/eid/'clock.json'
    if not path.exists() or fresh.READ(path).get('wrong_telemetry_control',{}).get('event')!=partner:
        audit((eid,partner))


def run(score_only=False):
    spec = protocol()
    import_pilot(spec['pilot'])
    fresh.OUT = OUT
    if not score_only:
        durations = {eid:fresh.READ(fresh.SOURCE/'prepared'/(eid+'.json'))['trim_duration'] for eid in spec['added']}
        runner,qwen = fresh.load_model()
        for eid in spec['added']:
            if (OUT/'video56/events'/(eid+'.json')).exists():
                continue
            ensure_clock(eid,durations)
            fresh.infer([eid],runner,qwen)
            fresh.integrate([eid],runner,qwen)
    for eid in spec['events']:
        assert (OUT/'video56/events'/(eid+'.json')).is_file()
    fresh.evaluate(spec['events'],include_integration=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-only',action='store_true')
    run(parser.parse_args().score_only)
