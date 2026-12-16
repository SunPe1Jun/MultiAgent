"""Build a standalone interactive HTML demo with sparse depth samples and selected RGBs."""
import argparse
import base64
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from MultiAgent.camera_geometry import project_world
from MultiAgent.gaze_evidence import gaze_records
from MultiAgent.point3d import project_hits, unproject


def build_recording(root, key, predictions, reference):
    event = json.loads((root / "source" / "prepared" / f"{key}.json").read_text())
    panels = {p["panel_id"]: p for p in event["panels"]}
    records = gaze_records(SimpleNamespace(json_path=event["telemetry_path"]))
    items = []
    for p in sorted(predictions, key=lambda item: int(item["mention_id"][1:])):
        if p["method"] in ("depth_map", "missing_depth"):
            raise ValueError("The interactive demo needs sparse gaze or calibrated monocular predictions")
        panel = panels[p["panel_id"]]
        camera = panel["camera"]
        if not camera or p["xyz"] is None:
            continue
        origin = np.asarray(camera["position_world"])
        size = (panel["image_width"], panel["image_height"])
        gt = reference.get((key, p["mention_id"]))
        projected = project_world(gt, camera, *size) if gt else {}
        hits = project_hits(panel, records)
        if not hits:
            continue
        basis = [unproject(uv, 1., camera, *size) - origin for uv in ((.5,.5),(.75,.5),(.5,.75))]
        data = base64.b64encode(Path(panel["frame_path"]).read_bytes()).decode()
        items.append(dict(phrase=p["mention"], pid=p["panel_id"], time=p["video_time"],
                          image="data:image/jpeg;base64," + data, uv=[p["x_norm"], p["y_norm"]],
                          origin=origin.tolist(), gt=gt, hitUV=projected.get("normalized_uv_unclipped")
                          if projected.get("in_frustum") else None,
                          basis=[basis[0].tolist(), ((basis[1]-basis[0])*4).tolist(), ((basis[2]-basis[0])*4).tolist()],
                          hits=hits, nearest=p.get("nearest_xyz") or p["xyz"],
                          estimated=p["xyz"] if p.get("nearest_xyz") else None))
    return dict(key=key, instruction=event["instruction"], items=items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--event", action="append")
    args = parser.parse_args()
    events = json.loads((args.out / "predictions.json").read_text())["events"]
    reference = {}
    with (args.out / "details.csv").open() as file:
        for row in csv.DictReader(file):
            if row["gt"]:
                reference[row["event"], row["mention_id"]] = json.loads(row["gt"])
    chosen = args.event or [key for key in [
        "scene2_176", "scene1_305", "scene3_152", "scene4_room1_127", "scene5_167",
        "scene1_194", "scene2_192", "scene3_155", "scene4_room1_187", "scene4_room1_199",
        "scene4_room1_180", "scene5_0"] if key in events]
    data = [build_recording(args.root, key, events[key], reference) for key in chosen or list(events)[:10]]
    data = [e for e in data if e["items"]]
    if not data:
        parser.error("No selected frames with camera pose and projected gaze samples")
    template = Path(__file__).with_name("grounding_3d.html").read_text()
    content = json.dumps(data, allow_nan=False, ensure_ascii=False).replace("<", r"\u003c")
    (args.out / "demo.html").write_text(template.replace("__RECORDINGS__", content))


if __name__ == "__main__":
    main()
