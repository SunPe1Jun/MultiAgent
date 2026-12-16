"""Compare world-space estimates with each expression's own annotated anchor."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from MultiAgent.camera_geometry import project_world


def read_csv(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def errors(point, target, origin):
    ref = math.dist(origin, target)
    if ref == 0:
        raise ValueError("The reference coincides with the camera")
    distance = math.dist(point, target)
    return distance, distance / ref


def evaluate(args):
    events = json.loads((args.out / "predictions.json").read_text())["events"]
    anchors = {(r["partition"], r["anchor_id"]): [float(r[k]) for k in "xyz"]
               for r in read_csv(args.anchors)}
    predictions = {(key, p["mention_id"]): p for key, items in events.items() for p in items}
    if len(predictions) != sum(map(len, events.values())):
        raise ValueError("Duplicate predictions")
    details = []
    current_event = None
    for m in read_csv(args.mentions):
        key = m["event"]
        if key not in events:
            continue
        p = predictions.pop((key, m["mention_id"]))
        if p["panel_id"] != m["frame"] or any(p[k] != float(m[k]) for k in ("x_norm", "y_norm")):
            raise ValueError(f"2D predictions differ for {key}/{m['mention_id']}")
        row = {k: m[k] for k in ("event", "mention_id", "instruction", "phrase", "role", "frame",
                                  "status", "target", "hit100", "distance_px")}
        row.update(scene=p["scene"].split("_")[0], method=p["method"], xyz=p["xyz"], gt=None,
                   error=None, relative=None, depth_error=None, axial_error=None,
                   lateral_error=None, angle_deg=None, nearest_error=None,
                   nearest_relative=None, reprojection_px=None, best_ray_relative=None)
        details.append(row)
        if not m["target"]:
            continue
        target = anchors[p["scene"], m["target"]]
        row["gt"] = target
        if p["xyz"] is None:
            continue
        origin = p["camera"]["position_world"]
        point = p["xyz"]
        row["error"], row["relative"] = errors(point, target, origin)
        row["depth_error"] = abs(math.dist(point, origin) - math.dist(target, origin))
        a, b = np.subtract(point, origin), np.subtract(target, origin)
        cosine = a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b))
        row["angle_deg"] = math.degrees(math.acos(np.clip(cosine, -1., 1.)))
        gt_range = float(np.linalg.norm(b))
        predicted_range = float(np.linalg.norm(a))
        along_gt_ray = float(a.dot(b) / gt_range)
        row["axial_error"] = predicted_range - gt_range
        row["lateral_error"] = float(np.linalg.norm(a - (a.dot(b) / b.dot(b)) * b))
        # For a fixed pixel ray, the nearest feasible location is the orthogonal
        # projection of the target onto the forward half-line. Evaluation only.
        closest = max(0., float(a.dot(b) / a.dot(a))) * a
        row["best_ray_relative"] = float(np.linalg.norm(b - closest) / np.linalg.norm(b))
        if p.get("nearest_xyz"):
            row["nearest_error"], row["nearest_relative"] = errors(p["nearest_xyz"], target, origin)
        if current_event != key:
            source = json.loads((args.root / "source" / "prepared" / f"{key}.json").read_text())
            panels = {panel["panel_id"]: panel for panel in source["panels"]}
            current_event = key
        panel = panels[m["frame"]]
        w, h = panel["image_width"], panel["image_height"]
        projected = project_world(point, p["camera"], w, h)["pixel_xy_unclipped"]
        row["reprojection_px"] = math.dist(projected, [p["x_norm"] * w, p["y_norm"] * h])
    if predictions:
        raise ValueError("Unmatched prediction keys")
    return details


def summary(rows, prefix=""):
    valid = [r for r in rows if r[prefix+"error"] is not None]
    result = dict(mapped=len(rows), predicted=len(valid))
    for key in ("error", "relative", "depth_error", "axial_error", "lateral_error", "angle_deg"):
        if prefix and key not in ("error", "relative"):
            continue
        values = [r[prefix+key] for r in valid]
        result["median_"+key] = float(np.median(values)) if values else None
        if key == "error":
            result["mean_error"] = float(np.mean(values)) if values else None
    for threshold in (.05, .1, .2):
        result[f"hits_rel_{threshold}"] = sum(r[prefix+"relative"] <= threshold for r in valid)
        result[f"ray_ceiling_rel_{threshold}"] = sum(r["best_ray_relative"] <= threshold for r in valid)
    for threshold in (.5, 1, 2):
        result[f"hits_abs_{threshold}"] = sum(r[prefix+"error"] <= threshold for r in valid)
    for threshold in (.25, .5, 1):
        result[f"within_anchor_radius_{threshold}"] = sum(r[prefix+"error"] <= threshold for r in valid)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mentions", type=Path, required=True)
    parser.add_argument("--anchors", type=Path, required=True)
    args = parser.parse_args()
    rows = evaluate(args)
    mapped = [r for r in rows if r["target"]]
    groups = {"all": mapped, "2d_hit": [r for r in mapped if r["hit100"] == "True"],
              "2d_miss": [r for r in mapped if r["hit100"] == "False"]}
    for scene in sorted(set(r["scene"] for r in mapped)):
        groups[scene] = [r for r in mapped if r["scene"] == scene]
    report = dict(counts=dict(Counter(r["status"] for r in rows)),
                  methods=dict(Counter(r["method"] for r in rows)),
                  max_reprojection_px=max((r["reprojection_px"] or 0 for r in mapped), default=None),
                  estimated={name: summary(group) for name, group in groups.items()})
    if any(r["nearest_error"] is not None for r in mapped):
        report["nearest"] = {name: summary(group, "nearest_") for name, group in groups.items()}
    with (args.out / "details.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["estimated"]["all"])


if __name__ == "__main__":
    main()
