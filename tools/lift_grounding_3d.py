"""Predict continuous world points from the selected frames of region_anchor."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from MultiAgent.gaze_evidence import gaze_records
from MultiAgent.point3d import predict, project_hits


def load(path):
    return json.loads(path.read_text())


def selected_frames(root, events):
    for key in events:
        event = load(root / "source" / "prepared" / f"{key}.json")
        panels = {p["panel_id"]: p for p in event["panels"]}
        grouped = defaultdict(list)
        for p in load(root / "outputs" / f"{key}.json"):
            grouped[p["panel_id"]].append(p)
        yield key, event, [(panels[pid], group) for pid, group in grouped.items()]


def model_inference(path):
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(path, backend="pil", local_files_only=True)
    model = AutoModelForDepthEstimation.from_pretrained(path, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def run(panels):
        if not panels:
            return []
        images = []
        for panel in panels:
            with Image.open(panel["frame_path"]) as image:
                images.append(image.convert("RGB"))
        data = processor(images=images, return_tensors="pt").to(device)
        return model(**data).predicted_depth.cpu().numpy()

    return run


def predict_batch(batch, args, infer):
    # Each selected panel is evaluated once even if several mentions share it.
    panels = [p for _, _, frames in batch for p, _ in frames]
    maps = iter(infer(panels)) if infer else None
    for key, event, frames in batch:
        records = gaze_records(SimpleNamespace(json_path=event["telemetry_path"])) if not args.depth_dir else []
        results = []
        for panel, group in frames:
            pid = panel["panel_id"]
            hits = []
            if not args.depth_dir:
                source = dict(disparity=next(maps) if maps is not None else None)
                if panel.get("camera"):
                    hits = project_hits(panel, records)
            else:
                source = dict(depth_map=np.load(args.depth_dir / key / f"{pid}.npy", allow_pickle=False))
            for point in group:
                uv = [point["x_norm"], point["y_norm"]]
                estimate = predict(panel, uv, hits, **source)
                results.append(dict(**point, **estimate, event=key, scene=event["scene"],
                                    video_time=panel["video_time"], clock=panel["clock_source"],
                                    in_frame_hits=len(hits), camera=panel["camera"]))
        yield key, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--event", action="append", help="Repeat for multiple event keys. Default: all outputs.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--model", type=Path, help="Local Depth Anything V2 relative model")
    sources.add_argument("--depth-dir", type=Path, help="Aligned camera Z arrays: EVENT/PANEL.npy")
    args = parser.parse_args()
    events = args.event or sorted(p.stem for p in (args.root / "outputs").glob("*.json"))
    if not events or len(set(events)) != len(events):
        parser.error("Expected unique event keys")
    args.out.mkdir(parents=True, exist_ok=True)
    infer = model_inference(args.model) if args.model else None
    results = {}
    for i in range(0, len(events), 8):
        batch = list(selected_frames(args.root, events[i:i+8]))
        results.update(predict_batch(batch, args, infer))
        if i % 80 == 0:
            print(f"{len(results)}/{len(events)} events", flush=True)
    path = args.out / "predictions.json"
    payload = dict(source=str(args.model or args.depth_dir or "nearest_hit"), events=results)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False, ensure_ascii=False))
    temp.replace(path)
    print(path, len(results), "events")


if __name__ == "__main__":
    main()
