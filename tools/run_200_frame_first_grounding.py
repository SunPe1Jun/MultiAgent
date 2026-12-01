#!/usr/bin/env python3
"""Run a fixed 200-event frame-first, single-frame localization experiment."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image

from MultiAgent.asr import _parse_dt, locate_audio
from MultiAgent.camera_geometry import CameraPoseTimeline, project_world
from MultiAgent.frame_pose_alignment import (
    DEFAULT_CONFIG as CLOCK_CONFIG,
    audit_event as fit_event_clock,
    camera_records,
    source_frame_pose,
)
from MultiAgent.telemetry import load_telemetry
from tools import iterate_original2d_visual as study
from tools.audit_synced_panel_grounding import identity
from tools.run_dynamic_occurrence_grounding import language_repair, parse_json, validate_language
from tools.run_synced_panel_grounding import cue
from tools.run_speech_panel_retry import inspect, mention_context, rank_frames, spoken_routes


OUT = study.ROOT / ".local-sync/frame_first_grounding_200_20261119"
TRIM_ROOT = study.ROOT.parent / "V3dMD_trim"
V3D_ROOT = study.ROOT.parent / "V3dMD"
PAPER = study.TRI / "paper_experiment_evidence"
EVALUATOR = PAPER / "evaluators/evaluate_2d_point_grounding.py"
GT_SOURCE = PAPER / "manifests/experiment3_evaluable_manifest.csv"
INSTRUCTIONS = study.TRI.parent / "TriModal-Referring.local-materials-20261104/data/instruction_set_merged.csv"
PILOT100 = study.TRI / ".local-sync/reconstructed_pilot100/pilot100.manifest.json"
PRIOR32 = study.ROOT / ".local-sync/referent_rgb_expansion32_20261109_repaired/manifest.json"
FFMPEG = study.ROOT.parent / "tools/ffmpeg/bin/ffmpeg"
FFPROBE = study.ROOT.parent / "tools/ffmpeg/bin/ffprobe"
if not FFMPEG.is_file():
    FFMPEG = shutil.which("ffmpeg") or FFMPEG
if not FFPROBE.is_file():
    FFPROBE = shutil.which("ffprobe") or FFPROBE
FRAME_COUNT = 56
FRAME_SIZE = 448
QUOTAS = {
    "scene1": 40,
    "scene2": 40,
    "scene3": 40,
    "scene5": 40,
    "scene4_room1": 10,
    "scene4_room2": 10,
    "scene4_room3": 10,
    "scene4_room4": 10,
}
SEED = 20261119
WHISPER = Path("/tmp/panel-whisper-tiny-en")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, value):
    study.save_json(Path(path), value)


def scene_instruction_rows(rows):
    result = {}
    for row in rows:
        result.setdefault(row["scene_id"], []).append(row)
    return result


def instruction_for(scene, row_index, indexed):
    if scene.startswith("scene4_room"):
        room = int(scene.rsplit("room", 1)[1])
        position = (room - 1) * 200 + row_index
        return indexed["4"][position]["instruction_text"]
    if scene == "scene3":
        if 400 <= row_index <= 404:
            return None
        position = row_index if row_index < 400 else row_index - 1
        return indexed["3"][position]["instruction_text"]
    scene_number = scene.removeprefix("scene")
    return indexed[scene_number][row_index]["instruction_text"]


def sample_folder(scene, row_index):
    sample_number = row_index + 1
    if scene.startswith("scene4_room"):
        room = scene.rsplit("room", 1)[1]
        return V3D_ROOT / "scene4" / f"room{room}" / str(sample_number)
    return V3D_ROOT / scene / str(sample_number)


def trim_records():
    records = {}
    for path in sorted(TRIM_ROOT.glob("*/_logs/trim_summary.json")):
        for row in read_json(path):
            if row.get("success", "").lower() != "true":
                continue
            source = str(Path(row["video_path"]).resolve())
            records[source] = row
    return records


def previous_keys():
    excluded = {(row["scene_key"], row["row_index"]) for row in read_json(PILOT100)["samples"]}
    excluded.update((row["scene_key"], row["row_index"]) for row in read_json(PRIOR32)["events"])
    return excluded


def sample_candidates():
    gt_rows = study.read_csv(GT_SOURCE)
    gt_by_key = {(row["scene"], int(row["row_index"])): row for row in gt_rows}
    instruction_rows = scene_instruction_rows(study.read_csv(INSTRUCTIONS))
    trims = trim_records()
    excluded = previous_keys()
    candidates = {scene: [] for scene in QUOTAS}

    for (scene, row_index), gt_row in sorted(gt_by_key.items()):
        if scene not in candidates or gt_row["gt_mapping_status"] != "valid" or int(gt_row["gt_count"]) < 1:
            continue
        event_id = gt_row["event_id"]
        if (scene, row_index) in excluded:
            continue
        instruction = instruction_for(scene, row_index, instruction_rows)
        if not instruction:
            continue
        folder = sample_folder(scene, row_index)
        telemetry = folder / "multimodal_data.json"
        videos = sorted(folder.glob("*.mp4"))
        metadata = sorted(folder.glob("metadata_*.json"))
        if not telemetry.is_file() or not videos or not metadata:
            continue
        video = videos[0]
        trim = trims.get(str(video.resolve()))
        if trim is None:
            continue
        candidate = {
            "id": f"{scene}_{row_index}",
            "scene": scene,
            "row_index": row_index,
            "event_id": event_id,
            "instruction": instruction,
            "video_path": str(video),
            "telemetry_path": str(telemetry),
            "metadata_path": str(metadata[0]),
            "trim_start": float(trim["offset_sec"]),
            "trim_duration": float(trim["duration_sec"]),
            "gt_points": json.loads(gt_row["gt_points_json"]),
        }
        candidate["sample_hash"] = hashlib.sha256(f"{SEED}:{event_id}".encode()).hexdigest()
        candidates[scene].append(candidate)

    selected = []
    for scene, quota in QUOTAS.items():
        ordered = sorted(candidates[scene], key=lambda row: row["sample_hash"])
        valid = []
        for candidate in ordered:
            try:
                metadata = read_json(candidate["metadata_path"])
                samples = load_telemetry(Path(candidate["telemetry_path"]))
                first = min(_parse_dt(row["timestamp"]) for row in samples)
                offset = candidate["trim_start"] + (_parse_dt(metadata["timestamp"]) - first).total_seconds()
                if not math.isfinite(offset) or abs(offset) > 30:
                    continue
                candidate["original_offset_seconds"] = offset
                candidate["original_offset_source"] = "trim_start + voice_metadata_timestamp - first_telemetry_timestamp"
                valid.append(candidate)
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if len(valid) == quota:
                break
        if len(valid) != quota:
            raise RuntimeError(f"Only {len(valid)} eligible source events for {scene}, expected {quota}")
        selected.extend(valid)

    selected.sort(key=lambda row: (list(QUOTAS).index(row["scene"]), row["row_index"]))
    return selected


def probe_video(video):
    payload = json.loads(subprocess.check_output([
        str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video),
    ], timeout=180))
    frame_rows = payload["frames"]
    if any(row.get("best_effort_timestamp_time") in (None, "N/A") for row in frame_rows):
        raise ValueError(f"A decoded frame lacks a presentation timestamp in {video}")
    pts = [float(row["best_effort_timestamp_time"]) for row in frame_rows]
    if len(pts) < 3 or not np.all(np.diff(pts) > 0):
        raise ValueError(f"Insufficient or non-monotonic frame PTS in {video}")
    return np.asarray(pts), *source_dimensions(video)


def source_dimensions(video):
    stream = json.loads(subprocess.check_output([
        str(FFPROBE), "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height", "-of", "json", str(video),
    ], timeout=60))["streams"][0]
    return int(stream["width"]), int(stream["height"])


def choose_frame_indices(pts, start, duration):
    end = min(start + duration, float(pts[-1]))
    valid = np.flatnonzero((pts >= start) & (pts <= end))
    if len(valid) < 3:
        raise ValueError(f"Only {len(valid)} frames in trim window [{start:.3f}, {end:.3f}]")
    count = min(FRAME_COUNT, len(valid))
    positions = np.rint(np.linspace(0, len(valid) - 1, count)).astype(int)
    indices = valid[positions]
    if len(set(indices.tolist())) != count:
        raise AssertionError("Frame selection produced duplicate source indices")
    return indices


def extract_panels(event, pts, source_width, source_height, out):
    folder = out / "frames" / event["id"]
    folder.mkdir(parents=True, exist_ok=True)
    indices = choose_frame_indices(pts, event["trim_start"], event["trim_duration"])
    expression = "+".join(f"eq(n\\,{index})" for index in indices)
    subprocess.run([
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-threads", "4", "-i",
        event["video_path"], "-vf", f"select='{expression}',scale={FRAME_SIZE}:{FRAME_SIZE}:flags=area",
        "-vsync", "0", "-q:v", "2", str(folder / "P%02d.jpg"),
    ], check=True, timeout=240)
    images = sorted(folder.glob("P*.jpg"))
    if len(images) != len(indices):
        raise RuntimeError(f"Frame extraction wrote {len(images)} of {len(indices)} images for {event['id']}")

    panels, audit_panels = [], []
    for order, (index, image_path) in enumerate(zip(indices, images), start=1):
        with Image.open(image_path) as image:
            if image.size != (FRAME_SIZE, FRAME_SIZE):
                raise ValueError(f"Unexpected frame size {image.size}: {image_path}")
        panel_id = f"P{order:02d}"
        video_time = float(pts[index])
        digest = study.sha_file(image_path)
        panel = {
            "panel_id": panel_id,
            "source_frame_index": int(index),
            "video_time": video_time,
            "frame_path": str(image_path),
            "rgb_sha256": digest,
            "image_width": source_width,
            "image_height": source_height,
        }
        panels.append(panel)
        audit_panels.append({
            "frame_id": panel_id,
            "source_path": str(image_path),
            "source_sha256": digest,
            "width": FRAME_SIZE,
            "height": FRAME_SIZE,
            "video_time_seconds": video_time,
            "requested_seek_seconds": video_time,
            "source_frame_index": int(index),
            "actual_container_pts_seconds": video_time,
            "container_pts_binding_verified": True,
            "container_pts_binding_method": "ffprobe sequential best-effort PTS index plus ffmpeg select(n)",
            "video_time_offset_seconds": event["original_offset_seconds"],
            "video_time_offset_source": event["original_offset_source"],
        })
    return panels, audit_panels, {
        "frame_count": len(pts),
        "source_resolution": [source_width, source_height],
        "trim_window": [event["trim_start"], min(event["trim_start"] + event["trim_duration"], float(pts[-1]))],
        "source_frame_indices": indices.tolist(),
        "container_pts_seconds": [float(pts[index]) for index in indices],
    }


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    existing = out / "selection.json"
    if existing.exists() and read_json(existing).get("exclusion_key") == "scene_and_row":
        print("Using frozen sample selection", existing, flush=True)
        return
    selected = sample_candidates()
    if len(selected) != 200:
        raise AssertionError(f"Expected 200 selected events, got {len(selected)}")
    events, score_gt, frame_audits = [], {}, []
    for number, source in enumerate(selected, start=1):
        event = {key: value for key, value in source.items()
                 if key not in ("sample_hash", "gt_points")}
        input_path = out / "clockfit/inputs" / event["scene"] / str(event["row_index"]) / "input_audit.json"
        if input_path.is_file():
            audit_panels = read_json(input_path)["panels"]
            width, height = source_dimensions(event["video_path"])
            panels = [dict(panel_id=p["frame_id"], source_frame_index=p["source_frame_index"],
                           video_time=p["actual_container_pts_seconds"], frame_path=p["source_path"],
                           rgb_sha256=p["source_sha256"], image_width=width, image_height=height)
                      for p in audit_panels]
            if any(study.sha_file(Path(p["frame_path"])) != p["rgb_sha256"] for p in panels):
                raise ValueError(f"Saved frame hash mismatch for {event['id']}")
            audit = {"source_resolution": [width, height],
                     "source_frame_indices": [p["source_frame_index"] for p in panels],
                     "container_pts_seconds": [p["video_time"] for p in panels]}
        else:
            pts, width, height = probe_video(event["video_path"])
            panels, audit_panels, audit = extract_panels(event, pts, width, height, out)
        event.update(panels=panels, source_resolution=[width, height], frame_audit=audit)
        events.append(event)
        score_gt[event["id"]] = source["gt_points"]
        save_json(input_path, {"panels": audit_panels, "ground_truth_used": False})
        frame_audits.append({"event": event["id"], **audit})
        print(f"PREPARE {number}/200 {event['id']} frames={len(panels)}", flush=True)

    save_json(out / "panels.json", events)
    save_json(out / "score_gt.json", score_gt)
    dependencies = [GT_SOURCE, INSTRUCTIONS, PILOT100, PRIOR32, Path(__file__).resolve()]
    save_json(out / "selection.json", {
        "status": "PREPARED",
        "requested_events": 200,
        "seed": SEED,
        "scene_quotas": QUOTAS,
        "events": [{"id": row["id"], "scene": row["scene"], "row_index": row["row_index"],
                    "event_id": row["event_id"]} for row in events],
        "previous_pilot_and_32_event_overlap_excluded": True,
        "exclusion_key": "scene_and_row",
        "scene3_instruction_rows_excluded": [400, 401, 402, 403, 404],
        "input_instruction_source": str(INSTRUCTIONS),
        "gt_isolated_in_score_gt_json": True,
        "source_sha256": {str(path): study.sha_file(path) for path in dependencies},
    })
    save_json(out / "frame_extraction_audit.json", {"events": frame_audits, "frame_count_per_event_target": FRAME_COUNT})


def build_camera_fallback(ctx, original_offset):
    timeline = CameraPoseTimeline(camera_records(ctx), CLOCK_CONFIG["max_pose_gap_seconds"])
    clock = {
        "status": "CLOCK_UNCERTAIN",
        "offset_seconds": None,
        "original_offset_seconds": original_offset,
        "original_clock_status": "ORIGINAL_CLOCK_UNCERTAIN",
        "pose_selection_status": "ORIGINAL_CLOCK_FALLBACK_PTS_POSE",
    }
    return timeline, clock


def pose_for_panel(panel, frame_contract, timeline, clock):
    fitted = frame_contract.get(panel["panel_id"])
    if fitted is not None:
        return fitted["attention_camera"]
    exact = {"status": "VERIFIED_CONTAINER_PTS_SEQUENCE",
             "actual_container_pts_seconds": panel["video_time"],
             "source_frame_index": panel["source_frame_index"]}
    return source_frame_pose(timeline, exact, clock)


def align_event(out, event):
    builder = study.load_module("frame_first_eval_manifest_builder", study.TRI / "exam2/build_2d_eval_manifest.py")
    alignment_root = out / "alignment"
    telemetry = load_telemetry(Path(event["telemetry_path"]))
    samples = builder.collect_timed_samples(telemetry)
    original_offset, original_source = builder.effective_video_time_offset(
        Path(event["telemetry_path"]), Path(event["video_path"]), telemetry, 0., True, "hybrid")
    input_path = out / "clockfit/inputs" / event["scene"] / str(event["row_index"]) / "input_audit.json"
    input_audit = read_json(input_path)
    for panel in input_audit["panels"]:
        panel.update(video_time_offset_seconds=original_offset, video_time_offset_source=original_source)
    save_json(input_path, input_audit)
    ctx = SimpleNamespace(scene_key=event["scene"], row_index=event["row_index"],
                          video_path=event["video_path"], json_path=event["telemetry_path"],
                          timed_samples=samples)
    fit_status, fit_error = "FAILED", ""
    contract, frames = {}, []
    try:
        contract, frames = fit_event_clock(
            ctx, out / "clockfit", alignment_root, CLOCK_CONFIG,
            str(FFMPEG), str(FFPROBE), reuse=True)
        fit_status = contract["clock"]["status"]
    except Exception as exc:
        fit_error = f"{type(exc).__name__}: {exc}"

    if not frames:
        timeline, fallback_clock = build_camera_fallback(ctx, original_offset)
        frame_contract = {}
        effective_clock = fallback_clock
    else:
        frame_contract = {row["frame_id"]: row for row in frames}
        clock_path = alignment_root / event["scene"] / str(event["row_index"]) / "clock_fit.json"
        effective_clock = read_json(clock_path)["clock"]
        timeline = CameraPoseTimeline(camera_records(ctx), CLOCK_CONFIG["max_pose_gap_seconds"])

    usable, skipped = [], Counter()
    for source_panel in event["panels"]:
        camera_row = pose_for_panel(source_panel, frame_contract, timeline, effective_clock)
        if camera_row.get("status") != "POSE_AVAILABLE":
            skipped["pose_unavailable"] += 1
            continue
        telemetry_time = float(camera_row["telemetry_time_seconds"])
        sensor_time, sample = builder.nearest_sample(samples, telemetry_time)
        if abs(sensor_time - telemetry_time) > 0.125001:
            skipped["no_nearby_sensor_sample"] += 1
            continue
        camera = {
            "position_world": camera_row["position_world"],
            "rotation_xyzw": camera_row["rotation_xyzw"],
            "fov_vertical_degrees": camera_row["fov_vertical_degrees"],
        }
        eye, hand = sample.get("eyeGaze") or {}, sample.get("handData") or {}
        panel = {
            **source_panel,
            "camera": camera,
            "telemetry_time": telemetry_time,
            "sensor_time": sensor_time,
            "clock_source": camera_row.get("clock_status"),
            "gaze": cue(builder, eye.get("gazePoint"), eye.get("isEyeOpen") is True, camera),
            "hand": cue(builder, hand.get("rightIndexFingerRayHitPoint"),
                        hand.get("isRightHandTracked") is True, camera),
        }
        usable.append(panel)

    aligned = {key: value for key, value in event.items() if key not in ("frame_audit",)}
    aligned.update(panels=usable, skipped_panels=dict(skipped),
                   offset=(effective_clock["offset_seconds"] if fit_status == "VALIDATED_CANDIDATE" else original_offset),
                   original_offset_seconds=original_offset, original_offset_source=original_source,
                   clock_fit_status=fit_status, clock_fit_error=fit_error)

    audit = {"event": event["id"], "clock_fit_status": fit_status, "fit_error": fit_error,
             "candidate_frames": len(event["panels"]), "usable_synced_frames": len(usable),
             "skipped": dict(skipped)}
    path = out / "synced" / (event["id"] + ".json")
    temporary = path.with_suffix(".tmp")
    save_json(temporary, aligned)
    temporary.replace(path)
    return aligned, audit


def align(out):
    events = read_json(out / "panels.json")
    aligned_events, alignment_rows = [], []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for number, (aligned, audit) in enumerate(pool.map(partial(align_event, out), events), 1):
            aligned_events.append(aligned)
            alignment_rows.append(audit)
            print(f"ALIGN {number}/200 {aligned['id']} fit={audit['clock_fit_status']} "
                  f"usable={audit['usable_synced_frames']}", flush=True)

    save_json(out / "observations.json", aligned_events)
    save_json(out / "alignment_summary.json", {
        "events": alignment_rows,
        "clock_fit_status_counts": dict(Counter(row["clock_fit_status"] for row in alignment_rows)),
        "events_with_at_least_3_synchronized_frames": sum(row["usable_synced_frames"] >= 3 for row in alignment_rows),
        "fit_uses_gt": False,
        "fit_uses_gaze": False,
        "frame_time_source": "ffprobe sequential decoded best-effort PTS and exact ffmpeg select(n) source index",
        "fallback": "When RGB-motion fit is uncertain, use metadata/telemetry origin offset without extrapolation.",
    })


def transcribe(out):
    import torch
    from transformers import AutomaticSpeechRecognitionPipeline, WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(2)
    model = WhisperForConditionalGeneration.from_pretrained(WHISPER, local_files_only=True, attn_implementation="eager")
    processor = WhisperProcessor.from_pretrained(WHISPER, local_files_only=True)
    asr = AutomaticSpeechRecognitionPipeline(model=model, tokenizer=processor.tokenizer,
                                             feature_extractor=processor.feature_extractor, device=-1)
    events = read_json(out / "panels.json") if (out / "panels.json").is_file() else sample_candidates()
    for number, event in enumerate(events, 1):
        path = out / "asr" / (event["id"] + ".json")
        if path.is_file():
            continue
        audio = locate_audio(event["video_path"])
        if audio is None or not audio.with_name(audio.name.replace("voice_", "metadata_")).with_suffix(".json").is_file():
            print(f"ASR {number}/200 {event['id']} missing audio or metadata", flush=True)
            continue
        audio_bytes = subprocess.check_output([str(FFMPEG), "-v", "error", "-i", str(audio),
                                               "-ar", "16000", "-ac", "1", "-f", "f32le", "-"], timeout=60)
        waveform = np.frombuffer(audio_bytes, dtype="<f4").copy()
        if not len(waveform):
            print(f"ASR {number}/200 {event['id']} empty audio", flush=True)
            continue
        result = asr({"sampling_rate": 16000, "raw": waveform}, return_timestamps="word",
                     generate_kwargs={"do_sample": False})
        save_json(path, dict(file=str(audio), model=WHISPER.name, **result))
        print(f"ASR {number}/200 {event['id']}", flush=True)


def recover_mentions(runner, qwen, event, path):
    instruction = event["instruction"]
    tokens = list(re.finditer(r"[\w]+(?:[’'][\w]+)*", instruction))
    numbered = " ".join(f"{index}={token.group()}" for index, token in enumerate(tokens))
    prompt = (
        "Extract referring expressions from the instruction using the numbered words. Include people, "
        "objects, parts, areas, destinations and every pronoun or here/there. Treat 'that box' as one "
        "expression. Include standalone 'that' when it has no following noun. Ignore action verbs and adverbs. "
        "Return JSON {\"mentions\":[[first_word,last_word,head,kind,antecedent_row]]}. "
        "Word indices are inclusive. Head is a noun or pronoun. Kind is object, part, location, or pronoun. "
        "For antecedent_row use the earlier zero-based mention row only for clear coreference, otherwise null. "
        f"Keep occurrences in word order.\nInstruction: {instruction}\nWords: {numbered}"
    )
    if path.is_file():
        parsed = read_json(path)["parsed"]
    else:
        messages = [{"role": "user", "content": prompt}]
        chat = runner.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = qwen.move_batch_to_device(runner.processor(text=[chat], return_tensors="pt"), runner.device)
        with runner.runtime.torch.inference_mode():
            generated = runner.model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=512)
        raw = qwen.decode_response(runner.processor, qwen.trim_generated_ids(inputs, generated)).strip()
        parsed = parse_json(raw)
        save_json(path, {"prompt": prompt, "raw": raw, "parsed": parsed})
    rows = parsed.get("mentions", []) if isinstance(parsed, dict) else []
    mentions = []
    groups_by_row, groups_by_span = {}, {}
    for row_index, row in enumerate(rows):
        if (not isinstance(row, list) or len(row) != 5
                or not all(type(i) is int for i in row[:2])
                or not 0 <= row[0] <= row[1] < len(tokens)
                or not isinstance(row[2], str) or row[3] not in ("object", "part", "location", "pronoun")):
            raise ValueError("Invalid token-index mention")
        first, last, head, kind, antecedent = row
        lo, hi = tokens[first].start(), tokens[last].end()
        if (lo, hi) in groups_by_span:
            groups_by_row[row_index] = groups_by_span[lo, hi]
            continue
        index = len(mentions)
        group = groups_by_row.get(antecedent, f"r{index}") if type(antecedent) is int else f"r{index}"
        groups_by_row[row_index] = groups_by_span[lo, hi] = group
        mentions.append(dict(mention_id=f"m{index}", text=instruction[lo:hi], span=[lo, hi],
                             object_type=head, kind=kind, role="referent", coreference_id=group))
    validate_language(instruction, mentions)
    return mentions


def normalize_mentions(instruction, mentions):
    """Keep demonstrative determiners with their noun phrase."""
    mentions = [dict(mention) for mention in mentions]
    drops = set()
    for mention in mentions:
        if mention["text"].casefold() not in {"this", "these", "that", "those"}:
            continue
        lo, hi = mention["span"]
        containing = next((other for other in mentions if other is not mention
                           and other["span"][0] <= lo and other["span"][1] >= hi
                           and other["span"] != mention["span"]), None)
        if containing is None:
            following = next((other for other in mentions if other["kind"] in {"object", "part", "location"}
                              and other["span"][0] > hi and instruction[hi:other["span"][0]].isspace()), None)
            if following is not None:
                following["span"] = [lo, following["span"][1]]
                following["text"] = instruction[slice(*following["span"])]
                containing = following
        if containing is not None:
            drops.add(mention["mention_id"])
    return sorted((m for m in mentions if m["mention_id"] not in drops), key=lambda m: m["span"])


def infer(out):
    events = read_json(out / "selection.json")["events"]
    qwen = study.visual().load_qwen_module(study.TRI)
    runner = qwen.LocalQwen3VLRunner(str(study.MODEL), "bfloat16", False, 196, True,
                                     "image", 1, None, None, "debug")
    runner.load()
    from MultiAgent.qwen_video_compat import ensure_timestamp_video_rope
    ensure_timestamp_video_rope(runner.model)

    language_dir = out / "language"
    for number, entry in enumerate(events, start=1):
        target = out / "events" / f"{entry['id']}.json"
        prior = read_json(target) if target.is_file() else {}
        if prior and "language_error" not in prior and normalize_mentions(
                prior["instruction"], prior["mentions"]) == prior["mentions"]:
            print(f"INFER {number}/200 {entry['id']} cached", flush=True)
            continue
        observation_path = out / "synced" / f"{entry['id']}.json"
        for _ in range(360):
            if observation_path.is_file():
                break
            time.sleep(5)
        event = read_json(observation_path)
        language_error = prior.get("language_error", prior.get("language_retry"))
        if prior.get("mentions"):
            mentions = prior["mentions"]
        elif language_error is None:
            try:
                mentions = language_repair(runner, qwen, event, language_dir / f"{event['id']}.json")
            except (ValueError, KeyError, TypeError) as exc:
                language_error = f"{type(exc).__name__}: {exc}"
        if language_error and not prior.get("mentions"):
            try:
                mentions = recover_mentions(runner, qwen, event, language_dir / f"{event['id']}_token_retry.json")
            except (ValueError, KeyError, TypeError) as exc:
                save_json(target, {"event": event["id"], "mentions": [], "occurrences": [],
                                   "language_error": language_error, "recovery_error": str(exc)})
                print(f"INFER {number}/200 {event['id']} language_error={exc}", flush=True)
                continue
        mentions = normalize_mentions(event["instruction"], mentions)
        validate_language(event["instruction"], mentions)
        event["mentions"] = mentions

        occurrences = []
        panel_lookup = {panel["panel_id"]: panel for panel in event["panels"]}
        routes = spoken_routes(event, event, out / "asr")
        for route in routes:
            mention = route["mention"]
            context = mention_context(event, mention)
            if route["panels"]:
                ranked, model_ranked, ranking_call = rank_frames(runner, qwen, route, context, out)
            else:
                ranked, model_ranked, ranking_call = [], 0, None
            attempts = []
            for panel_id in ranked:
                attempt = inspect(runner, qwen, event, mention, panel_lookup[panel_id], context, out)
                attempts.append(attempt)
                if attempt["status"] == "point":
                    break
            occurrences.append({
                "mention_id": mention["mention_id"],
                "mention": mention["text"],
                "coreference_id": mention.get("coreference_id"),
                "route": route["source"],
                "candidate_ids": [panel["panel_id"] for panel in route["panels"]],
                "speech_center": route["center"],
                "ranked": ranked,
                "model_ranked_count": model_ranked,
                "ranking_call": ranking_call,
                "attempts": attempts,
            })
            final = attempts[-1] if attempts else {"status": "no_candidate_frame"}
            print(f"  {event['id']} {mention['mention_id']} frames={ranked} result={final['status']}", flush=True)
        save_json(target, {"event": event["id"], "instruction": event["instruction"],
                           "mentions": mentions, "occurrences": occurrences,
                           "language_retry": language_error, "gt_used_in_inference": False})
        print(f"INFER {number}/200 {event['id']} mentions={len(mentions)}", flush=True)


def prediction_rows(events, result_dir, mode, score_gt):
    rows, occurrence_audit, collisions = [], [], []
    for event in events:
        result = read_json(result_dir / "events" / f"{event['id']}.json")
        panel_by_id = {panel["panel_id"]: panel for panel in event["panels"]}
        anchors = {target["id"]: target["point"] for target in score_gt[event["id"]]}
        labels = identity(result["mentions"], anchors)
        predictions, audit = [], []
        for occurrence in result.get("occurrences", []):
            attempts = occurrence.get("attempts", [])
            ranked = occurrence["ranked"]
            if [attempt["panel_id"] for attempt in attempts] != ranked[:len(attempts)]:
                raise ValueError(f"Localization order differs from ranking for {event['id']}")
            if any(attempt["status"] == "point" for attempt in attempts[:-1]):
                raise ValueError(f"Localization continued after a confirmed point for {event['id']}")
            if not attempts:
                selected = {"panel_id": None, "status": "no_candidate_frame", "x_norm": None, "y_norm": None}
                index = 0
            else:
                index = 0 if mode == "first" else len(attempts) - 1
                selected = attempts[index]
                panel = panel_by_id[selected["panel_id"]]
                for key in ("box_call", "format_retry_call", "point_call"):
                    if key in selected:
                        receipt = read_json(result_dir / "calls" / (selected[key] + ".json"))
                        if receipt["panel_ids"] != [panel["panel_id"]] or receipt["image_sha256"] != [panel["rgb_sha256"]]:
                            raise ValueError(f"Localization image differs from selected frame for {event['id']}")
            prediction = {
                "mention": occurrence["mention"],
                "mention_id": occurrence["mention_id"],
                "panel_id": selected.get("panel_id"),
                "x_norm": selected.get("x_norm"),
                "y_norm": selected.get("y_norm"),
            }
            predictions.append(prediction)
            target_id = labels.get(occurrence["mention_id"])
            panel = panel_by_id.get(selected.get("panel_id"))
            projected = (project_world(anchors[target_id], panel["camera"], panel["image_width"], panel["image_height"])
                         if target_id and panel else {})
            uv = projected.get("normalized_uv_unclipped") if projected.get("in_frustum") else None
            distance = (math.hypot((prediction["x_norm"] - uv[0]) * panel["image_width"],
                                   (prediction["y_norm"] - uv[1]) * panel["image_height"])
                        if uv and selected["status"] == "point" else None)
            audit.append({
                "event": event["id"], "mention_id": occurrence["mention_id"],
                "mention": occurrence["mention"], "coreference_id": occurrence.get("coreference_id"),
                "mode": mode, "panel_id": selected.get("panel_id"), "status": selected.get("status"),
                "attempt": index + 1 if attempts else 0, "ranked": json.dumps(ranked),
                "route": occurrence["route"], "speech_center": occurrence["speech_center"],
                "video_time": panel_by_id.get(selected.get("panel_id"), {}).get("video_time"),
                "target_if_unique": target_id, "target_in_frame": bool(uv), "distance_to_target_px": distance,
                "x_norm": selected.get("x_norm"), "y_norm": selected.get("y_norm"),
            })
        for index, left in enumerate(predictions):
            for right in predictions[index + 1:]:
                if (left["x_norm"] is not None and left["panel_id"] == right["panel_id"]
                        and left["x_norm"] == right["x_norm"] and left["y_norm"] == right["y_norm"]):
                    left_occ = next(x for x in result["occurrences"] if x["mention_id"] == left["mention_id"])
                    right_occ = next(x for x in result["occurrences"] if x["mention_id"] == right["mention_id"])
                    collisions.append({"event": event["id"], "mode": mode, "a": left, "b": right,
                                       "a_target": labels.get(left["mention_id"]),
                                       "b_target": labels.get(right["mention_id"]),
                                       "same_coreference_id": bool(left_occ.get("coreference_id")
                                           and left_occ.get("coreference_id") == right_occ.get("coreference_id"))})
        rows.append({"scene": event["scene"], "row_index": event["row_index"], "event_id": event["event_id"],
                     "instruction": event["instruction"],
                     "parsed_json": json.dumps({"referents": predictions}, ensure_ascii=False),
                     "parse_ok": "false" if result.get("language_error") else "true",
                     "error_message": result.get("language_error", ""), "prediction_count": len(predictions)})
        occurrence_audit.extend(audit)
    return rows, occurrence_audit, collisions


def build_projected_manifest(events, score_gt):
    rows = []
    for event in events:
        point_list = score_gt[event["id"]]
        panels = event["panels"] or [dict(panel_id="", image_width=0, image_height=0, frame_path="",
                                          video_time=None, telemetry_time=None)]
        for index, panel in enumerate(panels, start=1):
            camera = panel.get("camera")
            for target in point_list:
                projected = (project_world(target["point"], camera, panel["image_width"], panel["image_height"])
                             if camera else {"status": "no_panel_pose"})
                valid = projected.get("in_frustum") is True
                uv = projected.get("normalized_uv_unclipped") if valid else None
                rows.append({
                    "scene": event["scene"], "row_index": event["row_index"], "event_id": event["event_id"],
                    "instruction": event["instruction"], "panel_id": panel["panel_id"], "panel_index": index,
                    "referent_name": target["id"], "image_width": panel["image_width"],
                    "image_height": panel["image_height"], "frame_extracted": str(camera is not None),
                    "projection_valid": "True" if valid else "False",
                    "status": "point_evaluable" if valid else projected.get("status", "projection_invalid"),
                    "gt_u_norm": uv[0] if valid else "", "gt_v_norm": uv[1] if valid else "",
                    "frame_path": panel["frame_path"], "video_frame_time": panel["video_time"],
                    "json_sample_time": panel["telemetry_time"], "evidence_acceptable": "False",
                })
    return rows


def point100_totals(rows):
    tp, fp, fn = (sum(int(row[f"point_{metric}_100"]) for row in rows) for metric in ("tp", "fp", "fn"))
    return {
        "events": len(rows), "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else 0.,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.,
    }


def score(out):
    events = read_json(out / "observations.json")
    selected = read_json(out / "selection.json")
    if selected["status"] != "PREPARED" or len(events) != 200:
        raise ValueError("Refuse scoring because the fixed 200-event input manifest is incomplete")
    if [event["id"] for event in events] != [event["id"] for event in selected["events"]]:
        raise ValueError("Inference cohort differs from fixed sample selection")
    missing = [event["id"] for event in events if not (out / "events" / (event["id"] + ".json")).is_file()]
    if missing:
        raise ValueError(f"Missing frozen predictions for {len(missing)} events")
    score_gt = read_json(out / "score_gt.json")
    manifest_rows = build_projected_manifest(events, score_gt)
    manifest = out / "evaluation/projected_gt_manifest.csv"
    study.write_csv(manifest, manifest_rows, list(manifest_rows[0]))
    summaries, audits, collision_rows, details = {}, {}, {}, {}
    for mode in ("first", "retry"):
        pred_rows, audit_rows, collisions = prediction_rows(events, out, mode, score_gt)
        folder = out / "evaluation" / mode
        pred_path = folder / "predictions.csv"
        study.write_csv(pred_path, pred_rows, study.CSV_COLUMNS)
        subprocess.run([
            sys.executable, str(EVALUATOR), "--manifest", str(manifest), "--pred_csv", str(pred_path),
            "--output_dir", str(folder), "--coordinate_mode", "panel",
        ], check=True, capture_output=True, text=True)
        summaries[mode] = read_json(folder / "2d_eval_summary.json")
        details[mode] = study.read_csv(folder / "2d_eval_detail.csv")
        audits[mode] = audit_rows
        collision_rows[mode] = collisions

    status_counts = Counter()
    ranked_model_count = retry_success = retried_mentions = 0
    chosen_panels = Counter()
    for event in events:
        records = read_json(out / "events" / f"{event['id']}.json")
        for occurrence in records.get("occurrences", []):
            attempts = occurrence.get("attempts", [])
            if not attempts:
                status_counts["no_candidate_frame"] += 1
                continue
            status_counts[attempts[-1]["status"]] += 1
            ranked_model_count += occurrence.get("model_ranked_count", 0)
            retry_success += attempts[-1]["status"] == "point" and len(attempts) > 1
            retried_mentions += len(attempts) > 1
        if records.get("language_error"):
            status_counts["language_error"] += 1

    for row in audits["retry"]:
        if row["panel_id"]:
            chosen_panels[row["panel_id"]] += 1
    event_lookup = {(e["scene"], str(e["row_index"])): e for e in events}
    historical_path = PAPER / "predictions/exp2/qwen3_vl_8b.csv"
    historical_rows = [row for row in study.read_csv(historical_path)
                       if (row["scene"], row["row_index"]) in event_lookup]
    if len(historical_rows) != len(events):
        raise ValueError("Historical same-event baseline rows are incomplete")
    multi_mention_events = {}
    for mode, rows in audits.items():
        selected_by_event = {}
        for row in rows:
            selected_by_event.setdefault(row["event"], []).append(row["panel_id"])
        multi = [panels for panels in selected_by_event.values() if len(panels) > 1]
        multi_mention_events[mode] = {
            "events": len(multi),
            "all_mentions_on_one_frame": sum(None not in panels and len(set(panels)) == 1 for panels in multi),
        }
    clock_results = {}
    for status in {e["clock_fit_status"] for e in events}:
        clock_results[status] = point100_totals([
            row for row in details["retry"]
            if event_lookup[(row["scene"], row["row_index"])]["clock_fit_status"] == status])
    summary = {
        "status": "COMPLETE",
        "sample_count": len(events),
        "samples_by_scene": dict(Counter(event["scene"] for event in events)),
        "sample_seed": selected["seed"],
        "frames_per_event_target": FRAME_COUNT,
        "clock_fit_status_counts": read_json(out / "alignment_summary.json")["clock_fit_status_counts"],
        "events_with_at_least_3_synchronized_frames": read_json(out / "alignment_summary.json")[
            "events_with_at_least_3_synchronized_frames"],
        "mention_status_counts_final": dict(status_counts),
        "mention_status_counts_by_mode": {mode: dict(Counter(row["status"] for row in rows))
                                           for mode, rows in audits.items()},
        "mention_route_counts": dict(Counter(row["route"] for row in audits["retry"])),
        "mentions_with_retry": retried_mentions,
        "retry_resolved_mentions": retry_success,
        "model_selected_frame_ids_total": ranked_model_count,
        "final_selected_frame_distribution": dict(chosen_panels),
        "point_metrics": {mode: {key: value for key, value in score_summary.items()
                                  if key.startswith("point_100") or key in (
                                      "events", "gt_referents", "predictions", "point_tp_100",
                                      "point_fp_100", "point_fn_100", "mean_point_distance_px_100")}
                          for mode, score_summary in summaries.items()},
        "historical_same_events_exp2_qwen3vl8b": point100_totals(historical_rows),
        "retry_point100_by_scene": {scene: point100_totals([r for r in details["retry"] if r["scene"] == scene])
                                    for scene in QUOTAS},
        "retry_point100_by_clock_fit": clock_results,
        "multi_mention_event_frame_reuse": multi_mention_events,
        "exact_coordinate_overlap_pairs": {mode: len(rows) for mode, rows in collision_rows.items()},
        "different_annotated_targets_with_exact_coordinate_overlap": {
            mode: sum(bool(row["a_target"] and row["b_target"] and row["a_target"] != row["b_target"])
                      for row in rows) for mode, rows in collision_rows.items()},
        "unique_literal_identity_diagnostic": {
            mode: {"resolved_mentions": sum(bool(row["target_if_unique"]) for row in rows),
                   "target_in_selected_frame": sum(row["target_in_frame"] for row in rows),
                   "has_point_and_projection": sum(row["distance_to_target_px"] is not None for row in rows),
                   "hits100": sum(row["distance_to_target_px"] is not None and row["distance_to_target_px"] <= 100
                                  for row in rows)}
            for mode, rows in audits.items()
        },
        "different_language_coreference_group_overlap_pairs": {
            mode: sum(not row["same_coreference_id"] for row in rows)
            for mode, rows in collision_rows.items()},
        "annotated_target_count_before_projection_filter": sum(map(len, score_gt.values())),
        "gt_disclosure": "The GT table was used to select evaluable samples and subsequently project anchors for evaluation. GT positions, identities and counts were absent from model inputs.",
        "point_metric_scope": "Point@100 uses projected anchor proxy coordinates on each selected source frame; it is a set-based point score, not mention-to-anchor identity accuracy.",
    }
    save_json(out / "summary.json", summary)
    study.write_csv(out / "evaluation/per_mention_first.csv", audits["first"], list(audits["first"][0]))
    study.write_csv(out / "evaluation/per_mention_retry.csv", audits["retry"], list(audits["retry"][0]))
    save_json(out / "evaluation/exact_coordinate_overlaps.json", collision_rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "transcribe", "align", "infer", "score"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    stage = {"prepare": prepare, "transcribe": transcribe, "align": align, "infer": infer, "score": score}[args.stage]
    stage(args.output.resolve())


if __name__ == "__main__":
    main()
