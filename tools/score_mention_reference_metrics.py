"""Score mapped mention occurrences against their own referents, allowing coreference reuse."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO / "artifacts/implicit_reference_holdout_100"
MANIFEST = REPO.parent / "experiments/implicit_reference_holdout_100/evaluation/manifest.csv"
ARMS = ("baseline", "implicit_previous", "implicit_action_role", "action_role_original_gaze")

# Rules describe dataset names or the parent anchor used for a specific phrase.
ALIASES = {
    "assistant": "person", "colleague": "person", "fellow": "person",
    "other person": "person", "box": "cargo", "brush": "broom",
    "computer": "pc", "shelf": "bookshelf", "table": "dining table",
    "kitchen table": "dining table", "small table": "table",
    "wooden table": "table", "blue armchair": "armchair",
    "red sofa": "sofa", "small building": "building",
    "rear building": "building", "floor lamp": "lamp",
    "person by the door": "person", "curtains": "curtain",
}
PARENT_ANCHORS = {
    "cabinet top": "cabinet",
    "detergent bottle cap": "detergent bottle",
    "cockpit door": "helicopter",
    "table surface": "table", "table's left side": "table",
    "vacuum cleaner handle": "vacuum cleaner", "sink rim": "sink",
    "overhead cabinet's lower panel": "overhead cabinet",
    "edge of the platform": "platform", "center of the platform": "platform",
    "curtains' lower edge": "curtains", "curtains' left edge": "curtains",
    "above the sink area": "sink", "stove front": "stove",
    "blue sofa's right side": "blue sofa", "window sill": "window",
    "window area": "window", "window's right side": "window",
    "nearby window glass": "window", "cargo bay door": "truck",
    "washing machine door": "washing machine", "seal": "washing machine",
    "washing machine door rim": "washing machine",
    "desk surface": "desk", "lamp cord": "lamp", "tailgate": "truck",
    "nightstand's top surface": "nightstand",
    "bedside lamp base": "bedside lamp", "rear cover": "forklift",
}
OUT_OF_SCOPE = {
    "halfway", "clutter", "display issues", "right",
}
PRONOUNS = {"it", "them", "him", "her", "he", "she", "they"}
OWNER_REFERENCES = {"its label", "label", "its backrest", "its position", "its alignment", "its status"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    text = text.casefold().replace("’", "'").replace("_", " ")
    return re.sub(r"^(?:the|a|an|this|that|these|those)\s+", "", " ".join(text.split()))


def anchor_candidates(phrase, labels):
    # Anchor IDs remain intact. The unnumbered name is only a search key.
    visited = set()
    while phrase and phrase not in visited:
        visited.add(phrase)
        exact = {label for label in labels if normalize(label) == phrase}
        if exact:
            return exact
        numbered = {label for label in labels
                    if re.sub(r"\d+$", "", normalize(label)) == phrase}
        if numbered:
            return numbered
        phrase = ALIASES.get(phrase)
    return set()


def related_anchor(phrase, before, after):
    if phrase in {"right", "center", "right edge", "right side of the shelf"}:
        if phrase.endswith("of the shelf") or re.match(r"\s+of the shelf\b", after):
            return "shelf"
    if phrase == "area":
        nearby = re.match(r"\s+near (?:the )?(room\d+|dining table)\b", after)
        if nearby:
            return nearby[1]
    if phrase == "doorway":
        room = re.match(r"\s+of (room\d+)\b", after)
        if room:
            return room[1]
    if phrase == "lower edge" and "stove front" in before:
        return "stove"
    if phrase == "surface" and re.search(r"\bthe stove, wipe\s*$", before):
        return "stove"
    if phrase == "its label" and re.search(r"\bfile for\s*$", before):
        return "file"
    if phrase == "its status" and "cockpit door" in before and "helicopter" in before:
        return "helicopter"
    if phrase == "window" and re.match(r"\s+of the small building\b", after):
        return "building"
    return PARENT_ANCHORS.get(phrase)


def occurrence_targets(mentions, labels, annotations, instruction, *, ordered_labels=None,
                       ignored_spans=()):
    """Map text to GT identities without consulting predicted frames or points."""
    phrases = {mention["mention_id"]: normalize(mention["text"]) for mention in mentions}
    candidates, annotated, excluded = {}, {}, set()
    for mention in mentions:
        mid = mention["mention_id"]
        left, right = mention["span"]
        phrase = phrases[mid]
        if (left, right) in ignored_spans:
            excluded.add(mid)
            candidates[mid] = set()
            continue
        if target := annotations.get((left, right)):
            annotated[mid] = target
        matches = anchor_candidates(phrase, labels)
        if phrase == "over there" and re.fullmatch(r"move (?:this|that|the) chair over there[.!]?", instruction.casefold().strip()):
            places = {label for label in labels if re.fullmatch(r"point[a-z0-9]+", label.casefold())}
            if len(places) == 1 and labels - places == anchor_candidates("chair", labels):
                matches = places
        if not matches:
            parent = related_anchor(phrase, instruction[:left].casefold(), instruction[right:].casefold())
            name = parent or phrase
            matches = anchor_candidates(name, labels)
        if not matches and mid not in annotated and phrase in OUT_OF_SCOPE:
            excluded.add(mid)
        candidates[mid] = matches

    # GT annotations preserve the order of same-class entities in the instruction.
    # Owner references and pronouns inherit identity without consuming another ID.
    resolved = dict(annotated)
    if ordered_labels is not None:
        if len(ordered_labels) != len(set(ordered_labels)) or set(ordered_labels) != labels:
            raise ValueError("Ordered GT labels must contain each target exactly once")
        used = set()
        for mention in sorted(mentions, key=lambda item: item["span"]):
            mid = mention["mention_id"]
            if mid in resolved:
                used.add(resolved[mid])
                continue
            phrase = phrases[mid]
            matches = candidates[mid]
            if mid in excluded or phrase in PRONOUNS | OWNER_REFERENCES:
                continue
            remaining = [label for label in ordered_labels if label in matches and label not in used]
            if len(matches) > 1 and remaining:
                resolved[mid] = remaining[0]
            elif len(matches) == 1:
                resolved[mid] = next(iter(matches))
            if mid in resolved:
                used.add(resolved[mid])
        for mid, target in resolved.items():
            candidates[mid] = {target}

    parent = {mention["mention_id"]: mention["mention_id"] for mention in mentions}
    group_targets = {mid: {resolved[mid]} if mid in resolved else
                     (matches.copy() if len(matches) == 1 else set())
                     for mid, matches in candidates.items()}

    def find(mention_id):
        while parent[mention_id] != mention_id:
            parent[mention_id] = parent[parent[mention_id]]
            mention_id = parent[mention_id]
        return mention_id

    for mention in mentions:
        mid = mention["mention_id"]
        antecedent = mention.get("antecedent")
        phrase = phrases[mid]
        if antecedent in parent and mid not in excluded and antecedent not in excluded:
            if phrase in PRONOUNS | OWNER_REFERENCES or phrase == phrases[antecedent]:
                current_root, previous_root = find(mid), find(antecedent)
                current_targets, previous_targets = group_targets[current_root], group_targets[previous_root]
                if current_targets and previous_targets and current_targets.isdisjoint(previous_targets):
                    continue
                parent[current_root] = previous_root
                group_targets[previous_root] = current_targets | previous_targets

    groups = defaultdict(list)
    for mid in parent:
        if mid not in excluded:
            groups[find(mid)].append(mid)
    targets = {}
    for group in groups.values():
        evidence = [{annotated[mid]} if mid in annotated else candidates[mid]
                    for mid in group if mid in annotated or candidates[mid]]
        shared = set.intersection(*evidence) if evidence else set()
        for mid in group:
            available = {annotated[mid]} if mid in annotated else (shared or candidates[mid])
            if len(available) == 1:
                targets[mid] = next(iter(available))
            candidates[mid] = available
    return targets, candidates, excluded


def run(artifacts=ARTIFACTS, manifest=MANIFEST):
    event_ids = read_json(artifacts / "protocol.json")["events"]
    annotations = read_json(artifacts / "reference_annotations.json")
    correction_path = artifacts / "annotation_corrections.json"
    corrections = read_json(correction_path) if correction_path.exists() else {"events": {}}
    projections = {}
    labels = defaultdict(set)
    ordered_labels = defaultdict(list)
    instructions = {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            event_id = f"{row['scene']}_{row['row_index']}"
            instructions[event_id] = row["instruction"]
            label = row["referent_name"]
            if label not in labels[event_id]:
                ordered_labels[event_id].append(label)
            labels[event_id].add(label)
            if row["projection_valid"] == "True":
                projections[event_id, row["panel_id"], row["referent_name"]] = (
                    float(row["gt_u_norm"]), float(row["gt_v_norm"]),
                    float(row["image_width"]), float(row["image_height"]),
                )

    addition_path = artifacts / "gt_projection_additions.json"
    expected_additions = {(eid, target["id"]) for eid, edit in corrections["events"].items()
                          for target in edit.get("add_targets", [])}
    if expected_additions:
        additions = read_json(addition_path)
        if (additions["corrections_sha256"] != hashlib.sha256(correction_path.read_bytes()).hexdigest()
                or additions["source_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()):
            raise ValueError("Regenerate GT projections after changing corrections or source manifest")
        if {(item["event"], item["target"]) for item in additions["targets"]} != expected_additions:
            raise ValueError("GT projection additions differ from annotation corrections")
        for item in additions["targets"]:
            event_id, label = item["event"], item["target"]
            if label not in labels[event_id]:
                ordered_labels[event_id].append(label)
            labels[event_id].add(label)
            for panel in item["panels"]:
                if panel["projection_valid"]:
                    projections[event_id, panel["panel_id"], label] = (
                        *panel["uv"], panel["image_width"], panel["image_height"],
                    )

    totals = {arm: Counter() for arm in ARMS}
    by_kind = {arm: defaultdict(Counter) for arm in ARMS}
    audited = []
    unmapped = []
    excluded = []
    for event_id in event_ids:
        paired = read_json(artifacts / "paired" / f"{event_id}.json")["results"]
        mentions = [row["mention"] for row in paired]
        instruction = instructions[event_id]
        explicit = {}
        for annotation in annotations.get(event_id, []):
            left, right = annotation["span"]
            target = annotation["target"]
            if instruction[left:right] != annotation["text"] or target not in labels[event_id]:
                raise ValueError(f"Annotation does not match instruction or GT for {event_id}: {annotation}")
            explicit[left, right] = target
        edit = corrections["events"].get(event_id, {})
        if edit and edit["instruction"] != instruction:
            raise ValueError(f"Correction instruction mismatch for {event_id}")
        ignored = set()
        for decision in edit.get("decisions", []):
            left, right = decision["span"]
            mention = next(item for item in mentions if item["mention_id"] == decision["mention_id"])
            if (instruction[left:right] != decision["text"] or mention["span"] != [left, right]
                    or mention["text"] != decision["text"]):
                raise ValueError(f"Correction span mismatch for {event_id}: {decision}")
            if decision["action"] == "ignore":
                ignored.add((left, right))
            elif decision["action"] == "map" and decision["target"] in labels[event_id]:
                explicit[left, right] = decision["target"]
            else:
                raise ValueError(f"Invalid correction for {event_id}: {decision}")
        targets, candidates, out_of_scope = occurrence_targets(
            mentions, labels[event_id], explicit, instruction,
            ordered_labels=ordered_labels[event_id], ignored_spans=ignored)

        for row in paired:
            mention = row["mention"]
            mid = mention["mention_id"]
            target = targets.get(mid)
            if target is None:
                entry = dict(event=event_id, mention=mention["text"], mention_id=mid,
                             antecedent=mention.get("antecedent"), candidate_targets=sorted(candidates[mid]))
                (excluded if mid in out_of_scope else unmapped).append(entry)
                continue

            for arm in ARMS:
                prediction = (row["implicit_action_role"] if arm == "action_role_original_gaze"
                              and mention["kind"] != "pronoun" else row[arm])
                panel_id = prediction.get("panel_id") if prediction else None
                point = prediction.get("point") if prediction else None
                distance = None
                if panel_id and point:
                    gt = projections.get((event_id, panel_id, target))
                    if gt:
                        u, v, width, height = gt
                        distance = math.hypot((float(point[0]) - u) * width,
                                              (float(point[1]) - v) * height)
                hit = distance is not None and distance <= 100
                present = bool(panel_id and point)
                totals[arm]["targets"] += 1
                totals[arm]["predictions"] += int(present)
                totals[arm]["tp"] += int(hit)
                totals[arm]["fp"] += int(present and not hit)
                totals[arm]["fn"] += int(not hit)
                counts = by_kind[arm][mention.get("kind") or "unclassified"]
                counts.update(targets=1, predictions=int(present), tp=int(hit),
                              fp=int(present and not hit), fn=int(not hit))
                if arm == "implicit_previous":
                    audited.append({"event": event_id, "mention_id": mention["mention_id"],
                                    "mention": mention["text"], "kind": mention.get("kind"),
                                    "target": target, "antecedent": mention.get("antecedent"),
                                    "panel_id": panel_id, "distance_px": distance, "hit100": hit})

    metrics = {}
    for arm, counts in totals.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        metrics[arm] = {**dict(counts), "precision": precision, "recall": recall,
                        "f1": 2 * precision * recall / (precision + recall)
                        if precision + recall else 0.0,
                        "by_kind": {kind: dict(values) for kind, values in by_kind[arm].items()}}

    total = len(audited) + len(unmapped) + len(excluded)
    result = {
        "metric": "mention-level Point@100 on target-mapped occurrences",
        "matching": "Each occurrence is scored against its own mapped referent. Multiple coreferential mentions may match the same physical referent.",
        "same_class_identity": "GT target order follows instruction occurrence order. Owner references and pronouns reuse their antecedent identity.",
        "annotation_corrections": correction_path.name if correction_path.exists() else None,
        "mapped_occurrences": len(audited),
        "unmapped_occurrences": len(unmapped),
        "excluded_occurrences": len(excluded),
        "total_occurrences": total,
        "coverage": len(audited) / total,
        "coverage_of_in_scope_occurrences": len(audited) / (total - len(excluded)),
        "metrics": metrics,
        "implicit_previous_audit": audited,
        "unmapped": unmapped,
        "out_of_scope": excluded,
    }
    output = artifacts / "mention_level_metrics.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "mapped": result["mapped_occurrences"],
                      "unmapped": len(unmapped), "excluded": len(excluded), "coverage": result["coverage"],
                      "metrics": {arm: {k: v for k, v in values.items() if k != "by_kind"}
                                  for arm, values in metrics.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    run(args.artifacts, args.manifest)
