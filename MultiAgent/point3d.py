"""Lift a selected RGB pixel to Unity world coordinates using camera-axis depth."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .camera_geometry import camera_values, project_world


def unproject(uv, depth_z, camera, width, height):
    """Top-left normalized pixel and positive forward Z, not radial range."""
    u, v = uv
    if not (0 <= u < 1 and 0 <= v < 1 and math.isfinite(depth_z) and depth_z > 0
            and width > 0 and height > 0):
        raise ValueError("Invalid pixel, image size or depth")
    position, quaternion, fov = camera_values(
        camera["position_world"], camera["rotation_xyzw"], camera["fov_vertical_degrees"])
    focal = height / (2 * math.tan(math.radians(fov) / 2))
    ray = [(u - .5) * width / focal, (.5 - v) * height / focal, 1.]
    return position + Rotation.from_quat(quaternion).apply(ray) * depth_z


def sample_map(image, uv):
    """Median over a 3x3 neighborhood of the corresponding depth pixel."""
    h, w = image.shape
    u, v = uv
    if not (0 <= u < 1 and 0 <= v < 1):
        return None
    x, y = int(u*w), int(v*h)
    patch = image[max(0, y-1):y+2, max(0, x-1):x+2]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(valid)) if len(valid) else None


def project_hits(panel, records):
    """Reproject finite, open-eye collisions from this recording into the selected view."""
    hits = []
    for record in records:
        point = record["gaze_point_world"]
        if point is None or record["validity"] != "valid":
            continue
        result = project_world(point, panel["camera"], panel["image_width"], panel["image_height"])
        if result["in_frustum"]:
            hits.append(dict(uv=result["normalized_uv_unclipped"], z=result["camera_xyz"][2],
                             dt=abs(record["telemetry_time_seconds"] - panel["telemetry_time"]),
                             xyz=point))
    return hits


def estimate_depth(uv, hits, disparity):
    """Local robust scale for relative inverse depth, plus a nearest-hit control."""
    if not hits:
        return dict(depth_z=None, nearest_z=None, method="no_projected_hit")
    distances = np.linalg.norm(np.array([h["uv"] for h in hits]) - uv, axis=1)
    nearest = hits[int(distances.argmin())]["z"]
    if disparity is None:
        return dict(depth_z=nearest, method="nearest_hit")
    query = sample_map(disparity, uv)
    scales, weights = [], []
    if query is not None:
        for hit, distance in zip(hits, distances):
            d = sample_map(disparity, hit["uv"])
            if d is None:
                continue
            # Favor observations on the same visible surface, near the selected time.
            cost = (distance / .065)**2 + (math.log(d / query) / .25)**2 + (hit["dt"] / 1.5)**2
            scales.append(hit["z"] * d)
            weights.append((1 + cost)**-2)
    if not weights:
        return dict(depth_z=nearest, nearest_z=nearest, method="nearest_fallback")
    order = np.argsort(scales)
    cumulative = np.cumsum(np.asarray(weights)[order])
    scale = scales[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    return dict(depth_z=float(scale / query), nearest_z=nearest, method="local_scale",
                scale=float(scale), disparity=query)


def predict(panel, uv, hits=(), *, disparity=None, depth_map=None):
    """Default to sparse hit depth. Optionally use a Z map or relative disparity."""
    if disparity is not None and depth_map is not None:
        raise ValueError("Conflicting depth sources")
    if not panel.get("camera"):
        return dict(method="missing_pose", xyz=None)
    if not all(0 <= n < 1 for n in uv):
        return dict(method="invalid_pixel", xyz=None)
    if depth_map is not None:
        z = sample_map(depth_map, uv)
        estimate = dict(depth_z=z, method="depth_map" if z else "missing_depth")
    else:
        estimate = estimate_depth(uv, hits, disparity)
    estimate["xyz"] = None
    for name, field in (("depth_z", "xyz"), ("nearest_z", "nearest_xyz")):
        if estimate.get(name) is not None:
            point = unproject(uv, estimate[name], panel["camera"], panel["image_width"], panel["image_height"])
            estimate[field] = point.tolist()
    return estimate
