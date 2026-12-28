"""Validate exported simulation data and provenance without a simulator or torch."""

import hashlib
import json
import math
import operator
import os
import pickle
import stat
from array import array
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np

from vint_train.data.image_preprocessing import validate_image_preprocessing


SPLITS = ("train", "validation", "calibration_temperature", "calibration_threshold", "test")
UNKNOWN_STATUSES = {"timeout", "incomplete_map", "invalid_projection", "indeterminate"}
INDEX_THRESHOLD = 8 * 1024 * 1024


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def positive(value, name):
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be filled in with a positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _parse_row(line, path, line_number):
    try:
        row = json.loads(line)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON: {path}:{line_number}") from exc
    if not isinstance(row, dict):
        raise ValueError(f"Expected an object: {path}:{line_number}")
    return row


class IndexedRelations(Sequence):
    """Read-only JSONL sequence using 64-bit offsets and position-independent reads.

    Initial validation, indexing and raw file hashing share a single scan. No
    cache is trusted across runs. Forked workers may safely inherit a descriptor
    because pread has no shared seek position. Spawned workers reopen on demand.
    """
    @staticmethod
    def _identity(stream):
        s = os.fstat(stream.fileno())
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def __init__(self, path, visit=None):
        self.path = Path(path).resolve()
        self._stream = None
        self._offsets = array("Q")
        self.distance_count = 0
        codes = bytearray()
        digest = hashlib.sha256()
        pos = 0
        with self.path.open("rb") as stream:
            self.identity = self._identity(stream)
            for line_number, line in enumerate(stream, 1):
                digest.update(line)
                if line.strip():
                    row = _parse_row(line, self.path, line_number)
                    if visit is not None:
                        visit(row)
                    label = row.get("reachable")
                    codes.append(3 if label is None else 1 if label == 1 else 2 if row.get("hard_negative") else 0)
                    self.distance_count += int(row.get("distance_valid") is True)
                    self._offsets.append(pos)
                pos += len(line)
            self._check(stream)
        self._offsets.append(pos)
        self.label_codes = np.frombuffer(bytes(codes), dtype=np.uint8)
        self.sha256 = digest.hexdigest()

    def _check(self, stream):
        if self._identity(stream) != self.identity:
            raise ValueError(f"Changed relation file, reload manifest: {self.path}")

    def __len__(self):
        return len(self._offsets) - 1

    def __getstate__(self):
        return dict(self.__dict__, _stream=None)

    def __del__(self):
        stream = getattr(self, "_stream", None)
        if stream is not None:
            stream.close()

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._stream is None:
            self._stream = self.path.open("rb", buffering=0)
        stream = self._stream
        self._check(stream)
        start = self._offsets[index]
        line = os.pread(stream.fileno(), self._offsets[index + 1] - start, start)
        return json.loads(line)

    def __iter__(self):
        with self.path.open("rb") as stream:
            self._check(stream)
            for line in stream:
                if line.strip():
                    yield json.loads(line)
            self._check(stream)


def read_jsonl(path, visit=None):
    if Path(path).stat().st_size > INDEX_THRESHOLD:
        return IndexedRelations(path, visit)
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = _parse_row(line, path, line_number)
            if visit is not None:
                visit(row)
            rows.append(row)
    return rows


def validate_label_definition(labels):
    required = ("label_schema_version", "distance_unit", "max_path_length_m",
                "robot_footprint_id", "planner_config_id", "motion_constraint_id",
                "unknown_space_policy", "query_region", "max_projection_error_m")
    for key in required:
        if key not in labels or labels[key] is None or labels[key] == "":
            raise ValueError(f"Missing label definition: {key}")
    if labels["label_schema_version"] != 1 or labels["distance_unit"] != "meter":
        raise ValueError("Expected label schema 1 with meter distances")
    # The exporter defines these semantics. Keep them in the model and calibration fingerprint.
    for key in ("motion_constraint_id", "query_region"):
        if not isinstance(labels[key], str) or not labels[key].strip():
            raise ValueError(f"Expected a nonempty label definition: {key}")
    result = dict(labels)
    result["max_path_length_m"] = positive(labels["max_path_length_m"], "max_path_length_m")
    tolerance = float(labels["max_projection_error_m"])
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("max_projection_error_m must be finite and nonnegative")
    result["max_projection_error_m"] = tolerance
    return result


def _budget_excluded(row, labels):
    """Recheck the forward-only bounded-curvature lower bound independently."""
    proof = row.get("budget_certificate")
    if not isinstance(proof, dict) or "budget_radius_m" not in labels:
        return False
    radius = positive(labels["budget_radius_m"], "budget_radius_m")
    h = labels["max_path_length_m"]
    length = proof.get("optimistic_length_m")
    if (proof.get("radius_m") != radius or type(length) not in (float, int)
            or not math.isfinite(length) or length <= h):
        return False
    for p in (proof.get("start_xyyaw"), proof.get("goal_xyyaw")):
        if (not isinstance(p, list) or len(p) != 3
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in p)):
            return False
    x, y, a = proof["start_xyyaw"]
    u, v, b = proof["goal_xyyaw"]
    delta = math.hypot(u-x, v-y)
    lo = max(delta/radius, abs(math.remainder(a-b, math.tau)))
    hi = h/radius
    if lo > hi + 1e-7:
        return True
    # A Lipschitz bound on the angle along the path bounds projection on any axis.
    for i in range(32):
        axis = i * math.tau/32
        left = abs(math.remainder(a-axis, math.tau))
        right = abs(math.remainder(b-axis, math.tau))
        def projection(s):
            apex = (left + right + s)/2
            return (2*math.sin(min(math.pi, apex)) - math.sin(left) - math.sin(right)
                    - 2*max(0., apex - math.pi))
        actual = (u-x)*math.cos(axis) + (v-y)*math.sin(axis)
        if actual < radius * min(projection(lo), projection(hi)) - 1e-6:
            return True
    return False


def validate_relation(row, labels, context_size, root, *, image_check=None):
    for key in ("reachable", "path_length_m", "start_projection_error_m", "goal_projection_error_m"):
        if key not in row:
            raise ValueError(f"Relation requires explicit {key} (use null for unknown)")
    for key in ("pair_id", "scene_id", "episode_id", "geometry_map_id",
                "start_pose_ref", "goal_pose_ref", "query_status"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Relation requires nonempty {key}")
    paths = row.get("context_images")
    if not isinstance(paths, list) or len(paths) != context_size + 1:
        raise ValueError(f"{row['pair_id']}: expected oldest-to-current context_size+1 images")
    for path in paths + [row.get("goal_image")]:
        valid = isinstance(path, str) and (image_check(path, row["scene_id"]) if image_check
                                           else (root / path).is_file())
        if not valid:
            raise ValueError(f"{row['pair_id']}: RGB file missing: {path}")
    reachable = row["reachable"]
    if reachable is not None and (type(reachable) is not int or reachable not in (0, 1)):
        raise ValueError("reachable must be 0, 1, or null")
    if type(row.get("distance_valid")) is not bool or type(row.get("is_shortest")) is not bool:
        raise ValueError("distance_valid and is_shortest must be booleans")
    status = row["query_status"]
    errors = [row["start_projection_error_m"], row["goal_projection_error_m"]]
    if any(x is not None and (type(x) not in (int, float) or not math.isfinite(x) or x < 0) for x in errors):
        raise ValueError("Projection errors must be finite and nonnegative, or null")
    if reachable is not None and any(x is None or x > labels["max_projection_error_m"] for x in errors):
        raise ValueError("Known labels require valid endpoint projections")
    length = row["path_length_m"]
    if length is not None and (type(length) not in (int, float) or not math.isfinite(length) or length < 0):
        raise ValueError("path_length_m must be a nonnegative finite number or null")
    bound = labels["max_path_length_m"]
    over_bound = status == "found" and length is not None and length > bound
    if reachable == 1:
        if status != "found" or length is None or length > bound:
            raise ValueError("R=1 requires a found feasible path of length <= H")
        if row["distance_valid"] != row["is_shortest"]:
            raise ValueError("Only verified shortest positive paths supervise D")
    elif reachable == 0:
        if status == "budget_excluded":
            if length is not None or row["is_shortest"] or row["distance_valid"] or not _budget_excluded(row, labels):
                raise ValueError("Invalid bounded-curvature exclusion certificate")
            return row
        certified_disconnected = status == "no_path_certified"
        if certified_disconnected and (length is not None or row["is_shortest"]):
            raise ValueError("Certified disconnection must have path_length_m=null and is_shortest=false")
        if not (certified_disconnected or (over_bound and row["is_shortest"])):
            raise ValueError("R=0 requires certified disconnection or a shortest path > H")
    elif status not in UNKNOWN_STATUSES and not (over_bound and not row["is_shortest"]):
        raise ValueError("Unknown labels need an indeterminate query outcome")
    if reachable != 1 and row["distance_valid"]:
        raise ValueError("Negative/unknown pairs cannot supervise D")
    return row


def load_trajectory(path):
    # Same trusted-local-pickle contract as ViNT_Dataset.
    with Path(path).open("rb") as stream:
        data = pickle.load(stream)
    position = np.asarray(data["position"], dtype=np.float64)
    yaw = np.stack(data["yaw"]).astype(np.float64, copy=False).reshape(-1)
    if position.shape != (len(yaw), 2) or not np.isfinite(position).all() or not np.isfinite(yaw).all():
        raise ValueError(f"Invalid metric XY/radian trajectory: {path}")
    return position, yaw


def load_manifest(path, context_size=3, verify_files=True):
    path = Path(path).resolve()
    with path.open() as stream:
        manifest = json.load(stream)
    if manifest.get("schema_version") != 1:
        raise ValueError("Expected simulation manifest schema_version=1")
    validate_image_preprocessing(manifest.get("image_preprocessing"))
    if not isinstance(manifest.get("platform"), str) or not manifest["platform"].strip():
        raise ValueError("Provide a nonempty platform identifier for the export")
    if manifest.get("coordinate_frame") != "nomad_xy_ccw":
        raise ValueError("Convert exported coordinates to nomad_xy_ccw before training")
    if not manifest.get("data_revision"):
        raise ValueError("Provide an immutable data_revision for the RGB export")
    if not isinstance(manifest.get("splits"), dict) or set(manifest["splits"]) - set(SPLITS):
        raise ValueError(f"splits must use only {SPLITS}")
    manifest["action_scale_m"] = positive(manifest["action_scale_m"], "action_scale_m")
    manifest["action_time_step_s"] = positive(manifest["action_time_step_s"], "action_time_step_s")
    if type(manifest.get("waypoint_spacing")) is not int or manifest["waypoint_spacing"] < 1:
        raise ValueError("waypoint_spacing must be a positive integer")
    labels = validate_label_definition(manifest["label_definition"])
    manifest["label_definition"] = labels
    root = (path.parent / manifest["data_root"]).resolve()
    split_scenes, trajectories, relations, hashes = {}, {}, {}, {}
    trajectory_splits, pair_ids = {}, set()
    image_splits, declared_directories = {}, {}

    def register_image(info, split, scene, name):
        # Hard-linked files can belong to two different pathnames.
        owner = split, scene
        identity = info.st_dev, info.st_ino
        if image_splits.setdefault(identity, owner) != owner:
            raise ValueError(f"RGB reused across splits/scenes: {name}")

    for split in SPLITS:
        spec = manifest["splits"].get(split, {"trajectories": []})
        split_scenes[split] = set()
        trajectories[split] = spec.get("trajectories", [])
        for record in trajectories[split]:
            for key in ("name", "scene_id", "episode_id", "geometry_map_id"):
                if not isinstance(record.get(key), str) or not record[key]:
                    raise ValueError(f"Trajectory requires {key}")
            if record["name"] in trajectory_splits:
                raise ValueError(f"Duplicate trajectory {record['name']}")
            trajectory_splits[record["name"]] = split
            split_scenes[split].add(record["scene_id"])
            trajectory_path = root / record["name"] / "traj_data.pkl"
            folder = trajectory_path.parent.resolve()
            if folder in declared_directories:
                raise ValueError(f"Duplicate trajectory directory: {folder}")
            declared_directories[folder] = split, record["scene_id"]
            if verify_files:
                position, _ = load_trajectory(trajectory_path)
                if len(position) < 2:
                    raise ValueError(f"Trajectory too short: {trajectory_path}")
                for t in range(len(position)):
                    image = folder / f"{t}.jpg"
                    try:
                        info = image.stat()
                    except FileNotFoundError as exc:
                        raise ValueError(f"Missing RGB frame {record['name']}/{t}.jpg") from exc
                    if not stat.S_ISREG(info.st_mode):
                        raise ValueError(f"Missing RGB frame {record['name']}/{t}.jpg")
                    register_image(info, split, record["scene_id"], image)
                hashes[f"trajectory/{record['name']}"] = file_sha256(trajectory_path)

    @lru_cache(maxsize=4096)
    def real_parent(folder):
        return folder.resolve()

    for split in SPLITS:
        relation_file = manifest["splits"].get(split, {}).get("relations")

        @lru_cache(maxsize=65536)
        def image_check(relative, scene):
            image = root / relative
            try:
                info = image.stat()
            except FileNotFoundError:
                return False
            if not stat.S_ISREG(info.st_mode):
                return False
            folder = image.resolve().parent if image.is_symlink() else real_parent(image.parent)
            owner = declared_directories.get(folder)
            if owner is not None and owner != (split, scene):
                raise ValueError(f"Relation RGB conflicts with action trajectory split/scene: {relative}")
            register_image(info, split, scene, relative)
            return True

        def visit(row):
            validate_relation(row, labels, context_size, root, image_check=image_check)
            if row["pair_id"] in pair_ids:
                raise ValueError(f"Duplicate relation pair_id: {row['pair_id']}")
            pair_ids.add(row["pair_id"])
            split_scenes[split].add(row["scene_id"])

        rows = [] if relation_file is None else read_jsonl(path.parent / relation_file, visit)
        if relation_file:
            hashes[f"relations/{split}"] = (rows.sha256 if isinstance(rows, IndexedRelations)
                                           else file_sha256(path.parent / relation_file))
        relations[split] = rows
    for i, first in enumerate(SPLITS):
        for second in SPLITS[i + 1:]:
            overlap = split_scenes[first] & split_scenes[second]
            if overlap:
                raise ValueError(f"Scene leakage between {first} and {second}: {sorted(overlap)}")
    if not trajectories["train"]:
        raise ValueError("Scratch training needs simulation action trajectories")
    return {"manifest": manifest, "path": path, "root": root, "relations": relations,
            "trajectories": trajectories, "scenes": split_scenes,
            "fingerprint": digest_json({"manifest": manifest, "files": hashes}), "file_hashes": hashes}


def training_signature(bundle, context_size, horizon):
    manifest = bundle["manifest"]
    records = bundle["trajectories"]["train"]
    return digest_json({"records": records, "hashes": {r["name"]: bundle["file_hashes"][f"trajectory/{r['name']}"] for r in records},
                        "action_scale_m": manifest["action_scale_m"],
                        "waypoint_spacing": manifest["waypoint_spacing"],
                        "context_size": context_size, "horizon": horizon,
                        **{k: manifest[k] for k in ("action_time_step_s", "data_revision", "image_preprocessing") if k in manifest},
                        **{k: bundle[k] for k in ("end_slack", "goals_per_obs") if k in bundle}})


def load_action_statistics(path, bundle, context_size, horizon):
    with Path(path).open() as stream:
        saved = json.load(stream)
    expected = training_signature(bundle, context_size, horizon)
    if saved.get("schema_version") != 1 or saved.get("training_signature") != expected:
        raise ValueError("Action statistics do not match this training split, scale, or sampling configuration")
    if saved.get("fit_split") != "train":
        raise ValueError("Action bounds must be fitted on the training split only")
    for key in ("action_scale_m", "action_time_step_s"):
        if saved.get(key) != bundle["manifest"][key]:
            raise ValueError(f"Action statistics metadata mismatch: {key}")
    return saved
