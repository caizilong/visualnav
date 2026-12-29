"""Frozen CARLA v2 evaluation windows. Running the module only prepares indices.

From train/, run python -m vint_train.training.v2_fixed_eval. This reads poses
and manifest records only, never test pixels or model predictions. Each row
fixes the goal and two independent per-window CPU streams, one for sampling
and one for the denoising diagnostic. Models, masks and checkpoints all use
the same streams, independent of the batch size and the selected prefix.
"""

import json
from pathlib import Path

import numpy as np
import torch

from vint_train.data.simulation import file_sha256, load_trajectory
from vint_train.data.trajectory_regions import local_visit_positions, metric_visitation_histograms
from vint_train.models.action_codec import decode_actions, normalize_actions, normalize_rgb
from .relation_metrics import binary_metrics, distance_metrics
from .trajectory_visitation import VisitationMetrics
from .v2_prep import ROOT, PREP, FINGERPRINT


GROUPS = {"validation": ("validation", "Town04", 42620),
          "Town07": ("test", "Town07", 36480), "Town10HD": ("test", "Town10HD", 34680)}
LABELS = ("other", "straight", "left", "right")
SEED = 20461228


def rd_metrics(collected):
    valid = np.asarray(collected['reach_valid'],bool)
    pos = np.asarray(collected['distance_valid'],bool)
    y = np.asarray(collected['target'])[valid]
    logit = np.asarray(collected['logit'],np.float64)[valid]
    p = torch.sigmoid(torch.from_numpy(logit)).numpy()
    results = binary_metrics(p,y)
    # Pairwise rank statistic including 0.5 credit for ties.
    neg = np.sort(logit[y==0])
    positives = logit[y==1]
    if not len(neg) or not len(positives):
        raise ValueError('R/D validation requires both labels')
    ranks = (np.searchsorted(neg,positives,'left')+np.searchsorted(neg,positives,'right'))*.5
    results.update(auc=float(ranks.mean()/len(neg)), positive_fraction=float(y.mean()),
                   mean_probability=float(p.mean()), mean_p_positive=float(p[y==1].mean()),
                   mean_p_negative=float(p[y==0].mean()), unknown=int((~valid).sum()),
                   log_loss=float((np.logaddexp(0,logit)-logit*y).mean()))
    results.update(distance_metrics(collected))
    pred = np.asarray(collected['distance_m'])[pos]
    target = np.asarray(collected['target_distance_m'])[pos]
    results.update(distance_RMSE_m=float(np.sqrt(np.mean((pred-target)**2))),
                   mean_prediction_m=float(pred.mean()),std_prediction_m=float(pred.std()),
                   threshold=.5, calibrated=False)
    return results


def _turns(yaw, anchors, start_id):
    """Complete sustained yaw arcs as in carla_data.check_motion.turns.

    Use a 5 s margin on both sides and omit U-turns. A window belongs to an
    event when its two-second forecast midpoint is inside that event. Keep
    unclassified curved transitions separate from low-curvature windows.
    """
    degrees = np.degrees(np.unwrap(yaw))
    direction = np.diff(degrees)
    sign = np.where(abs(direction) > .25, np.sign(direction), 0)
    cuts = np.r_[0, np.flatnonzero(np.diff(sign)) + 1, len(sign)]
    straight = np.ptp(degrees[anchors[:, None] + np.arange(9)], axis=1) <= 5
    label = straight.astype(np.int8)
    event = np.full(len(anchors), -1, np.int32)
    for i, j in zip(cuts, cuts[1:]):
        angle = degrees[j] - degrees[i]
        if i >= 20 and j < len(yaw) - 20 and sign[i] and 45 <= abs(angle) < 150:
            active = (i <= anchors + 4) & (anchors + 4 < j)
            label[active] = 2 if angle > 0 else 3
            event[active] = start_id
            start_id += 1
    return label, event, start_id


def _counts(data):
    return dict(rows=len(data["t"]), families=len(np.unique(data["family"])),
                turns=len(np.unique(data["event"][data["event"] >= 0])),
                **{label: int(np.sum(data["label"] == i)) for i, label in enumerate(LABELS)},
                goal_before_2s=int(np.sum(data["offset"] < 8)),
                goal_at_least_4s=int(np.sum(data["offset"] >= 16)))


def _prepare_group(segments, seed):
    rng = np.random.default_rng(seed)
    pieces, next_id = [], 0
    families = sorted({r["route_family_id"] for r in segments})
    for i, row in enumerate(segments):
        _, yaw = load_trajectory(ROOT / row["name"] / "traj_data.pkl")
        if len(yaw) != row["frames"] or len(yaw) <= 11:
            raise ValueError("Invalid segment " + row["name"])
        t = np.arange(3, len(yaw)-8, dtype=np.int32)
        label, event, next_id = _turns(yaw, t, next_id)
        remaining = len(yaw) - t - 1
        # Condition on valid same-segment forward actions, never mined negatives.
        offset = rng.integers(4, np.minimum(19, remaining) + 1, dtype=np.int32)
        pieces.append(dict(segment=np.full_like(t, i), t=t, offset=offset,
                           family=np.full_like(t, families.index(row["route_family_id"])),
                           label=label, event=event,
                           noise_seed=rng.integers(0, 2**62, len(t), dtype=np.int64)))
    order = rng.permutation(sum(len(x["t"]) for x in pieces))
    data = {k: np.concatenate([x[k] for x in pieces])[order] for k in pieces[0]}
    # The CPU generator seeds its MT state from 32 bits. Allocate disjoint
    # 100k ranges by split and reserve the high bit for denoising loss.
    data["noise_seed"] = np.argsort(data["noise_seed"]) + SEED + (seed-SEED)*100000
    return data


def prepare_indices(out=PREP):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT/"manifest.json").read_text())
    if (manifest["coordinate_frame"], manifest["waypoint_spacing"], manifest["action_time_step_s"],
            manifest["image_preprocessing"]) != ("nomad_xy_ccw", 1, .25, "fisheye_letterbox_v1"):
        raise ValueError("Unexpected CARLA export")
    audit = json.loads((ROOT/"reports/export_audit.json").read_text())
    if audit["data_fingerprint"] != FINGERPRINT:
        raise ValueError("Source fingerprint changed")
    info = dict(version=1, seed=SEED, fingerprint=FINGERPRINT, manifest_sha256=file_sha256(ROOT/"manifest.json"),
                label_order=LABELS, context_offsets=[-3, -2, -1, 0], action_steps=8, samples=4,
                masks={"goal": 0, "goal_free": 1}, groups={},
                offsets="One uniform valid forward offset per anchor, 4 to min(19, remaining).",
                strata="Trajectory yaw at 4 Hz. Midpoint in complete 45 to <150 deg sustained turn with "
                       "5 s context per side. Straight if heading range over 2 s <=5 deg and no turn.",
                noise="Per-row CPU torch.Generator(seed) for DDPM, seed + 2^31 for denoising MSE.",
                pilot="Prefix of a fixed random permutation of Town04 validation.")
    for k, (group, (split, town, expected)) in enumerate(GROUPS.items()):
        rows = [r for r in manifest["splits"][split]["trajectories"] if r["map"] == town]
        data = _prepare_group(rows, SEED+k)
        if len(data["t"]) != expected or len(np.unique(data["noise_seed"])) != expected:
            raise ValueError("Window count or RNG collision in " + group)
        path = out / f"fixed_{group}.npz"
        np.savez_compressed(path, **data)
        desc = dict(split=split, town=town, sha256=file_sha256(path),
                    segments=[r["name"] for r in rows], counts=_counts(data))
        if split == "validation":
            desc["pilot512"] = _counts({k: v[:512] for k, v in data.items()})
        info["groups"][group] = desc
    (out/"fixed_eval.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


def _windows(group, limit, out):
    if group not in GROUPS or (group != "validation" and limit is not None):
        raise ValueError("Use validation for pilots. Test groups require an explicit full run.")
    if limit is not None and (not isinstance(limit, int) or not 1 <= limit <= GROUPS[group][2]):
        raise ValueError("Invalid fixed prefix size")
    info = json.loads((out/"fixed_eval.json").read_text())
    desc = info["groups"][group]
    path = out/f"fixed_{group}.npz"
    if (info["version"] != 1 or info["fingerprint"] != FINGERPRINT or
            file_sha256(ROOT/"manifest.json") != info["manifest_sha256"] or file_sha256(path) != desc["sha256"]):
        raise ValueError("Fixed index or source changed")
    manifest = json.loads((ROOT/"manifest.json").read_text())
    split, town, expected = GROUPS[group]
    segments = [r["name"] for r in manifest["splits"][split]["trajectories"] if r["map"] == town]
    if (segments != desc["segments"] or desc["split"] != split or desc["town"] != town or
            expected != desc["counts"]["rows"]):
        raise ValueError("Incorrect fixed split or segment order")
    with np.load(path, allow_pickle=False) as arrays:
        data = {k: arrays[k][:limit] for k in arrays.files}
    if len(data["t"]) != (limit or expected) or np.any((data["offset"] < 4) | (data["offset"] > 19)):
        raise ValueError("Malformed fixed windows")
    local = np.zeros((len(data["t"]), 16, 2), dtype=np.float64)
    remaining = np.empty(len(local), dtype=np.int32)
    for i in np.unique(data["segment"]):
        pos, yaw = load_trajectory(ROOT / desc["segments"][i] / "traj_data.pkl")
        at = np.flatnonzero(data["segment"] == i)
        t = data["t"][at]
        remaining[at] = len(yaw) - t - 1
        if np.any((t < 3) | (remaining[at] < 8) | (data["offset"][at] > remaining[at])):
            raise ValueError("Cross-segment evaluation window")
        steps = t[:, None] + np.arange(1, 17)
        xy = pos[steps.clip(max=len(yaw)-1)] - pos[t, None]
        local[at] = local_visit_positions(xy, yaw[t])
    return data, desc, local, remaining


def _draw(model, cond, targets, seeds, config, scheduler):
    """Keep DDPM and MSE paired at the individual anchor, even in uneven batches.

    The local diffusers version accepts only a single generator per scheduler
    step. Use the actual scheduler once per anchor on the CPU, with all of
    the expensive network calls batched on the model's device.
    """
    b = len(seeds)
    loss_rng = [torch.Generator().manual_seed(int(x) + 2**31) for x in seeds]
    eps = torch.stack([torch.randn((8, 2), generator=g) for g in loss_rng])
    ts = torch.stack([torch.randint(10, (), generator=g) for g in loss_rng])
    normalized = normalize_actions(targets / config["action_scale_m"], config["action_stats"])
    noisy = scheduler.add_noise(normalized, eps, ts)
    pred = model("noise_pred_net", sample=noisy.to(cond.device), timestep=ts.to(cond.device),
                 global_cond=cond)
    losses = (pred.float().cpu()-eps).square().mean((1, 2))

    rng = [torch.Generator().manual_seed(int(x)) for x in seeds]
    action = torch.stack([torch.randn((4, 8, 2), generator=g) for g in rng])
    repeated = cond.repeat_interleave(4, dim=0)
    for t in scheduler.timesteps:
        pred = model("noise_pred_net", sample=action.flatten(0, 1).to(cond.device),
                     timestep=t, global_cond=repeated).reshape_as(action).float().cpu()
        action = torch.stack([scheduler.step(pred[i], t, action[i], generator=g).prev_sample
                              for i, g in enumerate(rng)])
    sample = decode_actions(action.flatten(0, 1), config["action_stats"], config["action_scale_m"])
    return sample.reshape(b, 4, 8, 2), losses


def _summary(metrics, data):
    if not all(np.isfinite(v).all() for v in metrics.values()):
        raise FloatingPointError("Nonfinite fixed-evaluation metrics")
    def mean(keep, group_by=None):
        n = int(np.sum(keep))
        if n == 0:
            return dict(sampled_action_windows=0, **{k: None for k in metrics})
        result = {"sampled_action_windows": n}
        if group_by is not None:
            groups, inv, weights = np.unique(data[group_by][keep], return_inverse=True, return_counts=True)
            result["groups"] = len(groups)
        for key, values in metrics.items():
            sample = values[keep]
            if group_by is not None:
                sample = np.bincount(inv, weights=sample) / weights
            result[key] = float(np.mean(sample, dtype=np.float64))
        return result

    main = np.ones(len(data["t"]), bool)
    label, offset = data["label"], data["offset"]
    strata = {name: mean(label == i) for i, name in enumerate(LABELS)}
    strata.update(turn=mean(label >= 2), turn_event_macro=mean(label >= 2, "event"),
                  near=mean(offset < 8), at_least_2s=mean(offset >= 8), at_least_4s=mean(offset >= 16),
                  family_macro=mean(main, "family"))
    return dict(mean(main), strata=strata)


def _space_protocol(spatial, prep, local, remaining, matched_steps):
    """Native supervision or the strict common 16-step gate for A3/A4."""
    definition = spatial["discretization"]
    horizon = spatial.get("visitation_horizon_steps", 8)
    if horizon not in (8, 16):
        raise ValueError("Fixed v2 spatial evaluation supports 8 and 16 steps")
    if matched_steps is not None:
        if matched_steps not in (8, 16) or horizon != 16:
            raise ValueError("Matched evaluation needs a 16-step loader and an 8- or 16-step target")
        stats = json.loads((prep/"matched_spatial_priors.json").read_text())
        if stats["data_fingerprint"] != FINGERPRINT:
            raise ValueError("Incorrect paired spatial prior")
        prior = stats["by_target_steps"][str(matched_steps)]["probability_flat"]
    else:
        path = ROOT/"trajectory_region_statistics.json" if horizon == 16 else prep/"trajectory_region_statistics_8.json"
        stats = json.loads(path.read_text())
        prior = stats["visitation_prior"]["probability_flat"]
        if spatial.get("prior_probability", prior) != prior:
            raise ValueError("Mismatched training prior")
    if stats["fit_split"] != "train" or definition != stats["definition"]:
        raise ValueError("Wrong split or bins for spatial evaluation")
    steps = matched_steps or horizon
    histogram, counts = metric_visitation_histograms(local[:, :steps], definition)
    eligible = (remaining >= horizon) & (counts > 0)
    if matched_steps is not None:
        eligible &= (np.linalg.norm(local[:, :8], axis=-1) > definition["stationary_epsilon_m"]).any(axis=1)
    return histogram, counts, eligible, prior


def _side_metrics(histogram, probabilities, valid):
    report = {}
    for name, sector in (("left_front", 1), ("right_front", 5)):
        y = histogram[valid, sector].sum(axis=-1)
        prediction = probabilities[valid, sector].sum(axis=-1)
        error = np.abs(prediction-y)
        hit = y > 0
        report[name] = dict(visited_windows=int(hit.sum()),
                            mass_mae=float(error.mean()) if len(y) else None,
                            mass_mae_when_visited=float(error[hit].mean()) if hit.any() else None)
    return report


@torch.no_grad()
def evaluate_fixed(model, config, device, limit=256, batch_size=16, modes=("goal", "goal_free"),
                   memory=None, *, group="validation", image_loader=None, details_path=None,
                   prep=PREP, matched_steps=None):
    """Evaluate EMA or frozen models using a shared Town04 prefix or a whole group.

    With limit=None the named split is scored in full. Always report test
    towns separately. The optional image_loader(segment_name, frame_index)
    should return the same unnormalised RGB as ViNT_Dataset._load_image.
    Set matched_steps only for the paired A3/A4 experiment that used
    v2_ablation_protocol.matched_spatial_batch in training.
    """
    from vint_train.data.data_utils import img_path_to_data
    from vint_train.inference.rgb_policy import make_noise_scheduler
    from vint_train.models.memory_policy import apply_memory, encode_window
    from .simulation_train import action_sample_metrics

    modes = tuple(modes)
    if (not modes or not set(modes) <= {"goal", "goal_free"} or len(set(modes)) != len(modes)
            or batch_size < 1):
        raise ValueError("Expected distinct goal/goal_free modes and positive batch size")
    if (config["len_traj_pred"] != 8 or config["num_diffusion_iters"] != 10 or
            config["context_size"] != 3 or list(config["image_size"]) != [96, 96] or
            config["image_preprocessing"] != "fisheye_letterbox_v1"):
        raise ValueError("Unexpected v2 evaluation configuration")
    stats = json.loads((ROOT/"action_stats.json").read_text())
    if config["action_scale_m"] != stats["action_scale_m"] or config["action_stats"] != stats["action_stats"]:
        raise ValueError("Action normalization differs from v2")
    data, desc, local, remaining = _windows(group, limit, Path(prep))
    n = len(local)
    if image_loader is None:
        def load(name, t):
            return img_path_to_data(ROOT/name/f"{t}.jpg", config["image_size"],
                                    image_preprocessing=config["image_preprocessing"])
        image_loader = load
    scheduler = make_noise_scheduler(config)
    scheduler.set_timesteps(10)
    spatial = config.get("spatial_bottleneck", {})
    supervised = spatial.get("enabled") and spatial.get("visitation_head_trained",
                                                        spatial.get("lambda_visitation", 0) > 0)
    if matched_steps is not None and not supervised:
        raise ValueError("Expected trained spatial head for the matched evaluation")
    if supervised:
        histogram, counts, eligible, prior = _space_protocol(spatial, Path(prep), local, remaining, matched_steps)
        horizon = spatial.get("visitation_horizon_steps", 8)
        visits = {m: VisitationMetrics(True, prior) for m in modes}
        valid = {m: eligible & ((m == "goal_free") | (data["offset"] >= horizon)) for m in modes}
        probability = {m: np.empty(histogram.shape, dtype=np.float32) for m in modes}
    target = torch.from_numpy(local[:, :8]).float()
    outputs = {m: {} for m in modes}
    details = dict(**data, target_xy_m=target.numpy(), index_sha256=desc["sha256"])
    device = torch.device(device)
    trained, training_memory = model.training, memory is not None and memory.training
    model.eval()
    if memory is not None:
        memory.eval()
    try:
        for start in range(0, n, batch_size):
            sl = slice(start, min(n, start+batch_size))
            observations, goals = [], []
            for seg, t, d in zip(data["segment"][sl], data["t"][sl], data["offset"][sl]):
                name = desc["segments"][seg]
                observations.append(torch.cat([image_loader(name, i) for i in range(t-3, t+1)]))
                if "goal" in modes:
                    goals.append(image_loader(name, int(t+d)))
            obs = torch.stack(observations).to(device)
            visible = torch.stack(goals).to(device) if goals else None
            for mode in modes:
                hidden = mode == "goal_free"
                goal = torch.zeros_like(obs[:, -3:]) if hidden else visible
                mask = torch.full((len(obs),), int(hidden), dtype=torch.long, device=device)
                encoded = model("vision_encoder", obs_img=normalize_rgb(obs), goal_img=normalize_rgb(goal),
                                input_goal_mask=mask, return_visitation=bool(supervised))
                condition = encoded["condition"] if supervised else encoded
                if supervised:
                    logits = encoded["visitation_logits"].float().cpu()
                    if not torch.isfinite(logits).all():
                        raise FloatingPointError("Nonfinite spatial prediction")
                    probability[mode][sl] = torch.softmax(logits.flatten(1), dim=1).view_as(logits).numpy()
                    visits[mode].update(logits, torch.from_numpy(histogram[sl]).float(),
                                        torch.from_numpy(valid[mode][sl]),
                                        torch.from_numpy(counts[sl]))
                if memory is not None and not hidden:
                    window = encode_window(model, obs, goal, mask)
                    condition = apply_memory(memory, window)["condition"]
                samples, losses = _draw(model, condition, target[sl], data["noise_seed"][sl], config, scheduler)
                values = action_sample_metrics(samples, target[sl])
                values["diffusion_loss"] = losses
                for k, v in values.items():
                    outputs[mode].setdefault(k, []).append(v.numpy())
                if details_path is not None:
                    details.setdefault(mode+"_xy_m", []).append(samples.numpy())
    finally:
        model.train(trained)
        if memory is not None:
            memory.train(training_memory)
    result = {}
    for mode in modes:
        metrics = {k: np.concatenate(v) for k, v in outputs[mode].items()}
        result[mode] = _summary(metrics, data)
        result[mode].update(index_sha256=desc["sha256"], split=group, trajectories_per_window=4)
        if supervised:
            result[mode]["visitation"] = visits[mode].report()
            result[mode]["visitation"].update(target_steps=matched_steps or horizon,
                                              eligibility_steps=horizon,
                                              **_side_metrics(histogram, probability[mode], valid[mode]))
            if details_path is not None:
                details["spatial_target"] = np.where(eligible[:, None, None], histogram, 0.)
                details[mode+"_spatial_valid"] = valid[mode]
                details[mode+"_spatial_prediction"] = probability[mode]
        if details_path is not None:
            details[mode+"_xy_m"] = np.concatenate(details[mode+"_xy_m"])
            details.update({mode+"_"+k: v for k, v in metrics.items()})
    if details_path is not None:
        np.savez_compressed(details_path, **details)
    return result


if __name__ == "__main__":
    groups = prepare_indices()["groups"]
    for name, group in groups.items():
        print(name, group["counts"], group.get("pilot512", ""))
