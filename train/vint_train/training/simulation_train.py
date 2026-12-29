"""Train NoMaD from scratch on exported trajectories with optional spatial and relation supervision."""

import copy
import itertools
import json
import math
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler, Subset
from diffusers.training_utils import EMAModel

from vint_train.data.simulation import load_manifest, load_action_statistics
from vint_train.data.goal_relation_dataset import GoalRelationDataset
from vint_train.data.vint_dataset import ViNT_Dataset
from vint_train.models.factory import build_model
from vint_train.models.action_codec import normalize_rgb, validate_action_stats
from vint_train.inference.rgb_policy import make_noise_scheduler, score_rgb_pairs, sample_conditioned_actions
from .checkpoint import save_checkpoint
from .simulation_checkpoint import WINDOW_FIELDS, make_sim_checkpoint, restore_sim_checkpoint
from .goal_relation_train import (action_loss_sums, relation_loss_sums, relation_weight,
                                  window_denominators, weighted_loss, optimizer_update)
from .relation_metrics import binary_metrics, distance_metrics
from .trajectory_visitation import VisitationMetrics
from .experiment_protocol import (RNG_PROTOCOL, DiffusionStreams, stream_seed, branch_rng,
                                  audit_scratch_initialization)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@contextmanager
def isolated_evaluation_rng(cuda_devices):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def loader_for(dataset, batch_size, workers, seed, shuffle=True):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      drop_last=False, persistent_workers=False, worker_init_fn=seed_worker,
                      generator=generator, pin_memory=torch.cuda.is_available())


class _ReplayDataset:
    """Advance worker RNGs on the original indices without decoding images twice."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, item):
        index, replay = item
        if not replay:
            return self.dataset[index]
        data = self.dataset
        while isinstance(data, Subset):
            index, data = data.indices[index], data.dataset
        if type(data) is ViNT_Dataset:
            # The only random operation in a simulation observation is the goal draw.
            data._sample_goal(*data.index_to_data[index // data.goals_per_obs])
        else:
            # Unknown dataset implementations may perform additional random draws.
            data[index]
        return 0


def training_iterator(dataset, batch_size, workers, seed, shuffle=True, consumed=0):
    """Recreate the original shuffle, base worker seeds and batch assignments."""
    if not consumed:
        return iter(loader_for(dataset, batch_size, workers, seed, shuffle))
    if consumed == len(dataset):
        # No remaining draws from this epoch or relation cycle.
        return iter(())
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    source = dataset.dataset if isinstance(dataset, Subset) else dataset
    replay = workers > 0 and type(source) is not GoalRelationDataset
    if replay:
        # Mark the prefix before prefetch. Each worker must see its own random draws,
        # even when the checkpoint falls partway through a round of worker batches.
        sampler = ((i, n < consumed) for n, i in enumerate(sampler))
        dataset = _ReplayDataset(dataset)
    else:
        # R/D images are deterministic. For a single-process loader the checkpoint
        # already holds the main process RNG after these samples.
        sampler = itertools.islice(sampler, consumed, None)
    iterator = iter(DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=workers,
                               worker_init_fn=seed_worker, generator=generator,
                               pin_memory=torch.cuda.is_available()))
    if replay:
        for _ in range(math.ceil(consumed / batch_size)):
            next(iterator)
    return iterator


def balanced_relation_indices(rows, seed):
    """One shuffled training cycle. Every known pair occurs at least once."""
    codes = getattr(rows, "label_codes", None)
    if codes is None:
        codes = np.array([3 if row["reachable"] is None else 1 if row["reachable"]
                          else 2 if row.get("hard_negative") else 0 for row in rows], dtype=np.uint8)
    easy, positive, hard = [np.flatnonzero(codes == k) for k in range(3)]
    if not len(hard) or not len(positive):
        raise ValueError("Balanced training requires positive and certified hard negative pairs")
    n = max(len(positive), len(easy) + len(hard), (5 * len(easy) + 3) // 4)
    h = max((n + 4) // 5, round(n * len(hard) / (len(hard) + len(easy))))
    rng = np.random.default_rng(seed)
    def draw(pool, size):
        if not size:
            return pool[:0]
        return np.concatenate([rng.permutation(pool) for _ in range((size + len(pool) - 1) // len(pool))])[:size]
    neg = rng.permutation(np.concatenate([draw(hard, h), draw(easy, n - h)]))
    pos = draw(positive, n)
    swap = rng.integers(0, 2, n, dtype=np.uint8).astype(bool)
    return np.column_stack([np.where(swap, pos, neg), np.where(swap, neg, pos)]).reshape(-1)


class RelationStream:
    def __init__(self, dataset, config, epoch, consumed_batches=0):
        self.dataset, self.config, self.epoch = dataset, config, epoch
        self.cycle = self.seen = 0
        self.iterator = None
        while consumed_batches:
            skipped = self._start_cycle(consumed_batches)
            consumed_batches -= skipped
            if consumed_batches:
                self.cycle += 1

    def _start_cycle(self, skip=0):
        seed = stream_seed(self.config["seed"], self.epoch, "relation", self.cycle)
        data = self.dataset
        balanced = getattr(data, "balanced_training", False)
        if getattr(data, "turn_index", None) is not None:
            from vint_train.data.turn_sampling import direction_indices
            if self.cycle:
                raise RuntimeError("Directional sampling epoch exhausted prematurely")
            ids = direction_indices(data.rows.label_codes, data.turn_index,
                                    data.relation_epoch_size, seed,
                                    self.config["training_turn_sampling"])
            sides = data.turn_index[np.isin(data.turn_index[:, 0], ids), 1]
            self.direction_counts = dict(left=int((sides == 1).sum()), right=int((sides == -1).sum()))
            data = Subset(data, ids)
        elif balanced:
            data = Subset(data, balanced_relation_indices(data.rows, seed))
        batch_size = self.config["relation_batch_size"]
        if not len(data):
            raise ValueError("Cannot sample an empty relation dataset")
        batches = min(skip, math.ceil(len(data) / batch_size))
        consumed = min(batches * batch_size, len(data))
        self.seen += consumed
        self.iterator = training_iterator(data, batch_size, self.config["num_workers"], seed,
                                          shuffle=not balanced, consumed=consumed)
        return batches

    def next(self):
        if self.iterator is None:
            self._start_cycle()
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.cycle += 1
            self.iterator = None
            return self.next()
        self.seen += len(batch["obs_image"])
        return batch


def build_action_dataset(bundle, split, config):
    records = bundle["trajectories"][split]
    if not records:
        return None
    cache_root = Path(config["simulation"].get("cache_dir", bundle["path"].parent / ".nomad_cache"))
    split_dir = cache_root / bundle["fingerprint"] / split
    split_dir.mkdir(parents=True, exist_ok=True)
    (split_dir / "traj_names.txt").write_text("\n".join(r["name"] for r in records) + "\n")
    spacing = bundle["manifest"]["waypoint_spacing"]
    spatial = config.get("spatial_bottleneck", {})
    return ViNT_Dataset(
        data_folder=str(bundle["root"]), data_split_folder=str(split_dir), dataset_name="simulation",
        image_size=config["image_size"], waypoint_spacing=spacing,
        visitation_horizon_steps=spatial.get("visitation_horizon_steps") if spatial.get("enabled") else None,
        image_preprocessing=bundle["manifest"].get("image_preprocessing"),
        min_dist_cat=config["distance"]["min_dist_cat"], max_dist_cat=config["distance"]["max_dist_cat"],
        min_action_distance=config["action"]["min_dist_cat"], max_action_distance=config["action"]["max_dist_cat"],
        negative_mining=True, len_traj_pred=config["len_traj_pred"], learn_angle=False,
        context_size=config["context_size"], context_type="temporal", end_slack=0,
        goals_per_obs=1, normalize=True, dataset_index=0,
        dataset_config={"metric_waypoint_spacing": config["action_scale_m"] / spacing})


def make_optimizer(model, config):
    groups = {name: [] for name in ("vision", "transformer", "temporal", "diffusion", "relation", "spatial")}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            raise ValueError(f"Scratch training must not freeze {name}")
        if name.startswith("vision_encoder.spatial_bottleneck."):
            group = "spatial"
        elif name.startswith("vision_encoder.sa_"):
            group = "transformer"
        elif name.startswith("vision_encoder."):
            group = "vision"
        elif name.startswith("dist_pred_net."):
            group = "temporal"
        elif name.startswith("noise_pred_net."):
            group = "diffusion"
        elif name.startswith("goal_relation_head."):
            group = "relation"
        else:
            raise ValueError(f"Unassigned trainable parameter: {name}")
        groups[group].append(parameter)
    specs = [{"name": name, "params": parameters, "lr": float(config["lr"])}
             for name, parameters in groups.items() if parameters]
    return torch.optim.AdamW(specs, weight_decay=float(config.get("weight_decay", .01)))


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(finite_json(value), allow_nan=False) + "\n")


def autocast(config, device):
    return torch.cuda.amp.autocast(dtype=torch.float16) if config["amp"] and device.type == "cuda" else nullcontext()


def train_epoch(model, ema, optimizer, scaler, noise_scheduler, action_dataset,
                relation_dataset, config, device, epoch, successful_steps, folder, *, snapshot=None, progress=None):
    model.train()
    mask_generator = torch.Generator().manual_seed(stream_seed(config["seed"], epoch, "mask"))
    diffusion_streams = DiffusionStreams(config["seed"], epoch, device)
    totals = {k: 0 for k in ("windows", "updates", "amp_skips", "unsupervised_windows", "action_samples",
                             "relation_samples", "goal_relation_positive_count", "goal_relation_negative_count", "goal_relation_unknown_count",
                             "goal_relation_distance_valid_count", "action_supervised_samples", "temporal_visible_samples",
                             "updated_action_samples", "updated_action_supervised_samples", "updated_relation_samples",
                             "updated_visitation_valid_samples")}
    objectives = []
    alpha = float(config["alpha"])
    goal_relation = config.get("goal_relation", {})
    spatial_bottleneck = config.get("spatial_bottleneck", {})
    spatial_bottleneck_enabled = spatial_bottleneck.get("enabled", False)
    visitation = VisitationMetrics(spatial_bottleneck.get("visitation_head_trained", False), spatial_bottleneck.get("prior_probability")) if spatial_bottleneck_enabled else None
    if progress is not None:
        if totals.keys() != progress["totals"].keys():
            raise ValueError("Incompatible training counters in recovery checkpoint")
        totals, objectives, visitation = progress["totals"], progress["objectives"], progress["visitation"]
        mask_generator.set_state(progress["mask_rng"])
        diffusion_streams.noise.set_state(progress["noise_rng"])
        diffusion_streams.timesteps.set_state(progress["timestep_rng"])
    consumed_batches = math.ceil(totals["action_samples"] / config["batch_size"])
    actions = training_iterator(action_dataset, config["batch_size"], config["num_workers"],
                                stream_seed(config["seed"], epoch, "action"), consumed=totals["action_samples"])
    relation_stream = (RelationStream(relation_dataset, config, epoch, consumed_batches)
                       if relation_dataset is not None else None)
    if (relation_stream.seen if relation_stream else 0) != totals["relation_samples"]:
        raise ValueError("Relation sample count differs from the recovery checkpoint")
    while True:
        window = list(itertools.islice(actions, config["gradient_accumulation_steps"]))
        if not window:
            break
        relations = [relation_stream.next() for _ in window] if relation_stream else []
        masks = [(torch.rand(len(batch[0]), generator=mask_generator) < config["goal_mask_prob"]).long() for batch in window]
        denom = window_denominators(window, masks, relations, config)
        weights_a = {"action": 1 - alpha, "temporal": alpha}
        if spatial_bottleneck_enabled:
            weights_a["visitation"] = spatial_bottleneck["lambda_visitation"]
        weight = 0.
        if relations:
            weight = relation_weight(successful_steps, goal_relation.get("lambda_start", .1),
                                     goal_relation.get("lambda_end", 1.), goal_relation.get("warmup_steps", 500))
            weights_r = {"reach": weight * goal_relation.get("lambda_reach", 1.),
                         "distance": weight * goal_relation.get("lambda_distance", 1.)}
        totals["windows"] += 1
        totals["action_samples"] += denom["action_samples"]
        totals["action_supervised_samples"] += denom["action_count"]
        totals["temporal_visible_samples"] += denom["temporal_count"]
        for batch in relations:
            totals["relation_samples"] += len(batch["obs_image"])
            known = batch["reach_valid"]
            totals["goal_relation_positive_count"] += int(((batch["reachable"] == 1) & known).sum())
            totals["goal_relation_negative_count"] += int(((batch["reachable"] == 0) & known).sum())
            totals["goal_relation_unknown_count"] += int((~known).sum())
            totals["goal_relation_distance_valid_count"] += int(batch["distance_valid"].sum())
        optimizer.zero_grad(set_to_none=True)
        sums_cpu = {key: 0.0 for key in ("action", "temporal", "reach", "distance")}
        if spatial_bottleneck_enabled:
            sums_cpu["visitation"] = 0.0
        objective, backward_count = 0.0, 0
        for index, (batch, mask) in enumerate(zip(window, masks)):
            microbatch = (totals["windows"] - 1) * config["gradient_accumulation_steps"] + index
            if ((denom["action_count"] and weights_a["action"] > 0)
                    or (denom["temporal_count"] and weights_a["temporal"] > 0)
                    or (denom.get("visitation", 0) and weights_a.get("visitation", 0) > 0)):
                with branch_rng(stream_seed(config["seed"], epoch, "action_forward", microbatch), device), autocast(config, device):
                    sums = action_loss_sums(model, batch, mask, noise_scheduler, config, device,
                                            config["activation_checkpointing"], visitation, diffusion_streams)
                    loss = weighted_loss(sums, denom, weights_a)
                for key, value in sums.items():
                    sums_cpu[key] += float(value.detach())
                if loss is not None:
                    objective += float(loss.detach())
                    scaler.scale(loss).backward()
                    backward_count += 1
                del sums, loss
            if relations and ((denom["reach"] and weights_r["reach"] > 0) or (denom["distance"] and weights_r["distance"] > 0)):
                with branch_rng(stream_seed(config["seed"], epoch, "relation_forward", microbatch), device), autocast(config, device):
                    sums = relation_loss_sums(model, relations[index], config, device, config["activation_checkpointing"])
                    loss = weighted_loss(sums, denom, weights_r)
                for key, value in sums.items():
                    sums_cpu[key] += float(value.detach())
                if loss is not None:
                    objective += float(loss.detach())
                    scaler.scale(loss).backward()
                    backward_count += 1
                del sums, loss
        record = {"epoch": epoch, "window": totals["windows"], "successful_steps_before": successful_steps,
                  "lambda_goal_relation": weight, "window_denominators": denom,
                  "losses": {k: sums_cpu[k] / denom[k] if denom[k] else None for k in sums_cpu},
                  "objective": objective, "learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}
        if relations and not weights_r["distance"]:
            record["losses"]["distance"] = None
        if spatial_bottleneck_enabled:
            record["lambda_visitation"] = spatial_bottleneck["lambda_visitation"]
            record["visitation_head_trained"] = spatial_bottleneck["visitation_head_trained"]
            if not spatial_bottleneck["visitation_head_trained"]:
                record["losses"]["visitation"] = None
        if backward_count:
            grad_log = {} if config.get("log_grad_norms") else None
            did_update, norm = optimizer_update(model, optimizer, scaler, config["max_norm"], grad_log=grad_log)
            if grad_log is not None:
                record["grad_norms_before_clip"] = grad_log
            record.update(did_update=did_update, grad_norm_before_clip=norm, amp_scale=scaler.get_scale())
            if did_update:
                successful_steps += 1
                totals["updates"] += 1
                totals["updated_action_samples"] += denom["action_samples"]
                totals["updated_action_supervised_samples"] += denom["action_count"]
                totals["updated_relation_samples"] += sum(len(batch["obs_image"]) for batch in relations)
                if spatial_bottleneck_enabled and spatial_bottleneck["lambda_visitation"] > 0:
                    totals["updated_visitation_valid_samples"] += denom["visitation"]
                ema.step(model)
                objectives.append(objective)
            else:
                totals["amp_skips"] += 1
        else:
            record["did_update"] = False
            totals["unsupervised_windows"] += 1
        append_json(Path(folder) / "steps.jsonl", record)
        if snapshot is not None:
            snapshot(successful_steps, totals, objectives, visitation, mask_generator, diffusion_streams)
        if config["print_log_freq"] > 0 and totals["windows"] % config["print_log_freq"] == 0:
            print(f"epoch={epoch} window={totals['windows']} successful_steps={successful_steps} objective={objective:.6g}")
    optimizer.zero_grad(set_to_none=True)
    totals["mean_successful_window_objective"] = float(np.mean(objectives)) if objectives else None
    totals["relation_cycles_restarted"] = relation_stream.cycle if relation_stream else 0
    if hasattr(relation_stream, "direction_counts"):
        totals["sampled_side_positives"] = relation_stream.direction_counts
    totals["relation_repeated_samples"] = max(0, totals["relation_samples"] - len(relation_dataset)) if relation_dataset is not None else 0
    totals["goal_relation_valid_ratio"] = ((totals["goal_relation_positive_count"] + totals["goal_relation_negative_count"]) / totals["relation_samples"] if totals["relation_samples"] else None)
    if visitation is not None:
        totals["visitation"] = visitation.report()
    return totals, successful_steps


@torch.no_grad()
def collect_relations(model, dataset, config, device):
    model.eval()
    result = {key: [] for key in ("logit", "distance_m", "target", "target_distance_m", "reach_valid", "distance_valid", "temporal_distance", "row_index")}
    for batch in loader_for(dataset, config["eval_batch_size"], 0, 0, shuffle=False):
        predictions = score_rgb_pairs(model, batch["obs_image"].to(device), batch["goal_image"].to(device))
        values = {"logit": predictions["reachability_logit"], "distance_m": predictions["distance_m"],
                  "temporal_distance": predictions["temporal_distance"], "target": batch["reachable"],
                  "target_distance_m": batch["distance_m"], "reach_valid": batch["reach_valid"],
                  "distance_valid": batch["distance_valid"], "row_index": batch["row_index"]}
        for key, value in values.items():
            result[key].extend(value.detach().cpu().tolist())
    return result


def action_sample_metrics(samples, target):
    """One value per valid anchor, with action errors in the current rear axle frame."""
    error = samples - target[:, None]
    distances = error.norm(dim=-1)
    ade, fde = distances.mean(dim=-1), distances[..., -1]
    spread = (samples - samples.mean(dim=1, keepdim=True)).norm(dim=-1)
    return {"mean_ADE_m": ade.mean(dim=1), "min_ADE_m": ade.min(dim=1).values,
            "mean_FDE_m": fde.mean(dim=1), "min_FDE_m": fde.min(dim=1).values,
            "lateral_MAE_m": error[..., 1].abs().mean(dim=(1, 2)),
            "sample_spread_m": spread.mean(dim=(1, 2))}


@torch.no_grad()
def evaluate(model, action_dataset, relation_dataset, config, device, epoch):
    model.eval()
    result = {}
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    # Validation must not consume the training dropout/noise RNG stream.
    with isolated_evaluation_rng(cuda_devices):
        seed_all(stream_seed(config["seed"], epoch, "evaluation"))
        if action_dataset is not None:
            scheduler = make_noise_scheduler(config)
            limit = config.get("eval_sampling_batches", 1)
            if type(limit) is not int or limit < -1:
                raise ValueError("eval_sampling_batches must be -1 for all batches or a nonnegative integer")
            for mode in ("random", "goal", "goal_free"):
                # Keep NumPy goal sampling identical across the three modes.
                seed_all(stream_seed(config["seed"], epoch, "eval_action"))
                mask_generator = torch.Generator().manual_seed(stream_seed(config["seed"], epoch, "eval_mask"))
                diffusion_streams = DiffusionStreams(config["seed"], epoch, device, namespace="evaluation")
                numerator_a = numerator_t = denominator_a = denominator_t = 0.0
                sampler_sums, sampler_count = {}, 0
                spatial_bottleneck = config.get("spatial_bottleneck", {})
                visitation = (VisitationMetrics(spatial_bottleneck.get("visitation_head_trained", False), spatial_bottleneck.get("prior_probability"),
                              token_permutation=spatial_bottleneck.get("visitation_head_trained", False)
                              and spatial_bottleneck.get("representation", "query_tokens") != "global_condition")
                              if spatial_bottleneck.get("enabled", False) else None)
                for index, batch in enumerate(loader_for(action_dataset, config["eval_batch_size"], 0,
                                                  stream_seed(config["seed"], epoch, "eval_action"), shuffle=False)):
                    masks = ((torch.rand(len(batch[0]), generator=mask_generator) < config["goal_mask_prob"]).long() if mode == "random" else
                             torch.full((len(batch[0]),), int(mode == "goal_free"), dtype=torch.long))
                    sums = action_loss_sums(model, batch, masks, scheduler, config, device,
                                            visitation_metrics=visitation, diffusion_streams=diffusion_streams)
                    denom = window_denominators([batch], [masks], [], config)
                    numerator_a += float(sums["action"])
                    numerator_t += float(sums["temporal"])
                    denominator_a += denom["action"]
                    denominator_t += denom["temporal"]
                    if mode != "random" and (limit == -1 or index < limit) and (batch[6] > 0).any():
                        valid = batch[6] > 0
                        condition = model("vision_encoder", obs_img=normalize_rgb(batch[0][valid].to(device)),
                                          goal_img=normalize_rgb(batch[1][valid].to(device)), input_goal_mask=masks[valid].to(device))
                        with branch_rng(stream_seed(config["seed"], epoch, "eval_sampler", index), device):
                            samples = sample_conditioned_actions(model, condition, config, config.get("eval_action_samples", 4))
                        target = batch[2][valid].to(device) * config["action_scale_m"]
                        for key, values in action_sample_metrics(samples, target).items():
                            sampler_sums[key] = sampler_sums.get(key, 0.) + float(values.double().sum())
                        sampler_count += len(target)
                result[mode] = {"diffusion_loss": numerator_a / denominator_a if denominator_a else None,
                                "temporal_loss": numerator_t / denominator_t if denominator_t and mode != "goal_free" else None}
                if visitation is not None:
                    result[mode]["visitation"] = visitation.report()
                if mode != "random":
                    result[mode]["sampled_action_windows"] = sampler_count
                    result[mode].update({key: value / sampler_count for key, value in sampler_sums.items()})
        if relation_dataset is not None and len(relation_dataset):
            collected = collect_relations(model, relation_dataset, config, device)
            valid = np.array(collected["reach_valid"], bool)
            probabilities = torch.sigmoid(torch.tensor(collected["logit"], dtype=torch.float64)).numpy()
            result["relation"] = binary_metrics(probabilities[valid], np.array(collected["target"])[valid])
            result["relation"].update(distance_metrics(collected, config.get("goal_relation", {}).get("lambda_distance", 1.) > 0))
    return result


def run_simulation_scratch(config, *, stop_after_epoch=None, validation_fn=None,
                           recovery_every=None, resume_pending_validation=False):
    """An optional one-based stop boundary never shortens the LR schedule.

    A caller that verifies the run history can request completion of an interrupted
    validation. In that case the epoch checkpoint already includes the LR step.
    """
    config = copy.deepcopy(config)
    if recovery_every is not None:
        config["recovery_every"] = recovery_every
    recovery_every = config.setdefault("recovery_every", 0)
    if config.get("load_run") or config.get("pretrained_checkpoint") or config.get("init_from"):
        raise ValueError("simulation_scratch requires random initialization or a complete v2 resume checkpoint")
    if config.get("initialization", "scratch") != "scratch":
        raise ValueError("This experiment protocol requires initialization: scratch")
    config["initialization"] = "scratch"
    if config["model_type"] != "nomad" or config["vision_encoder"] != "nomad_vint" or config.get("learn_angle") or not config.get("normalize", True):
        raise ValueError("simulation_scratch requires normalized XY NoMaD_ViNT")
    defaults = {"batch_size": 4, "relation_batch_size": 4, "eval_batch_size": 4,
                "gradient_accumulation_steps": 4, "amp": True, "activation_checkpointing": False,
                "max_norm": 1., "warmup_epochs": 4, "num_workers": 4, "seed": 0,
                "weight_decay": .01, "print_log_freq": 50, "checkpoint_every": 10}
    for key, value in defaults.items():
        config.setdefault(key, value)
    for key in ("batch_size", "relation_batch_size", "eval_batch_size", "gradient_accumulation_steps", "epochs"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "seed", "warmup_epochs", "checkpoint_every", "recovery_every"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("lr", "max_norm"):
        if not math.isfinite(float(config[key])) or float(config[key]) <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(float(config["weight_decay"])) or config["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if config.get("optimizer", "adamw").lower() != "adamw" or not config.get("train", True):
        raise ValueError("simulation_scratch requires AdamW training. Run evaluation separately.")
    if config.get("scheduler") not in (None, "linear_warmup_cosine"):
        raise ValueError("simulation_scratch requires the linear_warmup_cosine scheduler")
    config["scheduler"] = "linear_warmup_cosine"
    if config.get("train_subset", 1.) != 1.:
        raise ValueError("An epoch must traverse the whole action training split")
    if not 0 < config["goal_mask_prob"] < 1 or not 0 < float(config["alpha"]) < 1:
        raise ValueError("Scratch joint training requires 0 < goal_mask_prob, alpha < 1")
    for key, lo, hi in (("distance", "min_dist_cat", "max_dist_cat"), ("action", "min_dist_cat", "max_dist_cat")):
        bounds = config[key]
        if any(type(bounds[x]) is not int for x in (lo, hi)) or not 0 <= bounds[lo] <= bounds[hi]:
            raise ValueError(f"Invalid nonnegative integer {key} bounds")
    if config["action"]["min_dist_cat"] >= min(config["action"]["max_dist_cat"] - 1, config["distance"]["max_dist_cat"]):
        raise ValueError("Action supervision is impossible with these distance/action bounds")
    if config.get("datasets"):
        raise ValueError("For simulation_scratch, clear datasets and set simulation.manifest")
    if config["epochs"] <= config["warmup_epochs"] or config["warmup_epochs"] < 1:
        raise ValueError("Set 0 < warmup_epochs < epochs")
    gpu_ids = config.get("gpu_ids", [0])
    gpu_ids = [gpu_ids] if isinstance(gpu_ids, int) else gpu_ids
    if len(gpu_ids) != 1:
        raise ValueError("The scratch trainer supports one GPU")
    device = torch.device(f"cuda:{gpu_ids[0]}" if torch.cuda.is_available() else "cpu")
    if config["amp"] and device.type != "cuda":
        raise ValueError("FP16 AMP requires CUDA; set amp=false for CPU checks")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    bundle = load_manifest(config["simulation"]["manifest"], config["context_size"])
    if config.get("expected_fingerprint", bundle["fingerprint"]) != bundle["fingerprint"]:
        raise ValueError("The actual training split or label files changed")
    preprocessing = bundle["manifest"].get("image_preprocessing")
    if "image_preprocessing" in config and config["image_preprocessing"] != preprocessing:
        raise ValueError("image_preprocessing differs from the simulation manifest")
    if preprocessing is not None:
        config["image_preprocessing"] = preprocessing
    stats = load_action_statistics(config["simulation"]["action_statistics"], bundle, config["context_size"], config["len_traj_pred"])
    config["action_stats"] = validate_action_stats(stats["action_stats"])
    config["action_scale_m"] = bundle["manifest"]["action_scale_m"]
    config["action_time_step_s"] = bundle["manifest"]["action_time_step_s"]
    config["observation_stride"] = bundle["manifest"]["waypoint_spacing"]
    trajectory_region_statistics = None
    if config.get("spatial_bottleneck", {}).get("enabled", False):
        from vint_train.data.trajectory_regions import load_region_statistics
        spatial_bottleneck = config["spatial_bottleneck"]
        coefficient = float(spatial_bottleneck.get("lambda_visitation", .1))
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError("spatial_bottleneck.lambda_visitation must be finite and nonnegative")
        if spatial_bottleneck.get("mode", "bottleneck") == "auxiliary" and coefficient == 0:
            raise ValueError("SPATIAL_BOTTLENECK auxiliary mode requires positive visitation supervision")
        path = config["simulation"].get("trajectory_region_statistics")
        if not path:
            raise ValueError("Set simulation.trajectory_region_statistics; fit it with prepare_trajectory_regions on train trajectories")
        definition, fingerprint, trajectory_region_statistics = load_region_statistics(path, bundle, config)
        spatial_bottleneck.update(discretization=definition, statistics_sha256=fingerprint,
                  lambda_visitation=coefficient, visitation_head_trained=coefficient > 0,
                  prior_probability=trajectory_region_statistics["visitation_prior"]["probability_flat"])
    config.setdefault("goal_relation", {})["label_definition"] = bundle["manifest"]["label_definition"]
    enabled = config["goal_relation"].get("enabled", False)
    if enabled:
        goal_relation = config["goal_relation"]
        for key in ("lambda_reach", "lambda_distance"):
            value = float(goal_relation.get(key, 1.))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"goal_relation.{key} must be finite and nonnegative")
        if goal_relation.get("lambda_reach", 1.) <= 0:
            raise ValueError("GOAL_RELATION requires reachability supervision")
        if type(goal_relation.get("warmup_steps", 500)) is not int or goal_relation.get("warmup_steps", 500) < 0:
            raise ValueError("goal_relation.warmup_steps must be a nonnegative integer")
        relation_weight(0, goal_relation.get("lambda_start", .1), goal_relation.get("lambda_end", 1.), goal_relation.get("warmup_steps", 500))
        if not math.isfinite(float(goal_relation.get("distance_beta", .1))) or goal_relation.get("distance_beta", .1) <= 0:
            raise ValueError("goal_relation.distance_beta must be finite and positive")
        if goal_relation.get("lambda_distance", 1.) == 0 and goal_relation.get("selector", {}).get("use_distance", True):
            raise ValueError("R-only training must disable distance-based selection")
        rows = bundle["relations"]["train"]
        if hasattr(rows, "label_codes"):
            both = np.any(rows.label_codes == 1) and np.any((rows.label_codes == 0) | (rows.label_codes == 2))
            distances = rows.distance_count > 0
        else:
            both = {row["reachable"] for row in rows if row["reachable"] is not None} == {0, 1}
            distances = any(row["distance_valid"] for row in rows)
        if not both:
            raise ValueError("GOAL_RELATION training requires both reachable and certified negative examples")
        if goal_relation.get("lambda_distance", 1.) > 0 and not distances:
            raise ValueError("GOAL_RELATION distance loss requires verified shortest positive paths")
    folder = Path(config["project_folder"])
    folder.mkdir(parents=True, exist_ok=True)
    # Common parameters are constructed before the new head, for matched seeds.
    seed_all(config["seed"])
    model = build_model(config)
    initialization_audit = audit_scratch_initialization(model, config)
    model.to(device)
    optimizer = make_optimizer(model, config)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=.1, end_factor=1., total_iters=config["warmup_epochs"])
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"] - config["warmup_epochs"])
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[config["warmup_epochs"]])
    scale_options = config.get("amp_scaler", {})
    scaler = torch.cuda.amp.GradScaler(enabled=config["amp"], **scale_options)
    ema = EMAModel(model=model, power=.75)
    noise_scheduler = make_noise_scheduler(config)
    action_train = build_action_dataset(bundle, "train", config)
    action_val = build_action_dataset(bundle, "validation", config)
    if not len(action_train):
        raise ValueError("No action windows: check trajectory length, spacing and context")
    def relation_dataset(split, actions):
        if enabled:
            return GoalRelationDataset(bundle["relations"][split], bundle["root"], config["image_size"],
                                       image_preprocessing=preprocessing,
                                       action_dataset=actions if preprocessing is not None else None)

    relation_train = relation_dataset("train", action_train)
    sampling = bundle["manifest"].get("relation_sampling")
    if relation_train is not None and sampling == "balanced_train_50_hard20_v1":
        relation_train.balanced_training = True
    relation_val = relation_dataset("validation", action_val)
    keys = ("seed", "epochs", "lr", "weight_decay", "scheduler", "batch_size", "relation_batch_size", "gradient_accumulation_steps",
            "amp", "activation_checkpointing", "max_norm", "warmup_epochs", "num_workers", "alpha", "goal_mask_prob",
            "distance", "action", "context_size", "len_traj_pred", "action_stats", "action_scale_m", "action_time_step_s", "observation_stride", "goal_relation")
    spec = {key: copy.deepcopy(config.get(key)) for key in keys}
    if scale_options:
        spec["amp_scaler"] = dict(scale_options)
    if sampling == "balanced_train_50_hard20_v1":
        spec["relation_sampling"] = sampling
    if relation_train is not None and config.get("training_turn_sampling", {}).get("enabled"):
        from vint_train.data.simulation import file_sha256
        from vint_train.data.turn_sampling import load_turn_index
        if sampling != "balanced_train_50_hard20_v1" or config["relation_batch_size"] % 2:
            raise ValueError("Direction sampling requires balanced pairs and an even relation batch size")
        turn_file = bundle["root"] / "relations/train_turns.npz"
        relation_train.turn_index = load_turn_index(turn_file, relation_train.rows)
        relation_train.relation_epoch_size = math.ceil(len(action_train) / config["batch_size"]) * config["relation_batch_size"]
        spec["training_turn_sampling"] = dict(config["training_turn_sampling"], index_sha256=file_sha256(turn_file))
        if config.get("match_relation_tail"):
            if config["relation_batch_size"] != config["batch_size"] or len(action_train) % 2:
                raise ValueError("Matching the last balanced batch requires equal batches and even train size")
            relation_train.relation_epoch_size = len(action_train)
            spec["match_relation_tail"] = True
    if preprocessing is not None:
        spec["image_preprocessing"] = preprocessing
    spec.update(initialization="scratch", epoch_basis="action_dataset", sampler_version=2,
                rng_protocol=RNG_PROTOCOL,
                normalization="window_sums; nomad_count+0.01B; relation_valid_count", lr_start_factor=.1)
    if config.get("spatial_bottleneck", {}).get("enabled", False):
        spec["spatial_bottleneck"] = copy.deepcopy(config["spatial_bottleneck"])
        spec["normalization"] += "; visitation_valid_sample_count"
    progress = None
    pending_train = None
    epoch_start = successful_steps = 0
    if config.get("resume_from"):
        saved = torch.load(config["resume_from"], map_location="cpu", weights_only=False)
        epoch_start, successful_steps = restore_sim_checkpoint(
            saved, model, ema, optimizer, scheduler, scaler, spec, bundle["fingerprint"],
            action_size=len(action_train))
        if saved["checkpoint_boundary"] == "window":
            progress = {key: saved[key] for key in WINDOW_FIELDS}
            print(f"Resuming epoch {epoch_start} after {progress['totals']['windows']} complete windows")
        elif resume_pending_validation:
            pending_train = saved.get("train_metrics")
        del saved
    if resume_pending_validation and pending_train is None:
        raise ValueError("Pending validation requires an epoch checkpoint with training metrics")
    end = config["epochs"] if stop_after_epoch is None else stop_after_epoch
    if type(end) is not int or not 0 <= epoch_start <= end <= config["epochs"] or (
            epoch_start == end and pending_train is None):
        raise ValueError("Invalid stop boundary for this training schedule")
    (folder / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (folder / "dataset_manifest.json").write_text(json.dumps({"manifest": bundle["manifest"],
                                                            "files": bundle["file_hashes"]}, indent=2, allow_nan=False))
    if trajectory_region_statistics is not None:
        (folder / "trajectory_region_statistics.json").write_text(json.dumps(trajectory_region_statistics, indent=2, allow_nan=False) + "\n")
    compatibility_only = [n for n, _ in model.named_parameters() if ".sa_layer." in n or "._fc." in n]
    inactive_spatial_bottleneck = []
    if config.get("spatial_bottleneck", {}).get("enabled", False):
        spatial_bottleneck = config["spatial_bottleneck"]
        prefixes = []
        if spatial_bottleneck.get("mode", "bottleneck") == "auxiliary":
            prefixes.extend(("condition_query.", "readout_attention.", "residual_projection."))
        if not spatial_bottleneck["visitation_head_trained"]:
            prefixes.extend(("visitation_context.", "visitation_head."))
        inactive_spatial_bottleneck = ["vision_encoder.spatial_bottleneck." + name for name, _ in
                       model.vision_encoder.spatial_bottleneck.named_parameters() if name.startswith(tuple(prefixes))]
    (folder / "provenance.json").write_text(json.dumps({"data_fingerprint": bundle["fingerprint"],
        **initialization_audit,
        "training_spec": spec, "model_config": model._model_config,
        "compatibility_parameters_not_used_in_forward": compatibility_only,
        "spatial_bottleneck_ablation_parameters_without_task_loss": inactive_spatial_bottleneck,
        "parameter_counts": {"total": sum(p.numel() for p in model.parameters()),
            "by_optimizer_group": {g["name"]: sum(p.numel() for p in g["params"]) for g in optimizer.param_groups},
            "excluding_known_unused": sum(p.numel() for n, p in model.named_parameters()
                                            if n not in set(compatibility_only + inactive_spatial_bottleneck))},
        "resume_from": config.get("resume_from"), "torch_version": torch.__version__}, indent=2))

    def finish_epoch(epoch, train_metrics, started):
        if validation_fn is None:
            validation = evaluate(ema.averaged_model, action_val, relation_val, config, device, epoch)
        else:
            with isolated_evaluation_rng(list(range(torch.cuda.device_count()))):
                validation = validation_fn(ema.averaged_model, action_val, relation_val, config, device, epoch)
        metrics = {"epoch": epoch, "successful_steps": successful_steps, "train": train_metrics,
                   "validation": validation, "next_lr": optimizer.param_groups[0]["lr"],
                   "epoch_wall_time_s": time.monotonic() - started}
        append_json(folder / "metrics.jsonl", metrics)
        print(f"Epoch {epoch} metrics: {finite_json(metrics)}")

    if pending_train is not None:
        finish_epoch(epoch_start - 1, pending_train, time.monotonic() - pending_train["wall_time_s"])

    def snapshot(updates, totals, objectives, visits, mask_generator, streams):
        if totals["windows"] % recovery_every:
            return
        # A complete accumulation window has no pending gradients. Even a final
        # window still needs the scheduler step and evaluation for this epoch.
        state = make_sim_checkpoint(model, ema, optimizer, scheduler, scaler, epoch, updates, spec,
                                    bundle["fingerprint"], config,
                                    {"manifest": bundle["manifest"], "files": bundle["file_hashes"]})
        state.update(checkpoint_boundary="window", totals=totals, objectives=objectives,
                     visitation=visits, mask_rng=mask_generator.get_state(),
                     noise_rng=streams.noise.get_state(), timestep_rng=streams.timesteps.get_state(),
                     elapsed_s=time.monotonic() - started, wall_start=wall_start)
        save_checkpoint(state, str(folder / "recovery_window.pt"))

    for epoch in range(epoch_start, end):
        started = time.monotonic() - (progress["elapsed_s"] if progress else 0.)
        wall_start = progress["wall_start"] if progress else time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_metrics, successful_steps = train_epoch(model, ema, optimizer, scaler, noise_scheduler,
            action_train, relation_train, config, device, epoch, successful_steps, folder,
            snapshot=snapshot if recovery_every else None, progress=progress)
        progress = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            train_metrics["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        train_metrics.update(wall_start=wall_start, wall_end=time.time(), wall_time_s=time.monotonic() - started)
        train_metrics["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        if train_metrics["updates"]:
            scheduler.step()
        saved = make_sim_checkpoint(model, ema, optimizer, scheduler, scaler, epoch, successful_steps,
                                    spec, bundle["fingerprint"], config,
                                    {"manifest": bundle["manifest"], "files": bundle["file_hashes"]})
        saved["train_metrics"] = train_metrics
        save_checkpoint(saved, str(folder / "checkpoint_latest.pth"))
        if (config["checkpoint_every"] and (epoch + 1) % config["checkpoint_every"] == 0) or epoch + 1 == end:
            save_checkpoint(saved, str(folder / f"checkpoint_{epoch}.pth"))
        finish_epoch(epoch, train_metrics, started)
