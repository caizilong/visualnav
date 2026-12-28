"""Strict epoch and accumulation-window checkpoints for scratch simulation experiments."""

import copy
import math

from vint_train.models.weights import load_model_weights, load_state_dict_strict
from vint_train.data.simulation import digest_json
from .checkpoint import make_nomad_checkpoint, restore_scheduler, EMA_FIELDS


WINDOW_FIELDS = ("totals", "objectives", "visitation", "mask_rng", "noise_rng", "timestep_rng",
                 "elapsed_s", "wall_start")


def parameter_groups(optimizer, model):
    names = {id(p): n for n, p in model.named_parameters()}
    return [{"name": group["name"], "parameters": [names[id(p)] for p in group["params"]]}
            for group in optimizer.param_groups]


def scale_fingerprint(config):
    return digest_json({key: config[key] for key in ("action_stats", "action_scale_m", "action_time_step_s", "observation_stride")})


def make_sim_checkpoint(model, ema, optimizer, scheduler, scaler, epoch,
                        successful_steps, training_spec, data_fingerprint, inference_config, data_manifest):
    result = make_nomad_checkpoint(model, ema, optimizer, scheduler, epoch)
    result.update(format_version=2, training_mode="full_joint", initialization="scratch",
                  checkpoint_boundary="epoch", successful_steps=successful_steps,
                  scaler=scaler.state_dict(), parameter_groups=parameter_groups(optimizer, model),
                  training_spec=copy.deepcopy(training_spec), data_fingerprint=data_fingerprint,
                  scale_fingerprint=scale_fingerprint(inference_config),
                  data_manifest=copy.deepcopy(data_manifest),
                  inference_config=copy.deepcopy(inference_config))
    return result


def _validate_window(saved, spec, action_size):
    """Only complete accumulation windows are restartable, including a short tail."""
    from .trajectory_visitation import VisitationMetrics

    if action_size is None:
        raise ValueError("Resuming a window requires the current training dataset size")
    missing = set(WINDOW_FIELDS).difference(saved)
    if missing:
        raise ValueError(f"Missing recovery state: {sorted(missing)}")
    totals = saved["totals"]
    counts = ("windows", "updates", "amp_skips", "unsupervised_windows", "action_samples", "relation_samples")
    if any(type(totals.get(k)) is not int or totals[k] < 0 for k in counts):
        raise ValueError("Invalid counters in recovery checkpoint")
    windows = totals["windows"]
    capacity = spec["batch_size"] * spec["gradient_accumulation_steps"]
    if (not 1 <= windows <= math.ceil(action_size / capacity)
            or totals["action_samples"] != min(action_size, windows * capacity)
            or windows != totals["updates"] + totals["amp_skips"] + totals["unsupervised_windows"]
            or len(saved["objectives"]) != totals["updates"]
            or totals["updates"] > saved["successful_steps"]):
        raise ValueError("Inconsistent accumulation window or update count")
    spatial = spec.get("spatial_bottleneck", {}).get("enabled", False)
    if (spatial and not isinstance(saved["visitation"], VisitationMetrics)) or (
            not spatial and saved["visitation"] is not None):
        raise ValueError("Recovery visitation state does not match spatial supervision")
    if (type(saved["epoch"]) is not int or not 0 <= saved["epoch"] < spec["epochs"]
            or not math.isfinite(saved["elapsed_s"]) or saved["elapsed_s"] < 0):
        raise ValueError("Invalid recovery epoch or elapsed time")


def restore_sim_checkpoint(saved, model, ema, optimizer, scheduler, scaler, training_spec, data_fingerprint,
                           *, action_size=None):
    import random
    import numpy as np
    import torch

    if (saved.get("format_version") != 2 or saved.get("initialization") != "scratch"
            or saved.get("training_mode") != "full_joint" or saved.get("checkpoint_boundary") not in ("epoch", "window")):
        raise ValueError("Resume requires a scratch full_joint v2 epoch or window checkpoint")
    if saved["training_spec"] != training_spec or saved["data_fingerprint"] != data_fingerprint:
        raise ValueError("Resume training/data specification differs from the checkpoint")
    if digest_json(saved["data_manifest"]) != data_fingerprint:
        raise ValueError("Checkpoint data manifest does not match its fingerprint")
    if saved.get("scale_fingerprint") != scale_fingerprint(training_spec):
        raise ValueError("Resume action-scale fingerprint differs from the checkpoint")
    if saved["parameter_groups"] != parameter_groups(optimizer, model):
        raise ValueError("Optimizer parameter names/order differ from the checkpoint")
    if saved["successful_steps"] != saved["ema"]["optimization_step"]:
        raise ValueError("EMA progress and successful optimizer steps disagree")
    window = saved["checkpoint_boundary"] == "window"
    if window:
        _validate_window(saved, training_spec, action_size)
        if len(saved["rng"].get("cuda", [])) != torch.cuda.device_count():
            raise ValueError("Window recovery requires the original CUDA device configuration")
    load_model_weights(model, saved, "nomad", use_ema=False)
    load_state_dict_strict(ema.averaged_model, saved["ema"]["model"])
    for key in EMA_FIELDS:
        setattr(ema, key, saved["ema"][key])
    optimizer.load_state_dict(saved["optimizer"])
    # Optimizer state_dict omits the scheduler's step marker. A final-window
    # resume may legitimately call scheduler.step() before the next update.
    if window and saved["successful_steps"] and hasattr(optimizer.step, "_wrapped_by_lr_sched"):
        optimizer._opt_called = True
    restore_scheduler(scheduler, saved["scheduler"])
    scaler.load_state_dict(saved["scaler"])
    rng = saved["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in rng:
        torch.cuda.set_rng_state_all([state.cpu() for state in rng["cuda"]])
    return saved["epoch"] + (0 if window else 1), saved["successful_steps"]
