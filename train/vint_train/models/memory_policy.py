"""Frozen SR-NoMaD and a separately checkpointed, action-only memory branch."""

from pathlib import Path

import torch
import yaml

from vint_train.models.action_codec import normalize_rgb
from vint_train.models.factory import build_model
from vint_train.models.weights import load_model_weights, load_state_dict_strict, weights_sha256
from vint_train.training.checkpoint import save_checkpoint


def load_baseline(path, config_path=None, device="cpu", use_ema=True):
    """Use trusted local checkpoints. Bare weights need the resolved training YAML."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if config_path is not None:
        config = yaml.safe_load(Path(config_path).read_text())
    else:
        config = checkpoint.get("inference_config") or checkpoint.get("model_config")
    if not isinstance(config, dict):
        raise ValueError("Provide --config with the resolved SR-NoMaD configuration")
    spatial = config.get("spatial_bottleneck", {})
    if not (config.get("model_type") == "nomad" and config.get("vision_encoder") == "nomad_vint"
            and config.get("context_size") == 3 and config.get("encoding_size") == 256
            and config.get("context_type", "temporal") == "temporal"
            and config.get("normalize", True) and not config.get("learn_angle")
            and config.get("goal_relation", {}).get("enabled")
            and spatial.get("enabled") and spatial.get("mode", "bottleneck") == "bottleneck"
            and spatial.get("representation", "query_tokens") == "query_tokens"
            and spatial.get("num_sectors", 6) == 6 and spatial.get("token_dim", 64) == 64):
        raise ValueError("Expected four-frame SR-NoMaD with 6x64 spatial queries and goal relations")
    for key in ("action_stats", "action_scale_m", "action_time_step_s", "observation_stride"):
        if key not in config:
            raise ValueError(f"Missing baseline {key}. Use the resolved training configuration")
    model = build_model(config)
    model._weights_origin = load_model_weights(model, checkpoint, "nomad", use_ema=use_ema)
    model._weights_sha256 = weights_sha256(model)
    model._training_config = {**checkpoint.get("training_spec", {}), **config}
    return model.to(device).eval().requires_grad_(False)


def save_memory(path, memory, model, **metadata):
    """Preserve the baseline state, calibration binding and original checkpoint."""
    save_checkpoint({
        "memory_version": 1, "variant": memory.variant, "memory": memory.state_dict(),
        "baseline_sha256": model._weights_sha256, "model_config": model._model_config,
        "metadata": metadata,
    }, str(path))


def load_memory(path, model):
    """An absent branch denotes the M0 baseline. Never silently change its weights."""
    if path is None:
        return None
    from vint_train.models.nomad.spatiotemporal_memory import SpatioTemporalMemory

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("memory_version") != 1:
        raise ValueError("Unsupported memory checkpoint")
    if (state["baseline_sha256"] != model._weights_sha256
            or state["model_config"] != model._model_config):
        raise ValueError("Memory checkpoint belongs to a different SR-NoMaD baseline or configuration")
    # Loading a branch must not advance the random stream used for DDPM sampling.
    with torch.random.fork_rng(devices=[]):
        memory = SpatioTemporalMemory(state["variant"])
    load_state_dict_strict(memory, state["memory"])
    return memory.to(next(model.parameters()).device).eval()


@torch.no_grad()
def encode_frames(model, rgb):
    """One frozen B0 pass over one or more independent [N,3,H,W] RGB frames."""
    if model.training:
        raise ValueError("SR-NoMaD must stay in eval mode during memory training and inference")
    encoder = model.vision_encoder
    endpoints = encoder.obs_encoder.extract_endpoints(normalize_rgb(rgb))
    fine, coarse = endpoints["reduction_4"], endpoints["reduction_6"]
    return fine, coarse, encoder.pool_observations(coarse)


@torch.no_grad()
def condition_goals(model, current, observations, spatial_tokens, goals, goal_mask=None):
    """Original candidate condition. A single observation can serve many goals."""
    encoder = model.vision_encoder
    n = len(goals)
    current = current.expand(n, -1, -1, -1)
    goal_token = encoder.encode_goal_token(normalize_rgb(current), normalize_rgb(goals))
    if goal_mask is None:
        goal_mask = torch.zeros(n, dtype=torch.long, device=goals.device)
    else:
        goal_mask = goal_mask.to(goals.device)
    temporal = encoder.temporal_condition(observations.expand(n, -1, -1), goal_token, goal_mask)
    spatial_tokens = spatial_tokens.expand(n, -1, -1)
    condition = encoder.spatial_bottleneck.fuse(temporal, spatial_tokens)
    return {"condition": condition, "goal_token": goal_token, "spatial_tokens": spatial_tokens,
            "goal_mask": goal_mask}


@torch.no_grad()
def encode_window(model, obs, goal, goal_mask=None):
    """Encode [B,12,H,W] oldest to newest and paired [B,3,H,W] goals in [0,1].

    The returned raw maps may be cached while training the new projections.
    No candidate, future RGB or previous goal enters the observation maps.
    """
    if obs.ndim != 4 or obs.shape[1] != 12 or goal.shape != obs[:, -3:].shape:
        raise ValueError("Expected four RGB frames and a matching RGB goal per sample")
    # Mirror the original frame-major concatenation even for B > 1.
    fine, coarse, pooled = encode_frames(model, torch.cat(obs.split(3, dim=1), dim=0))
    b = len(obs)
    z = model.vision_encoder.spatial_bottleneck.encode(coarse[-b:])

    def chronological(x):
        return x.reshape(4, b, *x.shape[1:]).transpose(0, 1)

    encoded = condition_goals(model, obs[:, -3:], chronological(pooled), z, goal, goal_mask)
    encoded.update(fine=chronological(fine), coarse=chronological(coarse))
    return encoded


def apply_memory(memory, encoded, valid_past=None, goal_mask=None, *, history=None,
                 query_goal_token=None, ages=None, uniform=False, repeat_current=False):
    """Refine only selected actions. Inputs and ablation edits never mutate the base.

    valid_past has columns [t-3,t-2,t-1]. Optional history is a donor window
    from encode_window. Its current frame, goal and global condition are ignored.
    """
    base = encoded["condition"]
    if memory is None:
        weights = base.new_zeros((len(base), 6, 7))
        weights[..., 0] = 1
        return {"condition": base, "delta": torch.zeros_like(base), "weights": weights}
    if goal_mask is None:
        goal_mask = encoded.get("goal_mask")
    elif "goal_mask" in encoded:
        goal_mask = goal_mask.to(base.device).bool() | encoded["goal_mask"].bool()
    content = encoded.get("content")
    if content is None:
        fine, coarse = encoded["fine"], encoded["coarse"]
        if history is not None:
            fine = torch.cat((history["fine"][:, :3], fine[:, 3:]), dim=1)
            coarse = torch.cat((history["coarse"][:, :3], coarse[:, 3:]), dim=1)
        content = memory.project(fine, coarse)
    elif history is not None:
        raise ValueError("Use offline encode_window outputs for history replacement")
    goal = encoded["goal_token"] if query_goal_token is None else query_goal_token
    result = memory(content, encoded["spatial_tokens"], goal, valid_past, goal_mask,
                    ages=ages, uniform=uniform, repeat_current=repeat_current)
    return dict(result, condition=base + result["delta"])
