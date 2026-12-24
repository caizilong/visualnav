"""RGB-only model operations, independent of simulator, ROS and training loggers."""

import math
import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from vint_train.models.action_codec import decode_actions, normalize_rgb


def make_noise_scheduler(config):
    return DDPMScheduler(num_train_timesteps=config["num_diffusion_iters"],
                         beta_schedule="squaredcos_cap_v2", clip_sample=True,
                         prediction_type="epsilon")


@torch.no_grad()
def predict_rgb_visitation(model, obs_images, goal_images=None, goal_mask=None):
    """Optional SPATIAL_BOTTLENECK diagnostic: expected waypoint visitation, NOT occupancy.

    No goal image means goal-free mode. Use an eval-mode model. The auxiliary
    head is not called by normal navigation and never replaces GOAL_RELATION selection.
    The global_auxiliary control returns spatial_tokens=None; other modes
    return the query tokens or fixed-pooling spatial slots.
    """
    spatial_bottleneck = model._model_config.get("spatial_bottleneck", {})
    if not spatial_bottleneck.get("enabled") or not spatial_bottleneck.get("visitation_head_trained"):
        raise ValueError("Visitation prediction requires a supervised SPATIAL_BOTTLENECK checkpoint")
    if model.training:
        raise ValueError("Call model.eval() before SPATIAL_BOTTLENECK diagnostics")
    if goal_images is None:
        if goal_mask is not None and (goal_mask != 1).any():
            raise ValueError("No goal image requires goal_mask=1")
        goal_images = torch.zeros_like(obs_images[:, -3:])
        goal_mask = torch.ones(len(obs_images), dtype=torch.long, device=obs_images.device)
    elif goal_mask is None:
        goal_mask = torch.zeros(len(obs_images), dtype=torch.long, device=obs_images.device)
    result = model("vision_encoder", obs_img=normalize_rgb(obs_images),
                   goal_img=normalize_rgb(goal_images), input_goal_mask=goal_mask, return_visitation=True)
    logits = result["visitation_logits"]
    result["visitation_probability"] = logits.float().flatten(1).softmax(dim=-1).reshape_as(logits)
    return result


@torch.no_grad()
def score_rgb_pairs(model, obs_images, goal_images, temperature=1.0):
    masks = torch.zeros(len(obs_images), dtype=torch.long, device=obs_images.device)
    condition = model("vision_encoder", obs_img=normalize_rgb(obs_images),
                      goal_img=normalize_rgb(goal_images), input_goal_mask=masks)
    return score_conditions(model, condition, temperature)


@torch.no_grad()
def score_conditions(model, condition, temperature=1.0):
    """Score the original fused conditions, before any action-only update."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive")
    result = {"condition": condition,
              "temporal_distance": model("dist_pred_net", obsgoal_cond=condition).flatten()}
    if hasattr(model, "goal_relation_head"):
        relation = model("goal_relation_head", obsgoal_cond=condition)
        result.update(relation)
        # Match the precision used by offline temperature/threshold fitting.
        logits = relation["reachability_logit"].double()
        result["probability"] = torch.where(torch.isfinite(logits), torch.sigmoid(logits / temperature),
                                             torch.full_like(logits, float("nan")))
    return result


@torch.no_grad()
def sample_conditioned_actions(model, condition, config, num_samples=1, *, generator=None):
    """Returns [batch, samples, horizon, 2] in meters, using checkpoint bounds."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    scheduler = make_noise_scheduler(config)
    scheduler.set_timesteps(config["num_diffusion_iters"])
    expanded = condition.repeat_interleave(num_samples, dim=0)
    action = torch.randn((len(expanded), config["len_traj_pred"], 2),
                         device=condition.device, generator=generator)
    for step in scheduler.timesteps:
        noise = model("noise_pred_net", sample=action, timestep=step, global_cond=expanded)
        action = scheduler.step(model_output=noise, timestep=step, sample=action,
                                generator=generator).prev_sample
    metric = decode_actions(action, config["action_stats"], config["action_scale_m"])
    return metric.reshape(len(condition), num_samples, config["len_traj_pred"], 2)
