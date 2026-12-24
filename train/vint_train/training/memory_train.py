"""Train only the action memory on local, four-frame NoMaD windows."""

import argparse
import itertools
import json
import math
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from vint_train.inference.rgb_policy import make_noise_scheduler
from vint_train.models.action_codec import normalize_actions, validate_action_stats
from vint_train.models.memory_policy import apply_memory, encode_window, load_baseline, save_memory
from vint_train.models.nomad.spatiotemporal_memory import SpatioTemporalMemory


def _select(batch, mask_prob, generator):
    """ViNT windows are complete. Other loaders can append validity and goal masks."""
    if len(batch) not in (7, 8, 9):
        raise ValueError("Expected a ViNT 7-tuple, optionally followed by valid_past and goal_mask")
    size = len(batch[0])
    valid_past = batch[7] if len(batch) >= 8 else torch.ones(size, 3, dtype=torch.bool)
    masked = batch[8] if len(batch) == 9 else torch.rand(size, generator=generator) < mask_prob
    if valid_past.shape != (size, 3) or masked.shape != (size,) or batch[6].shape != (size,):
        raise ValueError("Expected valid_past [B,3], goal_mask [B] and action_mask [B]")
    if not all(((t == 0) | (t == 1)).all() for t in (valid_past, masked, batch[6])):
        raise ValueError("Expected binary validity, goal and action masks")
    keep = batch[6].bool() & ~masked.bool() & valid_past.bool().any(dim=1)
    return batch, keep, valid_past.bool()


def _loss(model, memory, selected, scheduler, generator, device):
    batch, keep, valid_past = selected
    obs, goal, actions = (t[keep].to(device) for t in batch[:3])
    config = model._model_config
    if actions.shape != (len(obs), config["len_traj_pred"], 2):
        raise ValueError("Expected normalized local XY positions [B,horizon,2]")
    # Only unmasked positives reach this point. Cacheable features stop before
    # trainable memory projections. The frozen U-Net still needs input gradients.
    with torch.no_grad():
        encoded = encode_window(model, obs, goal)
        targets = normalize_actions(actions, config["action_stats"])
        noise = torch.randn(targets.shape, generator=generator).to(device)
        steps = torch.randint(config["num_diffusion_iters"], (len(obs),), generator=generator).to(device)
        noisy = scheduler.add_noise(targets, noise, steps)
    result = apply_memory(memory, encoded, valid_past=valid_past[keep].to(device))
    pred = model("noise_pred_net", sample=noisy, timestep=steps, global_cond=result["condition"])
    loss_sum = (pred.float() - noise).square().mean(dim=(1, 2)).sum()
    with torch.no_grad():
        base_norm = encoded["condition"].float().norm(dim=-1).clamp_min(1e-8)
        ratio = result["delta"].float().norm(dim=-1) / base_norm
        null_mass = result["weights"][:, :, 0].float().mean(dim=1)
    return loss_sum, float(null_mass.sum()), float(ratio.sum())


def _gradient_norms(memory, record):
    norms = {name: p.grad.detach().norm() for name, p in memory.named_parameters() if p.grad is not None}
    if not norms or not torch.isfinite(torch.stack(list(norms.values()))).all():
        raise FloatingPointError("Missing or non-finite action memory gradients")
    if record:
        def group(prefix, invert=False):
            values = [value for name, value in norms.items() if name.startswith(prefix) != invert]
            return float(torch.stack(values).norm()) if values else 0.
        return {"out_proj": group("out_proj."), "upstream": group("out_proj.", invert=True),
                "readout": group("readout."), "score": group("score.")}


def _epoch(model, memory, loader, scheduler, device, seed, mask_prob, accumulation_steps,
           optimizer=None):
    training = optimizer is not None
    memory.train(training)
    # Re-seed goal sampling (ViNT uses NumPy) and worker creation. The same
    # validation seed fixes both the goal and DDPM noise for every epoch.
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    masks = torch.Generator().manual_seed(seed + 1)
    diffusion = torch.Generator().manual_seed(seed + 2)
    iterator = iter(loader)
    samples = active = updates = skipped = 0
    loss_total = null_total = ratio_total = 0.
    gradients = []
    while True:
        window = [_select(batch, mask_prob, masks)
                  for batch in itertools.islice(iterator, accumulation_steps)]
        if not window:
            break
        count = sum(int(keep.sum()) for _, keep, _ in window)
        size = sum(len(keep) for _, keep, _ in window)
        samples += size
        active += count
        if not count:
            skipped += 1
            continue
        if training:
            optimizer.zero_grad(set_to_none=True)
        for selected in window:
            if not selected[1].any():
                continue
            with torch.set_grad_enabled(training):
                loss, null_sum, ratio_sum = _loss(model, memory, selected, scheduler, diffusion, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite memory training loss")
                if training:
                    (loss / (count + .01 * size)).backward()
            loss_total += float(loss.detach())
            null_total += null_sum
            ratio_total += ratio_sum
        if training:
            diagnostic = _gradient_norms(memory, record=updates < 2)
            if updates < 2:
                gradients.append(diagnostic)
            optimizer.step()
            updates += 1
    return {"samples": samples, "active": active, "updates": updates, "skipped_windows": skipped,
            "action_loss": loss_total / (active + .01 * samples) if active else None,
            "null_weight": null_total / active if active else None,
            "delta_norm_ratio": ratio_total / active if active else None, "gradient_norms": gradients}


def train_memory(model, memory, train_loader, *, validation_loader=None, output_dir=None,
                 epochs=1, lr=1e-4, weight_decay=.01, accumulation_steps=1, goal_mask_prob=None, seed=0):
    """Fit a separate memory module in place and return epoch reports.

    Loaders yield CPU tensors in the ViNT 7-tuple format, optionally followed by
    valid_past [B,3] in the order expected by apply_memory and goal_mask [B].
    Explicit masks supersede random masking. Validation uses visible goals.
    Seed memory construction separately if calling this function directly.
    """
    if goal_mask_prob is None:
        goal_mask_prob = getattr(model, "_training_config", {}).get("goal_mask_prob")
    if goal_mask_prob is None or not 0 <= float(goal_mask_prob) <= 1:
        raise ValueError("Supply --goal-mask-prob in [0,1] or save goal_mask_prob in the base config")
    if min(epochs, accumulation_steps) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, accumulation_steps and learning rate must be positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if any((output_dir / name).exists() for name in ("metrics.jsonl", "latest.pt", "best.pt")):
            raise FileExistsError("Use a new output directory for each memory run")
    device = next(model.parameters()).device
    model.eval().requires_grad_(False)
    model.zero_grad(set_to_none=True)
    memory.to(device)
    validate_action_stats(model._model_config["action_stats"])
    scheduler = make_noise_scheduler(model._model_config)
    optimizer = torch.optim.AdamW(memory.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    best = math.inf
    settings = {"seed": seed, "epochs": epochs, "lr": lr, "weight_decay": weight_decay,
                "accumulation_steps": accumulation_steps, "goal_mask_prob": float(goal_mask_prob),
                "batch_size": getattr(train_loader, "batch_size", None),
                "trainable_parameters": sum(p.numel() for p in memory.parameters() if p.requires_grad)}
    for split, loader in (("train", train_loader), ("validation", validation_loader)):
        dataset = getattr(loader, "dataset", None)
        if getattr(dataset, "dataset_name", None) == "memory":
            settings[split] = {"routes": dataset.traj_names, "workers": loader.num_workers,
                               "min_action_distance": dataset.min_action_distance,
                               "max_action_distance": dataset.max_action_distance,
                               "max_goal_distance": dataset.max_dist_cat}
    for epoch in range(1, epochs + 1):
        train = _epoch(model, memory, train_loader, scheduler, device, seed + 3 * epoch,
                       float(goal_mask_prob), accumulation_steps, optimizer)
        validation = None
        if validation_loader is not None:
            validation = _epoch(model, memory, validation_loader, scheduler, device, seed, 0., accumulation_steps)
        report = {"epoch": epoch, "train": train, "validation": validation}
        history.append(report)
        if output_dir is not None:
            record = json.dumps(report, allow_nan=False)
            print(record, flush=True)
            with (output_dir / "metrics.jsonl").open("a") as stream:
                stream.write(record + "\n")
            if train["updates"]:
                save_memory(output_dir / "latest.pt", memory, model, settings=settings, **report)
                loss = validation["action_loss"] if validation else None
                if loss is not None and loss < best:
                    best = loss
                    save_memory(output_dir / "best.pt", memory, model, settings=settings, **report)
    memory.eval()
    return history


def _dataset(model, args, split):
    from vint_train.data.vint_dataset import ViNT_Dataset

    c = model._model_config
    original = model._training_config
    action = original.get("action", {})
    distance = original.get("distance", {})
    lower = args.min_action_distance if args.min_action_distance is not None else action.get("min_dist_cat")
    upper = args.max_action_distance if args.max_action_distance is not None else action.get("max_dist_cat")
    limit = args.max_goal_distance if args.max_goal_distance is not None else distance.get("max_dist_cat")
    if any(type(n) is not int for n in (lower, upper, limit)) or not 0 <= lower < min(upper - 1, limit):
        raise ValueError("Check --min-action-distance, --max-action-distance and --max-goal-distance "
                         "or supply the original action and distance settings")
    stride = c["observation_stride"]
    dataset = ViNT_Dataset(
        data_folder=str(args.data_root.resolve()), data_split_folder=str(split), dataset_name="memory",
        image_size=c["image_size"], waypoint_spacing=stride, min_dist_cat=0, max_dist_cat=limit,
        min_action_distance=lower, max_action_distance=upper, negative_mining=True,
        len_traj_pred=c["len_traj_pred"], learn_angle=False, context_size=c["context_size"],
        normalize=True, dataset_index=0, dataset_config={"metric_waypoint_spacing": c["action_scale_m"] / stride})
    if not len(dataset):
        raise ValueError(f"No complete action windows in {split}")
    return dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--raw", action="store_true", help="Use raw baseline weights instead of EMA")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--train-split", type=Path, required=True, help="Directory with traj_names.txt")
    parser.add_argument("--val-split", type=Path, help="Held-out directory with traj_names.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=[f"M{i}" for i in range(1, 8)], default="M7")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=.01)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-mask-prob", type=float)
    parser.add_argument("--min-action-distance", type=int)
    parser.add_argument("--max-action-distance", type=int)
    parser.add_argument("--max-goal-distance", type=int)
    args = parser.parse_args(argv)
    if args.val_split:
        def routes(split):
            return {(args.data_root / name).resolve()
                    for name in (split / "traj_names.txt").read_text().splitlines() if name}
        if routes(args.train_split) & routes(args.val_split):
            parser.error("Training and validation must use disjoint trajectories")
    model = load_baseline(args.base, config_path=args.config, device=args.device, use_ema=not args.raw)
    torch.manual_seed(args.seed)
    memory = SpatioTemporalMemory(variant=args.variant)
    train = DataLoader(_dataset(model, args, args.train_split), batch_size=args.batch_size,
                       num_workers=args.workers, shuffle=True)
    val = (DataLoader(_dataset(model, args, args.val_split), batch_size=args.batch_size,
                      num_workers=args.workers) if args.val_split else None)
    reports = train_memory(model, memory, train, validation_loader=val, output_dir=args.output,
                           epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
                           accumulation_steps=args.accumulation_steps, goal_mask_prob=args.goal_mask_prob,
                           seed=args.seed)
    if not any(r["train"]["updates"] for r in reports):
        parser.error("No updates. Check action validity, goal masking and trajectory lengths.")
    if val is not None and not (args.output / "best.pt").exists():
        warnings.warn("No effective validation samples after updates. Only latest.pt was saved. "
                      "Check the held-out routes and action distance bounds.")


if __name__ == "__main__":
    main()
