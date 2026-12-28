"""Adapt the diffusion U-Net of a frozen joint EMA to a new action range."""

import argparse
import json
from pathlib import Path

import torch
from diffusers.training_utils import EMAModel

from vint_train.data.prepare_sim_data import compute_statistics
from vint_train.data.simulation import file_sha256
from vint_train.data.vint_dataset import ViNT_Dataset
from vint_train.inference.rgb_policy import make_noise_scheduler
from vint_train.models.memory_policy import load_baseline
from vint_train.models.weights import weights_sha256
from .checkpoint import make_nomad_checkpoint, save_checkpoint
from .experiment_protocol import DiffusionStreams, stream_seed
from .goal_relation_train import action_loss_sums, window_denominators
from .simulation_train import loader_for, seed_all


def fit_bounds(root, names, config):
    """Use the simulation fitter with only the training trajectory records."""
    records = [{"name": name} for name in names]
    hashes = {f"trajectory/{n}": file_sha256(root / n / "traj_data.pkl") for n in names}
    manifest = dict(waypoint_spacing=config["observation_stride"],
                    action_scale_m=config["action_scale_m"],
                    action_time_step_s=config["action_time_step_s"])
    if config.get("image_preprocessing") is not None:
        manifest["image_preprocessing"] = config["image_preprocessing"]
    bundle = dict(root=root, manifest=manifest, trajectories={"train": records}, file_hashes=hashes)
    return compute_statistics(bundle, config["context_size"], config["len_traj_pred"])


def dataset(root, split, config):
    stride = config["observation_stride"]
    spatial = config.get("spatial_bottleneck", {})
    return ViNT_Dataset(
        data_folder=str(root.resolve()), data_split_folder=str(split), dataset_name="simulation",
        visitation_horizon_steps=spatial.get("visitation_horizon_steps") if spatial.get("enabled") else None,
        image_preprocessing=config.get("image_preprocessing"),
        image_size=config["image_size"], waypoint_spacing=stride,
        min_dist_cat=config["distance"]["min_dist_cat"], max_dist_cat=config["distance"]["max_dist_cat"],
        min_action_distance=config["action"]["min_dist_cat"], max_action_distance=config["action"]["max_dist_cat"],
        negative_mining=True, len_traj_pred=config["len_traj_pred"], learn_angle=False,
        context_size=config["context_size"], normalize=True, dataset_index=0,
        dataset_config={"metric_waypoint_spacing": config["action_scale_m"] / stride})


def gradient_norms(net):
    groups = {name: torch.stack([p.grad.norm() for p in part.parameters()]).norm()
              for name, part in net.named_children()}
    return dict(zip(groups, torch.stack(list(groups.values())).tolist()))


def run_epoch(model, data, config, epoch, args, *, optimizer=None, ema=None, log=None):
    training = optimizer is not None
    model.eval()
    net = model.noise_pred_net
    net.train(training)
    device = next(net.parameters()).device
    # Repeat validation goals, noise and timesteps exactly, with visible goals.
    stream = epoch if training else 0
    loader = loader_for(data, args.batch_size, args.workers, stream_seed(args.seed, stream, "action"),
                        shuffle=training)
    masks = torch.Generator().manual_seed(stream_seed(args.seed, stream, "mask"))
    diffusion = DiffusionStreams(args.seed, stream, device)
    scheduler = make_noise_scheduler(config)
    totals = dict(action=0., temporal=0., visitation=0.)
    counts = dict.fromkeys(totals, 0)
    updates = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            prob = config["goal_mask_prob"] if training else 0.
            mask = (torch.rand(len(batch[0]), generator=masks) < prob).long()
            denom = window_denominators([batch], [mask], [], config)
            sums = action_loss_sums(model, batch, mask, scheduler, config, device,
                                    diffusion_streams=diffusion)
            counts["action"] += denom["action_count"]
            counts["temporal"] += denom["temporal_count"]
            counts["visitation"] += denom["visitation"]
            for name, value in sums.items():
                totals[name] += value.detach().item()
            if not training or not denom["action_count"]:
                continue
            # Preserve the joint trainer's action denominator. Other losses are diagnostics.
            loss = sums["action"] / denom["action"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norms = gradient_norms(net)
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            ema.step(model)
            updates += 1
            record = dict(epoch=epoch, step=ema.optimization_step, loss=loss.item(),
                          valid=denom["action_count"], grad_norm=float(norm), groups=norms)
            log.write(json.dumps(record, allow_nan=False) + "\n")
    return dict(samples=len(data), updates=updates, counts=counts,
                losses={name: totals[name] / n for name, n in counts.items() if n})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base", "data-root", "splits", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    seed_all(args.seed)
    splits = json.loads(args.splits.read_text())
    paths = [(args.data_root / name).resolve() for names in splits.values() for name in names]
    if len(paths) != len(set(paths)):
        raise ValueError("A trajectory occurs more than once in the action splits")
    model = load_baseline(args.base, device=args.device, use_ema=True)
    config = dict(model._model_config)
    for key in ("goal_mask_prob", "action", "distance"):
        config[key] = model._training_config[key]
    stats = fit_bounds(args.data_root, splits["train"], config)
    # Load the original EMA strictly first. Only the new run uses the refitted codec.
    config["action_stats"] = stats["action_stats"]
    model._model_config = dict(model._model_config, action_stats=stats["action_stats"])
    net = model.noise_pred_net.requires_grad_(True)
    frozen = weights_sha256(model, exclude_prefixes=("noise_pred_net.",))
    spec = dict(source=str(args.base), source_ema=model._weights_sha256, frozen_sha256=frozen,
                trainable_parameters=sum(p.numel() for p in net.parameters()),
                training_signature=stats["training_signature"], epochs=args.epochs, seed=args.seed,
                lr=args.lr, batch_size=args.batch_size, workers=args.workers, max_norm=1.,
                weight_decay=.01, ema_power=.75, splits=splits)
    out = args.output
    out.mkdir(parents=True)
    for split, names in splits.items():
        (out / split).mkdir()
        (out / split / "traj_names.txt").write_text("\n".join(names) + "\n")
    (out / "action_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out / "run.json").write_text(json.dumps(spec, indent=2) + "\n")
    train = dataset(args.data_root, out / "train", config)
    validation = dataset(args.data_root, out / "validation", config)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=spec["weight_decay"])
    ema = EMAModel(model, power=spec["ema_power"])
    best = float("inf")
    with (out / "steps.jsonl").open("w") as steps, (out / "metrics.jsonl").open("w") as metrics:
        for epoch in range(args.epochs + 1):
            report = {"epoch": epoch}
            if epoch:
                report["train"] = run_epoch(model, train, config, epoch, args,
                                            optimizer=optimizer, ema=ema, log=steps)
                steps.flush()
            report["validation"] = run_epoch(ema.averaged_model, validation, config, epoch, args)
            report["frozen_gradients"] = sum(p.grad is not None for p in model.parameters()
                                             if not p.requires_grad)
            for policy in (model, ema.averaged_model):
                if weights_sha256(policy, exclude_prefixes=("noise_pred_net.",)) != frozen:
                    raise RuntimeError("Frozen base changed during U-Net adaptation")
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            print(line, file=metrics, flush=True)
            score = report["validation"]["losses"]["action"]
            if epoch and (score < best or epoch == args.epochs):
                state = make_nomad_checkpoint(model, ema, optimizer, None, epoch - 1)
                state.update(training_mode="action_adaptation", initialization="joint_ema",
                             training_spec=spec, inference_config=config, metrics=report)
                if score < best:
                    best = score
                    save_checkpoint(state, str(out / "best.pth"))
                if epoch == args.epochs:
                    save_checkpoint(state, str(out / f"epoch_{epoch}.pth"))


if __name__ == "__main__":
    main()
