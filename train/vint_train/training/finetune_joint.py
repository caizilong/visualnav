"""Joint fine-tuning from an action-adapted NoMaD EMA, with original R/D replay."""
import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import torch
from diffusers.training_utils import EMAModel
from torch.nn import functional as F

from vint_train.data.goal_relation_dataset import GoalRelationDataset
from vint_train.data.simulation import load_manifest
from vint_train.inference.rgb_policy import make_noise_scheduler
from vint_train.models.memory_policy import load_baseline
from .adapt_actions import dataset, run_epoch
from .checkpoint import make_nomad_checkpoint, save_checkpoint
from .relation_metrics import binary_metrics
from .simulation_train import append_json, collect_relations, seed_all, train_epoch


def make_optimizer(model, weight_decay):
    enc = model.vision_encoder
    spatial = enc.spatial_bottleneck
    groups = [
        ("observation", 1e-6, [enc.obs_encoder]),
        ("goal", 1e-6, [enc.goal_encoder]),
        ("compression", 3e-6, [enc.compress_obs_enc, enc.compress_goal_enc]),
        ("transformer", 3e-6, [enc.sa_encoder, enc.sa_layer]),
        ("spatial", 3e-6, [m for name, m in spatial.named_children()
                           if not name.startswith("visitation_")]),
        ("visitation_head", 1e-5, [spatial.visitation_context, spatial.visitation_head]),
        ("temporal", 1e-5, [model.dist_pred_net]),
        ("relation", 1e-5, [model.goal_relation_head]),
        ("diffusion", 1e-5, [model.noise_pred_net]),
    ]
    specs = [dict(name=name, lr=lr, params=[p for m in modules for p in m.parameters()])
             for name, lr, modules in groups]
    # The spatial query table belongs to the module itself, outside its children.
    spatial_group = next(g for g in specs if g["name"] == "spatial")
    spatial_group["params"].extend(spatial.parameters(recurse=False))
    if {p for g in specs for p in g["params"]} != set(model.parameters()):
        raise ValueError("Optimizer must contain the entire joint model")
    return torch.optim.AdamW(specs, weight_decay=weight_decay)


def relation_replay(model, relations, config, device):
    data = collect_relations(model, relations, config, device)
    r, d = torch.tensor(data["reach_valid"]), torch.tensor(data["distance_valid"])
    logit, label = torch.tensor(data["logit"])[r], torch.tensor(data["target"])[r].float()
    dist, truth = torch.tensor(data["distance_m"])[d], torch.tensor(data["target_distance_m"])[d]
    rel = config["goal_relation"]
    bound = rel["label_definition"]["max_path_length_m"]
    result = binary_metrics(logit.sigmoid().numpy(), label.numpy())
    result.update(reach=F.binary_cross_entropy_with_logits(logit, label).item(),
                  distance=F.smooth_l1_loss(dist/bound, truth/bound, beta=rel["distance_beta"]).item(),
                  distance_mae_m=(dist-truth).abs().mean().item(), distance_valid=int(d.sum()))
    return result


def inputs(args):
    model = load_baseline(args.base, device=args.device).requires_grad_(True)
    adapted = model._training_config
    joint = torch.load(adapted["source"], map_location="cpu", weights_only=False)
    cfg = joint["inference_config"]
    bundle = load_manifest(cfg["simulation"]["manifest"], cfg["context_size"])
    if joint["data_fingerprint"] != bundle["fingerprint"]:
        raise ValueError("Relation data differs from the source joint run")
    if args.data_root is None:
        args.data_root = bundle["root"]
    splits = adapted["splits"]
    train_paths = {(args.data_root/n).resolve() for n in splits["train"]}
    replay_paths = {(bundle["root"]/r["name"]).resolve() for r in bundle["trajectories"]["train"]}
    if not replay_paths <= train_paths:
        raise ValueError("R/D replay includes a held-out trajectory")
    actions = {}
    for split in ("train", "validation"):
        cache = args.base.parent / split
        if (cache/"traj_names.txt").read_text().splitlines() != splits[split]:
            raise ValueError(f"{split} cache does not match the source split")
        actions[split] = dataset(args.data_root, cache, adapted)
    relations = GoalRelationDataset(bundle["relations"]["train"], bundle["root"], cfg["image_size"],
                                    image_preprocessing=cfg.get("image_preprocessing"))
    relations.image = lru_cache(maxsize=1800)(relations.image)
    cfg.update(action_stats=adapted["action_stats"], epochs=args.epochs, eval_batch_size=32,
               print_log_freq=100, batch_size=args.batch_size, num_workers=args.workers, seed=args.seed)
    # The original joint run already completed its R/D ramp.
    cfg["goal_relation"]["warmup_steps"] = 0
    return model, cfg, actions, relations, bundle["fingerprint"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Checkpoint produced by adapt_actions")
    parser.add_argument("--data-root", type=Path, help="Action split root (defaults to the source manifest's data root)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(4)
    seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    model, cfg, actions, relations, fingerprint = inputs(args)
    optimizer = make_optimizer(model, cfg["weight_decay"])
    ema = EMAModel(model, power=.75)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    noise = make_noise_scheduler(cfg)
    keys = ("seed", "epochs", "batch_size", "num_workers", "relation_batch_size", "alpha",
            "goal_mask_prob", "weight_decay", "max_norm", "action", "distance", "action_stats",
            "spatial_bottleneck", "goal_relation", "gradient_accumulation_steps", "amp")
    spec = {k: cfg[k] for k in keys}
    spec.update(source=str(args.base), source_ema=model._weights_sha256,
                relation_fingerprint=fingerprint, splits=model._training_config["splits"],
                data_root=str(args.data_root), training_signature=model._training_config["training_signature"],
                learning_rates={g["name"]:g["lr"] for g in optimizer.param_groups},
                optimizer="AdamW", scheduler="constant", ema_power=.75)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"run.json").write_text(json.dumps(spec, indent=2))
    steps = 0
    for epoch in range(args.epochs+1):
        start = time.monotonic()
        metrics = dict(epoch=epoch)
        if epoch:
            metrics["train"], steps = train_epoch(
                model, ema, optimizer, scaler, noise, actions["train"], relations,
                cfg, device, epoch, steps, args.output)
        metrics["validation"] = run_epoch(ema.averaged_model, actions["validation"], cfg,
                                          epoch, args)
        metrics["relation_train_replay"] = relation_replay(ema.averaged_model, relations, cfg, device)
        metrics.update(steps=steps, seconds=time.monotonic()-start)
        append_json(args.output/"metrics.jsonl", metrics)
        print(epoch, steps, metrics["validation"]["losses"], metrics["relation_train_replay"], flush=True)
        if epoch:
            state = make_nomad_checkpoint(model, ema, optimizer, None, epoch-1)
            state.update(training_mode="joint_finetune", initialization="action_ema",
                         training_spec=spec, successful_steps=steps, metrics=metrics,
                         inference_config=dict(model._model_config, **{k:cfg[k] for k in
                             ("action", "distance", "goal_mask_prob")}))
            save_checkpoint(state, str(args.output/f"epoch_{epoch}.pth"))


if __name__ == "__main__":
    main()
