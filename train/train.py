import argparse
import json
import os
import random
import time
from pathlib import Path

import wandb
import numpy as np
import yaml

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim import Adam, AdamW
from torchvision import transforms
import torch.backends.cudnn as cudnn
from warmup_scheduler import GradualWarmupScheduler

from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from vint_train.models.factory import build_model
from vint_train.data.vint_dataset import ViNT_Dataset
from vint_train.training.train_eval_loop import (
    train_eval_loop,
    train_eval_loop_nomad,
    load_model,
)


def prepare_visitation(config, dataset):
    """Fit spatial targets on the selected ViNT training trajectories only."""
    from vint_train.data.trajectory_regions import fit_vint_region_statistics

    spatial = config["spatial_bottleneck"]
    coefficient = float(spatial.get("lambda_visitation", .1))
    if not np.isfinite(coefficient) or coefficient < 0 or (not coefficient and spatial.get("mode") == "auxiliary"):
        raise ValueError("Use a positive lambda_visitation for supervision, or zero for tokens_only")
    stats = fit_vint_region_statistics(dataset, config)
    path = Path(config["project_folder"]) / "trajectory_region_statistics.json"
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    spatial.update(discretization=stats["definition"], lambda_visitation=coefficient,
                   visitation_head_trained=coefficient > 0)
    if coefficient:
        return {"spatial_bottleneck": spatial,
                "action_scale_m": dataset.data_config["metric_waypoint_spacing"] * dataset.waypoint_spacing}


def main(config):
    if config.get("training_profile") == "simulation_scratch":
        from vint_train.training.simulation_train import run_simulation_scratch
        return run_simulation_scratch(config)
    if config.get("goal_relation", {}).get("enabled"):
        raise ValueError("Goal relation training requires labeled simulation data")
    spatial_enabled = config.get("spatial_bottleneck", {}).get("enabled", False)
    if spatial_enabled and (len(config["datasets"]) != 1 or not config["normalize"] or config["learn_angle"]):
        raise ValueError("Spatial training requires one dataset with normalized XY actions")
    if not config["distance"]["min_dist_cat"] < config["distance"]["max_dist_cat"]:
        raise ValueError("Invalid goal distance range")
    if config["action"]["min_dist_cat"] >= min(config["action"]["max_dist_cat"] - 1, config["distance"]["max_dist_cat"]):
        raise ValueError("No goal distance can satisfy the strict action distance bounds")

    if torch.cuda.is_available():
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if "gpu_ids" not in config:
            config["gpu_ids"] = [0]
        elif type(config["gpu_ids"]) == int:
            config["gpu_ids"] = [config["gpu_ids"]]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            [str(x) for x in config["gpu_ids"]]
        )
        print("Using cuda devices:", os.environ["CUDA_VISIBLE_DEVICES"])
    else:
        print("Using cpu")

    first_gpu_id = config["gpu_ids"][0]
    device = torch.device(
        f"cuda:{first_gpu_id}" if torch.cuda.is_available() else "cpu"
    )

    if "seed" in config:
        random.seed(config["seed"])
        np.random.seed(config["seed"])
        torch.manual_seed(config["seed"])
        cudnn.deterministic = True

    cudnn.benchmark = True  # good if input sizes don't vary
    transform = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # Load the data
    train_dataset = []
    test_dataloaders = {}

    for dataset_name, data_config in config["datasets"].items():
        for data_split_type in ["train", "test"]:
            if data_split_type not in data_config:
                continue
            dataset = ViNT_Dataset(
                # Image caches use the full path as the LMDB key.
                data_folder=os.path.abspath(data_config["data_folder"]),
                data_split_folder=data_config[data_split_type],
                dataset_name=dataset_name,
                image_size=config["image_size"],
                image_preprocessing=config.get("image_preprocessing"),
                waypoint_spacing=data_config.get("waypoint_spacing", 1),
                min_dist_cat=config["distance"]["min_dist_cat"],
                max_dist_cat=config["distance"]["max_dist_cat"],
                min_action_distance=config["action"]["min_dist_cat"],
                max_action_distance=config["action"]["max_dist_cat"],
                negative_mining=data_config.get("negative_mining", True),
                len_traj_pred=config["len_traj_pred"],
                visitation_horizon_steps=(config["spatial_bottleneck"].get("visitation_horizon_steps")
                                          if spatial_enabled else None),
                learn_angle=config["learn_angle"],
                context_size=config["context_size"],
                context_type=config["context_type"],
                end_slack=data_config.get("end_slack", 0),
                goals_per_obs=data_config.get("goals_per_obs", 1),
                normalize=config["normalize"],
                goal_type=config["goal_type"],
            )
            if data_split_type == "train":
                train_dataset.append(dataset)
            else:
                test_dataloaders[f"{dataset_name}_{data_split_type}"] = dataset

    visitation_config = prepare_visitation(config, train_dataset[0]) if spatial_enabled else None
    # combine all the datasets from different robots
    train_dataset = ConcatDataset(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"],
        drop_last=False,
        persistent_workers=config["num_workers"] > 0,
    )

    config.setdefault("eval_batch_size", config["batch_size"])

    print(f"Batch sizes: train={config['batch_size']}, eval={config['eval_batch_size']}")

    for dataset_type, dataset in test_dataloaders.items():
        test_dataloaders[dataset_type] = DataLoader(
            dataset,
            batch_size=config["eval_batch_size"],
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )

    # Training and deployment must construct exactly the same architecture.
    model = build_model(config)
    if config["model_type"] == "nomad":
        (Path(config["project_folder"]) / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        noise_scheduler = DDPMScheduler(
            num_train_timesteps=config["num_diffusion_iters"],
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )

    if config["clipping"]:
        print("Clipping gradients to", config["max_norm"])
        for p in model.parameters():
            if not p.requires_grad:
                continue
            p.register_hook(
                lambda grad: torch.clamp(
                    grad, -1 * config["max_norm"], config["max_norm"]
                )
            )

    lr = float(config["lr"])
    config["optimizer"] = config["optimizer"].lower()
    if config["optimizer"] == "adam":
        optimizer = Adam(model.parameters(), lr=lr, betas=(0.9, 0.98))
    elif config["optimizer"] == "adamw":
        optimizer = AdamW(model.parameters(), lr=lr)
    elif config["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Optimizer {config['optimizer']} not supported")

    scheduler = None
    if config["scheduler"] is not None:
        config["scheduler"] = config["scheduler"].lower()
        if config["scheduler"] == "cosine":
            print("Using cosine annealing with T_max", config["epochs"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config["epochs"]
            )
        elif config["scheduler"] == "cyclic":
            print("Using cyclic LR with cycle", config["cyclic_period"])
            scheduler = torch.optim.lr_scheduler.CyclicLR(
                optimizer,
                base_lr=lr / 10.,
                max_lr=lr,
                step_size_up=config["cyclic_period"] // 2,
                cycle_momentum=False,
            )
        elif config["scheduler"] == "plateau":
            print("Using ReduceLROnPlateau")
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=config["plateau_factor"],
                patience=config["plateau_patience"],
            )
        else:
            raise ValueError(f"Scheduler {config['scheduler']} not supported")

        if config["warmup"]:
            print("Using warmup scheduler")
            scheduler = GradualWarmupScheduler(
                optimizer,
                multiplier=1,
                total_epoch=config["warmup_epochs"],
                after_scheduler=scheduler,
            )

    current_epoch = 0
    resume_checkpoint = None
    if "load_run" in config:
        load_project_folder = os.path.join("logs", config["load_run"])
        print("Loading model from ", load_project_folder)
        latest_path = os.path.join(load_project_folder, "latest.pth")
        if config["model_type"] == "nomad":
            full_path = os.path.join(load_project_folder, "checkpoint_latest.pth")
            if os.path.exists(full_path):
                latest_path = full_path
            resume_checkpoint = torch.load(latest_path, map_location="cpu", weights_only=False)
        else:
            latest_checkpoint = torch.load(latest_path, map_location=device, weights_only=False)
            load_model(model, config["model_type"], latest_checkpoint)
            if "epoch" in latest_checkpoint:
                current_epoch = latest_checkpoint["epoch"] + 1

    # Multi-GPU
    if len(config["gpu_ids"]) > 1:
        model = nn.DataParallel(model, device_ids=config["gpu_ids"])
    model = model.to(device)

    if "load_run" in config and config["model_type"] != "nomad":
        if "optimizer" in latest_checkpoint:
            optimizer.load_state_dict(latest_checkpoint["optimizer"].state_dict())
        if scheduler is not None and "scheduler" in latest_checkpoint:
            scheduler.load_state_dict(latest_checkpoint["scheduler"].state_dict())

    if config["model_type"] == "vint" or config["model_type"] == "gnm": 
        train_eval_loop(
            train_model=config["train"],
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataloader=train_loader,
            test_dataloaders=test_dataloaders,
            transform=transform,
            epochs=config["epochs"],
            device=device,
            project_folder=config["project_folder"],
            normalized=config["normalize"],
            print_log_freq=config["print_log_freq"],
            image_log_freq=config["image_log_freq"],
            num_images_log=config["num_images_log"],
            current_epoch=current_epoch,
            learn_angle=config["learn_angle"],
            alpha=config["alpha"],
            use_wandb=config["use_wandb"],
            eval_fraction=config["eval_fraction"],
        )
    else:
        train_eval_loop_nomad(
            train_model=config["train"],
            model=model,
            optimizer=optimizer,
            lr_scheduler=scheduler,
            noise_scheduler=noise_scheduler,
            train_loader=train_loader,
            test_dataloaders=test_dataloaders,
            transform=transform,
            goal_mask_prob=config["goal_mask_prob"],
            epochs=config["epochs"],
            device=device,
            project_folder=config["project_folder"],
            print_log_freq=config["print_log_freq"],
            wandb_log_freq=config["wandb_log_freq"],
            image_log_freq=config["image_log_freq"],
            num_images_log=config["num_images_log"],
            current_epoch=current_epoch,
            alpha=float(config["alpha"]),
            use_wandb=config["use_wandb"],
            eval_fraction=config["eval_fraction"],
            eval_freq=config["eval_freq"],
            resume_checkpoint=resume_checkpoint,
            visitation_config=visitation_config,
        )

    print("FINISHED TRAINING")


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("spawn")

    parser = argparse.ArgumentParser(description="Visual Navigation Transformer")

    # project setup
    parser.add_argument(
        "--config",
        "-c",
        default="config/vint.yaml",
        type=str,
        help="Path to the training YAML file",
    )
    parser.add_argument("--dataset", help="Train on one named ViNT dataset, optionally with spatial supervision")
    parser.add_argument("--ablation", choices=("baseline", "r_only", "r_d"),
                        help="Select the goal relation variant (baseline, reachability only, "
                             "or reachability with path length)")
    parser.add_argument("--spatial-bottleneck-mode", choices=("off", "bottleneck", "auxiliary", "tokens_only",
                                             "global_auxiliary", "pooled_auxiliary", "pooled_bottleneck"),
                        help="Select the trajectory-guided spatial bottleneck or a control for its "
                             "representation, supervision, or feedback")
    parser.add_argument("--resume", help="Resume simulation training after a saved accumulation window or completed epoch")
    args = parser.parse_args()

    config = yaml.safe_load(Path("config/defaults.yaml").read_text())
    config.update(yaml.safe_load(Path(args.config).read_text()))

    simulation_settings = config.pop("simulation_training", None)
    if args.dataset:
        if args.dataset not in config["datasets"]:
            parser.error(f"Unknown dataset {args.dataset!r} in {args.config}")
        if config.get("training_profile") == "simulation_scratch":
            parser.error("--dataset selects native ViNT data and cannot be used with simulation_scratch")
        config["datasets"] = {args.dataset: config["datasets"][args.dataset]}
        config.pop("simulation", None)
        config["run_name"] += "_" + args.dataset
    elif simulation_settings is not None and (
        config.get("training_profile") == "simulation_scratch"
        or args.ablation or args.spatial_bottleneck_mode or args.resume
        or any(config.get(module, {}).get("enabled", False)
               for module in ("spatial_bottleneck", "goal_relation"))
    ):
        config.update(simulation_settings)
        config["training_profile"] = "simulation_scratch"

    if (args.ablation or args.resume) and config.get("training_profile") != "simulation_scratch":
        parser.error("--ablation and --resume require training_profile: simulation_scratch")
    if args.ablation:
        relation = config.setdefault("goal_relation", {})
        relation["enabled"] = args.ablation != "baseline"
        relation["lambda_distance"] = 1. if args.ablation == "r_d" else 0.
        relation.setdefault("selector", {})["use_distance"] = args.ablation == "r_d"
        config["run_name"] += "_" + args.ablation
    if args.spatial_bottleneck_mode:
        spatial = config.setdefault("spatial_bottleneck", {})
        spatial["enabled"] = args.spatial_bottleneck_mode != "off"
        if args.spatial_bottleneck_mode != "off":
            spatial["mode"] = "auxiliary" if args.spatial_bottleneck_mode.endswith("auxiliary") else "bottleneck"
            spatial["representation"] = ("global_condition" if args.spatial_bottleneck_mode == "global_auxiliary" else
                                         "pooled_spatial" if args.spatial_bottleneck_mode.startswith("pooled_") else "query_tokens")
            if args.spatial_bottleneck_mode == "tokens_only":
                spatial["lambda_visitation"] = 0.
            else:
                spatial.setdefault("lambda_visitation", .1)
                if float(spatial["lambda_visitation"]) <= 0:
                    parser.error("Supervised spatial bottleneck modes require a positive spatial_bottleneck.lambda_visitation")
        config["run_name"] += "_spatial_bottleneck_" + args.spatial_bottleneck_mode
    if args.resume:
        config["resume_from"] = args.resume

    config["run_name"] += "_" + time.strftime("%Y_%m_%d_%H_%M_%S")
    config["project_folder"] = os.path.join(
        "logs", config["project_name"], config["run_name"]
    )
    os.makedirs(config["project_folder"])

    if config["use_wandb"]:
        wandb.login()
        wandb.init(project=config["project_name"])
        wandb.save(args.config, policy="now")  # save the config file
        wandb.run.name = config["run_name"]
        # update the wandb args with the training configurations
        if wandb.run:
            wandb.config.update(config)

    print(config)
    main(config)
