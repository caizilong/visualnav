"""SR-NoMaD v2. Full-split A0/B3 or explicit A4, seed 0, epochs 1-3 of 10.
The standalone training entry point permits no progression beyond epoch 3.
"""
import argparse
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import Subset

from vint_train.data.simulation import file_sha256
from vint_train.models.weights import weights_sha256
from . import simulation_train as st
from .v2_prep import TRAIN, PREP, FINGERPRINT, ROOT, base_config
from .v2_gpu import gpu_monitor
from .v2_fixed_eval import evaluate_fixed, rd_metrics

OUT = TRAIN / "logs/v2_stage1"
MODELS = ("A0", "B3")
SUPPORTED = ("A0", "A4", "B3")
STOP = 3


def make_settings(name):
    if name not in SUPPORTED:
        raise ValueError(name)
    cfg = base_config()
    cfg.update(project_folder=str(OUT / name), run_name=name, seed=0, epochs=10,
               warmup_epochs=1, batch_size=16, relation_batch_size=16, eval_batch_size=32,
               gradient_accumulation_steps=1, print_log_freq=250, checkpoint_every=1,
               amp_scaler=dict(init_scale=1024., growth_interval=1000000),
               match_relation_tail=True, expected_fingerprint=FINGERPRINT,
               validation_protocol="v2_fixed512_rd256_plus_full_at_3")
    cfg["goal_relation"]["enabled"] = name == "B3"
    cfg["spatial_bottleneck"]["enabled"] = name in ("A4", "B3")
    return cfg


def verify():
    verified = json.loads((PREP/"verified.json").read_text())
    # Older runs created the same validation panel in a separate pilot step.
    plan = verified if "valid_sha256" in verified else json.loads((PREP/"pilot.json").read_text())
    if (verified["fingerprint"] != FINGERPRINT or plan["fingerprint"] != FINGERPRINT
            or file_sha256(PREP/"rd_validation.npy") != plan["valid_sha256"]
            or any(file_sha256(ROOT/key) != value for key, value in verified["inputs"].items())):
        raise ValueError("Different data or evaluation cohort")
    cache = json.loads((PREP/"cache.json").read_text())
    if cache["fingerprint"] != FINGERPRINT or any(
            not (Path(info["path"])/"data.mdb").is_file() for info in cache["splits"].values()):
        raise ValueError("Wrong or missing shared image cache")


@torch.no_grad()
def score(model, actions, relations, cfg, device, epoch, *, full=False):
    folder = Path(cfg["project_folder"])
    suffix = "full" if full else "panel"
    tag = f"{epoch+1}_{suffix}"
    if len(actions) != 42620 or (relations is not None and len(relations) != 134856):
        raise ValueError("Only Town04 validation is supported")
    model.eval()
    started = time.monotonic()
    result = evaluate_fixed(model, cfg, device, limit=None if full else 512,
                            batch_size=32, image_loader=actions._load_image,
                            details_path=folder/f"pred_{tag}.npz")
    result.update(action_time_s=time.monotonic()-started, epoch=epoch+1, name=cfg["run_name"],
                  fingerprint=FINGERPRINT, weight_sha256=weights_sha256(model))
    if relations is not None:
        started = time.monotonic()
        ids = np.arange(len(relations)) if full else np.load(PREP/"rd_validation.npy")
        data = st.collect_relations(model, relations if full else Subset(relations,ids), cfg, device)
        if not np.array_equal(data["row_index"],ids):
            raise ValueError("R/D validation row order mismatch")
        np.savez_compressed(folder/f"rd_{tag}.npz",**data)
        result.update(relation=rd_metrics(data), relation_time_s=time.monotonic()-started)
    (folder/f"val_{tag}.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    g = result["goal"]
    print(f"{cfg['run_name']} {tag} validation ADE={g['mean_ADE_m']:.4f} FDE={g['mean_FDE_m']:.4f}",
          flush=True)
    return result


def validate(model, actions, relations, cfg, device, epoch):
    result = score(model, actions, relations, cfg, device, epoch)
    if epoch+1 == STOP:
        score(model, actions, relations, cfg, device, epoch, full=True)
    return result


def _copy_steps(source, target, counts, successful_steps):
    """Discard any uncheckpointed suffix, including a torn final write."""
    updates = 0
    with source.open() as src, target.open("x") as dst:
        for epoch, count in enumerate(counts):
            for window in range(1, count + 1):
                line = src.readline()
                step = json.loads(line)
                if (step["epoch"], step["window"], step["successful_steps_before"]) != (
                        epoch, window, updates):
                    raise ValueError("Missing or out-of-order step history")
                updates += int(step["did_update"])
                dst.write(line.rstrip("\n") + "\n")
    if updates != successful_steps:
        raise ValueError("Step history does not match checkpoint progress")


def prepare_resume(cfg, path, root):
    """Fork a stopped run at a complete checkpoint, leaving its directory intact."""
    path = Path(path).resolve(strict=True)
    source = path.parent
    initial = path.stat()
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    previous = saved["inference_config"]
    name = cfg["run_name"]
    epoch = saved["epoch"]
    boundary = saved["checkpoint_boundary"]
    if (saved.get("format_version") != 2 or boundary not in ("window", "epoch")
            or type(epoch) is not int or not 0 <= epoch < STOP
            or saved["data_fingerprint"] != cfg["expected_fingerprint"]
            or any(previous.get(k) != cfg[k] for k in
                   ("run_name", "validation_protocol", "seed", "epochs", "warmup_epochs"))):
        raise ValueError("Expected a matching stage 1 checkpoint for " + name)

    # Only a committed metrics line means BOTH the panel and any full validation finished.
    history = source / "metrics.jsonl"
    metrics = []
    if history.exists():
        with history.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    metrics.append(json.loads(line))
    if [m["epoch"] for m in metrics] != list(range(len(metrics))):
        raise ValueError("Non-contiguous stage 1 epoch history")
    if len(metrics) >= STOP:
        raise ValueError("Stage 1 already completed epoch 3. Refusing to restart or advance it.")
    pending = boundary == "epoch" and len(metrics) == epoch
    if not pending and len(metrics) != epoch + int(boundary == "epoch"):
        raise ValueError("Missing epoch history or stale checkpoint. Select the latest matching snapshot.")
    if pending and "train_metrics" not in saved:
        raise ValueError("Legacy checkpoint lacks pending validation metrics. Use the preceding window snapshot.")

    counts = [m["train"]["windows"] for m in metrics]
    if pending:
        counts.append(saved["train_metrics"]["windows"])
    elif boundary == "window":
        counts.append(saved["totals"]["windows"])
    elif metrics[-1]["successful_steps"] != saved["successful_steps"]:
        raise ValueError("Epoch history does not match checkpoint progress")

    folder = Path(root).resolve() / name
    folder.mkdir(parents=True, exist_ok=False)
    _copy_steps(source / "steps.jsonl", folder / "steps.jsonl", counts, saved["successful_steps"])
    for i, metric in enumerate(metrics):
        tag = f"{i+1}_panel"
        panel = json.loads((source / f"val_{tag}.json").read_text())
        if (panel != metric["validation"] or panel["name"] != name or panel["epoch"] != i+1
                or panel["fingerprint"] != cfg["expected_fingerprint"]):
            raise ValueError("Validation history differs from the selected stage 1 run")
        files = [f"val_{tag}.json", f"pred_{tag}.npz"]
        if name == "B3":
            files.append(f"rd_{tag}.npz")
        for filename in files:
            shutil.copyfile(source / filename, folder / filename)
        st.append_json(folder / "metrics.jsonl", metric)
    for i in range(epoch):
        shutil.copyfile(source / f"checkpoint_{i}.pth", folder / f"checkpoint_{i}.pth")
    # Load the copy we just checked. A source run replacing its rolling snapshot
    # must never pair newer weights with the prefix of an earlier step log.
    local = folder / (f"checkpoint_{epoch}.pth" if boundary == "epoch" else "recovery_window.pt")
    shutil.copyfile(path, local)
    final = path.stat()
    if (initial.st_dev, initial.st_ino, initial.st_size, initial.st_mtime_ns) != (
            final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns):
        raise ValueError("Checkpoint changed during recovery. Stop the source run first.")
    if boundary == "epoch":
        # The interruption may have occurred before writing the numbered copy.
        shutil.copyfile(local, folder / "checkpoint_latest.pth")
    telemetry = source / "gpu.csv"
    if telemetry.is_file():
        data = telemetry.read_bytes()
        complete = data[:data.rfind(b"\n")+1]
        if complete:
            (folder / "gpu.csv").write_bytes(complete)
    cfg.update(resume_from=str(local), resume_source=str(path), project_folder=str(folder))
    return pending


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",nargs="+",choices=SUPPORTED,default=MODELS)
    parser.add_argument("--resume", "--resume-from", type=Path,
                        help="Resume one model from its stage 1 window or epoch checkpoint")
    parser.add_argument("--resume-root", type=Path,
                        help="New output parent for the resumed model (default: logs/v2_stage1/resumed/<time>)")
    parser.add_argument("--recovery-every", type=int,
                        help="Snapshot interval in completed windows (default: YAML, 0 disables)")
    args=parser.parse_args(argv)
    if args.resume and len(args.models) != 1:
        parser.error("--resume requires exactly one explicit --models A0, A4 or B3")
    if args.resume_root and not args.resume:
        parser.error("--resume-root requires --resume")
    if args.recovery_every is not None and args.recovery_every < 0:
        parser.error("--recovery-every must be nonnegative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.set_num_threads(1)
    verify()
    print(torch.cuda.get_device_name(0),torch.cuda.mem_get_info(),flush=True)
    for name in args.models:
        cfg = make_settings(name)
        pending = False
        if args.resume:
            root = args.resume_root or OUT / "resumed" / str(time.time_ns())
            pending = prepare_resume(cfg, args.resume, root)
        elif cfg.get("resume_from"):
            raise ValueError("Stage 1 recovery requires an explicit --resume")
        folder = Path(cfg["project_folder"])
        if not args.resume:
            folder.mkdir(parents=True,exist_ok=False)
        print("Resuming" if args.resume else "Starting",name,folder,time.ctime(),flush=True)
        with gpu_monitor(folder/"gpu.csv", append=(folder/"gpu.csv").is_file()):
            st.run_simulation_scratch(cfg,stop_after_epoch=STOP,validation_fn=validate,
                                      recovery_every=args.recovery_every,
                                      resume_pending_validation=pending)
        print("Completed",name,time.ctime(),flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
