"""Exercise scratch recovery on CPU with the real training loop and synthetic inputs."""

import json
import pickle
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from PIL import Image

from vint_train.data.simulation import digest_json
from vint_train.data.vint_dataset import VisitationSample
from vint_train.training import simulation_train as train


class Actions:
    def __len__(self):
        return 13  # Batch size 2, accumulation 3: two full windows and one singleton.

    def __getitem__(self, index):
        # Advance every worker RNG, including when loading in the main process.
        obs = torch.rand(3, 2, 2)
        goal = torch.full_like(obs, (index + random.random()) / 13)
        xy = torch.tensor([[np.random.rand(), .3], [.7, .1]], dtype=torch.float32)
        return VisitationSample(obs, goal, xy, 5, xy[-1], index, 1, xy.repeat(2, 1), True)


class Relations(train.GoalRelationDataset):
    def image(self, path):
        return torch.full((3, 2, 2), float(path) / 20)


class IndexedRows(list):
    """Small in-memory equivalent of the indexed relation table used for sampling."""

    sha256 = "fixture"

    def __init__(self, size):
        super().__init__(dict(context_images=[str(i)], goal_image="1", reachable=i % 2,
                              hard_negative=i % 4 == 0, distance_valid=bool(i % 2),
                              path_length_m=1 + i % 8) for i in range(size))
        self.label_codes = np.tile([2, 1, 0, 1], size // 4)
        self.distance_count = size // 2


class TinyPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._model_config = {"model_type": "nomad"}
        self.vision_encoder = nn.Linear(3, 4)
        self.vision_encoder.spatial_bottleneck = nn.Linear(4, 4)
        self.dist_pred_net = nn.Linear(4, 1)
        self.noise_pred_net = nn.Linear(4, 2)
        self.goal_relation_head = nn.Linear(4, 2)

    def forward(self, name, **x):
        if name == "vision_encoder":
            visible = (1 - x["input_goal_mask"])[:, None, None, None]
            rgb = x["obs_img"] + x["goal_img"] * visible
            condition = nn.functional.dropout(self.vision_encoder(rgb.mean((2, 3))), .2, self.training)
            if x.get("return_visitation"):
                logits = self.vision_encoder.spatial_bottleneck(condition).view(-1, 2, 2)
                return dict(condition=condition, visitation_logits=logits)
            return condition
        if name == "noise_pred_net":
            return self.noise_pred_net(x["global_cond"])[:, None] + x["sample"] * x["timestep"][:, None, None]
        pred = getattr(self, name)(x["obsgoal_cond"])
        if name == "goal_relation_head":
            return dict(reachability_logit=pred[:, 0], distance_m=pred[:, 1])
        return pred


def records(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class GoalSamplingTests(unittest.TestCase):
    def test_worker_goal_rng_after_odd_number_of_batches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            route = root / "route"
            route.mkdir()
            length = 50
            xy = np.column_stack((np.arange(length), np.zeros(length)))
            with (route / "traj_data.pkl").open("wb") as stream:
                pickle.dump(dict(position=xy, yaw=np.zeros(length)), stream)
            for i in range(length):
                Image.new("RGB", (16, 12), (i * 5, 0, 0)).save(route / f"{i}.jpg")
            bundle = dict(root=root, path=root / "manifest.json", fingerprint="fixture",
                          trajectories={"train": [{"name": "route"}]}, manifest={"waypoint_spacing": 1})
            config = dict(simulation={}, image_size=[8, 8], context_size=3, len_traj_pred=8,
                          distance=dict(min_dist_cat=0, max_dist_cat=5), action_scale_m=1.,
                          action=dict(min_dist_cat=0, max_dist_cat=5))
            data = train.build_action_dataset(bundle, "train", config)
            try:
                expected = list(train.loader_for(data, 4, 2, 42))
                resumed = list(train.training_iterator(data, 4, 2, 42, consumed=12))
            finally:
                data._image_cache.close()
            torch.testing.assert_close(resumed, expected[3:], rtol=0, atol=0)


class SimulationResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = dict(
            model_type="nomad", vision_encoder="nomad_vint", epochs=2, warmup_epochs=1, lr=.001,
            seed=27, batch_size=2, relation_batch_size=2, gradient_accumulation_steps=3,
            num_workers=0, amp=False, alpha=.1, goal_mask_prob=.5, num_diffusion_iters=4,
            image_size=[2, 2], context_size=0, len_traj_pred=2, print_log_freq=0,
            distance=dict(min_dist_cat=0, max_dist_cat=8), action=dict(min_dist_cat=1, max_dist_cat=8),
            simulation=dict(manifest="stub", action_statistics="stub", trajectory_region_statistics="stub"),
            goal_relation=dict(enabled=True), spatial_bottleneck=dict(enabled=True, visitation_horizon_steps=4),
        )
        manifest = dict(action_scale_m=1., action_time_step_s=.25, waypoint_spacing=1,
                        label_definition=dict(max_path_length_m=12), relation_sampling="balanced_train_50_hard20_v1")
        self.relations = dict(train=IndexedRows(4), validation=[])
        bundle = dict(manifest=manifest, root=self.root, file_hashes={}, relations=self.relations,
                      fingerprint=digest_json(dict(manifest=manifest, files={})))
        bins = dict(num_sectors=2, num_radial_bins=2, radial_boundaries_m=[.5], stationary_epsilon_m=.001)
        spatial = bins, "digest", dict(visitation_prior=dict(probability_flat=[.25] * 4))
        mocks = [
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.cuda.device_count", return_value=0),
            patch.object(train, "load_manifest", return_value=bundle),
            patch.object(train, "load_action_statistics", return_value=dict(action_stats=dict(min=[-1]*2, max=[1]*2))),
            patch("vint_train.data.trajectory_regions.load_region_statistics", return_value=spatial),
            patch.object(train, "build_model", TinyPolicy),
            patch.object(train, "audit_scratch_initialization", return_value={}),
            patch.object(train, "build_action_dataset", return_value=Actions()),
            patch.object(train, "GoalRelationDataset", Relations),
            patch.object(train, "print", create=True),
        ]
        for mock in mocks:
            mock.start()
            self.addCleanup(mock.stop)

    def run_training(self, folder, resume=None, **settings):
        config = dict(self.config, project_folder=str(folder), **settings)
        if resume:
            config["resume_from"] = str(resume)
        train.run_simulation_scratch(config, validation_fn=lambda *args: {})

    def assert_same_result(self, full, resumed):
        expected, actual = (checkpoint(p / "checkpoint_latest.pth") for p in (full, resumed))
        for key in ("model", "ema"):
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        torch.testing.assert_close(expected["optimizer"]["state"], actual["optimizer"]["state"], rtol=0, atol=0)
        for key in ("epoch", "successful_steps", "scheduler", "scaler"):
            self.assertEqual(expected[key], actual[key])
        self.assertEqual(expected["optimizer"]["param_groups"], actual["optimizer"]["param_groups"])
        self.assertEqual(expected["rng"]["python"], actual["rng"]["python"])
        np.testing.assert_equal(expected["rng"]["numpy"], actual["rng"]["numpy"])
        self.assertTrue(torch.equal(expected["rng"]["torch"], actual["rng"]["torch"]))

    def check_interruption(self, interval):
        boundary = "window" if interval else "epoch"
        full, first, rest = (self.root / d for d in ("full", "interrupted", "resumed"))
        self.run_training(full, recovery_every=0)
        self.assertFalse((full / "recovery_window.pt").exists())
        save = train.save_checkpoint

        def interrupt(state, path):
            save(state, path)
            if state["checkpoint_boundary"] == boundary:
                raise InterruptedError

        with patch.object(train, "save_checkpoint", interrupt), self.assertRaises(InterruptedError):
            self.run_training(first, recovery_every=interval)
        source = first / ("recovery_window.pt" if boundary == "window" else "checkpoint_latest.pth")
        self.assertEqual(checkpoint(source)["checkpoint_boundary"], boundary)
        self.assertEqual(len(records(first, "steps.jsonl")), interval or 3)
        self.run_training(rest, source, recovery_every=0)
        steps = records(first, "steps.jsonl") + records(rest, "steps.jsonl")
        self.assertEqual(steps, records(full, "steps.jsonl"))
        self.assert_same_result(full, rest)

        expected = records(full, "metrics.jsonl")
        for row in records(rest, "metrics.jsonl"):
            original = expected[row["epoch"]]
            self.assertEqual(original["next_lr"], row["next_lr"])
            for key, value in original["train"].items():
                if not key.startswith("wall_"):
                    self.assertEqual(value, row["train"][key], key)

    def test_joint_accumulation_with_relation_cycles(self):
        self.check_interruption(interval=2)
        with self.assertRaisesRegex(ValueError, "specification"):
            self.run_training(self.root / "mismatch", self.root / "interrupted/recovery_window.pt", seed=28)

    def test_actions_and_spatial_supervision_only(self):
        self.config.update(goal_relation=dict(enabled=False), gradient_accumulation_steps=1)
        self.check_interruption(interval=4)

    def test_overflow_skips_an_update_but_consumes_the_window(self):
        # Use real dynamic loss scaling on CPU, injecting a nonfinite gradient once.
        update = train.optimizer_update

        def overflow(model, optimizer, scaler, *args, **kwargs):
            if scaler.get_scale() == 1024.:
                next(p for p in model.parameters() if p.grad is not None).grad.fill_(float("inf"))
            return update(model, optimizer, scaler, *args, **kwargs)

        with patch("torch.cuda.amp.GradScaler", side_effect=lambda **kw: torch.amp.GradScaler("cpu", init_scale=1024.)), \
                patch.object(train, "optimizer_update", overflow):
            self.check_interruption(interval=1)
        state = checkpoint(self.root / "interrupted/recovery_window.pt")
        self.assertEqual(state["totals"]["amp_skips"], 1)
        self.assertEqual(state["successful_steps"], 0)

    def test_partial_final_window_and_corrupt_progress(self):
        self.check_interruption(interval=3)
        state = checkpoint(self.root / "interrupted/recovery_window.pt")
        self.assertEqual(state["totals"]["action_samples"], 13)
        state["totals"]["action_samples"] -= 1
        torch.save(state, self.root / "broken.pt")
        with self.assertRaisesRegex(ValueError, "window"):
            self.run_training(self.root / "broken", self.root / "broken.pt")

    def test_directional_sampling_with_worker_prefetch(self):
        self.config.update(num_workers=2, training_turn_sampling=dict(
            enabled=True, max_fraction_per_side=.15, per_origin=3, per_family_site=24, per_site=100))
        self.relations["train"] = IndexedRows(20)
        (self.root / "relations").mkdir()
        np.savez(self.root / "relations/train_turns.npz", train_sha256=IndexedRows.sha256,
                 records=np.array([[1, 1, 0, 0, 0], [3, -1, 1, 1, 1]], dtype=np.int64))
        self.check_interruption(interval=1)

    def test_epoch_boundary_still_starts_next_epoch(self):
        self.check_interruption(interval=0)

    def test_validation_can_resume_before_training_or_at_the_stop_boundary(self):
        full = self.root / "continuous"
        self.run_training(full)
        for completed in (1, 2):
            with self.subTest(completed=completed):
                before = self.root / f"before_{completed}"
                after = self.root / f"after_{completed}"
                # The epoch file is durable, but its validation has not committed.
                def validate(*args):
                    random.random(), np.random.rand(), torch.rand(1)
                    if args[-1] + 1 == completed:
                        raise InterruptedError
                    return {}

                with self.assertRaises(InterruptedError):
                    train.run_simulation_scratch(dict(self.config, project_folder=str(before)),
                                                 validation_fn=validate)
                cfg = dict(self.config, project_folder=str(after),
                           resume_from=str(before / "checkpoint_latest.pth"))
                calls = []

                def replay(*args):
                    random.random(), np.random.rand(), torch.rand(1)
                    calls.append(args[-1])
                    return {}

                train.run_simulation_scratch(cfg, stop_after_epoch=2, validation_fn=replay,
                                             resume_pending_validation=True)
                self.assertEqual(calls, list(range(completed-1, 2)))
                rows = records(after, "metrics.jsonl")
                expected = records(full, "metrics.jsonl")[completed-1:]
                for row, ref in zip(rows, expected):
                    for key in ("epoch", "successful_steps", "next_lr"):
                        self.assertEqual(row[key], ref[key])
                    self.assertEqual(row["train"]["windows"], ref["train"]["windows"])
                if completed == 2:
                    self.assertFalse((after / "steps.jsonl").exists())
                    with self.assertRaisesRegex(ValueError, "stop boundary"):
                        train.run_simulation_scratch(cfg, stop_after_epoch=2)
                else:
                    self.assert_same_result(full, after)

    def test_missing_epoch_metrics_cannot_replay_validation(self):
        self.run_training(self.root / "base")
        saved = checkpoint(self.root / "base/checkpoint_latest.pth")
        del saved["train_metrics"]
        torch.save(saved, self.root / "legacy.pt")
        cfg = dict(self.config, project_folder=str(self.root / "after"),
                   resume_from=str(self.root / "legacy.pt"))
        with self.assertRaisesRegex(ValueError, "training metrics"):
            train.run_simulation_scratch(cfg, resume_pending_validation=True)

    def test_invalid_interval(self):
        for interval in (-1, True, 1.5):
            with self.subTest(interval=interval), self.assertRaisesRegex(ValueError, "recovery_every"):
                self.run_training(self.root / "invalid", recovery_every=interval)
