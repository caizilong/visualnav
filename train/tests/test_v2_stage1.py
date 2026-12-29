import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from vint_train.training import v2_gpu, v2_prep, v2_stage1 as stage
from vint_train.training.v2_stage1 import make_settings, STOP


class StageSettingsTest(unittest.TestCase):
    def test_budget_and_modules(self):
        a, b = (make_settings(k) for k in ['A0', 'B3'])
        for c in (a, b):
            self.assertEqual((c['epochs'], c['warmup_epochs'], c['checkpoint_every'], STOP), (10, 1, 1, 3))
            self.assertEqual((c['seed'], c['train_subset'], c['initialization']), (0, 1., 'scratch'))
            self.assertEqual((c['batch_size'], c['relation_batch_size'], c['gradient_accumulation_steps']), (16,16,1))
            self.assertEqual(c['len_traj_pred'], 8)
            self.assertTrue(c['match_relation_tail'])
            self.assertFalse(c.get('resume_from'))
            self.assertNotIn('pilot', Path(c['project_folder']).parent.name)
        for module in ['spatial_bottleneck','goal_relation']:
            self.assertFalse(a[module]['enabled'])
            self.assertTrue(b[module]['enabled'])
        self.assertEqual(b['spatial_bottleneck']['visitation_horizon_steps'], 16)
        self.assertTrue(b['training_turn_sampling']['enabled'])
        for key in a:
            if key not in ('project_folder','run_name','goal_relation','spatial_bottleneck'):
                self.assertEqual(a[key], b[key])

    def test_excludes_all_other_models(self):
        with self.assertRaises(ValueError):
            make_settings('M7')

    def test_a4_only_uses_the_spatial_extension(self):
        base, spatial, joint = (make_settings(k) for k in ('A0', 'A4', 'B3'))
        self.assertEqual(Path(spatial['project_folder']).name, 'A4')
        self.assertEqual(spatial['run_name'], 'A4')
        self.assertEqual(spatial['spatial_bottleneck'], joint['spatial_bottleneck'])
        self.assertEqual(spatial['goal_relation'], base['goal_relation'])
        self.assertTrue(spatial['spatial_bottleneck']['enabled'])
        self.assertFalse(spatial['goal_relation']['enabled'])
        for key in base.keys() - {'project_folder', 'run_name', 'spatial_bottleneck'}:
            self.assertEqual(spatial[key], base[key])


class StagePreflightTest(unittest.TestCase):
    def test_fixed_groups_retain_all_candidates_in_order(self):
        rows = [{"decision_id": f"decision-{n:03d}"} for n in range(300)]
        ids = v2_prep.validation_group_indices(rows + rows)
        selected = np.random.default_rng(10393).choice(300, 256, replace=False)
        np.testing.assert_array_equal(ids.reshape(-1, 2), np.column_stack([selected, selected+300]))

    def test_verify_accepts_original_and_standalone_panel_metadata(self):
        with TemporaryDirectory() as tmp, patch.object(stage, "PREP", Path(tmp)):
            panel = stage.PREP / "rd_validation.npy"
            np.save(panel, np.arange(4))
            digest = stage.file_sha256(panel)
            verified = dict(fingerprint=stage.FINGERPRINT, inputs={})
            (stage.PREP / "data.mdb").touch()
            cache = dict(fingerprint=stage.FINGERPRINT, splits={"train": {"path": tmp}})
            (stage.PREP / "cache.json").write_text(json.dumps(cache))
            path = stage.PREP / "verified.json"
            path.write_text(json.dumps(dict(verified, valid_sha256=digest)))
            stage.verify()
            path.write_text(json.dumps(verified))
            (stage.PREP / "pilot.json").write_text(json.dumps(dict(verified, valid_sha256=digest)))
            stage.verify()
            np.save(panel, np.arange(4)[::-1])
            with self.assertRaisesRegex(ValueError, "evaluation cohort"):
                stage.verify()

    def test_monitor_appends_without_another_header_after_interruption(self):
        with TemporaryDirectory() as tmp, patch.object(v2_gpu.subprocess, "Popen") as launch:
            path = Path(tmp) / "gpu.csv"
            path.write_text("timestamp, memory\n")
            with self.assertRaises(InterruptedError), v2_gpu.gpu_monitor(path, append=True):
                raise InterruptedError
            self.assertIn("--format=csv,noheader,nounits", launch.call_args.args[0])
            self.assertEqual(path.read_text(), "timestamp, memory\n")
            launch.return_value.terminate.assert_called_once()
            launch.return_value.wait.assert_called_once()


class StageValidationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        # 256 entire decision groups, not 256 individual pairs.
        self.panel = np.arange(3287, dtype=np.int64)[::-1]
        np.save(self.folder / 'rd_validation.npy', self.panel)
        self.model = Mock()
        self.actions = MagicMock()
        self.actions.__len__.return_value = 42620
        self.relations = range(134856)
        self.fixed = Mock(side_effect=lambda *a, **kw: {
            'goal': {'mean_ADE_m': 1., 'mean_FDE_m': 2.}, 'limit': kw['limit']})
        self.collect = Mock(side_effect=lambda model, rows, cfg, device: {
            'row_index': np.fromiter(rows, dtype=np.int64)})
        for p in (patch.object(stage, 'PREP', self.folder),
                  patch.object(stage, 'evaluate_fixed', self.fixed),
                  patch.object(stage.st, 'collect_relations', self.collect),
                  patch.object(stage, 'rd_metrics', return_value={}),
                  patch.object(stage, 'weights_sha256', return_value='ema')):
            p.start()
            self.addCleanup(p.stop)

    def test_b3_fixed_panels_then_full_validation(self):
        cfg = dict(run_name='B3', project_folder=str(self.folder))
        for epoch in range(3):
            result = stage.validate(self.model, self.actions, self.relations, cfg, 'cpu', epoch)
            self.assertEqual((result['epoch'], result['limit'], result['weight_sha256']),
                             (epoch + 1, 512, 'ema'))
        self.assertEqual(self.fixed.call_count, 4)
        self.assertEqual(self.collect.call_count, 4)
        for call, tag in zip(self.fixed.call_args_list, ['1_panel', '2_panel', '3_panel', '3_full']):
            full = tag == '3_full'
            self.assertEqual(call.kwargs['limit'], None if full else 512)
            self.assertEqual(call.kwargs['batch_size'], 32)
            self.assertEqual(call.kwargs['details_path'], self.folder / f'pred_{tag}.npz')
            self.assertTrue((self.folder / f'val_{tag}.json').is_file())
            with np.load(self.folder / f'rd_{tag}.npz') as saved:
                np.testing.assert_array_equal(saved['row_index'], np.arange(134856) if full else self.panel)

    def test_action_only_models_skip_relations(self):
        for name in ('A0', 'A4'):
            with self.subTest(model=name):
                cfg = dict(run_name=name, project_folder=str(self.folder))
                self.fixed.reset_mock()
                stage.validate(self.model, self.actions, None, cfg, 'cpu', 2)
                self.assertEqual([c.kwargs['limit'] for c in self.fixed.call_args_list], [512, None])
                self.collect.assert_not_called()

    def test_rejects_reordered_relation_panel(self):
        cfg = dict(run_name='B3', project_folder=str(self.folder))
        self.collect.side_effect = None
        self.collect.return_value = {'row_index': self.panel[::-1]}
        with self.assertRaisesRegex(ValueError, 'row order'):
            stage.validate(self.model, self.actions, self.relations, cfg, 'cpu', 0)
        self.assertFalse((self.folder / 'val_1_panel.json').exists())

    def test_rejects_wrong_validation_cohort(self):
        cfg = dict(run_name='B3', project_folder=str(self.folder))
        for actions, relations in ((self.actions, range(134855)), (range(42619), self.relations)):
            with self.assertRaisesRegex(ValueError, 'Town04'):
                stage.validate(self.model, actions, relations, cfg, 'cpu', 0)
        self.fixed.assert_not_called()


class StageResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source/B3"
        self.source.mkdir(parents=True)
        self.target = self.root / "resumed"
        self.cfg = make_settings("B3")
        self.path = self.source / "recovery_window.pt"
        self.saved = dict(inference_config=dict(self.cfg), format_version=2, epoch=1,
                          data_fingerprint=self.cfg["expected_fingerprint"], checkpoint_boundary="window",
                          totals=dict(windows=1), successful_steps=3)
        torch.save(self.saved, self.path)
        for i in range(4):
            stage.st.append_json(self.source / "steps.jsonl", dict(
                epoch=i//2, window=i%2+1, successful_steps_before=i, did_update=True))
        self.commit(0)
        (self.source / "gpu.csv").write_text("timestamp, memory\n")

    def commit(self, epoch):
        tag = f"{epoch+1}_panel"
        panel = dict(name="B3", epoch=epoch+1, fingerprint=self.cfg["expected_fingerprint"])
        stage.st.append_json(self.source / "metrics.jsonl", dict(
            epoch=epoch, train=dict(windows=2), successful_steps=(epoch+1)*2, validation=panel))
        (self.source / f"val_{tag}.json").write_text(json.dumps(panel))
        for filename in [f"pred_{tag}.npz", f"rd_{tag}.npz", f"checkpoint_{epoch}.pth"]:
            (self.source / filename).write_bytes(b"fixture")

    def test_resume_forks_history_and_discards_uncheckpointed_suffix(self):
        with (self.source / "steps.jsonl").open("a") as stream:
            stream.write('{"window":')
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        self.assertFalse(stage.prepare_resume(self.cfg, self.path, self.target))
        folder = self.target / "B3"
        self.assertEqual(self.cfg["project_folder"], str(folder))
        self.assertEqual(self.cfg["resume_source"], str(self.path))
        self.assertEqual(self.cfg["resume_from"], str(folder / "recovery_window.pt"))
        for filename, data in before.items():
            if filename == "steps.jsonl":
                data = b"".join(data.splitlines(keepends=True)[:3])
            self.assertEqual((folder / filename).read_bytes(), data)
        self.assertEqual({p.name: p.read_bytes() for p in self.source.iterdir()}, before)
        with self.assertRaises(FileExistsError):
            stage.prepare_resume(self.cfg, self.path, self.target)

    def test_torn_telemetry_is_not_appended_to(self):
        (self.source / "gpu.csv").write_bytes(b"timestamp, memory\n12, 384\n13, ")
        stage.prepare_resume(self.cfg, self.path, self.target)
        self.assertEqual((self.target / "B3/gpu.csv").read_bytes(), b"timestamp, memory\n12, 384\n")

    def test_source_replacement_during_resume_fails_closed(self):
        copy = stage.shutil.copyfile

        def replace_during_copy(src, dst):
            if src == self.path:
                temp = self.source / "new.pt"
                torch.save(dict(self.saved, successful_steps=4), temp)
                temp.replace(src)
            return copy(src, dst)

        with patch.object(stage.shutil, "copyfile", replace_during_copy), \
                self.assertRaisesRegex(ValueError, "changed during recovery"):
            stage.prepare_resume(self.cfg, self.path, self.target)
        self.assertNotIn("resume_source", self.cfg)

    def test_pending_validation_rebuilds_numbered_copy_and_ignores_torn_metric(self):
        self.saved.update(checkpoint_boundary="epoch", successful_steps=4, train_metrics=dict(windows=2))
        path = self.source / "checkpoint_latest.pth"
        torch.save(self.saved, path)
        with (self.source / "metrics.jsonl").open("a") as stream:
            stream.write('{"epoch":1,')
        self.assertTrue(stage.prepare_resume(self.cfg, path, self.target))
        folder = self.target / "B3"
        for file in ("checkpoint_1.pth", "checkpoint_latest.pth"):
            self.assertEqual((folder / file).read_bytes(), path.read_bytes())
        self.assertEqual(len((folder / "metrics.jsonl").read_text().splitlines()), 1)

    def test_legacy_epoch_with_committed_validation_can_resume(self):
        self.saved.update(checkpoint_boundary="epoch", successful_steps=4)
        path = self.source / "checkpoint_latest.pth"
        torch.save(self.saved, path)
        with self.assertRaisesRegex(ValueError, "Legacy"):
            stage.prepare_resume(self.cfg, path, self.target)
        self.commit(1)
        self.assertFalse(stage.prepare_resume(self.cfg, path, self.target))
        self.assertEqual(len((self.target / "B3/metrics.jsonl").read_text().splitlines()), 2)

    def test_refuse_stale_window_and_complete_stage_before_output(self):
        self.commit(1)
        with self.assertRaisesRegex(ValueError, "stale"):
            stage.prepare_resume(self.cfg, self.path, self.target)
        self.commit(2)
        with self.assertRaisesRegex(ValueError, "already completed"):
            stage.prepare_resume(self.cfg, self.path, self.target)
        self.assertFalse(self.target.exists())

    def test_refuse_other_protocol_model_data_schedule_or_out_of_range(self):
        for field, value in (("run_name", "A4"), ("validation_protocol", "pilot"),
                             ("expected_fingerprint", "other"), ("epochs", 3), ("seed", 1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "matching"):
                stage.prepare_resume(dict(self.cfg, **{field: value}), self.path, self.target)
        torch.save(dict(self.saved, epoch=3), self.path)
        with self.assertRaisesRegex(ValueError, "matching"):
            stage.prepare_resume(self.cfg, self.path, self.target)
        self.assertFalse(self.target.exists())

    def test_missing_steps_prevent_resume(self):
        (self.source / "steps.jsonl").write_text('{"epoch":0,"window":2,"successful_steps_before":0}\n')
        with self.assertRaisesRegex(ValueError, "step history"):
            stage.prepare_resume(self.cfg, self.path, self.target)

    def test_cli_keeps_protocol_and_requires_one_model(self):
        with patch.object(stage, "verify"), patch.object(stage, "gpu_monitor"), \
                patch.object(stage.st, "run_simulation_scratch") as run, \
                patch.object(stage.torch, "cuda") as cuda, patch("sys.stderr"):
            cuda.is_available.return_value = True
            for args in (["--resume", str(self.path)], ["--resume-root", str(self.root)],
                         ["--models", "B3", "A4", "--resume", str(self.path)],
                         ["--models", "B3", "--recovery-every", "-1"]):
                with self.assertRaises(SystemExit):
                    stage.main(args)
            run.assert_not_called()
            stage.main(["--models", "B3", "--resume", str(self.path), "--resume-root", str(self.target)])
            run.assert_called_once()
            cfg = run.call_args.args[0]
            self.assertEqual((cfg["epochs"], cfg["warmup_epochs"], cfg["recovery_every"]), (10, 1, 4000))
            self.assertEqual(run.call_args.kwargs, dict(stop_after_epoch=3, validation_fn=stage.validate,
                                                      recovery_every=None, resume_pending_validation=False))
