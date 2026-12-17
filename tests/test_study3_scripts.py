"""Fixed-length epochs, pilot overrides and the study-three scripts end to end."""
from dataclasses import replace
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import pandas as pd
import torch

import study3_common
from test_active_learning import make_fixture, tiny_model
from dp2.active_learning.protocol import prepare_experiment
from dp2.active_learning.training import train_subset


def dropout_model(cfg):
    """tiny_model whose single dropout uses whichever rate the config enables."""
    return tiny_model(replace(cfg, dropout=max(cfg.dropout, cfg.decoder_dropout)))


class FixedStepTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        paths, self.config = make_fixture(self.root / "data")
        self.paths = paths
        for name in ("dp2.common.training.build_model", "dp2.active_learning.training.build_model"):
            mock = patch(name, side_effect=dropout_model)
            mock.start()
            self.addCleanup(mock.stop)

    def prepare(self, **training):
        self.config["training"].update(training)
        experiment = prepare_experiment(self.root / "experiment", self.paths, self.config)
        return experiment, experiment.directory / "repeat_00/initial"

    def history(self, output):
        member = next(output.glob("member_*"))
        return json.loads((member / "history.json").read_text())

    def test_epoch_has_fixed_number_of_steps_regardless_of_set_size(self):
        experiment, initial = self.prepare(steps_per_epoch=5, epochs=3, early_stop_patience=5)
        train_subset(experiment, initial, "mc_dropout", self.root / "model")
        steps = [epoch["optimizer_steps"] for epoch in self.history(self.root / "model")]
        self.assertEqual(steps, [5, 10, 15])  # 4 labeled images, batch 2: 2 steps/epoch without the option

    def test_default_keeps_one_pass_per_epoch(self):
        experiment, initial = self.prepare(epochs=2, early_stop_patience=5)
        train_subset(experiment, initial, "mc_dropout", self.root / "model")
        self.assertEqual([e["optimizer_steps"] for e in self.history(self.root / "model")], [2, 4])

    def test_invalid_steps_rejected(self):
        experiment, initial = self.prepare(steps_per_epoch=0)
        with self.assertRaises(ValueError):
            train_subset(experiment, initial, "mc_dropout", self.root / "model")

    def test_overrides_are_recorded_and_validated(self):
        experiment, initial = self.prepare()
        output = self.root / "model"
        train_subset(experiment, initial, "mc_dropout", output, training_overrides={"dropout": .4, "decoder_dropout": 0.})
        config = json.loads((output / "model.json").read_text())["config"]
        self.assertEqual((config["dropout"], config["decoder_dropout"]), (.4, 0.))
        with patch("dp2.active_learning.training.train_model", side_effect=AssertionError("retrained")):
            train_subset(experiment, initial, "mc_dropout", output, resume=True,
                         training_overrides={"dropout": .4, "decoder_dropout": 0.})
        with self.assertRaises(ValueError):
            train_subset(experiment, initial, "mc_dropout", output, resume=True)  # different settings
        with self.assertRaises(ValueError):
            train_subset(experiment, initial, "mc_dropout", self.root / "other", training_overrides={"dropuot": .1})

    def test_manifest_without_steps_per_epoch_still_resumes(self):
        experiment, initial = self.prepare()
        output = self.root / "model"
        train_subset(experiment, initial, "mc_dropout", output)
        manifest = json.loads((output / "model.json").read_text())
        del manifest["config"]["steps_per_epoch"]
        (output / "model.json").write_text(json.dumps(manifest, indent=2))
        with patch("dp2.active_learning.training.train_model", side_effect=AssertionError("retrained")):
            train_subset(experiment, initial, "mc_dropout", output, resume=True)


class Study3ScriptBase(unittest.TestCase):
    """Fixture study paths and tiny models; no tests of its own."""
    def setUp(self):
        torch.set_num_threads(2)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.paths, _ = make_fixture(root / "data")
        config = json.loads(study3_common.CONFIG.read_text())
        config.update(initial_size=4, acquisition_size=2, acquisitions=2, repetitions=2,
                      mc_passes=3, ensemble_members=2, smoke=True)
        config["training"]["num_workers"] = 0
        self.config_path, paths_path = root / "config.json", root / "paths.json"
        self.config_path.write_text(json.dumps(config))
        paths_path.write_text(json.dumps(self.paths))
        self.base = root / "runs"
        overrides = dict(CONFIG=self.config_path, PATHS=paths_path, EXPERIMENT=self.base / "experiment_v3",
                         STUDY=self.base / "study_v3", SUMMARY=self.base / "summary_val_v3", PILOT=self.base / "pilot_v3")
        for name, value in overrides.items():
            mock = patch.object(study3_common, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        for name in ("dp2.common.training.build_model", "dp2.active_learning.training.build_model"):
            mock = patch(name, side_effect=dropout_model)
            mock.start()
            self.addCleanup(mock.stop)

    def run_script(self, name, *args):
        argv = [name, *args, "--device", "cpu", "--data-root", self.paths["dp1_root"]]
        with patch.object(sys, "argv", argv):
            runpy.run_path(str(SCRIPTS / name), run_name="__main__")

    def pilot_summary(self):
        (summary,) = self.base.glob("pilot_v3/*/repeat_00/pilot_summary.csv")
        return pd.read_csv(summary, index_col="run")


class Study3ScriptTests(Study3ScriptBase):

    def test_pilot_compares_dropout_variants_and_reuses_results(self):
        self.run_script("pilot_study3.py")
        table = self.pilot_summary()
        self.assertEqual(list(table.index), ["mc_dropout/config", "mc_dropout/head-dropout"])
        self.assertEqual(table.loc["mc_dropout/config", ["dropout_head", "dropout_decoder"]].tolist(), [0., .2])
        self.assertEqual(table.loc["mc_dropout/head-dropout", ["dropout_head", "dropout_decoder"]].tolist(), [.2, 0.])
        self.assertTrue((table.steps_per_epoch == 2).all())  # smoke override of the configured 100
        with patch("dp2.active_learning.training.train_model", side_effect=AssertionError("retrained")):
            self.run_script("pilot_study3.py")

    def test_changed_config_before_study_reprepares_and_after_study_is_refused(self):
        self.run_script("pilot_study3.py", "--variant", "config")
        first = json.loads((self.base / "experiment_v3/protocol.json").read_text())["config"]
        config = json.loads(self.config_path.read_text())
        config["training"]["steps_per_epoch"] = 3
        self.config_path.write_text(json.dumps(config))
        self.run_script("pilot_study3.py", "--variant", "config")
        self.assertEqual(len(list(self.base.glob("experiment_v3_old_*"))), 1)
        second = json.loads((self.base / "experiment_v3/protocol.json").read_text())["config"]
        self.assertNotEqual(first, second)
        self.assertEqual(len(list(self.base.glob("pilot_v3/*"))), 2)  # results kept per experiment
        self.run_script("run_study3.py")
        self.assertTrue((self.base / "study_v3/study_complete.json").exists())
        self.assertTrue((self.base / "summary_val_v3/summary.json").exists())
        config["training"]["steps_per_epoch"] = 4
        self.config_path.write_text(json.dumps(config))
        with self.assertRaises(SystemExit):
            self.run_script("run_study3.py")

    def test_domain_evaluation_uses_only_images_no_strategy_labeled(self):
        config = json.loads(self.config_path.read_text())
        config.update(acquisitions=1, acquisition_size=1)   # 4 initial + 1: unseen images remain
        self.config_path.write_text(json.dumps(config))
        self.run_script("run_study3.py")
        self.run_script("evaluate_domains_study3.py")
        out = self.base / "study3_domains"
        curves = pd.read_csv(out / "domain_curves.csv")
        self.assertTrue({"origa", "refuge_zeiss", "refuge_canon"} <= set(curves.domain))
        self.assertEqual(set(curves.strategy), {"random", "bald", "vcdr"})
        paired = pd.read_csv(out / "domain_paired.csv")
        self.assertEqual(set(paired.strategy), {"bald", "vcdr"})
        sizes = pd.read_csv(out / "unseen_sets.csv")
        self.assertTrue((sizes.unseen > 0).all())
        # Every evaluated image is outside every arm's final labeled set of its repetition and method.
        from dp2.active_learning.protocol import Experiment
        experiment = Experiment(self.base / "experiment_v3", self.paths["dp1_root"])
        for report in out.glob("*/report.json"):
            data = json.loads(report.read_text())
            per_image = pd.read_csv(report.parent / "per_image.csv", dtype={"image_id": str})
            repetition, method = data["provenance"]["repetition"], data["method"]
            for final in (self.base / f"study_v3/repeat_{repetition:02d}/{method}").glob("*/round_01/state/labeled.csv"):
                labeled = set(pd.read_csv(final, dtype={"image_id": str}).image_id)
                self.assertFalse(labeled & set(per_image.image_id))
        evaluated = len(list(out.glob("*/report.json")))
        with patch("dp2.active_learning.evaluation.evaluate_unseen_training_images",
                   side_effect=AssertionError("re-evaluated")):
            self.run_script("evaluate_domains_study3.py")          # reuses finished evaluations
        self.run_script("evaluate_domains_study3.py", "--summarize-only")
        self.assertEqual(len(list(out.glob("*/report.json"))), evaluated)

    def test_unseen_evaluation_refuses_labeled_images(self):
        from dp2.active_learning.evaluation import evaluate_unseen_training_images
        from dp2.active_learning.state import load_state
        self.run_script("pilot_study3.py", "--variant", "config")
        experiment = study3_common.load_experiment(self.paths["dp1_root"])
        state = experiment.directory / "repeat_00/initial"
        (predictor,) = self.base.glob("pilot_v3/*/repeat_00/mc_dropout_config/training")
        _, labeled, pool, _ = load_state(experiment, state)
        with self.assertRaises(ValueError):
            evaluate_unseen_training_images(experiment, state, predictor, self.base / "x", [labeled.image_id[0]])
        with self.assertRaises(ValueError):
            evaluate_unseen_training_images(experiment, state, predictor, self.base / "y",
                                            [experiment.splits["val"].image_id[0]])
        report = evaluate_unseen_training_images(experiment, state, predictor, self.base / "z", list(pool.image_id))
        self.assertEqual(sum(m["images"] for m in report["by_dataset"].values()), len(pool))


if __name__ == "__main__":
    unittest.main()
