"""Checks for the December 2026 fixes: mask cleanup, decoder dropout,
split validation cohorts and exclusion of the shared full-pool budget."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import numpy as np
import pandas as pd
import torch
from torch import nn

from test_active_learning import make_fixture, tiny_model
from test_image_uncertainty import logits_for
from dp2.baseline import Config, DropoutAfter, build_model
from dp2.common.uncertainty import (SCORING_PROTOCOL, ProbabilityAccumulator,
                                    experiment_scoring_protocol)
from dp2.common.vcdr import clean_segmentation, vertical_cup_to_disc
from dp2.active_learning.analysis import summarize_study
from dp2.active_learning.evaluation import EVALUATION_PROTOCOL, evaluation_protocol
from dp2.active_learning.protocol import prepare_experiment, validate_config
from dp2.active_learning.runner import run_study
from dp2.active_learning.training import train_subset
from dp2.mc_dropout.inference import _cacheable_head, mc_dropout_predict


def disc_with_blob():
    """Disc rows 4-11 with cup rows 6-9, plus far-away rim and cup fragments."""
    mask = torch.zeros(1, 20, 16, dtype=torch.long)
    mask[0, 4:12, 4:12] = 1
    mask[0, 6:10, 6:10] = 2
    mask[0, 17:19, 1:3] = 1   # distant rim fragment, stretches disc height
    mask[0, 0:2, 13:15] = 2   # distant cup fragment, stretches cup height
    return mask


class CleanupTests(unittest.TestCase):
    def test_distant_fragments_are_removed_and_vcdr_restored(self):
        mask = disc_with_blob()
        ratio, disc, cup = vertical_cup_to_disc(mask)
        self.assertEqual((disc.item(), cup.item()), (19, 10))  # fragments stretch both raw extents
        cleaned = clean_segmentation(mask)
        ratio, disc, cup = vertical_cup_to_disc(cleaned)
        self.assertEqual((disc.item(), cup.item()), (8, 4))
        self.assertAlmostEqual(ratio.item(), .5)
        self.assertEqual(cleaned[0, 17:19, 1:3].sum().item(), 0)
        self.assertEqual(cleaned[0, 0:2, 13:15].sum().item(), 0)
        self.assertTrue(torch.equal(cleaned[0, 4:12, 4:12], mask[0, 4:12, 4:12]))

    def test_cup_outside_disc_and_padding_are_dropped(self):
        mask = torch.zeros(1, 10, 10, dtype=torch.long)
        mask[0, 2:8, 2:8] = 1
        mask[0, 3:5, 3:5] = 2
        valid = torch.ones_like(mask, dtype=torch.bool)
        valid[0, 7:, :] = False
        cleaned = clean_segmentation(mask, valid)
        self.assertEqual(cleaned[0, 7:].sum().item(), 0)
        self.assertEqual((cleaned == 2).sum().item(), 4)
        self.assertTrue(torch.equal(clean_segmentation(mask, method=None), mask))
        with self.assertRaises(ValueError):
            clean_segmentation(mask, method="ellipse")

    def test_cleanup_does_not_deadlock_forked_loader_workers(self):
        """Regression: an OpenCV-based cleanup made later DataLoader workers hang."""
        import multiprocessing
        from torch.utils.data import DataLoader
        from dp2.common.training import seed_loader_worker
        big = torch.zeros(2, 512, 512, dtype=torch.long)
        big[:, 100:400, 100:400] = 1
        big[:, 200:300, 200:300] = 2
        big[:, 5:9, 5:9] = 2
        clean_segmentation(big)

        class Data(torch.utils.data.Dataset):
            def __init__(self):
                import albumentations
                self.transform = albumentations.Compose([albumentations.HorizontalFlip(p=.5)])

            def __len__(self):
                return 4

            def __getitem__(self, index):
                return self.transform(image=np.zeros((8, 8, 3), dtype=np.uint8))["image"]

        loader = DataLoader(Data(), batch_size=2, num_workers=2, worker_init_fn=seed_loader_worker,
                            multiprocessing_context=multiprocessing.get_context("fork"), timeout=60)
        self.assertEqual(len(list(loader)), 2)

    def test_loader_workers_start_after_full_size_resize_in_parent(self):
        """Regression: pilot training after pool scoring hung on the server.

        Resizing a full-size fundus image in the parent started OpenCV's thread
        pool; DataLoader workers forked afterwards froze in seed_loader_worker.
        Runs in a subprocess so a regression fails on the timeout instead of
        hanging the test suite.
        """
        import subprocess
        import sys
        root = Path(__file__).resolve().parents[1]
        script = """
import multiprocessing, sys
import numpy as np, torch
from torch.utils.data import DataLoader
from dp2.baseline import Config, build_transforms
from dp2.common.training import seed_loader_worker
_, evaluation = build_transforms(Config(img_size=512))
big = np.random.randint(0, 255, (2056, 2124, 3), np.uint8)
for _ in range(3):
    evaluation(image=big, mask=np.ones(big.shape[:2], np.uint8))
class Data(torch.utils.data.Dataset):
    def __init__(self):
        self.transform = build_transforms(Config(img_size=512))[0]
    def __len__(self):
        return 8
    def __getitem__(self, index):
        return self.transform(image=big, mask=np.zeros(big.shape[:2], np.uint8))["image"]
loader = DataLoader(Data(), batch_size=2, num_workers=4, worker_init_fn=seed_loader_worker,
                    multiprocessing_context=multiprocessing.get_context("fork"), timeout=60)
print(len(list(loader)))
"""
        environment = {**os.environ, "PYTHONPATH": str(root / "src"), "NO_ALBUMENTATIONS_UPDATE": "1"}
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                timeout=180, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertEqual(result.stdout.strip().splitlines()[-1], "4")

    def test_empty_prediction_stays_empty(self):
        empty = torch.zeros(2, 6, 6, dtype=torch.long)
        self.assertTrue(torch.equal(clean_segmentation(empty), empty))

    def test_accumulator_cleans_each_sample_and_final_prediction(self):
        mask = disc_with_blob()
        for postprocess, expected in ((None, 10 / 19), ("largest_component", .5)):
            accumulator = ProbabilityAccumulator(postprocess=postprocess)
            accumulator.update_logits(logits_for(mask))
            accumulator.update_logits(logits_for(mask))
            result = accumulator.result()
            torch.testing.assert_close(result.vcdr_samples, torch.full((2, 1), expected))
            self.assertAlmostEqual(result.vcdr_scores()["vcdr_prediction"].item(), expected)
            blob_pixels = result.prediction[0, 17:19, 1:3].count_nonzero().item()
            self.assertEqual(blob_pixels, 4 if postprocess is None else 0)

    def test_default_protocols_are_unchanged(self):
        self.assertEqual(experiment_scoring_protocol({}), SCORING_PROTOCOL)
        self.assertEqual(evaluation_protocol({}), EVALUATION_PROTOCOL)
        self.assertIn("postprocess", experiment_scoring_protocol({"postprocess": "largest_component"}))
        changed = evaluation_protocol({"postprocess": "largest_component", "selection_validation_fraction": .5})
        self.assertIn("postprocess", changed)
        self.assertIn("validation_cohort", changed)


class DecoderDropoutTests(unittest.TestCase):
    def test_default_architecture_is_unchanged(self):
        model = build_model(Config(encoder_weights=None))
        self.assertFalse(any(isinstance(m, DropoutAfter) for m in model.modules()))
        self.assertIsNotNone(_cacheable_head(model))

    def test_decoder_dropout_varies_features_and_disables_head_cache(self):
        torch.manual_seed(3)
        cfg = Config(encoder_weights=None, decoder_dropout=.3)
        model = build_model(cfg).eval()
        wrapped = [m for m in model.decoder.blocks if isinstance(m, DropoutAfter)]
        self.assertEqual(len(wrapped), len(model.decoder.blocks) - 1)
        self.assertIsNone(_cacheable_head(model))  # dropout outside the head forces full passes
        images = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(model(images), model(images))  # eval: deterministic
        result = mc_dropout_predict(model, images, 3, seed=4)
        self.assertGreater(result.std_probabilities.max().item(), 0)
        clone = build_model(cfg)
        clone.load_state_dict(model.state_dict(), strict=True)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("dp2.common.training.build_model", "dp2.active_learning.training.build_model"):
            mock = patch(name, side_effect=tiny_model)
            mock.start()
            self.addCleanup(mock.stop)

    def test_config_validation(self):
        _, config = make_fixture(self.root / "data")
        for key, value in (("postprocess", "ellipse"), ("selection_validation_fraction", 1.),
                           ("selection_validation_fraction", 0.), ("selection_validation_fraction", 1)):
            with self.assertRaises(ValueError):
                validate_config({**config, key: value})
        validate_config({**config, "postprocess": "largest_component", "selection_validation_fraction": .5})

    def test_validation_cohorts_are_disjoint_and_used_for_their_roles(self):
        paths, config = make_fixture(self.root / "data")
        config.update(smoke=True, selection_validation_fraction=.5, postprocess="largest_component",
                      repetitions=1)
        experiment = prepare_experiment(self.root / "experiment", paths, config)
        selection = experiment.validation_subset("selection")
        evaluation = experiment.validation_subset("evaluation")
        self.assertEqual(len(selection), 1)
        self.assertEqual(len(evaluation), 1)
        self.assertFalse(set(selection.image_id) & set(evaluation.image_id))
        self.assertEqual(set(selection.image_id) | set(evaluation.image_id), set(experiment.splits["val"].image_id))
        self.assertTrue(selection.equals(experiment.validation_subset("selection")))
        with self.assertRaises(ValueError):
            experiment.validation_subset("test")
        root = self.root / "study"
        run_study(experiment, root, ["mc_dropout"], ["random", "bald"], [0])
        predictor = root / "shared/repeat_00/mc_dropout/training"
        trained_on = pd.read_csv(predictor / "splits/val.csv").image_id.tolist()
        self.assertEqual(trained_on, selection.image_id.tolist())
        report = json.loads((root / "shared/repeat_00/mc_dropout/validation/report.json").read_text())
        reported = pd.read_csv(root / "shared/repeat_00/mc_dropout/validation/per_image.csv", dtype={"image_id": str})
        self.assertEqual(reported.image_id.tolist(), evaluation.image_id.tolist())
        self.assertIn("validation_cohort", report["evaluation_protocol"])
        scores = json.loads((root / "shared/repeat_00/mc_dropout/scores/report.json").read_text())
        self.assertIn("postprocess", scores["scoring_protocol"])

    def test_full_pool_budget_is_excluded_from_strategy_comparison(self):
        paths, config = make_fixture(self.root / "data")
        config.update(smoke=True, repetitions=1)
        experiment = prepare_experiment(self.root / "experiment", paths, config)
        root = self.root / "study"
        run_study(experiment, root, ["mc_dropout"], ["random", "bald"], [0])
        summary = summarize_study(experiment, root, self.root / "summary", include_smoke=True)
        info = json.loads((summary / "summary.json").read_text())
        self.assertEqual(info["label_interval"], [4, 6])  # schedule 4, 6, 8; pool has 8 images
        self.assertEqual(info["excluded_budgets"], [8])
        curves = pd.read_csv(summary / "learning_curves.csv")
        self.assertFalse(curves[curves.labeled_count == 8].strategy_comparable.any())
        fixed = pd.read_csv(summary / "fixed_budget_comparisons.csv")
        self.assertTrue(fixed[fixed.labeled_count == 8].difference_valid_mean_dice.isna().all())
        self.assertTrue(fixed[fixed.labeled_count < 8].difference_valid_mean_dice.notna().all())
        areas = pd.read_csv(summary / "curve_areas.csv")
        for row in areas.itertuples():
            part = curves[(curves.strategy == row.strategy) & (curves.labeled_count < 8)].sort_values("labeled_count")
            self.assertAlmostEqual(row.normalized_dice_auc, part.valid_mean_dice.mean())  # two points: plain mean

    def test_manifest_from_before_decoder_dropout_still_resumes(self):
        paths, config = make_fixture(self.root / "data")
        config["smoke"] = True
        experiment = prepare_experiment(self.root / "experiment", paths, config)
        initial = experiment.directory / "repeat_00/initial"
        output = self.root / "model"
        train_subset(experiment, initial, "mc_dropout", output)
        manifest_path = output / "model.json"
        manifest = json.loads(manifest_path.read_text())
        del manifest["config"]["decoder_dropout"]
        manifest_path.write_text(json.dumps(manifest, indent=2))
        with patch("dp2.active_learning.training.train_model", side_effect=AssertionError("retrained")):
            train_subset(experiment, initial, "mc_dropout", output, resume=True)


if __name__ == "__main__":
    unittest.main()
