"""Uncertainty maps of stored study-three predictors (inference only)."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_study3_scripts as scripts_fixture   # puts scripts/ on sys.path
import study3_common


class UncertaintyMapTests(scripts_fixture.Study3ScriptBase):
    def test_maps_figure_and_table_without_training(self):
        self.run_script("run_study3.py")
        with patch("dp2.active_learning.training.train_model", side_effect=AssertionError("trained")):
            self.run_script("uncertainty_maps_study3.py")
            self.run_script("uncertainty_maps_study3.py", "--round", "0", "--repetition", "1")
        out = study3_common.STUDY.parent / "study3_uncertainty_maps"
        folder = out / "random_rep0_round2"
        frame = pd.read_csv(folder / "per_image.csv")
        self.assertEqual(set(frame.method), {"deep_ensembles", "mc_dropout"})
        self.assertEqual(frame.groupby("method").size().nunique(), 1)
        for name in ("uncertainty_maps.pdf", "uncertainty_maps.png"):
            self.assertGreater((folder / name).stat().st_size, 1000)
        arrays = np.load(next((folder / "maps/deep_ensembles").glob("*.npz")))
        self.assertEqual(arrays["mutual_information"].shape, arrays["prediction"].shape)
        self.assertGreaterEqual(float(arrays["mutual_information"].min()), -1e-6)
        self.assertTrue((out / "initial_rep1_round0/uncertainty_maps.png").exists())

    def test_matches_study_evaluation(self):
        """Same seeds and predictor as the study's own evaluation: identical per-image Dice."""
        self.run_script("run_study3.py")
        self.run_script("uncertainty_maps_study3.py")
        from dp2.active_learning.runner import verify_completed_study
        experiment = study3_common.load_experiment(self.paths["dp1_root"])
        _, found = verify_completed_study(study3_common.STUDY, experiment)
        (record,) = [r for _, r in found if r["method"] == "mc_dropout" and r.get("strategy") == "random"
                     and r["repetition"] == 0 and r["round"] == 2]
        reported = pd.read_csv(study3_common.STUDY / record["validation"] / "per_image.csv").set_index("image_id")
        maps = pd.read_csv(study3_common.STUDY.parent / "study3_uncertainty_maps/random_rep0_round2/per_image.csv")
        maps = maps[maps.method == "mc_dropout"].set_index("image_id")
        common = reported.index.intersection(maps.index)
        self.assertTrue(len(common))
        np.testing.assert_allclose(maps.loc[common, "dice_cup"], reported.loc[common, "valid_dice_cup"], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
