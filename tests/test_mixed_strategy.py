"""Mixed BALD acquisition and the study-three extension (study_v3_ext) end to end."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import test_study3_scripts as scripts_fixture   # puts scripts/ on sys.path
import study3_common
from dp2.active_learning.acquisition import mixed_split, select_images


def scores_for(ids, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"image_id": ids, "method": "mc_dropout", "inference_seed": 1,
                         "bald": rng.random(len(ids)), "image_uncertainty": 0., "image_uncertainty_valid": True,
                         "vcdr_uncertainty": 0., "vcdr_uncertainty_valid": True, "empty_foreground": False,
                         "roi_pixels": 1, "vcdr_missing_cup_fraction": 0.})


class MixedSelectionTests(unittest.TestCase):
    ids = [f"origa:{i:03d}" for i in range(100)]

    def test_split(self):
        self.assertEqual([mixed_split(n) for n in (1, 2, 25, 26)], [(1, 0), (1, 1), (13, 12), (13, 13)])

    def test_half_top_uncertainty_half_random_from_rest(self):
        scores = scores_for(self.ids)
        chosen, ranking = select_images(self.ids, "mixed_bald", 25, 7, scores)
        self.assertEqual(len(chosen), 25)
        self.assertEqual(chosen.image_id.nunique(), 25)
        self.assertTrue(set(chosen.image_id) <= set(self.ids))
        top = set(scores.nlargest(13, "bald").image_id)
        self.assertEqual(set(chosen[chosen.selected_by == "uncertainty"].image_id), top)
        randoms = chosen[chosen.selected_by == "random"]
        self.assertEqual(len(randoms), 12)
        self.assertFalse(set(randoms.image_id) & top)
        self.assertFalse(chosen.fallback.any())
        self.assertEqual(len(ranking), 100)
        self.assertTrue((ranking[~ranking.selected].selected_by == "").all())

    def test_deterministic_and_seed_dependent(self):
        scores = scores_for(self.ids)
        a, _ = select_images(self.ids, "mixed_bald", 25, 7, scores)
        b, _ = select_images(self.ids, "mixed_bald", 25, 7, scores.sample(frac=1, random_state=3))
        c, _ = select_images(self.ids, "mixed_bald", 25, 8, scores)
        self.assertEqual(a.image_id.tolist(), b.image_id.tolist())
        self.assertNotEqual(set(a.image_id), set(c.image_id))

    def test_random_part_follows_no_score(self):
        """The random half is the same whatever the scores of the non-top images are."""
        scores = scores_for(self.ids)
        top = scores.nlargest(13, "bald").image_id
        changed = scores.copy()
        rest = ~changed.image_id.isin(top)
        changed.loc[rest, "bald"] = changed.loc[rest, "bald"].to_numpy()[::-1] * .5
        a, _ = select_images(self.ids, "mixed_bald", 25, 7, scores)
        b, _ = select_images(self.ids, "mixed_bald", 25, 7, changed)
        self.assertEqual(set(a.image_id), set(b.image_id))

    def test_small_pool(self):
        chosen, _ = select_images(self.ids[:5], "mixed_bald", 25, 7, scores_for(self.ids[:5]))
        self.assertEqual(sorted(chosen.image_id), self.ids[:5])


class Study3ExtensionTests(scripts_fixture.Study3ScriptBase):
    def setUp(self):
        super().setUp()
        for name, value in dict(STUDY_EXT=self.base / "study_v3_ext", SUMMARY_EXT=self.base / "summary_val_v3_ext").items():
            mock = patch.object(study3_common, name, value)
            mock.start()
            self.addCleanup(mock.stop)
        config = json.loads(self.config_path.read_text())
        config.update(acquisitions=1, acquisition_size=1)   # 4 initial + 1: unseen images remain
        self.config_path.write_text(json.dumps(config))

    def test_extension_reuses_round_zero_and_pairs_with_study3(self):
        self.run_script("run_study3.py")
        self.run_script("evaluate_domains_study3.py")
        out = self.base / "study3_domains"
        before = {p.parent.name for p in out.glob("*/report.json")}

        import dp2.active_learning.training as training
        fits = []
        original = training.train_model

        def counting(*args, **kwargs):
            fits.append(1)
            return original(*args, **kwargs)
        with patch("dp2.active_learning.training.train_model", side_effect=counting):
            self.run_script("run_study3_ext.py")
        ext = self.base / "study_v3_ext"
        self.assertTrue((ext / "study_complete.json").exists())
        # Default arm is deep ensembles only; only round 1 is trained: 2 repetitions x 2 members.
        self.assertEqual(len(fits), 2 * 2)
        sealed = list(study3_common.STUDY.glob("shared/repeat_*/deep_ensembles/**/_complete.json"))
        self.assertTrue(sealed)
        for original_seal in sealed:
            copy = ext / original_seal.relative_to(study3_common.STUDY)
            self.assertEqual(original_seal.read_text(), copy.read_text())   # copied, not retrained
        self.assertFalse(list(ext.glob("shared/repeat_*/mc_dropout")))
        events = [pd.read_csv(p) for p in ext.rglob("*.csv") if "mixed_bald" in str(p) and "acquisition" in str(p)]
        self.assertTrue(events)
        self.assertTrue(any("selected_by" in e for e in events))

        summaries = list(self.base.glob("summary_val_v3_ext*/paired_comparisons.csv"))
        paired = pd.read_csv(summaries[-1])
        self.assertEqual(set(paired[paired.strategy == "mixed_bald"].method), {"deep_ensembles"})
        self.assertEqual(set(paired.strategy), {"bald", "vcdr", "mixed_bald"})   # --methods: deep ensembles

        # Domain evaluation now includes the extension, reuses every study_v3 evaluation
        # and evaluates only the new mixed_bald predictors.
        from dp2.active_learning import evaluation
        new = []
        original_eval = evaluation.evaluate_unseen_training_images

        def only_new(experiment, state, predictor, output, ids, **kwargs):
            new.append(output.name)
            return original_eval(experiment, state, predictor, output, ids, **kwargs)
        with patch("dp2.active_learning.evaluation.evaluate_unseen_training_images", side_effect=only_new):
            self.run_script("evaluate_domains_study3.py")
        self.assertTrue(new)
        self.assertTrue(all("mixed_bald" in name for name in new))
        self.assertFalse({n for n in new if not n.startswith(".")} & before)
        curves = pd.read_csv(out / "domain_curves.csv")
        self.assertEqual(set(curves.strategy), {"random", "bald", "vcdr", "mixed_bald"})
        self.assertIn("pool", set(curves.domain))
        sizes = pd.read_csv(out / "unseen_sets.csv").set_index(["repetition", "method"])
        for (repetition, method), row in sizes.iterrows():
            labeled = set()
            for root in (study3_common.STUDY, ext):
                for final in root.glob(f"repeat_{repetition:02d}/{method}/*/round_01/state/labeled.csv"):
                    labeled |= set(pd.read_csv(final, dtype={"image_id": str}).image_id)
            experiment = study3_common.load_experiment(self.paths["dp1_root"])
            self.assertEqual(row.unseen, len(set(experiment.splits["train"].image_id) - labeled))
        paired = pd.read_csv(out / "domain_paired.csv")
        self.assertEqual(set(paired.strategy), {"bald", "vcdr", "mixed_bald"})
        self.assertEqual(set(paired[paired.strategy == "mixed_bald"].method), {"deep_ensembles"})


if __name__ == "__main__":
    unittest.main()
