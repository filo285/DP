"""Numerical equivalence and stochastic-state checks for runtime shortcuts."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import directed_hausdorff
from dp2.baseline import Config, build_model, build_transforms, evaluate, hausdorff_binary
from dp2.common.training import seed_loader_worker
from dp2.mc_dropout.inference import mc_dropout_predict, _cacheable_head


class AugmentationDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.transform, _ = build_transforms(Config(img_size=32))

    def __len__(self):
        return 8

    def __getitem__(self, index):
        image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
        return self.transform(image=image, mask=np.zeros((32, 32), dtype=np.uint8))["image"]


class RuntimeTests(unittest.TestCase):
    def test_workers_replay_without_identical_augmentation_streams(self):
        def collect():
            loader = torch.utils.data.DataLoader(AugmentationDataset(), batch_size=1,
                num_workers=2, persistent_workers=True, worker_init_fn=seed_loader_worker,
                generator=torch.Generator().manual_seed(19))
            return [torch.cat(list(loader)), torch.cat(list(loader))]
        first, second = collect(), collect()
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        self.assertFalse(torch.equal(first[0], first[1]))
        self.assertFalse(torch.equal(first[0][0::2], first[0][1::2]))

    def test_epoch_metrics_keep_dice_and_vcdr_without_hausdorff_calls(self):
        cfg = Config(device="cpu")
        logits = torch.randn(2, 3, 16, 16)
        targets = torch.randint(0, 3, (2, 16, 16))
        model = torch.nn.Identity()
        full = evaluate(model, [(logits, targets)], cfg)
        with patch("dp2.baseline.hausdorff_binary", side_effect=AssertionError("unneeded Hausdorff")):
            fast = evaluate(model, [(logits, targets)], cfg, compute_hausdorff=False)
        for key in ("dice_disc", "dice_cup", "cdr_mae"):
            self.assertEqual(full[key], fast[key])
        self.assertTrue(np.isnan(fast["hd_disc"]))

    def test_cached_unet_matches_full_passes_and_preserves_rng_and_modes(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            model = build_model(Config(encoder_weights=None)).train()
            images = torch.randn(1, 3, 64, 64)
            valid = torch.ones(1, 64, 64, dtype=torch.bool)
            valid[:, :8] = False
            states = [m.training for m in model.modules()]
            rng = torch.get_rng_state().clone()
            with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as encode:
                cached = mc_dropout_predict(model, images, 5, 19, valid)
                self.assertEqual(encode.call_count, 1)
            full = mc_dropout_predict(model, images, 5, 19, valid, cache_features=False)
            for key in ("mean_probabilities", "std_probabilities", "mutual_information", "vcdr_samples"):
                torch.testing.assert_close(getattr(cached, key), getattr(full, key), rtol=0, atol=0, equal_nan=True)
            for scores in ("image_scores", "vcdr_scores"):
                for key, value in getattr(cached, scores)().items():
                    torch.testing.assert_close(value, getattr(full, scores)()[key], rtol=0, atol=0, equal_nan=True)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(states, [m.training for m in model.modules()])
            # A failure must not leave the temporary capture hook installed.
            with patch.object(model.segmentation_head, "forward", side_effect=RuntimeError("failure")):
                with self.assertRaises(RuntimeError):
                    mc_dropout_predict(model, images, 2, 19)
            self.assertFalse(model.segmentation_head._forward_pre_hooks)
            self.assertEqual(states, [m.training for m in model.modules()])
            model.encoder.extra_dropout = torch.nn.Dropout(.2)
            self.assertIsNone(_cacheable_head(model))
        finally:
            torch.set_num_threads(old_threads)

    def test_tree_hausdorff_matches_original_for_noisy_and_empty_masks(self):
        rng = np.random.default_rng(19)
        for density in (.01, .2, .8, 1.):
            a, b = rng.random((2, 96, 96)) < density
            pa, pb = [np.argwhere(mask & ~binary_erosion(mask)) for mask in (a, b)]
            expected = max(directed_hausdorff(pa, pb)[0], directed_hausdorff(pb, pa)[0])
            self.assertEqual(hausdorff_binary(a, b), expected)
        self.assertTrue(np.isnan(hausdorff_binary(np.zeros((8, 8), bool), np.ones((8, 8), bool))))


if __name__ == "__main__":
    unittest.main()
