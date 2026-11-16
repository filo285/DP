"""Study-two region and unequal-repetition integration checks."""
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from test_active_learning import make_fixture, tiny_model
from test_image_uncertainty import segmentation, logits_for
from dp2.common.uncertainty import ProbabilityAccumulator, scoring_protocol, SCORING_PROTOCOL
from dp2.active_learning.protocol import prepare_experiment
from dp2.active_learning.runner import run_study, verify_completed_study
from dp2.active_learning.analysis import summarize_study


class StudyTwoTests(unittest.TestCase):
    def test_cup_region_excludes_rim_and_padding(self):
        mask = segmentation(4)
        a = ProbabilityAccumulator()
        a.update_logits(logits_for(mask))
        a.update_logits(logits_for(mask))
        result = a.result()
        result.mutual_information.fill_(9)
        result.mutual_information[mask == 2] = 2
        self.assertEqual(result.image_scores(region='cup')['bald'].item(), 2)
        self.assertGreater(result.image_scores()['bald'].item(), 2)
        valid = mask != 2
        self.assertTrue(torch.isnan(result.image_scores(valid, region='cup')['bald']).all())
        self.assertEqual(scoring_protocol(), SCORING_PROTOCOL)
        self.assertNotEqual(scoring_protocol('cup'), SCORING_PROTOCOL)

    def test_small_study(self):
        old = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, old)
        def cup_model(cfg):
            model = tiny_model(cfg)
            with torch.no_grad():
                model[-1].bias.copy_(torch.tensor([-4., 1., 3.]))
            return model
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, cfg = make_fixture(root / 'data')
            cfg.update(repetitions=3, shared_initial=True, uncertainty_region='cup',
                       strategy_repetitions={'random':3,'bald':1,'vcdr':1}, smoke=True)
            exp = prepare_experiment(root/'experiment', paths, cfg)
            initial = [(exp.directory/f'repeat_{r:02d}/initial/labeled.csv').read_bytes() for r in range(3)]
            self.assertEqual(initial[0], initial[1])
            self.assertEqual(initial[0], initial[2])
            with patch('dp2.common.training.build_model', side_effect=cup_model), patch('dp2.active_learning.training.build_model', side_effect=cup_model):
                run_study(exp, root/'study')
            _, records = verify_completed_study(root/'study', exp)
            self.assertEqual(len(records), 36)  # 10 arms x 3 rounds + 6 references
            summarize_study(exp, root/'study', root/'summary', include_smoke=True)
            self.assertTrue((root/'summary/figures/valid_dice_cup.png').exists())
