import copy
import unittest

import torch

from scripts.train_report_conditioned_network import Forecaster, fine_tune_reports


class FrozenStatisticsTest(unittest.TestCase):
    def test_report_tuning_only_changes_report_parameters(self):
        torch.manual_seed(230)
        model = Forecaster().eval()
        x = torch.randn(12, 252)
        reports = torch.randn_like(x)
        target = torch.linspace(0.1, 0.9, len(x))
        before = model(x).detach()
        self.assertTrue(torch.equal(before, model(x, reports)))
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        updates = fine_tune_reports(model, x, reports, target, 0.001)
        for _ in range(5):
            tuned = next(updates)
            for key, tensor in tuned.state_dict().items():
                if not key.startswith("condition."):
                    self.assertTrue(torch.equal(initial[key], tensor), key)
            self.assertTrue(torch.equal(before, tuned(x)))
            self.assertFalse(torch.equal(before, tuned(x, reports)))

    def test_fractional_weight_matches_full_batch_repetition(self):
        torch.manual_seed(230)
        model = Forecaster().eval()
        repeated = copy.deepcopy(model)
        stats = torch.randn(4, 252)
        reports = torch.randn_like(stats)
        target = torch.rand(4)
        counts = torch.tensor([5, 4, 4, 4])
        indices = torch.arange(4).repeat_interleave(counts)
        weighted = fine_tune_reports(model, stats, reports, target, 0.001, weights=counts / 4)
        duplicated = fine_tune_reports(repeated, stats[indices], reports[indices], target[indices], 0.001)
        for _ in range(3):
            next(weighted)
            next(duplicated)
        torch.testing.assert_close(model(stats, reports), repeated(stats, reports))
