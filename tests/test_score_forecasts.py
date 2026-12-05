import csv
import gzip
import json
import unittest

from scripts.score_forecasts import GAMES, RESULTS, score, verify_reference


class PublishedForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.published = json.loads(RESULTS.read_bytes())["report_conditioned_network"]["halfseason_test"]
        with gzip.open(GAMES, "rt") as f:
            cls.games = list(csv.DictReader(f))

    def test_frozen_forecasts_reproduce_split_scores_and_intervals(self):
        scores = score(self.games, self.published["temperatures"])
        verify_reference(scores, self.published)

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            score([*self.games, self.games[0]], self.published["temperatures"])

    def test_report_adjustment_requires_a_report(self):
        changed = list(self.games)
        index = next(i for i, game in enumerate(changed) if game["with_reports"] == "0")
        changed[index] = dict(changed[index], statistics_reports="0")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            score(changed, self.published["temperatures"])
