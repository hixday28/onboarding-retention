import unittest
from datetime import date, timedelta
from pathlib import Path

from retention import Spell
from transfer_risk import evaluate, load_inputs


class TransferTests(unittest.TestCase):
    def test_known_training_and_heldout_scores(self):
        demo = Path(__file__).parent / "demo"
        result = evaluate(*load_inputs(demo / "forecast_spells.csv", demo / "forecast_transfers.csv"),
                          date(2020, 1, 1), date(2022, 1, 1))
        self.assertEqual(result["train"]["all"], {"n": 4, "exits": 1, "risk": .25})
        test = result["test"]
        self.assertEqual((test["transfer"]["n"], test["no_transfer"]["n"]), (1, 1))
        self.assertEqual((test["transfer"]["group_prediction"], test["no_transfer"]["group_prediction"]), (.5, 0))
        self.assertEqual(test["all"]["brier_baseline"], .3125)
        self.assertEqual(test["all"]["brier_transfer"], .125)
        self.assertEqual(result["excluded_spells"]["left_by_landmark"], 1)

    def test_split_censoring_and_unseen_group(self):
        split = date(2020, 1, 1)
        as_of = split + timedelta(days=180)
        prior = split - timedelta(days=360)
        spells = [Spell("A", prior, prior + timedelta(days=120)),
                  Spell("B", split - timedelta(days=180), None),
                  Spell("C", split, None), Spell("D", split + timedelta(days=1), split + timedelta(days=120)),
                  Spell("A", split + timedelta(days=3), None)]
        result = evaluate(spells, {"C": [split + timedelta(days=15)]}, split, as_of)
        self.assertEqual(result["train"]["all"]["risk"], 1)
        self.assertEqual(result["test"]["all"]["n"], 1)
        self.assertEqual(result["excluded_spells"], {"train_horizon_reaches_split": 1,
                                                     "incomplete_followup": 1, "repeat_spells": 1})
        test = result["test"]["transfer"]
        self.assertTrue(test["used_baseline_fallback"])
        self.assertEqual(test["group_prediction"], 1)
        self.assertEqual(result["test"]["all"]["brier_baseline"], result["test"]["all"]["brier_transfer"])

    def test_absent_training_data(self):
        result = evaluate([Spell("Z", date(2021, 1, 1), None)], {}, date(2020, 1, 1), date(2022, 1, 1))
        self.assertIsNone(result["test"]["no_transfer"]["group_prediction"])
        self.assertIsNone(result["test"]["all"]["brier_transfer"])
