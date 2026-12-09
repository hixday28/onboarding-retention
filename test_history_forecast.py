import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from history_forecast import Frequencies, HORIZON, as_at, auc, current_forecast, evaluate, index_inputs, snapshot
from retention import Spell
from transfer_risk import load_inputs


class HistoryTests(unittest.TestCase):
    def test_features_use_only_dates_already_known_in_current_spell(self):
        day = date(2020, 7, 1)
        spell = Spell("A", day-timedelta(days=180), day+HORIZON)
        events = [spell.hire, day-HORIZON, day, day, day+timedelta(days=1)]
        index = index_inputs([spell], {"A": events})
        row = snapshot(spell, day, index["A"])
        self.assertEqual((row.tenure, row.transfers, row.outcome()), ("180-364", "one_recent", True))
        self.assertEqual(snapshot(spell, day-timedelta(days=1), index["A"]).transfers, "one_recent")
        self.assertEqual(snapshot(spell, day+timedelta(days=1), index["A"]).transfers, "several_recent")
        self.assertEqual(snapshot(spell, spell.hire, index["A"]).transfers, "never")
        self.assertEqual(snapshot(spell, day, [day-HORIZON]).transfers, "older")
        self.assertIsNone(snapshot(spell, spell.exit, index["A"]))

    def test_previous_spell_events_and_future_exits(self):
        hire = date(2020, 4, 1)
        prior = Spell("A", hire-timedelta(days=180), hire-timedelta(days=30))
        current = Spell("A", hire, hire+HORIZON+timedelta(days=1))
        index = index_inputs([prior, current], {"A": [prior.hire+timedelta(days=10), hire]})
        row, = as_at([prior, current], index, hire)
        self.assertEqual(row.transfers, "never")
        self.assertFalse(row.outcome())
        with self.assertRaisesRegex(ValueError, "пересекающиеся"):
            index_inputs([Spell("A", prior.hire, None), current], {})

    def test_temporal_gap_and_unseen_group_fallback(self):
        split, stop = date(2020, 4, 1), date(2020, 8, 30)
        start = date(2019, 12, 1)
        early = Spell("A", start, date(2020, 2, 1))
        active = Spell("B", start, None)
        new = Spell("C", split, None)
        rehire = Spell("A", split, None)
        spells = [early, active, new, rehire]
        result = evaluate(spells, {}, start, split, stop)
        # 01.01.2020 + 90 days < split; 01.02 and 01.03 outcomes cross split.
        self.assertEqual(result["train"], {"snapshots": 4, "people": 2, "months": 2,
                                          "positive_snapshots": 2, "distinct_exits": 1})
        self.assertEqual(result["latest_test"]["day"], "2020-06-01")
        self.assertEqual(result["test_new_hires"]["snapshots"], 3)
        age_zero, = as_at([new], {}, split)
        model = Frequencies(list(as_at([early, active], {}, start)))
        self.assertEqual(model.predict(age_zero), (.5, .5, .5))
        unobserved, = as_at([active], {}, date(2025, 1, 1))
        self.assertEqual(model.predict(unobserved), (.5, .5, .5))

    def test_pairwise_auc_handles_ties_and_single_class(self):
        self.assertEqual(auc([0, 1, 0, 1], [.25, .75, .75, .75]), .75)
        self.assertIsNone(auc([1, 1], [.2, .5]))

    def test_current_csv_uses_all_mature_labels_and_active_ids_only(self):
        demo = Path(__file__).parent / "demo"
        spells, transfers = load_inputs(demo/"forecast_spells.csv", demo/"forecast_transfers.csv")
        index = index_inputs(spells, transfers)
        cut = date(2022, 1, 1)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"forecasts.csv"
            result = current_forecast(spells, index, date(2019, 1, 1), cut, path)
            with path.open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual({r["person_id"] for r in records},
                             {s.person for s in spells if s.hire <= cut and (s.exit is None or s.exit > cut)})
            self.assertAlmostEqual(sum(float(r['risk_history']) for r in records), result["expected_exits"]["history"])
            with self.assertRaises(FileExistsError):
                current_forecast(spells, index, date(2019, 1, 1), cut, path)
