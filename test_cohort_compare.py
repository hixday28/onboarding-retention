import unittest
from datetime import date
from pathlib import Path

from cohort_compare import compare, horizon_counts, retention_difference, wilson
from retention import Spell, parse_spell, read_by_spell


class CohortTests(unittest.TestCase):
    def test_calendar_followup_and_exit_on_horizon(self):
        path = Path(__file__).parent / "demo" / "cohorts.csv"
        spells = read_by_spell(path, ("spell_id", "person_id", "hire_date", "exit_date"), parse_spell)
        program = (date(2020, 1, 1), date(2020, 2, 1))
        after = (date(2020, 2, 1), date(2020, 3, 1))
        result = compare(spells.values(), program, after, date(2020, 3, 15), [30, 365])
        first, second = result["horizons"]
        self.assertEqual(first["program"]["eligible"], 3)
        self.assertEqual(first["program"]["retained"], 2)
        self.assertEqual(first["after"]["eligible"], 3)
        self.assertEqual(first["after"]["short_followup"], 1)
        self.assertEqual(first["after"]["at_risk_before_horizon"], 2)
        self.assertEqual(first["after"]["retained"], 1)
        self.assertAlmostEqual(first["difference_pp"], 100 / 3)
        self.assertLess(first["ci95_pp"][0], 0)
        self.assertIsNone(second["program"]["retention"])
        self.assertIsNone(second["difference_pp"])

    def test_calendar_eligibility_does_not_depend_on_outcome(self):
        d = date.fromisoformat
        spells = [Spell("A", d("2020-01-01"), None), Spell("B", d("2020-01-02"), d("2020-01-03")),
                  Spell("C", d("2020-01-01"), d("2020-03-01"))]
        result = horizon_counts(spells, d("2020-01-31"), 30)
        self.assertEqual((result["eligible"], result["retained"], result["short_followup"]), (2, 2, 1))

    def test_hire_windows_and_repeated_spells(self):
        d = date.fromisoformat
        spells = [Spell("A", d("2019-12-01"), d("2019-12-17")), Spell("A", d("2020-01-15"), None),
                  Spell("B", d("2020-02-01"), None), Spell("C", d("2020-02-02"), None),
                  Spell("D", d("2020-03-01"), None), Spell("C", d("2021-08-03"), None)]
        program = (d("2020-01-01"), d("2020-02-01"))
        after = (d("2020-02-02"), d("2020-03-01"))
        result = compare(spells, program, after, d("2020-04-30"), [30])
        self.assertEqual(result["groups"]["program"]["excluded_repeat_spells"], 1)
        self.assertEqual(result["groups"]["after"]["hires"], 1)
        self.assertEqual(result["horizons"][0]["after"]["retained"], 1)
        self.assertIsNone(result["horizons"][0]["ci95_pp"])
        with self.assertRaises(ValueError):
            compare(spells, after, program, d("2020-04-30"), [30])

    def test_known_intervals(self):
        # 0/1 и 1/1 дают зеркальные интервалы Уилсона.
        empty = {"retention": 0.0, "ci95": wilson(0, 1)}
        full = {"retention": 1.0, "ci95": wilson(1, 1)}
        self.assertAlmostEqual(empty["ci95"][1], 0.7934506856)
        result = retention_difference(full, empty)
        self.assertEqual(result["difference_pp"], 100)
        self.assertAlmostEqual(result["ci95_pp"][0], -12.210874, places=4)
        self.assertAlmostEqual(result["ci95_pp"][1], 100)
