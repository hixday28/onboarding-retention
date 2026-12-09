import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

from retention import group_data, horizon_points, load_tables, run, survival_curve


DEMO = Path(__file__).parent / "demo"
CUTOFF = date(2026, 6, 30)


class RetentionTests(unittest.TestCase):
    def test_tied_exit_and_censor(self):
        points = survival_curve([(5, True), (5, False), (10, True)])
        self.assertEqual(points[0]["at_risk"], 3)
        self.assertAlmostEqual(points[0]["survival"], 2 / 3)
        self.assertEqual(points[-1]["survival"], 0)

    def test_censoring_and_unobserved_horizon(self):
        records = [(10, False), (20, False)]
        curve = survival_curve(records)
        rows = horizon_points(records, curve, [5, 15, 25])
        self.assertEqual([row["at_risk"] for row in rows], [2, 1, 0])
        self.assertEqual([row["survival"] for row in rows], [1, 1, None])

    def test_known_comparisons_in_demo(self):
        with tempfile.TemporaryDirectory() as output:
            result = run(DEMO, Path(output), CUTOFF, 30, 33, [60, 90])
            self.assertEqual(result["groups"]["from_hire"]["n"], 10)
            self.assertEqual(result["groups"]["score_1_3"]["median_days"], 40)
            self.assertEqual(result["groups"]["score_4_5"]["median_days"], 87)
            with (Path(output) / "horizons.csv").open(encoding="utf-8-sig") as src:
                obs = {(r["group"], r["day"]): float(r["survival"]) for r in csv.DictReader(src)}
            self.assertEqual((obs["score_1_3", "60"], obs["score_4_5", "60"]), (.5, 1.))
            self.assertEqual((obs["score_1_3", "90"], obs["score_4_5", "90"]), (.5, .5))

    def test_landmark_denominators(self):
        _, flow = group_data(*load_tables(DEMO), CUTOFF, 30, 33)
        self.assertEqual(flow["departed_by_landmark"], 1)
        self.assertEqual(flow["censored_by_landmark"], 1)
        self.assertEqual(flow["active_after_landmark"], 8)
        self.assertEqual(flow["no_survey_by_landmark"], 2)
        self.assertEqual(flow["outside_survey_window"], 1)
        self.assertEqual(flow["training_unconfirmed_at_answer"], 1)
        self.assertEqual(flow["score_1_3"] + flow["score_4_5"], 4)

    def test_cutoff_hides_later_events(self):
        groups, flow = group_data(*load_tables(DEMO), date(2026, 1, 12), 30, 33)
        self.assertEqual(flow["hired_by_cutoff"], 9)
        self.assertEqual(groups["from_hire"], [(11, False)] * 9)
        self.assertFalse(groups["score_4_5"])

    def test_invalid_or_unlinked_input(self):
        cases = [
            ("spells.csv", "person_id,spell_id,hire_date,exit_date\nP1,D1,2026-01-02,2026-01-01\n"),
            ("spells.csv", "person_id,spell_id,hire_date,exit_date\nP1,D1,2026-01-02,\nP1,D1,2026-01-05,\n"),
            ("survey.csv", "spell_id,answered_at,helpfulness\nunknown,2026-02-01,5\n"),
            ("survey.csv", "spell_id,answered_at,helpfulness\nD03,2026-02-01,9\n"),
            ("survey.csv", "spell_id,answered_at,helpfulness\nD02,2026-04-01,5\n"),
            ("onboarding.csv", "spell_id,program_version,assigned_at,started_at,completed_at\nD02,V1,2026-01-01,,2026-01-15\n"),
        ]
        for name, content in cases:
            with self.subTest(name=name, contents=content), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "spells.csv").write_bytes((DEMO / "spells.csv").read_bytes())
                (folder / name).write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_tables(folder)

    def test_hr_only_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "spells.csv").write_bytes((DEMO / "spells.csv").read_bytes())
            spells, training, surveys = load_tables(folder)
            groups, _ = group_data(spells, training, surveys, CUTOFF, 30, 33)
            self.assertEqual(len(groups["from_hire"]), 10)
            self.assertFalse(groups["score_1_3"] or groups["score_4_5"])


if __name__ == "__main__":
    unittest.main()
