"""Ежемесячный прогноз увольнений по стажу и истории кадровых перемещений."""

import argparse
import csv
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby
from pathlib import Path

from retention import Spell
from transfer_risk import load_inputs


HORIZON = timedelta(days=90)
PRIOR_WEIGHT = 30
TENURE_LIMITS = (90, 180, 365, 730, 1095)
TENURE_LABELS = ("0-89", "90-179", "180-364", "365-729", "730-1094", "1095+")
MODEL_NAMES = ("overall", "tenure", "history")


@dataclass(frozen=True)
class Snapshot:
    spell: Spell
    day: date
    tenure: str
    transfers: str

    def outcome(self):
        return self.spell.exit is not None and self.day < self.spell.exit <= self.day + HORIZON


def monthly_dates(start, last):
    if start.day != 1:
        raise ValueError("начало наблюдения должно приходиться на первое число месяца")
    day = start
    while day <= last:
        yield day
        day = (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def index_inputs(spells, transfers):
    by_person = defaultdict(list)
    for spell in spells:
        by_person[spell.person].append(spell)
    for periods in by_person.values():
        periods.sort(key=lambda s: s.hire)
        for previous, current in zip(periods, periods[1:]):
            if previous.exit is None or previous.exit >= current.hire:
                raise ValueError("обнаружены пересекающиеся периоды работы одного человека")
    if set(transfers) - set(by_person):
        raise ValueError("таблица перемещений содержит неизвестный код человека")
    return {person: sorted(set(dates)) for person, dates in transfers.items()}


def snapshot(spell, day, transfer_dates):
    if spell.hire > day or (spell.exit is not None and spell.exit <= day):
        return None
    tenure = TENURE_LABELS[bisect_right(TENURE_LIMITS, (day - spell.hire).days)]
    first = bisect_right(transfer_dates, spell.hire)
    last = bisect_right(transfer_dates, day)
    recent_start = max(first, bisect_right(transfer_dates, day - HORIZON))
    if first == last:
        status = "never"
    elif recent_start == last:
        status = "older"
    elif last - recent_start == 1:
        status = "one_recent"
    else:
        status = "several_recent"
    return Snapshot(spell, day, tenure, status)


def as_at(spells, indexed_transfers, day):
    for spell in spells:
        row = snapshot(spell, day, indexed_transfers.get(spell.person, ()))
        if row is not None:
            yield row


def smoothed(counts, parent):
    n, exits = counts
    return (exits + PRIOR_WEIGHT * parent) / (n + PRIOR_WEIGHT)


class Frequencies:
    def __init__(self, rows):
        if not rows:
            raise ValueError("до границы обучения нет полных 90-дневных наблюдений")
        self.overall = sum(r.outcome() for r in rows) / len(rows)
        self.tenure = defaultdict(lambda: [0, 0])
        self.history = defaultdict(lambda: [0, 0])
        for r in rows:
            for cell in (self.tenure[r.tenure], self.history[r.tenure, r.transfers]):
                cell[0] += 1
                cell[1] += r.outcome()

    def predict(self, row):
        tenure = smoothed(self.tenure.get(row.tenure, (0, 0)), self.overall)
        history = smoothed(self.history.get((row.tenure, row.transfers), (0, 0)), tenure)
        return self.overall, tenure, history


def auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    wins = 0.0
    below = 0
    for _, tied in groupby(sorted(zip(scores, labels)), key=lambda pair: pair[0]):
        outcomes = [label for _, label in tied]
        pos = sum(outcomes)
        neg = len(outcomes) - pos
        wins += pos * (below + 0.5 * neg)
        below += neg
    return wins / (positives * negatives)


def counts(rows):
    return {"snapshots": len(rows), "people": len({r.spell.person for r in rows}),
            "months": len({r.day for r in rows}),
            "positive_snapshots": sum(r.outcome() for r in rows),
            "distinct_exits": len({(r.spell.person, r.spell.exit) for r in rows if r.outcome()})}


def assess(rows, model):
    predictions = [model.predict(r) for r in rows]
    labels = [r.outcome() for r in rows]
    result = counts(rows)
    result["models"] = {}
    for i, name in enumerate(MODEL_NAMES):
        scores = [p[i] for p in predictions]
        result["models"][name] = {
            "expected_sum": sum(scores),
            "brier": sum((s-y)**2 for s, y in zip(scores, labels)) / len(rows) if rows else None,
            "auc": auc(labels, scores),
        }
    return result


def group_rates(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    result = {}
    for label, grouped in sorted(groups.items()):
        stats = counts(grouped)
        result[label] = {**stats, "rate": stats["positive_snapshots"] / len(grouped)}
    return result


def evaluate(spells, indexed_transfers, start, split, as_of):
    if not start < split <= as_of:
        raise ValueError("проверьте начало наблюдения, границу обучения и дату среза")
    train, test = [], []
    for day in monthly_dates(start, as_of - HORIZON):
        if day + HORIZON < split:
            train.extend(as_at(spells, indexed_transfers, day))
        elif day >= split:
            test.extend(as_at(spells, indexed_transfers, day))
    model = Frequencies(train)
    if not test:
        raise ValueError("после границы разделения нет полностью наблюдаемых срезов")
    last = test[-1].day
    previously_employed = {s.person for s in spells if s.hire < split}
    return {
        "start": start.isoformat(), "split": split.isoformat(), "as_of": as_of.isoformat(),
        "train": counts(train), "test": assess(test, model),
        "test_new_hires": assess([r for r in test if r.spell.person not in previously_employed], model),
        "latest_test": {"day": last.isoformat(), **assess([r for r in test if r.day == last], model)},
        "test_by_tenure": group_rates(test, lambda r: r.tenure),
        "test_by_transfers": group_rates(test, lambda r: r.transfers),
    }


def current_forecast(spells, indexed_transfers, start, as_of, output_path=None):
    train = [r for d in monthly_dates(start, as_of - HORIZON)
             for r in as_at(spells, indexed_transfers, d)]
    model = Frequencies(train)
    active = list(as_at(spells, indexed_transfers, as_of))
    estimates = [model.predict(r) for r in active]
    if output_path is not None:
        with output_path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("person_id", "snapshot_date", "tenure_band", "transfer_state",
                             "risk_overall", "risk_tenure", "risk_history"))
            for row, probs in zip(active, estimates):
                writer.writerow((row.spell.person, as_of, row.tenure, row.transfers, *probs))
    return {"day": as_of.isoformat(), "horizon_end": (as_of + HORIZON).isoformat(),
            "active": len(active), "expected_exits": {
                name: sum(p[i] for p in estimates) for i, name in enumerate(MODEL_NAMES)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spells", type=Path, required=True)
    parser.add_argument("--transfers", type=Path, required=True)
    parser.add_argument("--forecast-csv", type=Path,
                        help="новый локальный файл прогнозов по кодам работников на дату среза")
    for field in ("start", "as-of", "split"):
        parser.add_argument("--" + field, type=date.fromisoformat, required=True)
    args = parser.parse_args()
    try:
        spells, transfers = load_inputs(args.spells, args.transfers)
        indexed = index_inputs(spells, transfers)
        result = evaluate(spells, indexed, args.start, args.split, args.as_of)
        result["forecast"] = current_forecast(spells, indexed, args.start, args.as_of, args.forecast_csv)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
