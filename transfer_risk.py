"""Проверка прогноза увольнения между 91-м и 180-м днями работы."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from retention import date_value, parse_spell


def read_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        headers = reader.fieldnames or []
        if not set(fields).issubset(headers) or len(headers) != len(set(headers)):
            raise ValueError(f"{path.name}: нужны столбцы {', '.join(fields)}")
        for row in reader:
            if None in row or any(not isinstance(row[key], str) for key in fields):
                raise ValueError(f"{path.name}, строка {reader.line_num}: неверное число полей")
            yield {key: row[key].strip() for key in fields}


def load_inputs(spells_path, transfers_path):
    spells = [parse_spell(row) for row in read_rows(spells_path, ("person_id", "hire_date", "exit_date"))]
    transfers = defaultdict(set)
    for row in read_rows(transfers_path, ("person_id", "transfer_date")):
        if not row["person_id"]:
            raise ValueError("пустой код человека в таблице переводов")
        transfers[row["person_id"]].add(date_value(row["transfer_date"]))
    return spells, transfers


def summarize(n, exits):
    return {"n": n, "exits": exits, "risk": exits / n if n else None}


def brier(n, exits, risk):
    if not n or risk is None:
        return None
    return (exits * (1 - risk)**2 + (n - exits) * risk**2) / n


def evaluate(spells, transfers, split, as_of):
    if split >= as_of:
        raise ValueError("граница обучения должна предшествовать дате среза")
    observed = [s for s in spells if s.hire <= as_of]
    train_spells = Counter(s.person for s in observed if s.hire < split)
    all_spells = Counter(s.person for s in observed)
    counts = {part: {group: [0, 0] for group in ("no_transfer", "transfer")} for part in ("train", "test")}
    excluded = Counter()
    for spell in observed:
        landmark = spell.hire + timedelta(days=90)
        end = spell.hire + timedelta(days=180)
        part = "train" if spell.hire < split else "test"
        known_spells = train_spells if part == "train" else all_spells
        if known_spells[spell.person] > 1:
            excluded["repeat_spells"] += 1
            continue
        if spell.hire < split and end >= split:
            excluded["train_horizon_reaches_split"] += 1
            continue
        if end > as_of:
            excluded["incomplete_followup"] += 1
            continue
        if spell.exit and spell.exit <= landmark:
            excluded["left_by_landmark"] += 1
            continue
        early_transfer = any(spell.hire < t <= landmark for t in transfers.get(spell.person, ()))
        cell = counts[part]["transfer" if early_transfer else "no_transfer"]
        cell[0] += 1
        cell[1] += int(spell.exit is not None and spell.exit <= end)

    summaries = {}
    for part, groups in counts.items():
        summaries[part] = {group: summarize(*cell) for group, cell in groups.items()}
        totals = [sum(column) for column in zip(*groups.values())]
        summaries[part]["all"] = summarize(*totals)
    training, test = summaries["train"], summaries["test"]
    baseline = training["all"]["risk"]
    total_group_error = 0.0
    for group in counts["test"]:
        n, exits = counts["test"][group]
        estimated = training[group]["risk"]
        risk = estimated if estimated is not None else baseline
        test[group].update(baseline_prediction=baseline, group_prediction=risk,
                           used_baseline_fallback=estimated is None and baseline is not None,
                           brier_baseline=brier(n, exits, baseline), brier_transfer=brier(n, exits, risk))
        if n and risk is not None:
            total_group_error += n * test[group]["brier_transfer"]
    total = test["all"]
    total["brier_baseline"] = brier(total["n"], total["exits"], baseline)
    total["brier_transfer"] = total_group_error / total["n"] if baseline is not None and total["n"] else None
    return {"split": split.isoformat(), "as_of": as_of.isoformat(), "excluded_spells": dict(excluded),
            "train": training, "test": test}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spells", type=Path, required=True)
    parser.add_argument("--transfers", type=Path, required=True)
    parser.add_argument("--split", type=date.fromisoformat, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    try:
        result = evaluate(*load_inputs(args.spells, args.transfers), args.split, args.as_of)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
