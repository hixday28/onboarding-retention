"""Сравнение удержания сотрудников, принятых в два заданных периода."""

import argparse
import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

from retention import difference_ci, parse_spell, read_by_spell, wilson


def horizon_counts(spells, as_of, days):
    # Условие включения зависит только от даты найма, даже при известном увольнении.
    eligible = [s for s in spells if (as_of - s.hire).days >= days]
    departures = [(s.exit - s.hire).days for s in eligible if s.exit and s.exit <= as_of]
    left = sum(t <= days for t in departures)
    n = len(eligible)
    stayed = n - left
    return {
        "eligible": n,
        "short_followup": len(spells) - n,
        "at_risk_before_horizon": n - sum(t < days for t in departures),
        "exits_by_horizon": left,
        "retained": stayed,
        "retention": stayed / n if n else None,
        "ci95": wilson(stayed, n) if n else None,
    }


def retention_difference(first, second):
    """Разность долей (процентные пункты) и 95%-й интервал Ньюкомба."""
    p, q = first["retention"], second["retention"]
    if p is None or q is None:
        return {"difference_pp": None, "ci95_pp": None}
    lower, upper = difference_ci(p, first["ci95"], q, second["ci95"])
    return {"difference_pp": 100 * (p - q), "ci95_pp": [100 * lower, 100 * upper]}


def compare(spells, program, after, as_of, horizons):
    if not (program[0] < program[1] <= after[0] < after[1]):
        raise ValueError("периоды найма должны идти по порядку и не пересекаться")
    if not horizons or min(horizons) <= 0:
        raise ValueError("горизонты должны быть положительными")

    observed = [s for s in spells if s.hire <= as_of]
    spells_per_person = Counter(s.person for s in observed)
    groups = {}
    flow = {}
    for label, (start, end) in (("program", program), ("after", after)):
        hires = [s for s in observed if start <= s.hire < end]
        groups[label] = [s for s in hires if spells_per_person[s.person] == 1]
        flow[label] = {"start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
                       "hires": len(hires), "excluded_repeat_spells": len(hires) - len(groups[label])}
    rows = []
    for days in sorted(set(horizons)):
        counts = {label: horizon_counts(group, as_of, days) for label, group in groups.items()}
        diff = retention_difference(counts["program"], counts["after"])
        rows.append({"days": days, **counts, **diff})
    return {"as_of": as_of.isoformat(), "groups": flow, "horizons": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spells", type=Path, required=True, help="CSV периодов работы")
    for option in ("--program", "--after"):
        parser.add_argument(option, type=date.fromisoformat, nargs=2, required=True,
                            metavar=("START", "END"), help="начало включительно, конец исключительно")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", required=True, help="сроки от найма в днях")
    args = parser.parse_args()
    try:
        spells = read_by_spell(args.spells, ("spell_id", "person_id", "hire_date", "exit_date"), parse_spell)
        if not spells:
            raise ValueError("таблица периодов пуста")
        result = compare(spells.values(), args.program, args.after, args.as_of, args.horizons)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
