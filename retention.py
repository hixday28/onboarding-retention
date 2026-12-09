"""Анализ обезличенных периодов работы и датированных оценок обучения."""

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class Spell:
    person: str
    hire: date
    exit: date | None


@dataclass(frozen=True)
class Training:
    version: str
    assigned: date
    started: date | None
    completed: date | None


@dataclass(frozen=True)
class Survey:
    answered: date
    helpfulness: int


def date_value(value, required=True):
    if not required and not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"ожидалась дата YYYY-MM-DD, получено {value!r}") from exc


def read_by_spell(path, fields, parse):
    """Каждая таблица содержит не более одной строки на период."""
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        headers = reader.fieldnames or []
        missing = set(fields).difference(headers)
        if missing or len(headers) != len(set(headers)):
            raise ValueError(f"{path.name}: проверьте заголовок; нужны {', '.join(fields)}")
        for row in reader:
            try:
                if None in row or any(row[key] is None for key in fields):
                    raise ValueError("неверное число полей")
                row = {key: value.strip() for key, value in row.items()}
                key = row["spell_id"]
                if not key or key in result:
                    raise ValueError("пустой или повторный код периода")
                result[key] = parse(row)
            except ValueError as exc:
                raise ValueError(f"{path.name}, строка {reader.line_num}: {exc}") from exc
    return result


def parse_spell(row):
    spell = Spell(row["person_id"], date_value(row["hire_date"]),
                  date_value(row["exit_date"], required=False))
    if not spell.person or (spell.exit and spell.exit < spell.hire):
        raise ValueError("проверьте код сотрудника и даты периода")
    return spell


def parse_training(row):
    training = Training(row["program_version"], date_value(row["assigned_at"]),
                        date_value(row["started_at"], required=False),
                        date_value(row["completed_at"], required=False))
    if not training.version or (training.started and training.started < training.assigned):
        raise ValueError("проверьте версию программы и дату начала")
    if training.completed and (not training.started or training.completed < training.started):
        raise ValueError("завершение указано без начала или предшествует началу")
    return training


def parse_survey(row):
    score = int(row["helpfulness"])
    if score not in range(1, 6):
        raise ValueError("оценка полезности должна быть целым числом от 1 до 5")
    return Survey(date_value(row["answered_at"]), score)


def load_tables(folder):
    spells = read_by_spell(folder / "spells.csv", ["person_id", "spell_id", "hire_date", "exit_date"], parse_spell)
    training_file = folder / "onboarding.csv"
    survey_file = folder / "survey.csv"
    training = read_by_spell(training_file, ["spell_id", "program_version", "assigned_at", "started_at",
                                             "completed_at"], parse_training) if training_file.exists() else {}
    surveys = read_by_spell(survey_file, ["spell_id", "answered_at", "helpfulness"], parse_survey) if survey_file.exists() else {}
    if not spells:
        raise ValueError("таблица периодов пуста")
    for key in training.keys() | surveys.keys():
        if key not in spells:
            raise ValueError(f"код периода {key!r} отсутствует в spells.csv")
        spell = spells[key]
        dates = []
        if key in training:
            t = training[key]
            dates.extend((t.assigned, t.started, t.completed))
        if key in surveys:
            dates.append(surveys[key].answered)
        if any(day and (day < spell.hire or (spell.exit and day > spell.exit)) for day in dates):
            raise ValueError(f"запись вне периода занятости {key!r}")
    return spells, training, surveys


def wilson(successes, n):
    """Двусторонний 95%-й интервал Уилсона для доли."""
    z = 1.959963984540054
    rate = successes / n
    scale = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / scale
    width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / scale
    return max(0.0, center - width), min(1.0, center + width)


def difference_ci(first, first_ci, second, second_ci):
    """Интервал Ньюкомба для разности двух независимых долей."""
    delta = first - second
    lower = delta - math.hypot(first - first_ci[0], second_ci[1] - second)
    upper = delta + math.hypot(first_ci[1] - first, second - second_ci[0])
    return lower, upper


def survival_curve(observations):
    """Каплан–Майер, события перед цензурированием при совпадении сроков."""
    exits = Counter(day for day, event in observations if event)
    counts = Counter(day for day, _ in observations)
    at_risk = len(observations)
    survival = 1.0
    greenwood = 0.0
    points = []
    for day, size in sorted(counts.items()):
        events = exits[day]
        survival *= 1 - events / at_risk
        if at_risk > events:
            greenwood += events / (at_risk * (at_risk - events))
        low = high = survival
        if 0 < survival < 1:
            log_s = math.log(survival)
            margin = 1.959963984540054 * math.sqrt(greenwood) / abs(log_s)
            center = math.log(-log_s)
            low = math.exp(-math.exp(center + margin))
            high = math.exp(-math.exp(center - margin))
        points.append({"day": day, "at_risk": at_risk, "exits": events, "censored": size - events,
                       "survival": survival, "ci_low": low, "ci_high": high})
        at_risk -= size
    return points


def horizon_points(observations, curve, horizons):
    results = []
    for horizon in horizons:
        at_risk = sum(day >= horizon for day, _ in observations)
        point = {"day": horizon, "at_risk": at_risk, "survival": None, "ci_low": None, "ci_high": None}
        if at_risk:
            point.update(survival=1.0, ci_low=1.0, ci_high=1.0)
            for record in curve:
                if record["day"] > horizon:
                    break
                for field in ("survival", "ci_low", "ci_high"):
                    point[field] = record[field]
        results.append(point)
    return results


def group_data(spells, training, surveys, as_of, start, landmark):
    """Возраст стажа на дату приёма равен нулю; сравнение ведётся после замера."""
    groups = {"from_hire": [], "score_1_3": [], "score_4_5": []}
    flow = Counter(dict.fromkeys(("hired_by_cutoff", "departed_by_landmark", "censored_by_landmark",
                                   "active_after_landmark", "no_survey_by_landmark", "outside_survey_window",
                                   "training_unconfirmed_at_answer", "score_1_3", "score_4_5"), 0))
    for key, spell in spells.items():
        if spell.hire > as_of:
            continue
        exited = spell.exit is not None and spell.exit <= as_of
        end = spell.exit if exited else as_of
        day = (end - spell.hire).days
        groups["from_hire"].append((day, exited))
        flow["hired_by_cutoff"] += 1
        if day <= landmark:
            flow["departed_by_landmark" if exited else "censored_by_landmark"] += 1
            continue
        flow["active_after_landmark"] += 1
        answer = surveys.get(key)
        if not answer or (answer.answered - spell.hire).days > landmark:
            flow["no_survey_by_landmark"] += 1
            continue
        if (answer.answered - spell.hire).days < start:
            flow["outside_survey_window"] += 1
            continue
        study = training.get(key)
        if not study or not study.started or study.started > answer.answered:
            flow["training_unconfirmed_at_answer"] += 1
            continue
        label = "score_4_5" if answer.helpfulness >= 4 else "score_1_3"
        groups[label].append((day - landmark, exited))
        flow[label] += 1
    return groups, flow


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def run(input_dir, output_dir, as_of, start, landmark, horizons):
    if not 0 <= start <= landmark or not horizons or min(horizons) < 0:
        raise ValueError("проверьте окно замера и горизонты")
    groups, flow = group_data(*load_tables(input_dir), as_of, start, landmark)
    if not groups["from_hire"]:
        raise ValueError("на дату среза ещё нет принятых сотрудников")
    all_steps = []
    all_horizons = []
    summary = {"as_of": as_of.isoformat(), "survey_start_day": start, "landmark_day": landmark,
               "flow": dict(flow), "groups": {}}
    for group, records in groups.items():
        curve = survival_curve(records)
        summary["groups"][group] = {"n": len(records), "exits": sum(event for _, event in records),
                                    "median_days": next((row["day"] for row in curve if row["survival"] <= 0.5), None)}
        all_steps.extend({"group": group, **row} for row in curve)
        all_horizons.extend({"group": group, **row} for row in horizon_points(records, curve, horizons))
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "curve.csv", ("group", "day", "at_risk", "exits", "censored", "survival", "ci_low", "ci_high"), all_steps)
    write_csv(output_dir / "horizons.csv", ("group", "day", "at_risk", "survival", "ci_low", "ci_high"), all_horizons)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--survey-start", type=int, default=30)
    parser.add_argument("--landmark", type=int, default=33)
    parser.add_argument("--horizons", type=int, nargs="+", default=[365, 730, 1095])
    opts = parser.parse_args()
    try:
        summary = run(opts.input, opts.output, opts.as_of, opts.survey_start, opts.landmark, opts.horizons)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(f"Периодов в расчёте: {summary['groups']['from_hire']['n']}. Результаты: {opts.output}")


if __name__ == "__main__":
    main()
