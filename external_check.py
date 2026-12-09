"""External checks for the INTED/NIR design. Python 3.10+, numpy, pandas.

Run without arguments to download the author's public Ctrip archive, or pass
--archive /path/to/WFH.zip. The script prints aggregate results only.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


CTRIP_ARCHIVE = "https://drive.google.com/uc?export=download&id=1xvEVI74v3xsfnwNvRwyOz9Mup-aNYiE8"
CTRIP_SHA256 = "c858416d2e3eb1ce967a63584014738923454511288621ecb0e003b44c7bb2fa"
END_WEEK = 37
SEED = 20261129
REPETITIONS = 5000


def wilson(events, total):
    """Two-sided 95% Wilson score interval for a proportion."""
    z = 1.959963984540054
    risk = events / total
    denominator = 1 + z**2 / total
    center = (risk + z**2 / (2 * total)) / denominator
    half_width = z * math.sqrt(risk * (1 - risk) / total + z**2 / (4 * total**2)) / denominator
    return center - half_width, center + half_width


def bank_reanalysis():
    # Portocarrero & Burbano, Management Science 70(9), section 7 and Figure 2.
    invited_exits, invited_n = 33, 158
    control_exits, control_n = 22, 63
    invited = invited_exits / invited_n
    control = control_exits / control_n
    diff = invited - control
    lower_invited, upper_invited = wilson(invited_exits, invited_n)
    lower_control, upper_control = wilson(control_exits, control_n)
    ratio = invited / control
    se_log_ratio = math.sqrt(1 / invited_exits - 1 / invited_n + 1 / control_exits - 1 / control_n)
    return {
        "source": "https://doi.org/10.1287/mnsc.2022.01517",
        "followup_months_after_activity": 10,
        "assigned_to_activity": {"departures": invited_exits, "total": invited_n, "risk": invited},
        "control": {"departures": control_exits, "total": control_n, "risk": control},
        "risk_difference": diff,
        "risk_difference_ci95_newcombe": [
            diff - math.hypot(invited - lower_invited, upper_control - control),
            diff + math.hypot(upper_invited - invited, control - lower_control),
        ],
        "risk_ratio": ratio,
        "risk_ratio_ci95_log_wald": [ratio * math.exp(sign * 1.959963984540054 * se_log_ratio) for sign in (-1, 1)],
    }


def ctrip_followup(archive_path):
    if archive_path:
        archive_bytes = archive_path.read_bytes()
    else:
        with urlopen(CTRIP_ARCHIVE, timeout=30) as response:
            archive_bytes = response.read()
    digest = hashlib.sha256(archive_bytes).hexdigest()
    if digest != CTRIP_SHA256:
        raise ValueError(f"Expected the verified Ctrip archive. SHA-256 received: {digest}")

    with ZipFile(io.BytesIO(archive_bytes)) as archive:
        with archive.open("WFH/attrition.dta") as member:
            rows = pd.read_stata(io.BytesIO(member.read()), convert_categoricals=False,
                                 columns=["personid", "week", "expgroup", "quitjob"])

    groups = rows.groupby("personid", sort=True)
    if rows.duplicated(["personid", "week"]).any() or not groups.size().eq(38).all():
        raise ValueError("Expected one observation per participant and week 0 through 37")
    if set(rows["week"]) != set(range(END_WEEK + 1)) or set(rows["expgroup"]) != {0, 1}:
        raise ValueError("Unexpected week or group values")
    if not groups["expgroup"].nunique(dropna=False).eq(1).all():
        raise ValueError("Group labels must be stable within participants")

    observed_quits = rows.loc[rows["quitjob"].notna()]
    if not observed_quits["quitjob"].eq(1).all() or observed_quits["personid"].duplicated().any():
        raise ValueError("Expected one quit flag per departing participant")
    if observed_quits["week"].min() < 1:
        raise ValueError("A departure precedes the follow-up window")

    participants = groups["expgroup"].first().to_frame()
    exit_week = observed_quits.set_index("personid")["week"].reindex(participants.index)
    participants["exit_week"] = exit_week.fillna(END_WEEK + 1).astype(int)
    samples = []
    for arm, group in participants.groupby("expgroup"):
        sample = group["exit_week"].to_numpy()
        cumulative = {week: int((sample <= week).sum()) for week in (4, 8, 12, 24, END_WEEK)}
        # All participating non-departures are censored at the same end of study.
        # At that time K-M equals 1 minus the observed cumulative departure risk.
        samples.append({"arm": "office" if arm == 0 else "home",
                        "participants": len(sample), "cumulative_departures": cumulative,
                        "retention_at_week_37": 1 - cumulative[END_WEEK] / len(sample)})
    return participants["exit_week"].to_numpy(), {"archive_sha256": digest, "person_weeks": len(rows),
                                                      "participants": len(participants), "groups": samples}


def stress_test(exit_week, stage_weeks):
    """Hold observed outcomes fixed and create unrelated invitations at entry.

    An invited worker receives artificial completion only when still employed
    at the end of the designated week. The label cannot affect the fixed data.
    """
    rng = np.random.default_rng(SEED)
    invites = rng.random((REPETITIONS, exit_week.size)) < 0.5
    departures = exit_week <= END_WEEK
    results = []
    for week in stage_weeks:
        still_working = exit_week > week
        completed = invites & still_working
        naive = ((completed & departures).sum(axis=1) / completed.sum(axis=1)
                 - ((~completed) & departures).sum(axis=1) / (~completed).sum(axis=1))
        comparison = (~invites) & still_working
        conditional = ((completed & departures).sum(axis=1) / completed.sum(axis=1)
                       - (comparison & departures).sum(axis=1) / comparison.sum(axis=1))
        if not (np.isfinite(naive).all() and np.isfinite(conditional).all()):
            raise ValueError("An artificial group was empty")
        results.append({"stage_week": week, "already_departed": int((~still_working).sum()),
                        "working_at_measurement": int(still_working.sum()),
                        "naive_difference_q025_median_q975": np.quantile(naive, [.025, .5, .975]).tolist(),
                        "conditional_difference_q025_median_q975": np.quantile(conditional, [.025, .5, .975]).tolist()})
    return {"repetitions": REPETITIONS, "seed": SEED, "outcome_end_week": END_WEEK, "stages": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local copy of the original WFH.zip")
    args = parser.parse_args()
    exit_week, samples = ctrip_followup(args.archive)
    result = {"bank_aggregate_reanalysis": bank_reanalysis(), "ctrip_weekly_data": samples,
              "simulated_completion_on_observed_departure_dates": stress_test(exit_week, (4, 8, 12))}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
