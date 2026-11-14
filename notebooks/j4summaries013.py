"""Scientific exports from strictly merged D4 records.

Requires mc_truth.csv with explicit validation flags and summary_config.json.
Never substitutes estimated values for missing truth.
"""
import ast
import gzip
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from j4audit015 import (
    check_summary_outputs, oos_inventory, smoke_mode
)

from j4shards013 import (
    encoded, file_hash, hash_value, publish, scientific_identity
)

ROOT = Path(os.environ["PAPER_ROOT"])
PRIOR = ROOT / "prior_outputs"
OUT = ROOT / "outputs"
YEARS = np.arange(2005, 2026)
TARGETS = [
    f"{u}:{name}"
    for u in (1/3, 1.)
    for name in ("g_A", "g_B", "g_C", "g_D")
] + [f"PR:{name}" for name in ("g_A", "g_B", "g_C", "g_D")]
PROFILE_TARGETS = {
    f"{1/3}:g_A", "1.0:g_A", "PR:g_A"
}


def d5_truth_allowed(scenario, target):
    return (
        scenario in {"S4", "S4-BIC", "S4-sel"}
        and target in {"PR:g_B", "PR:g_C"}
    )


def check_postprocessing_identity(identity):
    """Keep shard identity; audit postprocessing separately.

    Supply byte-for-byte production j4extra013.py as the prior input
    j4extra013.production.py. Only truth_export may differ in the current file.
    """
    current = scientific_identity()
    if identity == current:
        return current
    postprocessing = {"j4merge013.py", "j4summaries013.py", "j4extra013.py"}
    if set(identity) != set(current) or set(identity["code"]) != set(current["code"]):
        raise ValueError("Identity schema mismatch")
    if any(identity[k] != current[k] for k in current if k != "code"):
        raise ValueError("Data/software/design identity mismatch")
    if any(
        identity["code"][name] != digest
        for name, digest in current["code"].items()
        if name not in postprocessing
    ):
        raise ValueError("Shard-producing code identity mismatch")
    frozen = PRIOR / "j4extra013.production.py"
    if file_hash(frozen) != identity["code"]["j4extra013.py"]:
        raise ValueError("Frozen production extra-module hash mismatch")

    def shard_code(path):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [
            node for node in tree.body
            if not (
                isinstance(node, ast.FunctionDef)
                and node.name == "truth_export"
            )
        ]
        return ast.dump(tree, include_attributes=False)

    if shard_code(frozen) != shard_code(Path(__file__).with_name("j4extra013.py")):
        raise ValueError("Shard-producing extra-module code changed")
    return current


def csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if len(frame.columns) == 0:
        raise ValueError(f"Refusing headerless output: {name}")
    publish(name, frame.to_csv(index=False).encode(), "stage13 scientific export")
    return frame


def interval_items(result):
    for target, item in result["intervals"].items():
        yield target, item
    for target, item in result["ratios"].items():
        yield "PR:" + target, item


def interval_row(item, method):
    estimate = item.get("estimate")
    if method == "profile":
        record = item.get("profile")
        if record is None:
            if item.get("status") == "boundary_undefined":
                return estimate, None, None, "boundary_undefined", False
            return estimate, None, None, "not_attempted", False
        status = record.get("status", "ok")
        return (
            estimate, record.get("lower"), record.get("upper"), status,
            status == "ok" and record.get("coverage_eligible", True)
        )
    if method.endswith("probability_wald"):
        lower, upper = item.get("wald_probability", [None, None])
        ok = lower is not None and upper is not None
        return (
            estimate, lower, upper,
            "ok" if ok else item.get("status", "unavailable"), ok
        )
    status = item.get("status", "ok")
    return (
        estimate, item.get("lower"), item.get("upper"), status,
        status == "ok" and item.get("coverage_eligible", True)
    )


def method_name(target, probability=False):
    if probability:
        return "probability_wald"
    return "log_wald" if target.startswith("PR:") else "logit_wald"


def finite(value):
    return value is not None and np.isfinite(value)


def mc_exports(stages, truth):
    required = {"scenario", "N", "target", "truth", "truth_se", "validated"}
    if not required.issubset(truth.columns):
        raise ValueError(f"mc_truth.csv requires {sorted(required)}")
    if truth.duplicated(["scenario", "N", "target"]).any():
        raise ValueError("Duplicate truth keys")
    if not pd.api.types.is_bool_dtype(truth.validated):
        raise TypeError("truth.validated must contain boolean values")
    unexpected = [
        (r.scenario, r.N, r.target)
        for r in truth.itertuples(index=False)
        if not r.validated and not d5_truth_allowed(r.scenario, r.target)
    ]
    if not smoke_mode() and unexpected:
        raise ValueError(f"Unvalidated truth outside D5 allowlist: {unexpected}")
    if not np.isfinite(truth[["truth", "truth_se"]].to_numpy()).all():
        raise ValueError("Nonfinite truth")
    if (truth.truth_se < 0).any():
        raise ValueError("Negative truth SE")
    truths = truth.set_index(["scenario", "N", "target"])

    rows = []

    def add(unit, stage, target, method, item=None, bounds=None,
            status=None, attempted=False):
        scenario, n, replicate = unit[1:]
        key = (scenario, n, target)
        if key not in truths.index:
            raise ValueError(f"Missing truth: {key}")
        t = truths.loc[key]
        estimate, lower, upper, target_status, eligible = (
            interval_row(item, method) if item is not None
            else (None, None, None, status or "unit_failed", False)
        )
        if bounds is not None:
            lower, upper = bounds
            target_status = status
            eligible = status == "ok"
        eligible = bool(
            eligible and finite(lower) and finite(upper)
            and lower <= upper
        )
        if target_status == "ok" and not eligible:
            raise ValueError(f"Malformed successful interval: {unit}, {target}")
        estimate_ok = finite(estimate)
        true = float(t.truth)
        validated = bool(t.validated)
        error = estimate - true if validated and estimate_ok else np.nan
        width = np.nan
        if eligible:
            if target.startswith("PR:"):
                if lower > 0 and upper > 0:
                    width = np.log(upper) - np.log(lower)
            elif 0 < lower <= upper < 1:
                width = (
                    np.log(upper / (1-upper))
                    - np.log(lower / (1-lower))
                )
        rows.append(dict(
            stage=stage, scenario=scenario, N=n, replicate=replicate,
            target=target, method=method, scheduled=1,
            unit_executed=int(
                record["status"] not in (
                    "excluded_selection_failed", "skipped_budget"
                )
            ),
            prerequisite_ok=int(completed),
            interval_evaluated=int(
                completed and (
                    (
                        method == "profile"
                        and item is not None
                        and "profile" in item
                        and item["profile"].get("status")
                            != "boundary_undefined"
                    )
                    or method == "bootstrap_percentile"
                    or (
                        method != "profile"
                        and method != "bootstrap_percentile"
                        and item is not None
                        and item.get("status") != "boundary_undefined"
                    )
                )
            ),
            status=(
                target_status if validated else
                "truth_not_validated" if d5_truth_allowed(scenario, target)
                else "smoke_truth_not_validated"
            ),
            interval_status=target_status,
            truth_validated=validated,
            truth_not_validated=int(not validated),
            failed=int(
                target_status not in ("ok", "boundary_undefined")
            ),
            boundary=int(target_status == "boundary_undefined"),
            eligible=int(eligible), estimate_eligible=int(estimate_ok),
            truth=true, truth_se=float(t.truth_se), estimate=estimate,
            lower=lower, upper=upper,
            covered=(
                float(lower <= true <= upper)
                if validated and eligible else np.nan
            ),
            error=error, squared_error=error*error,
            relative_error=error/true if estimate_ok and true != 0 else np.nan,
            transformed_width=width
        ))

    for stage in ("05a_mc_main", "05b_mc_intervals", "05c_mc_selection"):
        for record in stages[stage]:
            unit = record["unit"]
            kind = unit[0]
            completed = record["status"] == "completed"
            items = (
                dict(interval_items(record["value"]["result"]))
                if completed and kind != "B" else {}
            )
            if kind in ("M", "C"):
                for target in TARGETS:
                    item = items.get(target)
                    if completed and item is None:
                        raise ValueError(f"Missing Wald target: {unit}, {target}")
                    for probability in (False, True):
                        add(
                            unit, stage, target,
                            method_name(target, probability),
                            item=item, status=record["status"],
                            attempted=True
                        )
                if unit[1] in ("S4", "S4-BIC", "S4-sel"):
                    sandwich = {}
                    if completed:
                        result = record["value"]["result"]
                        if "sandwich" not in result:
                            raise ValueError(
                                f"Completed S4 unit lacks sandwich: {unit}"
                            )
                        sandwich = dict(interval_items(result["sandwich"]))
                        if set(sandwich) != set(TARGETS):
                            raise ValueError(
                                f"Incomplete sandwich targets: {unit}"
                            )
                    for target in TARGETS:
                        add(
                            unit, stage, target,
                            "sandwich_" + method_name(target),
                            item=sandwich.get(target),
                            status=record["status"],
                            attempted=True,
                        )
            elif kind == "P":
                for target in sorted(PROFILE_TARGETS):
                    item = items.get(target)
                    if completed and item is None:
                        raise ValueError(f"Missing profile target: {unit}")
                    attempted = bool(
                        completed and item is not None and "profile" in item
                    )
                    add(
                        unit, stage, target, "profile", item=item,
                        status=record["status"], attempted=attempted
                    )
            elif kind == "B":
                value = record["value"] if completed else None
                complete_b = bool(
                    value is not None and value["B_requested"] == 199
                    and value["B_success"] == 199
                    and value["percentile"] is not None
                )
                if complete_b and value["target_order"] != TARGETS:
                    raise ValueError("Unexpected bootstrap target order")
                # Point estimates are the matching original-sample Wald fits.
                original = {
                    tuple(r["unit"][1:]): r for r in stages["05a_mc_main"]
                }.get(tuple(unit[1:]))
                original_items = (
                    dict(interval_items(original["value"]["result"]))
                    if original and original["status"] == "completed" else {}
                )
                for i, target in enumerate(TARGETS):
                    bounds = (
                        [value["percentile"][0][i],
                         value["percentile"][1][i]]
                        if complete_b else [None, None]
                    )
                    add(
                        unit, stage, target, "bootstrap_percentile",
                        item=original_items.get(target), bounds=bounds,
                        status="ok" if complete_b else "bootstrap_failed",
                        attempted=completed
                    )

    detailed = pd.DataFrame(rows)
    invalid_status = detailed.status.eq("truth_not_validated")
    allowed_status = (
        detailed.scenario.isin(["S4", "S4-BIC", "S4-sel"])
        & detailed.target.isin(["PR:g_B", "PR:g_C"])
    )
    if (invalid_status & ~allowed_status).any():
        raise ValueError("truth_not_validated status outside D5 allowlist")
    detailed = csv("mc_results.csv", detailed)
    summaries = []
    keys = ["stage", "scenario", "N", "method", "target"]
    for key, group in detailed.groupby(keys, dropna=False, sort=True):
        eligible = group.loc[group.eligible == 1]
        estimates = group.loc[group.estimate_eligible == 1]
        validated = bool(group.truth_validated.all())
        coverage = eligible.covered.mean() if validated else np.nan
        n_eligible = len(eligible)
        truth_se = float(group.truth_se.iloc[0])
        # Worst required planned coverage precision is R=1000.
        truth_limit = 0.1*np.sqrt(0.95*0.05/1000)
        if (
            not smoke_mode()
            and key[1] in ("S4", "S4-BIC", "S4-sel")
            and validated and truth_se >= truth_limit
        ):
            raise ValueError(f"S4 truth precision inadequate: {key}")
        summaries.append(dict(
            **dict(zip(keys, key)),
            status=(
                "ok" if validated else
                "truth_not_validated" if d5_truth_allowed(key[1], key[-1])
                else "smoke_truth_not_validated"
            ),
            truth_validated=validated,
            truth_not_validated=int(group.truth_not_validated.sum()),
            scheduled=len(group),
            unit_executed=int(group.unit_executed.sum()),
            prerequisite_ok=int(group.prerequisite_ok.sum()),
            interval_evaluated=int(group.interval_evaluated.sum()),
            failed=int(group.failed.sum()),
            boundary=int(group.boundary.sum()),
            eligible=n_eligible,
            estimate_eligible=len(estimates),
            coverage=coverage,
            coverage_mcse=(
                np.sqrt(coverage*(1-coverage)/n_eligible)
                if n_eligible else np.nan
            ),
            bias=estimates.error.mean(),
            relative_bias=estimates.relative_error.mean(),
            rmse=np.sqrt(estimates.squared_error.mean()),
            median_transformed_width=eligible.transformed_width.median(),
            width_scale="log" if key[-1].startswith("PR:") else "logit",
            truth=float(group.truth.iloc[0]), truth_se=truth_se
        ))
    csv("mc_summary.csv", summaries)

    selections = []
    for stage in ("05a_mc_main", "05c_mc_selection"):
        for record in stages[stage]:
            unit = record["unit"]
            if not (
                unit[2] == 50 and
                (unit[1] in ("S2-sel", "S4-sel")
                 or (unit[1] == "S4-BIC" and unit[3] < 500))
            ):
                continue
            model = (
                record["value"]["model"]
                if record["status"] == "completed" else {}
            )
            selections.append(dict(
                stage=stage, scenario=unit[1], N=unit[2],
                replicate=unit[3], status=record["status"], **model
            ))
    csv("mc_selection.csv", selections)


def draw_years(random, block_length):
    if block_length == 1:
        return random.integers(0, 21, size=21)
    # Non-circular, overlapping consecutive blocks; truncate to 21.
    starts = random.integers(0, 21-block_length+1, size=7)
    return np.concatenate([
        np.arange(start, start+block_length) for start in starts
    ])[:21]


def resample_means(frame, columns, block_length, seed):
    sums = (
        frame.groupby("year")[columns].sum()
        .reindex(YEARS, fill_value=0).to_numpy(dtype=float)
    )
    counts = (
        frame.groupby("year").size()
        .reindex(YEARS, fill_value=0).to_numpy(dtype=float)
    )
    random = np.random.default_rng(np.random.SeedSequence(seed))
    values = []
    for _ in range(999):
        indices = draw_years(random, block_length)
        denominator = counts[indices].sum()
        if denominator == 0:
            raise ValueError("Empty resampled year-block sample")
        values.append(sums[indices].sum(axis=0)/denominator)
    return np.asarray(values)


def oos_exports(stages, config):
    forecasts, selections, exclusions = oos_inventory(stages, csv)
    frame = pd.DataFrame(forecasts)
    if frame.empty:
        raise ValueError("No scored OOS forecasts")
    keys = ["station", "year", "statistic", "model"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate scored forecast")
    csv("model_selection.csv", selections)
    csv("oos_exclusions.csv", exclusions or [
        dict(station=None, reason="none", status="none")
    ])
    csv("oos_rps.csv", frame.drop(columns=["pit_mass", "central_sets"]))
    csv(
        "oos_frozen_trend.csv",
        frame.loc[frame.model == "frozen_trend"].drop(
            columns=["pit_mass", "central_sets"]
        )
    )

    pairs, comparisons = [], []
    pair_keys = ["station", "year", "statistic"]
    for reference in ("R1", "R2", "R3"):
        model = frame.loc[frame.model == "model", pair_keys + ["rps"]]
        ref = frame.loc[frame.model == reference, pair_keys + ["rps"]]
        paired = model.merge(
            ref, on=pair_keys, validate="one_to_one", suffixes=("_model", "_ref")
        )
        paired["reference"] = reference
        paired["difference"] = paired.rps_model-paired.rps_ref
        pairs.extend(paired.to_dict("records"))
        for statistic, group in paired.groupby("statistic", sort=True):
            mean_difference = float(group.difference.mean())
            mean_ref = float(group.rps_ref.mean())
            for length in (1, 3):
                draws = resample_means(
                    group, ["difference", "rps_ref"], length,
                    [20261105, 1201, ("W", "R", "S").index(statistic),
                     ("R1", "R2", "R3").index(reference), length]
                )
                difference_ci = np.quantile(draws[:, 0], [.025, .975])
                skill = (
                    1-float(group.rps_model.mean())/mean_ref
                    if mean_ref > 0 else np.nan
                )
                if np.any(draws[:, 1] <= 0):
                    raise ValueError("Undefined bootstrap relative RPS skill")
                skill_draws = -draws[:, 0]/draws[:, 1]
                skill_ci = np.quantile(skill_draws, [.025, .975])
                comparisons.append(dict(
                    statistic=statistic, reference=reference,
                    block_length=length, B=999,
                    n_pairs=len(group), n_years=group.year.nunique(),
                    mean_difference=mean_difference,
                    difference_lower=difference_ci[0],
                    difference_upper=difference_ci[1],
                    relative_skill=skill,
                    skill_lower=skill_ci[0], skill_upper=skill_ci[1]
                ))
    pair_frame = pd.DataFrame(pairs)
    comparison_frame = pd.DataFrame(comparisons)
    # Repeat comparison intervals on each paired row, as requested for A11.
    csv(
        "oos_rps_paired.csv",
        pair_frame.merge(
            comparison_frame, on=["statistic", "reference"],
            validate="many_to_many"
        )
    )
    csv("oos_rps_comparison.csv", comparison_frame)

    # oos_inventory omits observed; recover it from the stored diagnostics
    # without changing the inventory helper or the existing export schemas.
    diagnostics_by_key = {
        (record["unit"][1], int(forecast["year"]),
         forecast["statistic"], forecast["model"]): forecast["diagnostics"]
        for record in stages["06_fit_oos"]
        if record["status"] == "completed"
        for forecast in record["value"]["forecasts"]
        if forecast["diagnostics"] is not None
    }
    pit_rows, bands, set_rows, coverage = [], [], [], []
    zero_mass_counts = []
    for (model, statistic), group in frame.groupby(
        ["model", "statistic"], sort=True
    ):
        mass = np.asarray(group.pit_mass.tolist(), dtype=float)
        if mass.shape != (len(group), 10):
            raise ValueError("Invalid PIT dimensions")
        zero_mass = np.all(mass == 0, axis=1)
        n_upper, n_lower = 0, 0
        # endpoint PIT mass for extreme misses only.
        # Work on the local array; never modify stored forecast diagnostics.
        for position in np.flatnonzero(zero_mass):
            row = group.iloc[position]
            key = (row["station"], int(row["year"]), statistic, model)
            observed = diagnostics_by_key[key]["observed"]
            central = row["central_sets"]["0.95"]
            if observed > central["upper"]:
                mass[position, -1] = 1.
                n_upper += 1
            elif observed < central["lower"]:
                mass[position, 0] = 1.
                n_lower += 1
            else:
                raise ValueError(
                    f"All-zero PIT mass inside 95% central set: {key}"
                )
        if not np.allclose(mass.sum(axis=1), 1, atol=1e-10, rtol=0):
            raise ValueError("Invalid PIT mass")
        zero_mass_counts.append(dict(
            model=model, statistic=statistic, n_forecasts=len(group),
            n_zero_mass_upper=n_upper, n_zero_mass_lower=n_lower
        ))
        h = mass.mean(axis=0)
        work = group[["year"]].copy()
        columns = [f"b{i}" for i in range(10)]
        work[columns] = mass
        for i, value in enumerate(h):
            pit_rows.append(dict(
                model=model, statistic=statistic, bin=i,
                lower=i/10, upper=(i+1)/10, share=value, n=len(group)
            ))
        for length in (1, 3):
            draws = resample_means(
                work, columns, length,
                [20261105, 1202,
                 ("model", "frozen_trend", "R1", "R2", "R3").index(model),
                 ("W", "R", "S").index(statistic), length]
            )
            centered = draws-h
            maxima = np.max(np.abs(centered), axis=1)
            critical = float(np.quantile(maxima, .95))
            observed = float(np.max(np.abs(h-.1)))
            lower, upper = .1 + np.quantile(centered, [.025, .975], axis=0)
            for i in range(10):
                bands.append(dict(
                    model=model, statistic=statistic, bin=i,
                    block_length=length, B=999, share=h[i],
                    pointwise_lower=lower[i], pointwise_upper=upper[i],
                    simultaneous_lower=.1-critical,
                    simultaneous_upper=.1+critical,
                    M=observed, critical=critical,
                    result=(
                        "no detected miscalibration" if observed <= critical
                        else "miscalibration detected"
                    )
                ))
        for row in group.to_dict("records"):
            for level, central in row["central_sets"].items():
                set_rows.append(dict(
                    station=row["station"], year=row["year"],
                    model=model, statistic=statistic, level=float(level),
                    set_definition=config["central_set_definition"],
                    **central
                ))
    sets = csv("oos_sets.csv", set_rows)
    for key, group in sets.groupby(["model", "statistic", "level"]):
        observed = float(group.contains.mean())
        probability = float(group.probability.mean())
        coverage.append(dict(
            model=key[0], statistic=key[1], level=key[2],
            n=len(group), observed_membership=observed,
            mean_forecast_probability=probability,
            discrepancy=observed-probability,
            within_five_points=abs(observed-probability) <= .05,
            set_definition=config["central_set_definition"]
        ))
    csv("oos_pit_zero_mass_counts.csv", zero_mass_counts)
    csv("oos_pit.csv", pit_rows)
    csv("oos_pit_bands.csv", bands)
    csv("oos_coverage.csv", coverage)


def application_exports(stages, config):
    probabilities, ratios, pmfs, tails, designs = [], [], [], [], []
    for record in stages["07_application"]:
        station = record["unit"][1]
        if record["status"] != "completed":
            continue
        value = record["value"]
        result = value["result"]
        for target, item in interval_items(result):
            for method in (
                method_name(target), "probability_wald",
                *(("profile",) if target in PROFILE_TARGETS else ())
            ):
                estimate, lower, upper, status, eligible = interval_row(
                    item, method
                )
                row = dict(
                    station=station, target=target, method=method,
                    estimate=estimate, lower=lower, upper=upper,
                    status=status, interval_eligible=bool(eligible),
                    conditional_on_selected_model=True
                )
                (ratios if target.startswith("PR:") else probabilities).append(row)
        for key, values in result.get("pmfs", {}).items():
            u, statistic = key.split(":")
            for outcome, probability in enumerate(values):
                pmfs.append(dict(
                    station=station, u=float(u), statistic=statistic,
                    outcome=outcome, probability=probability
                ))
        for statistic, values in result["tail_observed_2025"].items():
            if "status" in values:
                tails.append(dict(
                    station=station, statistic=statistic,
                    status=values["status"], u=None, probability=None
                ))
            else:
                for u, probability in values.items():
                    tails.append(dict(
                        station=station, statistic=statistic, status="ok",
                        u=float(u), probability=probability
                    ))
        for target, item in interval_items(result):
            designs.append(dict(
                station=station, target=target,
                design_eigen_min=result["design_eigen_min"],
                gradient_norm=item.get("gradient_norm"),
                complete_common_transitions=result["complete_common_transitions"],
                dropped_transitions=result["dropped_transitions"]
            ))
    csv("probabilities.csv", probabilities)
    ratio_frame = csv("ratios.csv", ratios)
    csv("pmf_showcase.csv", pmfs)
    csv("tail_prob_2025.csv", tails)
    csv("design_eigen.csv", designs)

    network = []
    for method in (method_name("PR:g_A"), "probability_wald", "profile"):
        group = ratio_frame.loc[
            (ratio_frame.target == "PR:g_A")
            & (ratio_frame.method == method)
        ]
        estimates = group.loc[group.estimate.notna(), "estimate"]
        intervals = group.loc[
            group.interval_eligible
            & group.lower.notna() & group.upper.notna()
        ]
        network.append(dict(
            target="PR:g_A", method=method,
            scheduled_stations=len(stages["07_application"]),
            estimate_stations=len(estimates),
            interval_stations=len(intervals),
            median=estimates.median(),
            q25=estimates.quantile(.25), q75=estimates.quantile(.75),
            iqr=estimates.quantile(.75)-estimates.quantile(.25),
            share_excluding_one=(
                ((intervals.lower > 1) | (intervals.upper < 1)).mean()
            ),
            stations_without_eligible_interval=(
                len(stages["07_application"])-len(intervals)
            ),
            denominator="stations_with_eligible_interval",
            descriptive=True
        ))
    csv("network_pr.csv", network)


def main():
    config = json.loads((PRIOR / "summary_config.json").read_text())
    required = {
        "central_set_definition": "minimum_cardinality_consecutive_about_median",
        "moving_block_definition": "noncircular_overlapping_truncate_21",
        "rps_skill_definition": "one_minus_ratio_of_pooled_mean_scores",
        "network_denominator": "stations_with_eligible_interval",
    }
    # Explicit decisions are inputs: no silent resolution of plan ambiguities.
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f"Resolve summary convention: {key}={value!r}")
    with gzip.open(PRIOR / "study_units_merged.json.gz", "rt") as stream:
        merged = json.load(stream)
    if merged["profile_reps"] != 75:
        raise ValueError("Not D4")
    postprocessing_identity = check_postprocessing_identity(merged["identity"])
    stages = merged["stages"]
    # D4: failed units remain scheduled; missing units are errors.
    if not smoke_mode():
        from j4shards013 import expected_units
        for stage, records in stages.items():
            wanted = {
                tuple(unit) for unit in expected_units(stage, 75)
            }
            got = [tuple(record["unit"]) for record in records]
            if len(got) != len(set(got)) or set(got) != wanted:
                raise ValueError(
                    f"D4 summary unit inventory mismatch: {stage}"
                )
    truth = pd.read_csv(PRIOR / "mc_truth.csv")
    mc_exports(stages, truth)
    oos_exports(stages, config)
    application_exports(stages, config)

    from j4extra013 import extra_exports
    extra_exports(stages, config)
    missing = check_summary_outputs(OUT, stages)
    report = dict(
        D3=True, D4=True,
        profile_reps=75, bootstrap_reps=50, bootstrap_B=199,
        summary_exports_complete=not missing,
        smoke_only=smoke_mode(),
        truth_precision_validated=bool(truth.validated.all()),
        section11_complete=(
            not missing and not smoke_mode() and bool(truth.validated.all())
        ),
        unresolved_outputs=missing,
        conventions=config,
        merged_input_sha256=file_hash(PRIOR / "study_units_merged.json.gz"),
        truth_input_sha256=file_hash(PRIOR / "mc_truth.csv")
    )
    publish(
        "summary_report.json", encoded(report),
        "Summary completion and explicit remaining A11 outputs"
    )
    if missing:
        print("SUMMARY_SCHEMA_FAILURES", missing, flush=True)
        raise ValueError("Required summary files/schema checks failed")
    files = {
        p.name: file_hash(p) for p in OUT.iterdir()
        if p.is_file() and p.name not in ("manifest.json", "MANIFEST.md")
    }
    publish(
        "manifest.json",
        encoded(dict(
            files=files, identity=merged["identity"],
            postprocessing_identity=postprocessing_identity,
            code_commit=config["code_commit"],
            data_version=config["data_version"],
            configuration_sha256=hash_value(config)
        )),
        "Output hashes and supplied code/data provenance"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
