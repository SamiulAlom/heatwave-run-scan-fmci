"""stage15 forecast accounting, schema checks and isolated smoke controls."""
import json
import os
from pathlib import Path

import pandas as pd

MODE_ENV = "J4_STAGE15_SMOKE"


def smoke_mode():
    value = os.environ.get(MODE_ENV, "0")
    if value not in ("0", "1"):
        raise ValueError(f"Invalid {MODE_ENV}")
    return value == "1"


def smoke_plan(root):
    path = Path(root) / "data/smoke015.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if cfg.get("smoke_only") is not True:
        raise ValueError("Smoke configuration must declare smoke_only=true")
    if cfg.get("workers") != 2:
        raise ValueError("Smoke requires exactly two workers")
    if cfg.get("truth_trajectories_per_year") != 100000:
        raise ValueError("Unexpected reduced smoke truth size")
    return cfg


def configure_shards(module):
    """An explicit identity prevents smoke shards entering production."""
    original_identity = module.scientific_identity

    def identity():
        result = original_identity()
        result["execution_design"] = (
            dict(mode="smoke015", plan=smoke_plan(module.ROOT))
            if smoke_mode()
            else dict(mode="production")
        )
        return result

    module.scientific_identity = identity
    if not smoke_mode():
        return

    plan = smoke_plan(module.ROOT)
    schedules = plan["units"]
    required = {
        "05a_mc_main", "05b_mc_intervals", "05c_mc_selection",
        "05d_mc_truth", "06_fit_oos", "07_application", "07b_sensitivity"
    }
    if set(schedules) != required:
        raise ValueError("Incomplete smoke stage schedule")

    for stage in required:
        module.COUNTS[stage] = 1

    original_units = module.units

    def units(stage, profile_reps=75):
        if stage in schedules:
            return [tuple(unit) for unit in schedules[stage]]
        return original_units(stage, profile_reps)

    def control(stage):
        if stage not in schedules:
            raise ValueError("Stage outside smoke schedule")
        return dict(
            stage=stage,
            SHARD_INDEX=0,
            SHARD_COUNT=1,
            profile_reps=75,
            budget_seconds=plan["stage_budget_seconds"],
        )

    module.units = units
    module.control = control


def normalize_oos(value, series, observed):
    """Complete the scheduled 21 x 3 x 5 forecast inventory.

    Placeholder rows describe excluded forecasts. They contain no invented
    prediction or score. Existing computed predictions are retained.
    """
    models = ("model", "frozen_trend", "R1", "R2", "R3")
    statistics = ("W", "R", "S")
    existing = {}
    for forecast in value["forecasts"]:
        key = (
            int(forecast["year"]),
            forecast["statistic"],
            forecast["model"],
        )
        if key in existing:
            raise ValueError(f"Duplicate raw forecast: {key}")
        existing[key] = dict(forecast)

    initial_errors = {}
    for exclusion in value["exclusions"]:
        key = (int(exclusion["year"]), exclusion["model"])
        if key in initial_errors:
            raise ValueError(f"Duplicate initial-history exclusion: {key}")
        initial_errors[key] = exclusion["reason"]

    rows, exclusions = [], []
    for year in range(2005, 2026):
        sub = series.loc[f"{year}-01-01":f"{year}-12-31"]
        missing_days = int(sub.isna().sum())
        for statistic in statistics:
            observed_value = observed(series, year, statistic)
            for model in models:
                key = (year, statistic, model)
                row = existing.pop(key, None)
                reason = None
                if row is None:
                    reason = initial_errors.get((year, model))
                    if reason is None:
                        raise ValueError(
                            f"Forecast absent without initial exclusion: {key}"
                        )
                    row = dict(
                        year=year, statistic=statistic, model=model,
                        diagnostics=None, pmf=None,
                        usable=missing_days <= 10,
                    )
                    exclusion_kind = "initial_history_unavailable"
                elif row["diagnostics"] is not None:
                    exclusion_kind = None
                    if missing_days > 10 or observed_value is None:
                        raise ValueError(f"Scored an ineligible window: {key}")
                elif missing_days > 10:
                    exclusion_kind = "unusable_year"
                    reason = "more_than_10_missing_days_in_calendar_year"
                elif observed_value is None:
                    exclusion_kind = "missing_observation_window"
                    reason = "statistic_window_contains_missing_observations"
                else:
                    raise ValueError(
                        f"Unscored forecast has no exclusion reason: {key}"
                    )

                row.update(
                    scoring_status="scored" if reason is None else "excluded",
                    exclusion_kind=exclusion_kind,
                    exclusion_reason=reason,
                    missing_days_year=missing_days,
                )
                if reason is not None:
                    exclusions.append(dict(
                        year=year, statistic=statistic, model=model,
                        status="excluded", exclusion_kind=exclusion_kind,
                        reason=reason,
                    ))
                rows.append(row)

    if existing:
        raise ValueError(f"Unexpected OOS forecasts: {sorted(existing)}")
    value["forecasts"] = rows
    value["exclusions"] = exclusions
    return value


def oos_inventory(stages, csv):
    """Export all scheduled forecasts before computing scored-only summaries."""
    inventory, scored, selections = [], [], []
    models = ("model", "frozen_trend", "R1", "R2", "R3")

    for record in stages["06_fit_oos"]:
        station = record["unit"][1]
        if record["status"] != "completed":
            for year in range(2005, 2026):
                for statistic in ("W", "R", "S"):
                    for model in models:
                        inventory.append(dict(
                            station=station, year=year, statistic=statistic,
                            model=model, scoring_status="excluded",
                            exclusion_kind="unit_failed",
                            reason=record.get("message", record["status"]),
                            unit_status=record["status"],
                        ))
            continue

        value = record["value"]
        selections.append(dict(station=station, **value["model"]))
        expected = {
            (year, statistic, model)
            for year in range(2005, 2026)
            for statistic in ("W", "R", "S")
            for model in models
        }
        seen = set()
        for forecast in value["forecasts"]:
            key = (
                int(forecast["year"]),
                forecast["statistic"],
                forecast["model"],
            )
            if key not in expected or key in seen:
                raise ValueError(f"Unexpected/duplicate forecast: {station}, {key}")
            seen.add(key)
            diag = forecast["diagnostics"]
            status = forecast.get("scoring_status")
            reason = forecast.get("exclusion_reason")
            if status not in ("scored", "excluded"):
                raise ValueError(f"Missing scoring status: {station}, {key}")
            if (status == "scored") != (diag is not None):
                raise ValueError(f"Score/status conflict: {station}, {key}")
            if status == "excluded" and not reason:
                raise ValueError(f"Missing exclusion reason: {station}, {key}")

            row = dict(
                station=station, year=key[0], statistic=key[1], model=key[2],
                scoring_status=status,
                exclusion_kind=forecast.get("exclusion_kind"),
                reason=reason, unit_status=record["status"],
            )
            inventory.append(row)
            if diag is not None:
                scored.append(dict(
                    station=station, year=key[0], statistic=key[1], model=key[2],
                    rps=diag["rps"], pit_mass=diag["pit_mass"],
                    central_sets=diag["central_sets"],
                ))
        if seen != expected:
            raise ValueError(f"Incomplete forecast inventory: {station}")

    frame = pd.DataFrame(inventory)
    keys = ["station", "year", "statistic", "model"]
    if frame.empty or frame.duplicated(keys).any():
        raise ValueError("Empty or duplicated OOS inventory")
    csv("oos_inventory.csv", frame)

    counts = []
    for keys_used in (
        ["station", "statistic", "model"],
        ["station", "statistic"],
    ):
        for key, group in frame.groupby(keys_used, sort=True):
            if not isinstance(key, tuple):
                key = (key,)
            row = dict(zip(keys_used, key))
            row.setdefault("model", "ALL_MODELS")
            n_scored = int(group.scoring_status.eq("scored").sum())
            n_excluded = int(group.scoring_status.eq("excluded").sum())
            expected_count = 21 if len(keys_used) == 3 else 105
            if (
                len(group) != expected_count
                or n_scored + n_excluded != expected_count
            ):
                raise ValueError(f"OOS denominator mismatch: {row}")
            counts.append(dict(
                **row, scheduled=expected_count,
                scored=n_scored, excluded=n_excluded,
            ))
    csv("oos_score_counts.csv", counts)
    exclusions = frame.loc[
        frame.scoring_status.eq("excluded")
    ].rename(columns={"scoring_status": "status"}).to_dict("records")
    return scored, selections, exclusions


def check_files(directory, schemas):
    failures = []
    directory = Path(directory)
    for name, required in schemas.items():
        path = directory / name
        if not path.is_file():
            failures.append(f"{name}:missing")
            continue
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            failures.append(f"{name}:unreadable:{exc}")
            continue
        absent = set(required) - set(frame.columns)
        if absent:
            failures.append(f"{name}:missing_columns:{sorted(absent)}")
    return failures


def check_summary_outputs(directory, stages):
    schemas = {
        "mc_results.csv": {
            "stage", "scenario", "N", "replicate", "method", "target",
            "scheduled", "unit_executed", "prerequisite_ok",
            "interval_evaluated", "status", "eligible"
        },
        "mc_summary.csv": {
            "stage", "scenario", "N", "method", "target",
            "scheduled", "unit_executed", "prerequisite_ok",
            "interval_evaluated", "failed", "boundary", "eligible"
        },
        "mc_selection.csv": {"stage", "scenario", "replicate", "status"},
        "mc_width_status.csv": {
            "scheduled", "width_available", "width_missing"
        },
        "model_selection.csv": {"station", "m", "K", "interaction"},
        "oos_inventory.csv": {
            "station", "year", "statistic", "model",
            "scoring_status", "exclusion_kind", "reason"
        },
        "oos_score_counts.csv": {
            "station", "statistic", "model", "scheduled", "scored", "excluded"
        },
        "oos_exclusions.csv": {"station", "reason", "status"},
        "oos_rps.csv": {"station", "year", "statistic", "model", "rps"},
        "oos_frozen_trend.csv": {
            "station", "year", "statistic", "model", "rps"
        },
        "oos_rps_paired.csv": {
            "station", "year", "statistic", "reference", "difference"
        },
        "oos_rps_comparison.csv": {
            "statistic", "reference", "block_length", "n_pairs"
        },
        "oos_sets.csv": {
            "station", "year", "statistic", "model", "level",
            "lower", "upper", "probability", "contains"
        },
        "oos_pit.csv": {"model", "statistic", "bin", "share", "n"},
        "oos_pit_bands.csv": {
            "model", "statistic", "bin", "block_length", "result"
        },
        "oos_coverage.csv": {
            "model", "statistic", "level", "n", "observed_membership"
        },
        "probabilities.csv": {"station", "target", "method", "status"},
        "ratios.csv": {"station", "target", "method", "status"},
        "pmf_showcase.csv": {
            "station", "u", "statistic", "outcome", "probability"
        },
        "tail_prob_2025.csv": {"station", "statistic", "status"},
        "design_eigen.csv": {"station", "target", "design_eigen_min"},
        "network_pr.csv": {
            "target", "method", "scheduled_stations",
            "interval_stations", "stations_without_eligible_interval"
        },
        "annual_pearson_components.csv": {
            "stage", "station", "year", "status"
        },
        "interannual_acf.csv": {
            "stage", "station", "n_years", "n_pairs", "acf1", "status"
        },
        "sensitivity_SA6_network_membership.csv": {"station", "retained"},
    }
    for arm in ("SA1", "SA2", "SA3", "SA4", "SA5", "SA6"):
        schemas[f"sensitivity_{arm}.csv"] = {
            "station", "analysis", "variant", "status"
        }

    failures = check_files(directory, schemas)
    if failures:
        return failures

    directory = Path(directory)
    detail = pd.read_csv(directory / "mc_results.csv")
    counts = pd.read_csv(directory / "oos_score_counts.csv")
    inventory = pd.read_csv(directory / "oos_inventory.csv")

    if not (
        counts.scored + counts.excluded == counts.scheduled
    ).all():
        failures.append("oos_score_counts.csv:denominator_mismatch")

    if inventory.duplicated(
        ["station", "year", "statistic", "model"]
    ).any():
        failures.append("oos_inventory.csv:duplicate_keys")

    for stage in ("05a_mc_main", "05c_mc_selection"):
        for scenario in ("S4", "S4-BIC", "S4-sel"):
            scheduled = sum(
                record["unit"][1] == scenario
                for record in stages[stage]
            )
            if not scheduled:
                continue
            for target in detail.target.unique():
                rows = detail.loc[
                    detail.stage.eq(stage)
                    & detail.scenario.eq(scenario)
                    & detail.target.eq(target)
                    & detail.method.str.startswith("sandwich_")
                ]
                if len(rows) != scheduled:
                    failures.append(
                        f"sandwich_denominator:{stage}:{scenario}:{target}"
                    )

    membership = pd.read_csv(
        directory / "sensitivity_SA6_network_membership.csv"
    )
    if membership.retained.any():
        sa6_schemas = {
            "sensitivity_SA6_" + name: required
            for name, required in schemas.items()
            if (
                name.startswith("oos_")
                or name in (
                    "model_selection.csv", "probabilities.csv", "ratios.csv",
                    "pmf_showcase.csv", "tail_prob_2025.csv",
                    "design_eigen.csv", "network_pr.csv"
                )
            )
        }
        failures.extend(check_files(directory, sa6_schemas))
    else:
        failures.extend(check_files(directory, {
            "sensitivity_SA6_empty_network.csv": {"retained", "status"}
        }))

    for path in directory.glob("sensitivity_*.csv"):
        frame = pd.read_csv(path)
        if "method" in frame and frame.method.eq("profile").any():
            failures.append(f"{path.name}:D3d_profile_method_present")
    return failures
