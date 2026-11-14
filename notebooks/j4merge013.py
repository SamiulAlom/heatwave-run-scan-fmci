"""Strict transport merge and target-status exports.

Scientific §11 aggregation remains a separate required implementation.
"""
import gzip
import io
import json
import os
from pathlib import Path

import pandas as pd

from j4shards013 import (
    clean, encoded, hash_value, load_stage, publish, scientific_identity)

ROOT = Path(os.environ["PAPER_ROOT"])
PRIOR = ROOT / "prior_outputs"
STAGES = ('05a_mc_main', '05b_mc_intervals', '05c_mc_selection', '05d_mc_truth', '06_fit_oos', '07_application', '07b_sensitivity')


def csv_bytes(rows, columns=None):
    stream = io.StringIO()
    pd.DataFrame(rows, columns=columns).to_csv(stream, index=False)
    return stream.getvalue().encode()


def target_records(stage, row):
    unit = row["unit"]
    if row["status"] != "completed":
        return []

    value = row["value"]
    result = value.get("result")
    if result is None:
        return []

    if unit[0] == "A":
        context = dict(station=unit[1], scenario=None,
                       N=None, replicate=None)
    else:
        context = dict(station=None, scenario=unit[1],
                       N=unit[2], replicate=unit[3])

    rows = []
    for group in ("intervals", "ratios"):
        for target, item in result[group].items():
            scheduled_profile = (
                (unit[0] == "P" and stage == "05b_mc_intervals")
                or (unit[0] == "A" and stage == "07_application")
            ) and (
                (group == "intervals"
                 and target in (f"{1/3}:g_A", "1.0:g_A"))
                or (group == "ratios" and target == "g_A")
            )
            if "profile" not in item:
                if scheduled_profile:
                    raise ValueError(
                        f"Missing scheduled profile: {stage}, {unit}, {target}"
                    )
                continue
            profile = item["profile"]
            status = profile.get("status", "ok")
            eligible = bool(
                status == "ok"
                and profile.get("coverage_eligible", True))
            rows.append(dict(
                stage=stage, **context, group=group, target=target,
                method="profile", status=status,
                coverage_eligible=eligible,
                lower=profile.get("lower"),
                upper=profile.get("upper"),
                estimate=profile.get("estimate"),
                message=profile.get("message"),
                traceback=profile.get("traceback")))
    return rows


def main():
    config = PRIOR / "merge_config.json"
    if not config.is_file():
        raise FileNotFoundError("Supply outputs/merge_config.json")
    cfg = json.loads(config.read_text())
    profile_reps = cfg["profile_reps"]
    if profile_reps != 75:
        raise ValueError("Invalid profile design")

    from j4shards013 import verify
    from j4summaries013 import check_postprocessing_identity

    paths = sorted(PRIOR.rglob("05a_mc_main-shard-*.json.gz"))
    if not paths:
        raise FileNotFoundError("Missing production main shards")
    with gzip.open(paths[0], "rt", encoding="utf-8") as stream:
        identity = verify(json.load(stream))["identity"]
    postprocessing_identity = check_postprocessing_identity(identity)
    merged = {
        stage: load_stage(stage, identity, profile_reps)
        for stage in STAGES}

    dependencies = {}
    for row in merged["06_fit_oos"].values():
        dependencies[row["unit"][1]] = dict(
            status=row["status"], message=row.get("message"),
            model=(row["value"]["model"]
                   if row["status"] == "completed" else None))
    expected_dependency_hash = hash_value(dependencies)

    # Check 07's frozen-selection dependency in every original envelope.
    from j4shards013 import verify
    for path in list(
            PRIOR.rglob("07_application-shard-*.json.gz")
        ) + list(PRIOR.rglob("07b_sensitivity-shard-*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = verify(json.load(stream))
        if payload["dependency_hash"] != expected_dependency_hash:
            raise ValueError("Application used a different training selection")

    from j4extra013 import truth_export
    truth_export(merged, 10)
    targets, failures, audit = [], [], []
    for stage, records in merged.items():
        for key in sorted(records):
            row = records[key]
            targets.extend(target_records(stage, row))
            audit.append(dict(
                stage=stage, unit=key, status=row["status"],
                seconds=row.get("seconds")))
            if row["status"] != "completed":
                failures.append(dict(
                    stage=stage, unit=key, target=None,
                    status=row["status"], message=row.get("message"),
                    traceback=row.get("traceback")))
            for failure in row.get("failures", []):
                failures.append(dict(
                    stage=stage, unit=key, target=None,
                    status="candidate_or_bootstrap_failure",
                    message=failure.get("reason"),
                    traceback=None))

    for target in targets:
        if target["status"] != "ok":
            failures.append(dict(
                stage=target["stage"],
                unit=json.dumps({
                    k: target[k] for k in
                    ("station", "scenario", "N", "replicate")}),
                target=target["target"], status=target["status"],
                message=target["message"],
                traceback=target["traceback"]))

    columns = [
        "stage", "station", "scenario", "N", "replicate", "group",
        "target", "method", "status", "coverage_eligible",
        "lower", "upper", "estimate", "message", "traceback"]
    publish(
        "profile_target_status.csv", csv_bytes(targets, columns),
        "Per-target statuses; only coverage_eligible rows enter coverage")

    frame = pd.DataFrame(targets, columns=columns)
    keys = [
        "stage", "station", "scenario", "N", "group",
        "target", "method", "status"]
    counts = frame.groupby(keys, dropna=False).size().reset_index(name="count")
    publish(
        "profile_target_status_counts.csv",
        counts.to_csv(index=False).encode(),
        "Failure and boundary counts per method and target cell")

    publish(
        "failures.csv",
        csv_bytes(failures, [
            "stage", "unit", "target", "status", "message", "traceback"]),
        "Unit, candidate, bootstrap and target-profile failures")
    publish(
        "shard_unit_audit.csv", csv_bytes(audit),
        "Exactly-once unit inventory after code/input/hash checks")

    # Portable validated intermediates for the scientific exporters.
    payload = clean(dict(
        identity=identity, profile_reps=profile_reps,
        postprocessing_identity=postprocessing_identity,
        stages={stage: list(records.values())
                for stage, records in merged.items()}))
    publish(
        "study_units_merged.json.gz",
        gzip.compress(encoded(payload), mtime=0),
        "Validated study intermediates; scientific aggregation still required")

    from j4audit015 import check_files, smoke_mode
    transport_schemas = {
        "profile_target_status.csv": {
            "stage", "target", "status", "coverage_eligible"
        },
        "profile_target_status_counts.csv": {
            "stage", "target", "status", "count"
        },
        "failures.csv": {"stage", "unit", "status", "message"},
        "shard_unit_audit.csv": {"stage", "unit", "status"},
        "mc_truth.csv": {
            "scenario", "N", "target", "truth",
            "truth_se", "validated", "source"
        },
    }
    from j4shards013 import OUT
    missing = check_files(OUT, transport_schemas)
    intermediate = OUT / "study_units_merged.json.gz"
    if not intermediate.is_file():
        missing.append("study_units_merged.json.gz:missing")
    report = dict(
        transport_complete=not missing,
        smoke_only=smoke_mode(),
        scientific_export_complete=False,
        unresolved_outputs=missing,
        profile_reps=profile_reps,
        unit_counts={stage: len(rows) for stage, rows in merged.items()},
        required_next_step=(
            "Run 09_summaries and inspect its required-file/schema "
            "checks, exclusion counts, and completion report."
        ),
    )
    if missing:
        print("MERGE_SCHEMA_FAILURES", missing, flush=True)
        raise ValueError("Merge output schema checks failed")
    publish(
        "merge_report.json", encoded(report),
        "Transport completeness and explicit scientific-export limitation")
    print(json.dumps(report, indent=2), flush=True)
