"""stage13 execution, portable between the Colab and Kaggle runners."""
import gzip
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import j4engine013 as e

ROOT = Path(os.environ["PAPER_ROOT"])
PRIOR = ROOT / "prior_outputs"
OUT = ROOT / "outputs"
CHECK = ROOT / "checkpoints" / "stage13"

COUNTS = {'05a_mc_main': 8, '05b_mc_intervals': 18, '05c_mc_selection': 3, '05d_mc_truth': 4, '06_fit_oos': 3, '07_application': 6, '07b_sensitivity': 24, '04b_s5_retest': 1}
ARMS = ("S1", "S2", "S3a", "S3b", "S4", "S5", "S4-BIC")
FROZEN_SHA = (
    "5c68ffe288eb9683f57b2ed9db2a96e52"
    "baa86db9dade6c82e8c30d39de5a7e4"
)
TERMINAL = {"completed", "fit_failed", "excluded_selection_failed"}
WORK = None


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, e.jl.Model):
        return dict(m=value.m, K=value.K, interaction=value.interaction)
    if isinstance(value, float) and not np.isfinite(value):
        raise ArithmeticError("nonfinite_summary_value")
    return value


def encoded(value):
    return json.dumps(
        clean(value), sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode()


def hash_value(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    temp.write_bytes(data)
    temp.replace(path)


def signed(value):
    return dict(payload=value, sha256=hash_value(value))


def verify(record):
    if set(record) != {"payload", "sha256"}:
        raise ValueError("Malformed signed record")
    if hash_value(record["payload"]) != record["sha256"]:
        raise ValueError("Summary/checkpoint hash mismatch")
    return record["payload"]


def unit_id(unit):
    return json.dumps(unit, separators=(",", ":"))


def control(stage):
    paths = sorted((ROOT / "data" / "shard-configs").glob("*.json"))
    if len(paths) != 1:
        raise ValueError("Upload exactly one shard-control file")
    cfg = json.loads(paths[0].read_text())
    if cfg["stage"] != stage:
        raise ValueError("Notebook/control stage mismatch")

    # Environment overrides are optional; the control file remains the default.
    for key in ("SHARD_INDEX", "SHARD_COUNT"):
        if key in os.environ:
            cfg[key] = int(os.environ[key])

    i, n = cfg["SHARD_INDEX"], cfg["SHARD_COUNT"]
    if n != COUNTS[stage] or not 0 <= i < n:
        raise ValueError("Invalid or unexpected shard assignment")
    if cfg["profile_reps"] != 75:
        raise ValueError("D4 requires profile_reps=75")
    if not 0 < cfg["budget_seconds"] <= 10200:
        raise ValueError("Budget must be in (0,10200]")
    return cfg


def scientific_identity():
    inputs = {
        name: file_hash(PRIOR / name)
        for name in ("tmax_eligible.parquet", "stations_eligible.csv",
                     "showcase_stations.csv")}
    if inputs["tmax_eligible.parquet"] != FROZEN_SHA:
        raise ValueError("Frozen station data hash mismatch")

    helper = Path(__file__).resolve().parent
    code = {
        name: file_hash(helper / name)
        for name in ("j4lib.py", "j4engine013.py",
                     "j4shards013.py", "j4merge013.py", "j4summaries013.py", "j4extra013.py", "j4audit015.py", "j4smoke015.py")}
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "pandas", "pyarrow")}
    return dict(
        inputs=inputs, code=code, versions=versions,
        master=20261105, scenario_codes=e.SCENARIOS,
        registered_design=dict(
            deviation="D4", profile_reps=75,
            bootstrap_reps=50, bootstrap_B=199,
            replicate_rule="first_indices_same_seeds"))


def stations():
    frame = pd.read_csv(PRIOR / "stations_eligible.csv")
    ids = frame["station"].astype(str).tolist()
    if len(ids) != 265 or len(set(ids)) != len(ids):
        raise ValueError("Expected 265 unique frozen eligible stations")
    return sorted(ids)


def units(stage, profile_reps=75):
    if stage == "05d_mc_truth":
        return [
            ("T", ui, block)
            for ui in (0, 1)
            for block in range(10)
        ]
    if stage == "07b_sensitivity":
        showcase = sorted(set(
            pd.read_csv(PRIOR/"showcase_stations.csv").station.astype(str)
        ))
        return (
            [
                ("X", station, "SA1", year)
                for station in showcase
                for year in range(1961, 1991)
            ] + [
                ("X", station, arm, variant)
                for station in stations()
                for arm, variants in (
                    ("SA2", (0,)),
                    ("SA3", (0,)),
                    ("SA4", (0,)),
                    ("SA5", (1, 3)),
                    ("SA6", (0,)),
                )
                for variant in variants
            ]
        )

    if stage == "05a_mc_main":
        return [
            ("M", arm, n, r)
            for arm in ARMS for n in (30, 50, 75) for r in range(1000)]
    if stage == "05b_mc_intervals":
        # D4 uses the first 75 profile and 50 bootstrap indices.
        # Arm, N and replicate seed mapping are unchanged.
        return [
            ("P", arm, 50, r) for r in range(75) for arm in ARMS
        ] + [
            ("B", arm, 50, r)
            for r in range(50) for arm in ("S3b", "S4")]
    if stage == "05c_mc_selection":
        return [
            ("C", arm, 50, r)
            for arm in ("S2-sel", "S4-sel") for r in range(500)]
    if stage == "04b_s5_retest":
        return [("P", "S5", 50, r) for r in range(2)]
    if stage == "06_fit_oos":
        return [("O", station) for station in stations()]
    if stage == "07_application":
        return [("A", station) for station in stations()]
    raise ValueError(stage)


def selected_units(stage, index, count, profile_reps):
    return [
        unit for ordinal, unit in enumerate(units(stage))
        if ordinal % count == index
        and not (unit[0] == "P" and stage == "05b_mc_intervals"
                 and unit[3] >= profile_reps)]


def expected_units(stage, profile_reps):
    return [
        u for u in units(stage)
        if not (u[0] == "P" and stage == "05b_mc_intervals"
                and u[3] >= profile_reps)]


def load_stage(stage, identity, profile_reps=75):
    paths = sorted(PRIOR.rglob(f"{stage}-shard-*.json.gz"))
    shards, records = {}, {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = verify(json.load(stream))
        if payload["stage"] != stage:
            raise ValueError("Shard stage mismatch")
        if payload["identity"] != identity:
            raise ValueError("Code/input/software identity mismatch")
        if payload["count"] != COUNTS[stage]:
            raise ValueError("Unexpected shard count")
        if stage == "05b_mc_intervals":
            if payload["profile_reps"] != profile_reps:
                raise ValueError("Mixed profile designs")
        index = payload["index"]
        if not 0 <= index < COUNTS[stage] or index in shards:
            raise ValueError("Duplicate/invalid shard index")
        assigned = selected_units(
            stage, index, COUNTS[stage], profile_reps)
        got = [tuple(row["unit"]) for row in payload["records"]]
        if got != assigned:
            raise ValueError("Shard membership/order mismatch")
        shards[index] = payload
        for row in payload["records"]:
            key = unit_id(row["unit"])
            if key in records:
                raise ValueError("Unit occurs more than once")
            if row["status"] not in TERMINAL:
                raise ValueError(
                    f"Incomplete unit {key}: {row['status']}")
            records[key] = row

    if set(shards) != set(range(COUNTS[stage])):
        raise ValueError(f"Missing {stage} shards")
    expected = {unit_id(u) for u in expected_units(stage, profile_reps)}
    if set(records) != expected:
        raise ValueError(f"Missing or extra {stage} units")
    return records


def compact_inference(result, pmfs=False):
    answer = {
        k: result[k] for k in ("intervals", "ratios")
        if k in result}
    if "sandwich" in result:
        answer["sandwich"] = compact_inference(result["sandwich"])
    if pmfs:
        answer["pmfs"] = {
            key: value["pmf"] for key, value in result["pmfs"].items()}
    for key in ("annual_pearson", "fit", "complete_common_transitions", "dropped_transitions",
                "design_eigen_min", "tail_observed_2025"):
        if key in result:
            answer[key] = result[key]
    return answer


def initialise(identity, deadline, dependencies, dependency_hash):
    global WORK
    WORK = dict(identity=identity, deadline=deadline,
                dependencies=dependencies, dependency_hash=dependency_hash)
    e.PILOT_DEADLINE = deadline
    e.jl.PROFILE_DEADLINE = deadline
    e.threshold_large = True


def checkpoint_path(unit):
    fingerprint = hash_value(dict(
        identity=WORK["identity"],
        dependency_hash=WORK["dependency_hash"],
        unit=unit))
    return CHECK / fingerprint / "record.json"


def execute(unit):
    if unit[0] in ("T", "X"):
        from j4extra013 import custom_execute
        return custom_execute(unit)

    path = checkpoint_path(unit)
    if path.exists():
        prior = verify(json.loads(path.read_text()))
        if prior["unit"] != list(unit):
            raise ValueError("Checkpoint unit mismatch")
        if prior["status"] in TERMINAL:
            return unit_id(unit)

    start = time.perf_counter()
    e.FAILURES.clear()
    row = dict(unit=list(unit), status="completed", value=None)
    try:
        if time.perf_counter() >= WORK["deadline"]:
            raise TimeoutError("shard_budget")

        kind = unit[0]
        if kind in ("M", "P", "B", "C"):
            _, arm, n, replicate = unit
            # The pilot uses S4-BIC's registered stream and selected fit
            # for the S4 selection arm; retain that mapping explicitly.
            internal = "S4-BIC" if arm == "S4-sel" else arm
            bundle = e.mc_main(internal, n, replicate)
            if kind in ("M", "C"):
                value = dict(
                    model=bundle["model"],
                    fit={k: bundle["fit"][k]
                         for k in ("theta", "loglik", "bic", "iterations",
                                   "n", "eigen_min")},
                    result=compact_inference(bundle["result"]))
            elif kind == "P":
                value = dict(result=compact_inference(e.mc_profile(bundle)))
            else:
                value = e.bootstrap_unit(bundle)
            row["value"] = clean(value)

        elif kind == "O":
            station = unit[1]
            series, _ = e.read_station(station)
            result = e.real_oos(station, series)
            row["value"] = clean(dict(
                model=result["model"],
                candidates=[
                    {k: f[k] for k in ("model", "bic", "loglik",
                                       "iterations", "n")}
                    for f in result["candidates"]],
                forecasts=[
                    {k: v for k, v in f.items() if k != "pmf"}
                    for f in result["forecasts"]],
                exclusions=result["exclusions"], annual_pearson=result["annual_pearson"]))

        elif kind == "A":
            station = unit[1]
            dependency = WORK["dependencies"][station]
            if dependency["status"] != "completed":
                row.update(
                    status="excluded_selection_failed",
                    message=dependency.get("message", "training fit failed"))
            else:
                series, _ = e.read_station(station)
                model = e.jl.Model(**dependency["model"])
                result = e.real_final(series, model)
                showcase = set(
                    pd.read_csv(PRIOR / "showcase_stations.csv").station)
                row["value"] = clean(dict(
                    model=model,
                    result=compact_inference(
                        result, pmfs=station in showcase)))
        else:
            raise ValueError(f"Unknown unit kind: {kind}")

    except TimeoutError as exc:
        row.update(status="skipped_budget", message=str(exc))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        row.update(status="fit_failed", message=str(exc),
                   traceback=traceback.format_exc())
    except Exception:
        # Programming, input and dependency errors must block merge.
        row.update(status="fatal_error", traceback=traceback.format_exc())

    row["seconds"] = time.perf_counter() - start
    row["failures"] = clean(e.FAILURES)
    atomic(path, encoded(signed(row)))
    return unit_id(unit)


def publish(name, data, description):
    OUT.mkdir(parents=True, exist_ok=True)
    atomic(OUT / name, data)
    manifest_path = OUT / "MANIFEST.md"
    if manifest_path.exists():
        text = manifest_path.read_text()
    elif (PRIOR / "MANIFEST.md").exists():
        text = (PRIOR / "MANIFEST.md").read_text()
    else:
        text = (
            "| file | notebook | cell | description |\n"
            "|---|---|---|---|\n")
    text += f"| {name} | stage13 | output | {description} |\n"
    atomic(manifest_path, text.encode())


def run(stage):
    cfg = control(stage)
    identity = scientific_identity()
    dependencies, dependency_hash = {}, None

    if stage in ("07_application", "07b_sensitivity"):
        prior = load_stage("06_fit_oos", identity)
        for row in prior.values():
            dependencies[row["unit"][1]] = dict(
                status=row["status"], message=row.get("message"),
                model=(row["value"]["model"]
                       if row["status"] == "completed" else None))
        dependency_hash = hash_value(dependencies)

    work = selected_units(
        stage, cfg["SHARD_INDEX"], cfg["SHARD_COUNT"],
        cfg["profile_reps"])
    deadline = time.perf_counter() + cfg["budget_seconds"]
    initialise(identity, deadline, dependencies, dependency_hash)

    # Linux spawn avoids forking an already initialised BLAS runtime.
    ctx = mp.get_context("spawn")
    workers = os.cpu_count() or 1
    pool = ctx.Pool(
        workers, initializer=initialise,
        initargs=(identity, deadline, dependencies, dependency_hash))
    jobs = [pool.apply_async(execute, (unit,)) for unit in work]
    try:
        while not all(job.ready() for job in jobs):
            if time.perf_counter() >= deadline:
                break
            time.sleep(1)
        for job in jobs:
            if job.ready():
                job.get()  # Surface worker-process/checkpoint failures.
    finally:
        pool.terminate()
        pool.join()

    rows = []
    for unit in work:
        path = checkpoint_path(unit)
        if path.exists():
            row = verify(json.loads(path.read_text()))
        else:
            row = dict(unit=list(unit), status="skipped_budget",
                       message="unfinished at shard deadline",
                       value=None, seconds=None, failures=[])
        rows.append(row)

    payload = dict(
        stage=stage, index=cfg["SHARD_INDEX"],
        count=cfg["SHARD_COUNT"], profile_reps=cfg["profile_reps"],
        identity=identity, dependency_hash=dependency_hash,
        workers=workers, records=rows)
    name = f"{stage}-shard-{cfg['SHARD_INDEX']:03d}.json.gz"
    publish(
        name, gzip.compress(encoded(signed(payload)), mtime=0),
        "Fingerprint-checked unit summaries; inspect completion statuses")

    statuses = pd.Series([r["status"] for r in rows]).value_counts()
    print(statuses.to_dict(), flush=True)
    if stage == "04b_s5_retest":
        counts = {}
        for row in rows:
            if row["status"] != "completed":
                continue
            result = row["value"]["result"]
            for group in ("intervals", "ratios"):
                for item in result[group].values():
                    if "profile" not in item:
                        continue
                    status = item["profile"]["status"]
                    counts[status] = counts.get(status, 0) + 1
        attempted = sum(counts.values())
        print(dict(
            S5_target_status_counts=counts,
            target_attempts=attempted,
            profile_failed_fraction=(
                counts.get("profile_failed", 0) / attempted
                if attempted else None)), flush=True)

    if any(r["status"] not in TERMINAL for r in rows):
        raise RuntimeError("Incomplete shard; resume before merge")
    if any(r["status"] == "fatal_error" for r in rows):
        raise RuntimeError("Fatal unit errors; inspect shard/checkpoints")

from j4audit015 import configure_shards
configure_shards(__import__(__name__))
