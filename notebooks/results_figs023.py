"""Build J4 results displays from existing outputs; no analysis refitting.

Dependencies: pandas, matplotlib and Python standard library.
Run from any directory: python path/to/results_figs023.py

It also writes the N1-N6 summary tables. It does not change source outputs.
"""
from pathlib import Path
from itertools import product
import math

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"
TAB = ROOT / "tables"

SCENARIOS = ["S1", "S2", "S3a", "S3b", "S4", "S4-BIC", "S5"]
YEARS = [30, 50, 75]
PRIMARY = ["0.3333333333333333:g_A", "1.0:g_A", "PR:g_A"]
TARGETS = [
    f"{u}:{g}"
    for u in ["0.3333333333333333", "1.0", "PR"]
    for g in ["g_A", "g_B", "g_C", "g_D"]
]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
MARKERS = ["o", "s", "^", "D"]
README = [
    "# J4 results displays",
    "",
    "All empirical values come from the source CSVs below. "
    "No fits, bootstrap runs, or simulations are performed here.",
    "",
    "Intervals in application tables are conditional on the selected model. "
    "Network summaries are descriptive.",
    "",
    "D5: coverage, coverage MCSE, bias, relative bias and RMSE are "
    "'not evaluable' for unvalidated truths; available interval widths, "
    "replicate counts and truth precision remain visible.",
    "",
    "D3/D4: scheduled and eligible replicate counts are retained. "
    "Profile intervals are scheduled only at N=50; bootstrap intervals "
    "only for S3b/S4 at N=50.",
    "",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(name, columns):
    path = OUT / name
    require(path.is_file(), f"Missing source: {path}")
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    require(not missing, f"{name}: missing columns {sorted(missing)}")
    require(not df.empty, f"{name}: empty source")
    return df


def unique(df, keys, name):
    require(not df.duplicated(keys).any(),
            f"{name}: duplicate keys {keys}")


def expected(df, keys, rows, name):
    actual = set(df[keys].itertuples(index=False, name=None))
    missing = set(rows) - actual
    require(not missing, f"{name}: missing rows {sorted(missing)[:20]}")


def finite(df, columns, name):
    for col in columns:
        vals = pd.to_numeric(df[col], errors="raise")
        require(vals.map(lambda v: pd.notna(v) and math.isfinite(v)).all(),
                f"{name}: missing/nonfinite {col}")


def boolean(series, name):
    text = series.astype(str).str.lower()
    require(text.isin(["true", "false"]).all(),
            f"{name}: invalid boolean")
    return text.eq("true")


def register(name, sources, selection):
    README.append(f"- **{name}** - source: "
                  f"{', '.join('`outputs/' + s + '`' for s in sources)}. "
                  f"Filter/transformation: {selection}")


def markdown(df):
    # Avoid pandas.to_markdown's optional tabulate dependency.
    def cell(x):
        if pd.isna(x):
            return "-"
        return str(x).replace("|", r"\|").replace("\n", " ")
    lines = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    lines += [
        "| " + " | ".join(cell(x) for x in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join(lines) + "\n"


def table(name, sections):
    """sections: (section label, dataframe, sources, selection)."""
    parts = []
    for label, df, sources, selection in sections:
        require(not df.empty, f"{name}/{label}: empty table section")
        part = df.copy()
        part.insert(0, "section", label)
        parts.append(part)
        register(f"{name}: {label}", sources, selection)
    result = pd.concat(parts, ignore_index=True, sort=False)
    result.to_csv(TAB / f"{name}.csv", index=False)
    text = []
    for label, df, sources, selection in sections:
        text.extend([
            f"## {label}", "",
            "Sources: " + ", ".join(f"`outputs/{s}`" for s in sources),
            "", selection, "", markdown(df), "",
        ] if name.startswith("N") else [
            f"## {label}", "", markdown(df), "",
        ])
    (TAB / f"{name}.md").write_text("\n".join(text), encoding="utf-8")


def savefig(fig, name, data, sources, selection):
    require(not data.empty, f"{name}: no plotted values")
    data.to_csv(FIG / f"{name}_data.csv", index=False)
    fig.savefig(FIG / f"{name}.pdf", facecolor="white")
    fig.savefig(FIG / f"{name}.png", dpi=600, facecolor="white")
    plt.close(fig)
    register(f"{name}.pdf/.png and {name}_data.csv", sources, selection)


def source_table(name, source, columns):
    df = read(source, columns)
    table(name, [("All source rows", df, [source], "All rows; no aggregation.")])


def interval_classes(df, eligibility_column, name):
    """Retain source eligibility; require valid endpoints for eligible rows."""
    ok = boolean(df[eligibility_column], f"{name} eligibility")
    finite(df.loc[ok], ["lower", "upper"], name)
    require(df.loc[ok, "lower"].le(df.loc[ok, "upper"]).all(),
            f"{name}: reversed eligible interval")
    result = pd.Series("no eligible interval", index=df.index, dtype=object)
    result.loc[ok & df.lower.gt(1)] = "entirely above 1"
    result.loc[ok & df.upper.lt(1)] = "entirely below 1"
    result.loc[ok & df.lower.le(1) & df.upper.ge(1)] = "containing 1"
    return result


def five_number(series):
    finite(pd.DataFrame({"value": series}), ["value"], "Five-number summary")
    q = series.quantile([0, .25, .5, .75, 1], interpolation="linear")
    return dict(zip(["min", "q25", "median", "q75", "max"], q.tolist()))


def summary_exports(mc, probabilities, ratios):
    """N1-N6: only summaries of existing, explicitly named CSV sources."""
    eigen = read("design_eigen.csv", [
        "station", "target", "design_eigen_min", "gradient_norm",
        "complete_common_transitions", "dropped_transitions",
    ])
    unique(eigen, ["station", "target"], "N1 design eigen")
    finite(eigen, [
        "design_eigen_min", "gradient_norm",
        "complete_common_transitions", "dropped_transitions",
    ], "N1 design eigen")
    require(eigen.gradient_norm.ge(0).all(), "Negative gradient norm")
    require(eigen[[
        "complete_common_transitions", "dropped_transitions"
    ]].ge(0).all().all(), "Negative transition count")

    # Design and transition counts repeat once per target: count each
    # station once, and reject disagreement instead of picking one record.
    station_columns = [
        "design_eigen_min", "complete_common_transitions", "dropped_transitions"
    ]
    for col in station_columns:
        require(eigen.groupby("station")[col].nunique(dropna=False).eq(1).all(),
                f"N1: inconsistent station-level {col}")
    stations = eigen.drop_duplicates("station").copy()
    require(set(stations.station) == set(ratios.station),
            "N1: design stations differ from the main interval network")

    n1 = [{
        "metric": "design_eigen_min",
        "target": "all targets; one value per station",
        "n_values": len(stations),
        "n_stations": stations.station.nunique(),
        **five_number(stations.design_eigen_min),
        "threshold": 0,
        "threshold_rule": "<= 0; violation of strict positivity",
        "stations_at_or_below_threshold":
            int(stations.design_eigen_min.le(0).sum()),
        "positive_numerical_cutoff": "not specified in plan",
    }]
    for target, group in eigen.groupby("target", sort=True):
        n1.append({
            "metric": "gradient_norm",
            "target": target,
            "n_values": len(group),
            "n_stations": group.station.nunique(),
            **five_number(group.gradient_norm),
            "threshold": 0,
            "threshold_rule": "<= 0; zero target gradient",
            "stations_at_or_below_threshold":
                group.loc[group.gradient_norm.le(0), "station"].nunique(),
            "positive_numerical_cutoff": "not specified in plan",
        })
    n1.append({
        "metric": "gradient_norm",
        "target": "all target norms pooled",
        "n_values": len(eigen),
        "n_stations": eigen.station.nunique(),
        **five_number(eigen.gradient_norm),
        "threshold": 0,
        "threshold_rule": "any target norm <= 0",
        "stations_at_or_below_threshold":
            eigen.loc[eigen.gradient_norm.le(0), "station"].nunique(),
        "positive_numerical_cutoff": "not specified in plan",
    })
    table("N1_design_diagnostics", [(
        "Main-network A3/A4 diagnostics", pd.DataFrame(n1),
        ["design_eigen.csv"],
        "Linear-interpolation quartiles. Design eigenvalues counted once "
        "per station; target gradients reported separately by target and "
        "pooled. A3 requires positive definiteness; A4 requires a nonzero "
        "target gradient. The plan specifies no positive numerical cutoff "
        "for either, so no near-zero cutoff is invented. These diagnostics "
        "alone do not establish every part of A4.",
    )])

    flow = read("data_flow.csv", [
        "stage", "count", "excluded_at_step", "missing_training_days_retained",
    ])
    unique(flow, ["stage"], "N2 data flow")
    finite(flow, [
        "count", "excluded_at_step", "missing_training_days_retained"
    ], "N2 data flow")
    require(flow[[
        "count", "excluded_at_step", "missing_training_days_retained"
    ]].ge(0).all().all(), "N2: negative data-flow count")
    flow = flow.copy()
    flow["candidates_entering_step"] = flow["count"].shift(1)
    flow.loc[flow.index[0], "candidates_entering_step"] = flow["count"].iloc[0]
    require(
        flow["candidates_entering_step"].sub(flow["excluded_at_step"])
        .eq(flow["count"]).all(),
        "N2: selection counts do not reconcile in source row order",
    )
    flow["candidates_entering_step"] = (
        flow["candidates_entering_step"].astype(int)
    )
    totals = pd.DataFrame([
        {
            "metric": "stations_excluded_across_selection_steps",
            "value": int(flow.excluded_at_step.sum()),
            "unit": "stations",
            "status": "available",
            "scope": "sum of sequential exclusions in data_flow.csv",
        },
        {
            "metric": "complete_common_transitions",
            "value": int(stations.complete_common_transitions.sum()),
            "unit": "transitions",
            "status": "available",
            "scope": "design_eigen.csv; one row per main-network station",
        },
        {
            "metric": "dropped_transitions",
            "value": int(stations.dropped_transitions.sum()),
            "unit": "transitions",
            "status": "available",
            "scope": "design_eigen.csv; one row per main-network station",
        },
        {
            "metric": "excluded_index_years_missing_days",
            "value": pd.NA,
            "unit": "index-years",
            "status": "not available in permitted sources",
            "scope": "data_flow.csv has missing-day totals, not "
                     "index-year exclusions; cannot infer one from the other",
        },
    ])
    table("N2_data_flow_summary", [
        (
            "Sequential station selection", flow, ["data_flow.csv"],
            "Source row order defines sequential selection. Entering count "
            "is the previous retained count; the first row is the candidate "
            "inventory. Source missing-day totals are retained unchanged.",
        ),
        (
            "Selection and missingness totals", totals,
            ["data_flow.csv", "design_eigen.csv"],
            "Transition counts are deduplicated by station, not summed "
            "over targets. Excluded index-years cannot be recovered from "
            "the permitted sources and remain explicitly unavailable.",
        ),
    ])

    check_specs = [
        ("verification_enumeration.csv", ["check", "statistic", "error",
                                          "passed"]),
        ("verification_long_runs.csv", ["check", "error", "passed"]),
        ("verification_v2.csv", ["check", "error", "passed"]),
        ("gradient_check.csv", ["check", "statistic", "method",
                                 "relative_error", "passed"]),
        ("lipschitz_check.csv", ["check", "statistic", "difference", "bound",
                                  "passed"]),
        ("timing.csv", ["check", "statistic", "seconds", "graph_seconds",
                        "limit_seconds", "passed"]),
    ]
    check_rows = []
    timing = None
    for source, columns in check_specs:
        df = read(source, columns)
        df = df.copy()
        df["_passed"] = boolean(df.passed, f"N3 {source} passed")
        keys = [c for c in ["check", "statistic", "method"] if c in df.columns]
        for key, group in df.groupby(keys, sort=True, dropna=False):
            if not isinstance(key, tuple):
                key = (key,)
            row = {
                "source": source, **dict(zip(keys, key)),
                "n": len(group),
                "n_passed_recorded": int(group["_passed"].sum()),
                "n_failed_recorded": int((~group["_passed"]).sum()),
                "pass_fail_recorded":
                    "pass" if group["_passed"].all() else "fail",
                "max_absolute_error": pd.NA,
                "max_relative_error": pd.NA,
                "max_recorded_metric": pd.NA,
                "recorded_metric": "not recorded",
                "max_difference": pd.NA,
                "max_difference_to_bound": pd.NA,
            }
            check = str(row["check"])
            if "error" in group.columns:
                finite(group, ["error"], f"N3 {source}/{check}")
                maximum = group.error.abs().max()
                row["max_recorded_metric"] = maximum
                if source == "verification_v2.csv" and check.startswith(
                    "Fu_moment_r"
                ):
                    row["recorded_metric"] = (
                        "absolute moment error / max(1, abs(reference moment))"
                    )
                    # This is not unqualified relative error or absolute error.
                else:
                    row["recorded_metric"] = "absolute error"
                    row["max_absolute_error"] = maximum
            elif "relative_error" in group.columns:
                finite(group, ["relative_error"], f"N3 {source}/{check}")
                maximum = group.relative_error.abs().max()
                row["max_relative_error"] = maximum
                row["max_recorded_metric"] = maximum
                row["recorded_metric"] = "relative_error as exported"
            elif "difference" in group.columns:
                finite(group, ["difference", "bound"],
                       f"N3 {source}/{check}")
                require(group.bound.gt(0).all(),
                        "N3: nonpositive Lipschitz bound")
                row["max_difference"] = group.difference.abs().max()
                row["max_difference_to_bound"] = (
                    group.difference.abs() / group.bound
                ).max()
                row["max_recorded_metric"] = group.difference.abs().max()
                row["recorded_metric"] = (
                    "absolute perturbation difference; not numerical error"
                )
            else:
                row["recorded_metric"] = (
                    "timing check; no numerical error recorded"
                )
            check_rows.append(row)
        if source == "timing.csv":
            timing = df

    timing_rows = []
    for statistic, group in timing.groupby("statistic", sort=True):
        finite(group, ["seconds"], f"N3 timing/{statistic}")
        graph = group.graph_seconds.dropna()
        if not graph.empty:
            finite(pd.DataFrame({"seconds": graph}), ["seconds"],
                   f"N3 graph timing/{statistic}")
        timing_rows.append({
            "statistic": statistic,
            "n": len(group),
            "median_cpu_seconds": group.seconds.median(),
            "max_cpu_seconds": group.seconds.max(),
            "n_graph_timings": len(graph),
            "median_graph_cpu_seconds":
                graph.median() if not graph.empty else pd.NA,
            "max_graph_cpu_seconds":
                graph.max() if not graph.empty else pd.NA,
            "pass_fail_recorded":
                "pass" if group["_passed"].all() else "fail",
            "scope": "timing.csv verification timings; not production CPU hours",
        })
    table("N3_verification_timing", [
        (
            "Checks", pd.DataFrame(check_rows),
            [source for source, _ in check_specs],
            "Group by source/check and available statistic/method. n counts "
            "source rows, not the source field named n (sequence length). "
            "Pass/fail aggregates recorded passed flags without changing "
            "tolerances. Missing absolute or relative errors are not inferred. "
            "V2 Fu_moment_r* uses the recorded max(1, reference) normalization; "
            "printed-expectation checks remain separate from PMF checks. "
            "Lipschitz differences are perturbations, not numerical errors.",
        ),
        (
            "Timing by statistic", pd.DataFrame(timing_rows), ["timing.csv"],
            "Median/max of recorded seconds, separately retaining available "
            "graph_seconds. Missing graph timings are not zero. The S_w15 "
            "feasibility case remains distinct from S. These few check timings "
            "cannot establish total production CPU hours.",
        ),
    ])

    # Coverage in mc_summary.csv is the mean over eligible intervals.
    # interval_evaluated counts attempted evaluations and can include failures.
    correct = (
        mc.scenario.isin(["S1", "S2", "S3a", "S3b"])
        & mc.N.ge(50)
        & mc.method.isin(["logit_wald", "log_wald", "profile"])
    )
    invalid_truth = ~boolean(mc.truth_validated, "N4 truth validated")
    n4 = mc.loc[correct | invalid_truth, [
        "stage", "scenario", "N", "method", "target", "scheduled",
        "interval_evaluated", "eligible", "coverage", "truth_validated",
        "status",
    ]].copy()
    n4["R_method"] = pd.to_numeric(n4.eligible, errors="raise")
    finite(n4, ["R_method"], "N4 evaluated coverage count")
    require(n4.R_method.ge(0).all(), "N4: negative R_method")
    require(n4.R_method.mod(1).eq(0).all(), "N4: noninteger R_method")
    n4["coverage_proportion"] = n4.coverage
    n4["coverage_percent"] = 100 * n4.coverage
    n4["nominal_proportion"] = .95
    n4["margin_proportion"] = float("nan")
    positive = n4.R_method.gt(0)
    n4.loc[positive, "margin_proportion"] = (
        2 * (.95 * .05 / n4.loc[positive, "R_method"]).pow(.5)
    )
    n4["margin_percentage_points"] = 100 * n4.margin_proportion
    n4["absolute_deviation_proportion"] = (
        n4.coverage_proportion - .95
    ).abs()
    n4["absolute_deviation_percentage_points"] = (
        100 * n4.absolute_deviation_proportion
    )
    truth_ok = boolean(n4.truth_validated, "N4 selected truth")
    evaluable = truth_ok & positive
    finite(n4.loc[evaluable], ["coverage_proportion"], "N4 coverage")
    require(n4.loc[evaluable, "coverage_proportion"].between(0, 1).all(),
            "N4: coverage outside [0,1]")
    n4["flag"] = "not evaluable"
    n4["reason"] = "truth not validated (D5)"
    n4.loc[truth_ok & ~positive, "reason"] = "no eligible coverage intervals"
    n4.loc[evaluable, "flag"] = "fail"
    n4.loc[evaluable, "reason"] = "outside pre-specified margin"
    passed = evaluable & n4.absolute_deviation_proportion.le(
        n4.margin_proportion
    )
    n4.loc[passed, "flag"] = "pass"
    n4.loc[passed, "reason"] = "within pre-specified margin, inclusive"
    for col in [
        "coverage", "coverage_proportion", "coverage_percent",
        "absolute_deviation_proportion", "absolute_deviation_percentage_points",
    ]:
        n4[col] = n4[col].astype(object)
        n4.loc[~truth_ok, col] = "not evaluable"
    n4["R_source_column"] = "eligible"
    n4["criterion"] = (
        "abs(coverage_proportion - 0.95) <= 2*sqrt(0.95*0.05/R_method)"
    )
    table("N4_mc_success_flags", [(
        "Per-cell Monte Carlo success", n4, ["mc_summary.csv"],
        "S1/S2/S3a/S3b, N>=50, logit_wald/log_wald/profile, plus every "
        "D5 row explicitly marked not evaluable. R_method=eligible, the "
        "denominator actually used for source coverage; interval_evaluated "
        "and scheduled are retained separately. All targets are retained. "
        "The comparison uses unrounded proportions; multiply both coverage "
        "deviation and margin by 100 for percentage-point presentation. "
        "No scheduled-count substitution or rounding tolerance is used.",
    )])

    pr = ratios.loc[ratios.target.eq("PR:g_A")].copy()
    unique(pr, ["station", "method"], "N5 PR")
    pr["interval_class"] = interval_classes(
        pr, "interval_eligible", "N5 PR"
    )
    n5 = []
    for method, group in pr.groupby("method", sort=True):
        counts = group.interval_class.value_counts()
        above = int(counts.get("entirely above 1", 0))
        below = int(counts.get("entirely below 1", 0))
        containing = int(counts.get("containing 1", 0))
        unavailable = int(counts.get("no eligible interval", 0))
        require(above + below + containing + unavailable == len(group),
                "N5: interval partition does not reconcile")
        n5.append({
            "target": "PR:g_A", "method": method,
            "stations": group.station.nunique(),
            "entirely_above_1": above,
            "entirely_below_1": below,
            "containing_1": containing,
            "no_eligible_interval": unavailable,
            "eligible_intervals": above + below + containing,
            "share_above_1_all_stations": above / len(group),
            "share_below_1_all_stations": below / len(group),
            "share_containing_1_all_stations": containing / len(group),
            "share_no_eligible_interval_all_stations": unavailable / len(group),
        })
    table("N5_network_pr_split", [(
        "Directional PR interval split", pd.DataFrame(n5), ["ratios.csv"],
        "PR:g_A, each source method. Above means lower>1; below means "
        "upper<1; containing includes endpoints equal to 1. Source "
        "interval_eligible determines availability. Counts partition all "
        "source stations for each method; shares use all these stations.",
    )])

    main_intervals = pd.concat([probabilities, ratios], ignore_index=True)
    main_intervals = main_intervals.loc[
        main_intervals.target.isin(PRIMARY)
        & main_intervals.method.isin([
            "logit_wald", "log_wald", "probability_wald"
        ])
    ].copy()
    unique(main_intervals, ["station", "target", "method"], "N6 main")
    main_intervals["main_class"] = interval_classes(
        main_intervals, "interval_eligible", "N6 main"
    )
    main_intervals = main_intervals[[
        "station", "target", "method", "estimate", "main_class"
    ]].rename(columns={"estimate": "main_estimate"})

    def paired_summary(group):
        """One observation per station after reducing repeated variants."""
        paired_estimates = group.loc[
            group["_finite_pair"], ["station", "change"]
        ]
        station_changes = paired_estimates.groupby("station").change.median()
        comparable = group.loc[group["_interval_pair"]]
        any_change = comparable.groupby("station")["_class_changed"].any()
        any_reversal = comparable.groupby("station")["_direction_reversed"].any()
        return {
            "n_source_station_variants": len(group),
            "n_stations": group.station.nunique(),
            "n_estimate_pairs": len(paired_estimates),
            "n_stations_with_estimate_pairs": len(station_changes),
            "median_change":
                station_changes.median() if len(station_changes) else pd.NA,
            "n_interval_pairs": len(comparable),
            "n_stations_with_interval_pairs": len(any_change),
            "n_stations_interval_class_changed": int(any_change.sum()),
            "share_stations_interval_class_changed":
                any_change.mean() if len(any_change) else pd.NA,
            "n_stations_direction_reversed": int(any_reversal.sum()),
            "share_stations_direction_reversed":
                any_reversal.mean() if len(any_reversal) else pd.NA,
            "n_unmatched_main_rows": int(group["_merge"].eq("left_only").sum()),
        }

    sa_rows, variant_rows = [], []
    for number in range(1, 6):
        source = f"sensitivity_SA{number}.csv"
        sa = read(source, [
            "station", "analysis", "variant", "status", "target", "method",
            "estimate", "lower", "upper", "eligible",
        ])
        require(sa.analysis.eq(f"SA{number}").all(),
                f"N6: unexpected analysis in {source}")
        sa = sa.loc[
            sa.target.isin(PRIMARY)
            & sa.method.isin(["logit_wald", "log_wald", "probability_wald"])
        ].copy()
        require(not sa.empty, f"N6: no requested targets in {source}")
        unique(sa, ["station", "variant", "target", "method"], source)
        sa["sa_class"] = interval_classes(sa, "eligible", source)
        joined = sa.merge(
            main_intervals, on=["station", "target", "method"],
            how="left", validate="many_to_one", indicator=True,
        )
        # A failed/missing sensitivity estimate remains unavailable.
        def isfinite(value):
            return pd.notna(value) and math.isfinite(float(value))
        joined["_finite_pair"] = (
            joined.estimate.map(isfinite)
            & joined.main_estimate.map(isfinite)
            & joined["_merge"].eq("both")
            & joined.status.eq("completed")
        )
        joined["change"] = joined.estimate - joined.main_estimate
        joined["_interval_pair"] = (
            joined.status.eq("completed")
            & joined["_merge"].eq("both")
            & joined.sa_class.ne("no eligible interval")
            & joined.main_class.ne("no eligible interval")
        )
        joined["_class_changed"] = joined.sa_class.ne(joined.main_class)
        joined["_direction_reversed"] = (
            (joined.sa_class.eq("entirely above 1")
             & joined.main_class.eq("entirely below 1"))
            | (joined.sa_class.eq("entirely below 1")
               & joined.main_class.eq("entirely above 1"))
        )
        wide = {
            "analysis": f"SA{number}",
            "join_keys": "station,target,method",
            "sensitivity_row_keys": "station,variant,target,method",
            "n_variants": sa.variant.nunique(),
            "variant_values": ";".join(sorted(sa.variant.astype(str).unique())),
            "station_reduction":
                "median paired estimate change across available variants; "
                "any interval-class change across comparable variants",
        }
        for (target, method), group in joined.groupby(
            ["target", "method"], sort=True
        ):
            target_label = {
                PRIMARY[0]: "g_A_u_one_third",
                PRIMARY[1]: "g_A_u_one",
                PRIMARY[2]: "PR_g_A",
            }[target]
            prefix = f"{target_label}__{method}"
            for field, value in paired_summary(group).items():
                wide[f"{prefix}__{field}"] = value
        sa_rows.append(wide)
        for (variant, target, method), group in joined.groupby(
            ["variant", "target", "method"], sort=True, dropna=False
        ):
            variant_rows.append({
                "analysis": f"SA{number}", "variant": variant,
                "target": target, "method": method,
                **paired_summary(group),
            })
    table("N6_sensitivity_summary", [
        (
            "One row per sensitivity analysis", pd.DataFrame(sa_rows),
            [f"sensitivity_SA{i}.csv" for i in range(1, 6)]
            + ["probabilities.csv", "ratios.csv"],
            "Left join sensitivity rows to the main analysis on "
            "(station,target,method), validated many-to-one; variant remains "
            "a sensitivity-only key. Recompute changes as sensitivity minus "
            "main estimate rather than trusting stored change fields. "
            "For each target/method, first take the median change within "
            "station across available variants, then the median across "
            "stations. Interval-class-change share counts stations with any "
            "change among above/below/containing 1 over stations with at "
            "least one eligible paired interval. Direction reversal requires "
            "above-to-below or below-to-above. Missing pairs are excluded "
            "from those denominators and counted. For probability g_A, 1 is "
            "a boundary, not a no-change reference; PR:g_A is the meaningful "
            "no-change comparison. SA1 describes its source station subset, "
            "not an inferred full-network sensitivity.",
        ),
        (
            "Variant-specific paired summaries", pd.DataFrame(variant_rows),
            [f"sensitivity_SA{i}.csv" for i in range(1, 6)]
            + ["probabilities.csv", "ratios.csv"],
            "Same join, eligibility and class definitions, separately for "
            "each variant/target/method. With one variant, the median change "
            "is the station-paired median. This preserves SA1 leave-one-year "
            "variants and both SA5 orders instead of presenting a pooled "
            "variant median as a distinct fitted model.",
        ),
    ])


def main():
    # Validate all main inputs before creating any deliverables.
    mc_cols = [
        "stage", "scenario", "N", "method", "target", "status",
        "truth_validated", "truth_not_validated", "scheduled",
        "unit_executed", "prerequisite_ok", "interval_evaluated",
        "failed", "boundary", "eligible", "estimate_eligible",
        "coverage", "coverage_mcse", "bias", "relative_bias", "rmse",
        "median_transformed_width", "width_scale", "truth", "truth_se",
    ]
    mc = read("mc_summary.csv", mc_cols)
    unique(mc, ["stage", "scenario", "N", "method", "target"], "MC")
    expected_rows = []
    for scenario, n, target in product(SCENARIOS, YEARS, TARGETS):
        transformed = "log_wald" if target.startswith("PR:") else "logit_wald"
        expected_rows.extend([
            (scenario, n, transformed, target),
            (scenario, n, "probability_wald", target),
        ])
        if scenario in ["S4", "S4-BIC"]:
            expected_rows.append((scenario, n, "sandwich_" + transformed, target))
    for scenario, target in product(SCENARIOS, PRIMARY):
        expected_rows.append((scenario, 50, "profile", target))
    for scenario, target in product(["S3b", "S4"], TARGETS):
        expected_rows.append((scenario, 50, "bootstrap_percentile", target))
    for scenario, target in product(["S2-sel", "S4-sel"], TARGETS):
        transformed = "log_wald" if target.startswith("PR:") else "logit_wald"
        expected_rows.extend([
            (scenario, 50, transformed, target),
            (scenario, 50, "probability_wald", target),
        ])
        if scenario == "S4-sel":
            expected_rows.append((scenario, 50, "sandwich_" + transformed, target))
    expected(mc, ["scenario", "N", "method", "target"], expected_rows, "MC")

    validated = boolean(mc.truth_validated, "MC truth_validated")
    d5 = (
        mc.scenario.isin(["S4", "S4-BIC", "S4-sel"])
        & mc.target.isin(["PR:g_B", "PR:g_C"])
    )
    require((~validated).equals(d5), "Unexpected truth-validation pattern")
    finite(mc, ["scheduled", "eligible", "failed", "boundary"], "MC")
    require((mc.scheduled > 0).all(), "Nonpositive scheduled count")
    require((mc.eligible <= mc.scheduled).all(), "Eligible exceeds scheduled")
    for method, count in [("profile", 75), ("bootstrap_percentile", 50)]:
        require(mc.loc[mc.method.eq(method), "scheduled"].eq(count).all(),
                f"D4 scheduled count mismatch: {method}")
    require(mc.loc[mc.method.eq("profile"), "N"].eq(50).all(),
            "Unexpected profile N")
    finite(mc.loc[validated & mc.eligible.gt(0)],
           ["coverage", "coverage_mcse"], "Evaluable MC")

    coverage = read("oos_coverage.csv", [
        "model", "statistic", "level", "n", "observed_membership",
        "mean_forecast_probability", "discrepancy", "within_five_points",
        "set_definition",
    ])
    pit = read("oos_pit_bands.csv", [
        "model", "statistic", "bin", "block_length", "B", "share",
        "pointwise_lower", "pointwise_upper", "simultaneous_lower",
        "simultaneous_upper", "M", "critical", "result",
    ])
    rps = read("oos_rps_comparison.csv", [
        "statistic", "reference", "block_length", "B", "n_pairs",
        "n_years", "mean_difference", "difference_lower", "difference_upper",
        "relative_skill", "skill_lower", "skill_upper",
    ])
    zero = read("oos_pit_zero_mass_counts.csv", [
        "model", "statistic", "n_forecasts",
        "n_zero_mass_upper", "n_zero_mass_lower",
    ])
    models = ["model", "R1", "R2", "R3", "frozen_trend"]
    expected(coverage, ["model", "statistic", "level"],
             product(models, ["W", "R", "S"], [.8, .95]), "OOS sets")
    expected(pit, ["model", "statistic", "block_length", "bin"],
             product(models, ["W", "R", "S"], [1, 3], range(10)), "PIT")
    expected(rps, ["statistic", "reference", "block_length"],
             product(["W", "R", "S"], ["R1", "R2", "R3"], [1, 3]), "RPS")
    expected(zero, ["model", "statistic"],
             product(models, ["W", "R", "S"]), "Zero-mass counts")
    unique(coverage, ["model", "statistic", "level"], "OOS sets")
    unique(pit, ["model", "statistic", "block_length", "bin"], "PIT")
    unique(rps, ["statistic", "reference", "block_length"], "RPS")
    unique(zero, ["model", "statistic"], "Zero-mass counts")
    require(pit.result.isin([
        "no detected miscalibration", "miscalibration detected"
    ]).all(), "Unexpected PIT wording")
    finite(pit, ["share", "pointwise_lower", "pointwise_upper",
                 "simultaneous_lower", "simultaneous_upper", "M", "critical"],
           "PIT")
    finite(coverage, ["observed_membership", "mean_forecast_probability"],
           "OOS sets")

    interval_cols = [
        "station", "target", "method", "estimate", "lower", "upper",
        "status", "interval_eligible", "conditional_on_selected_model",
    ]
    probabilities = read("probabilities.csv", interval_cols)
    ratios = read("ratios.csv", interval_cols)
    network = read("network_pr.csv", [
        "target", "method", "scheduled_stations", "estimate_stations",
        "interval_stations", "median", "q25", "q75", "iqr",
        "share_excluding_one", "stations_without_eligible_interval",
        "denominator", "descriptive",
    ])
    showcase = read("showcase_stations.csv", [
        "station", "city", "name", "distance_km", "test_years_usable",
    ])
    unique(showcase, ["station"], "Showcase")
    require(set(showcase.city) ==
            {"New York", "Chicago", "Atlanta", "Phoenix", "Seattle"},
            "Missing/unexpected showcase city")
    pmf = read("pmf_showcase.csv", [
        "station", "u", "statistic", "outcome", "probability",
    ])
    unique(probabilities, ["station", "target", "method"], "Probabilities")
    unique(ratios, ["station", "target", "method"], "Ratios")
    unique(network, ["target", "method"], "Network")
    unique(pmf, ["station", "u", "statistic", "outcome"], "PMF")
    for df, targets, methods, name in [
        (probabilities, PRIMARY[:2], ["logit_wald", "probability_wald", "profile"],
         "Showcase probabilities"),
        (ratios, ["PR:g_A"], ["log_wald", "probability_wald", "profile"],
         "Showcase ratios"),
    ]:
        expected(df, ["station", "target", "method"],
                 product(showcase.station, targets, methods), name)
    expected(network, ["target", "method"],
             product(["PR:g_A"], ["log_wald", "probability_wald", "profile"]),
             "Network")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7,
        "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.transparent": False,
    })
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    display_mc = mc.copy()
    for col in ["coverage", "coverage_mcse", "bias", "relative_bias", "rmse"]:
        display_mc[col] = display_mc[col].astype(object)
        display_mc.loc[d5, col] = "not evaluable"
    display_mc.loc[d5, "status"] = "not evaluable"
    # Coverage needs more than one evaluated interval (S5, g_A at u = 1).
    few = mc.interval_evaluated.le(1)
    for col in ["coverage", "coverage_mcse"]:
        display_mc[col] = display_mc[col].astype(object)
        display_mc.loc[few, col] = "not evaluable"
    main_mc = display_mc[
        display_mc.scenario.isin(SCENARIOS)
        & display_mc.target.isin(PRIMARY)
    ]
    table("T1_mc_coverage", [
        ("Primary targets", main_mc, ["mc_summary.csv"],
         "Scenarios S1/S2/S3a/S3b/S4/S4-BIC/S5; g_A at both u values "
         "and PR:g_A; all available methods, including sandwich.")
    ])

    pit_test = pit.drop(columns=[
        "bin", "share", "pointwise_lower", "pointwise_upper",
        "simultaneous_lower", "simultaneous_upper",
    ]).drop_duplicates()
    unique(pit_test, ["model", "statistic", "block_length"], "PIT decisions")
    table("T2_oos", [
        ("Paired RPS comparisons", rps, ["oos_rps_comparison.csv"],
         "All statistics, references and block lengths; source intervals."),
        ("Central predictive sets", coverage, ["oos_coverage.csv"],
         "All models/statistics/levels; actual mean set probability."),
        ("PIT decisions", pit_test, ["oos_pit_bands.csv"],
         "One identical decision record per model/statistic/block length."),
        ("Zero-mass extreme misses", zero, ["oos_pit_zero_mass_counts.csv"],
         "All rows, retaining separate lower/upper counts (D6)."),
    ])

    def showcase_rows(df, targets):
        selected = df[df.target.isin(targets)]
        return showcase[[
            "station", "city", "name", "distance_km", "test_years_usable"
        ]].merge(selected, on="station", how="inner", validate="one_to_many")

    table("T3_application", [
        ("Network PR", network, ["network_pr.csv"], "All source rows."),
        ("Showcase g_A", showcase_rows(probabilities, PRIMARY[:2]),
         ["probabilities.csv", "showcase_stations.csv"],
         "Five fixed showcase stations; g_A at u=1/3 and u=1; all methods."),
        ("Showcase PR", showcase_rows(ratios, ["PR:g_A"]),
         ["ratios.csv", "showcase_stations.csv"],
         "Five fixed showcase stations; PR:g_A; all methods."),
    ])

    # F2: retain source values; mark out-of-range point estimates at the edge.
    # Error bars remain observed coverage +/-2 source MCSE.
    f2 = mc[mc.scenario.isin(SCENARIOS) & mc.target.isin(PRIMARY)].copy()
    # Not evaluable: at most one interval evaluated; coverage is not plotted.
    f2["not_evaluable"] = f2.interval_evaluated.le(1)
    f2.loc[f2.not_evaluable, ["coverage", "coverage_mcse"]] = float("nan")
    f2["nominal"] = .95
    f2["success_lower"] = .95 - 2 * (.95 * .05 / f2.scheduled).pow(.5)
    f2["success_upper"] = .95 + 2 * (.95 * .05 / f2.scheduled).pow(.5)
    f2["coverage_lower_2mcse"] = f2.coverage - 2 * f2.coverage_mcse
    f2["coverage_upper_2mcse"] = f2.coverage + 2 * f2.coverage_mcse
    f2["display_ymin"] = .70
    f2["display_ymax"] = 1.00
    f2["coverage_clipped"] = f2.coverage.lt(.70) | f2.coverage.gt(1.00)
    f2["clip_direction"] = ""
    f2.loc[f2.coverage.lt(.70), "clip_direction"] = "below"
    f2.loc[f2.coverage.gt(1.00), "clip_direction"] = "above"
    f2["coverage_display"] = f2.coverage.clip(.70, 1.00)
    f2["errorbar_clipped"] = (
        f2.coverage_lower_2mcse.lt(.70)
        | f2.coverage_upper_2mcse.gt(1.00)
    )
    method_groups = [
        ["logit_wald", "log_wald"],
        ["probability_wald"],
        ["profile"],
        ["bootstrap_percentile"],
        ["sandwich_logit_wald", "sandwich_log_wald"],
    ]
    colors = PALETTE + ["#000000"]
    markers = MARKERS + ["x"]
    labels = ["Transformed Wald", "Probability Wald", "Profile",
              "Bootstrap", "Sandwich"]
    fig, axes = plt.subplots(7, 3, figsize=(174/25.4, 250/25.4),
                             sharex=True, sharey=True, layout="constrained")
    for i, scenario in enumerate(SCENARIOS):
        for j, target in enumerate(PRIMARY):
            ax = axes[i, j]
            sub = f2[(f2.scenario == scenario) & (f2.target == target)]
            for k, methods in enumerate(method_groups):
                g = sub[sub.method.isin(methods)].sort_values("N")
                if g.empty or g.coverage.isna().all():
                    continue  # nothing evaluable: no band either
                ax.fill_between(
                    g.N.to_numpy(), g.success_lower.to_numpy(),
                    g.success_upper.to_numpy(), color=colors[k], alpha=.06
                )
                ax.vlines(g.N, g.success_lower, g.success_upper,
                          color=colors[k], alpha=.25, linewidth=2)
                ax.errorbar(g.N, g.coverage, yerr=2*g.coverage_mcse,
                            color=colors[k], marker=markers[k],
                            linestyle="-" if k in [0, 1, 4] else "none",
                            linewidth=.7, markersize=3, capsize=1)
                for direction, symbol in [("below", "v"), ("above", "^")]:
                    clipped = g[g.clip_direction.eq(direction)]
                    if not clipped.empty:
                        ax.scatter(
                            clipped.N, clipped.coverage_display,
                            marker=symbol, s=22, color=colors[k],
                            edgecolors="white", linewidths=.35,
                            clip_on=False, zorder=6,
                        )
            ax.axhline(.95, color=".35", linestyle=":", linewidth=.6)
            ax.set_ylim(.70, 1.00)
            ax.set_yticks([.70, .80, .90, .95, 1.00])
            ax.set_xticks(YEARS)
            if j == 0:
                ax.set_ylabel(f"{scenario}\nCoverage")
            if i == 6:
                ax.set_xlabel("N (years)")
    handles = [
        Line2D([], [], color=c, marker=m, label=l, linewidth=.7)
        for c, m, l in zip(colors, markers, labels)
    ]
    if f2.coverage_clipped.any():
        handles.append(Line2D(
            [], [], color=".25", marker="v", linestyle="none",
            label="Point outside axis range",
        ))
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    for j, label in enumerate(["g_A(1/3)", "g_A(1)", "PR of g_A"]):
        axes[0, j].set_xlabel(label)
        axes[0, j].xaxis.set_label_position("top")
    savefig(fig, "F2_coverage", f2[[
        "scenario", "N", "method", "target", "scheduled", "eligible",
        "failed", "boundary", "coverage", "coverage_mcse", "nominal",
        "success_lower", "success_upper",
        "coverage_lower_2mcse", "coverage_upper_2mcse",
        "display_ymin", "display_ymax", "coverage_display",
        "coverage_clipped", "clip_direction", "errorbar_clipped",
        "interval_evaluated", "not_evaluable",
    ]], ["mc_summary.csv"],
        "Primary targets/all main scenarios/all methods; bands use scheduled "
        "replicates; error bars use exported coverage MCSE. "
        "Single-N methods are points, without interpolated ribbons. "
        "Axis range .70-1.00; downward/upward edge triangles mark point "
        "estimates outside the range. CSV identifies clipped points and "
        "error bars; coverage and MCSE are blank where not_evaluable is "
        "True (interval_evaluated <= 1); source values are in mc_summary.csv.")

    # F3: one figure-level legend, reserved above all panels.
    fig, axes = plt.subplots(2, 3, figsize=(174/25.4, 110/25.4),
                             layout="constrained")
    plotted = []
    for i, statistic in enumerate(["W", "S"]):
        for j, block in enumerate([1, 3]):
            ax = axes[i, j]
            g = pit[(pit.model == "model") & (pit.statistic == statistic)
                    & (pit.block_length == block)].sort_values("bin").copy()
            g["x"] = (g.bin + .5) / 10
            g["null_share"] = .1
            g["panel"] = f"{statistic}: block {block}"
            ax.fill_between(g.x.to_numpy(), g.simultaneous_lower.to_numpy(),
                            g.simultaneous_upper.to_numpy(),
                            color=PALETTE[0], alpha=.15)
            ax.vlines(g.x, g.pointwise_lower, g.pointwise_upper,
                      color=PALETTE[0], linewidth=1.5)
            ax.plot(g.x, g.share, "s", color="black", markersize=3)
            ax.axhline(.1, color=".35", linestyle=":", linewidth=.7)
            ax.set(
                xlim=(0, 1), ylim=(0, .4),
                xlabel=("PIT (year-block bootstrap)" if block == 1
                        else "PIT (3-year moving block)"),
                ylabel=f"{statistic}: PIT mass share",
            )
            ax.text(.02, .97, g.result.iloc[0].replace(" ", "\n", 1),
                    transform=ax.transAxes, va="top", fontsize=7)
            plotted.append(g)
        ax = axes[i, 2]
        g = coverage[(coverage.model == "model")
                     & (coverage.statistic == statistic)].copy()
        g["panel"] = f"{statistic}: predictive sets"
        for k, (_, row) in enumerate(g.sort_values("level").iterrows()):
            ax.scatter(row.mean_forecast_probability, row.observed_membership,
                       color=PALETTE[k], marker=MARKERS[k], s=20)
        ax.plot([0, 1], [0, 1], ":", color=".35", linewidth=.7)
        ax.set(xlim=(0, 1), ylim=(0, 1),
               xlabel="Mean forecast set probability",
               ylabel=f"{statistic}: observed membership")
        plotted.append(g)
    f3_handles = [
        Patch(facecolor=PALETTE[0], alpha=.15, label="Simultaneous"),
        Line2D([], [], color=PALETTE[0], marker="|", markersize=8,
               linestyle="none", label="Pointwise"),
        Line2D([], [], color="black", marker="s", markersize=3,
               linestyle="none", label="Observed"),
        Line2D([], [], color=PALETTE[0], marker=MARKERS[0],
               linestyle="none", label="Level 0.8"),
        Line2D([], [], color=PALETTE[1], marker=MARKERS[1],
               linestyle="none", label="Level 0.95"),
    ]
    fig.legend(handles=f3_handles, loc="outside upper center",
               ncol=len(f3_handles), columnspacing=1.2, handlelength=1.5)
    savefig(fig, "F3_calibration",
            pd.concat(plotted, ignore_index=True, sort=False),
            ["oos_pit_bands.csv", "oos_coverage.csv"],
            "Model='model', statistics W/S; PIT block lengths 1/3; "
            "sets at levels .80/.95. Bands copied unchanged; "
            "PIT x=(bin+.5)/10, null=.1; set identity line spans [0,1].")

    # F4: retain full support in the CSV; change only the display window.
    w = pmf[pmf.statistic.eq("W")].copy()
    expected(w, ["station", "u"],
             product(showcase.station, [1/3, 1.0]), "W showcase")
    finite(w, ["outcome", "probability"], "W showcase")
    require(w.probability.between(0, 1).all(), "Invalid PMF probability")
    for key, g in w.groupby(["station", "u"]):
        require(set(g.outcome) == set(range(366)),
                f"Incomplete annual W support: {key}")
        require(abs(g.probability.sum() - 1) < 1e-8,
                f"W PMF does not sum to one: {key}")
    w = w.merge(showcase[["station", "city", "name"]],
                on="station", validate="many_to_one")

    # Sum upper tails directly, avoiding subtraction from nearly one.
    w["upper_tail_mass"] = float("nan")
    cutoffs = []
    for _, g in w.groupby(["station", "u"]):
        g = g.sort_values("outcome")
        tail = g.probability.iloc[::-1].cumsum().iloc[::-1].shift(
            -1, fill_value=0
        )
        w.loc[g.index, "upper_tail_mass"] = tail
        candidates = g.loc[tail.lt(1e-3), "outcome"]
        require(not candidates.empty, "No W tail cutoff found")
        cutoffs.append(int(candidates.iloc[0]))
    common_wmax = max(cutoffs)
    require(common_wmax > 0, "Degenerate W display range")
    w["display_xmax"] = common_wmax
    w["within_display"] = w.outcome.le(common_wmax)
    tail_at_limit = w[w.outcome.eq(common_wmax)].set_index(
        ["station", "u"]
    ).upper_tail_mass
    require(tail_at_limit.lt(1e-3).all(),
            "Common W cutoff does not satisfy the tail criterion")
    w["omitted_upper_tail_mass"] = [
        tail_at_limit.loc[(station, u)]
        for station, u in zip(w.station, w.u)
    ]

    fig, axes = plt.subplots(5, 1, figsize=(174/25.4, 180/25.4),
                             sharex=True, sharey=True, layout="constrained")
    for ax, row in zip(axes, showcase.itertuples()):
        for k, u in enumerate([1/3, 1.0]):
            g = w[(w.station == row.station) & (w.u == u)].sort_values("outcome")
            stems = ax.vlines(
                g.outcome, 0, g.probability, color=PALETTE[k],
                linewidth=1.0 if k == 0 else .8,
                linestyles=["solid", "dashed"][k],
                alpha=.85, zorder=2+k,
            )
            stems.set_clip_on(True)
            ax.scatter(
                g.outcome, g.probability, color=PALETTE[k],
                marker=MARKERS[k], s=5, linewidths=.4,
                facecolors="none" if k == 1 else PALETTE[k],
                zorder=4+k,
            )
            p0 = g.loc[g.outcome.eq(0), "probability"].iloc[0]
            ax.plot(
                [0, 0], [0, p0], color=PALETTE[k],
                linestyle=["-", "--"][k], linewidth=1.2,
                clip_on=False, zorder=6+k,
            )
            ax.scatter(
                [0], [p0], color=PALETTE[k], marker=MARKERS[k],
                s=12, facecolors="none" if k == 1 else PALETTE[k],
                linewidths=.7, clip_on=False, zorder=8+k,
            )
        ax.set_ylabel("Probability")
        ax.text(.98, .9, f"{row.city}: {row.name}",
                ha="right", va="top", transform=ax.transAxes, fontsize=7)
        ax.set_xlim(0, common_wmax)
        ax.set_ylim(bottom=0)
    f4_handles = [
        Line2D([], [], color=PALETTE[k], marker=MARKERS[k],
               linestyle=["-", "--"][k],
               markerfacecolor=PALETTE[k] if k == 0 else "none",
               label=["1975 (u=1/3)", "2025 (u=1)"][k])
        for k in range(2)
    ]
    fig.legend(handles=f4_handles, loc="outside upper center", ncol=2)
    axes[-1].set_xlabel("W: qualifying hot-spell days in the year (days)")
    savefig(fig, "F4_showcase_pmf", w, ["pmf_showcase.csv",
            "showcase_stations.csv"],
            "Statistic W; all five fixed showcase stations, both u values. "
            f"Display 0-{common_wmax}: smallest common integer cutoff with "
            "P(W>cutoff)<1e-3 for every PMF. Discrete stems; no smoothing "
            "or renormalisation. CSV retains full support 0-365, visibility "
            "flags, upper tails and omitted upper-tail mass.")

    # Retain the existing Wald station order for the supplementary panels.
    base = ratios[(ratios.target == "PR:g_A")
                  & (ratios.method == "log_wald")].copy()
    unique(base, ["station"], "F5 station order")
    finite(base, ["estimate"], "F5 ordering")
    order = base.sort_values(["estimate", "station"])[["station"]].copy()
    order["rank"] = range(1, len(order) + 1)
    f5 = ratios[ratios.target.eq("PR:g_A")].merge(
        order, on="station", validate="many_to_one"
    )
    expected(f5, ["station", "method"],
             product(order.station, ["log_wald", "probability_wald", "profile"]),
             "F5 intervals")

    # Main F5 must actually use the profile ordering named by its label.
    profile_order = ratios[
        ratios.target.eq("PR:g_A") & ratios.method.eq("profile")
    ].copy()
    unique(profile_order, ["station"], "F5 profile station order")
    finite(profile_order, ["estimate"], "F5 profile ordering")
    require(set(profile_order.station) == set(order.station),
            "F5: profile and Wald station inventories differ")
    profile_order = profile_order.sort_values(
        ["estimate", "station"]
    )[["station"]].copy()
    profile_order["rank"] = range(1, len(profile_order) + 1)

    def draw_pr_panel(ax, method, color, marker, label, log_scale=False,
                      rank_order=None):
        g = f5[f5.method.eq(method)].copy()
        if rank_order is not None:
            g = g.drop(columns="rank").merge(
                rank_order, on="station", how="left", validate="one_to_one"
            )
            finite(g, ["rank"], "F5 profile ranks")
        ok = boolean(g.interval_eligible, "F5 interval eligibility")
        finite(g.loc[ok], ["estimate", "lower", "upper"], "F5 intervals")
        require((g.loc[ok, "lower"] <= g.loc[ok, "upper"]).all(),
                "Reversed F5 interval")
        if log_scale:
            finite(g, ["estimate"], "F5 log-axis estimates")
            require(g.estimate.gt(0).all(),
                    "Nonpositive profile estimate cannot use a log PR axis")
            require(g.loc[ok, ["lower", "upper"]].gt(0).all().all(),
                    "Nonpositive profile endpoint cannot use a log PR axis")
            ax.set_xscale("log")
        ax.hlines(g.loc[ok, "rank"], g.loc[ok, "lower"], g.loc[ok, "upper"],
                  color=color, linewidth=.45, alpha=.55)
        ax.scatter(g.estimate, g["rank"], s=3, color=color, marker=marker)
        if (~ok).any():
            ax.scatter(g.loc[~ok, "estimate"], g.loc[~ok, "rank"],
                       marker="x", color="black", s=12)
        ax.axvline(1, color=".35", linestyle=":", linewidth=.7)
        ax.set_xlabel(label)
        ax.set_ylim(.5, len(order) + .5)
        return g

    fig, ax = plt.subplots(figsize=(174/25.4, 140/25.4),
                           layout="constrained")
    profile_data = draw_pr_panel(
        ax, "profile", PALETTE[2], MARKERS[2],
        "Profile PR (log scale)", log_scale=True, rank_order=profile_order,
    )
    ax.autoscale_view()
    lo, hi = ax.get_xlim()
    ax.set_xlim(min(lo, .25), max(hi, 4))
    ax.xaxis.set_major_locator(FixedLocator([.25, .5, 1, 2, 4]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.25", "0.5", "1", "2", "4"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Station rank by profile point estimate")
    savefig(fig, "F5_network_pr", profile_data,
            ["ratios.csv", "network_pr.csv"],
            "PR:g_A; profile only; stations ranked by profile estimate, "
            "ties by ID. Log PR axis with ticks .25/.5/1/2/4 and limits "
            "expanded to retain all eligible interval endpoints. "
            "Nonpositive profile values cause an explicit error. "
            "Source intervals unchanged; ineligible intervals omitted and "
            "estimates marked x. Reference PR=1; network summaries in T3.")

    # Supplement retains the existing Wald ordering and linear scales.
    fig, axes = plt.subplots(1, 2, figsize=(174/25.4, 140/25.4),
                             sharex=True, sharey=True, layout="constrained")
    supplement_data = []
    for k, method in enumerate(["log_wald", "probability_wald"]):
        supplement_data.append(draw_pr_panel(
            axes[k], method, PALETTE[k], MARKERS[k],
            ["Log-Wald PR", "Probability-Wald PR"][k],
        ))
    axes[0].set_ylabel("Station rank by Log-Wald point estimate")
    savefig(
        fig, "S_F5_network_pr_methods",
        pd.concat(supplement_data, ignore_index=True),
        ["ratios.csv", "network_pr.csv"],
        "PR:g_A; log_wald/probability_wald; original log-Wald station ranks. "
        "Shared linear PR scale retains negative probability-Wald limits. "
        "Source intervals unchanged; ineligible intervals omitted and "
        "estimates marked x. Reference PR=1.",
    )

    table("S1_mc_other_targets", [
        ("Other targets", display_mc[~display_mc.target.isin(PRIMARY)],
         ["mc_summary.csv"], "Nonprimary targets; all scenarios and methods; D5 applied."),
    ])
    table("S2_mc_selection_arms", [
        ("Selection-arm inference",
         display_mc[display_mc.scenario.isin(["S2-sel", "S4-sel"])],
         ["mc_summary.csv"], "S2-sel/S4-sel; all targets and methods; D5 applied."),
        ("Selected structures", read("mc_selection.csv", [
            "stage", "scenario", "N", "replicate", "status", "K",
            "interaction", "m",
        ]), ["mc_selection.csv"], "All rows; no aggregation."),
    ])

    sensitivity_cols = [
        "station", "analysis", "variant", "status", "target", "method",
        "primary_estimate", "estimate_change", "estimate", "lower", "upper",
        "interval_status", "eligible", "conditional_on_selected_structure",
        "design_names",
    ]
    for number in range(1, 6):
        source_table(f"S{number+2}_SA{number}",
                     f"sensitivity_SA{number}.csv", sensitivity_cols)
    source_table("S8_SA6_screen", "sensitivity_SA6.csv", [
        "station", "analysis", "variant", "status", "screen_K",
        "screen_change_after", "screen_excluded", "screen_n", "screen_p",
        "screen_p_method", "screen_status", "screen_years",
    ])
    sa6_specs = [
        ("network_membership", ["station", "retained"]),
        ("network_pr", list(network.columns)),
        ("model_selection", ["station", "K", "interaction", "m"]),
        ("design_eigen", ["station", "target", "design_eigen_min",
                          "gradient_norm", "complete_common_transitions",
                          "dropped_transitions"]),
        ("oos_rps_comparison", list(rps.columns)),
        ("oos_coverage", list(coverage.columns)),
        ("oos_pit_bands", list(pit.columns)),
        ("oos_pit_zero_mass_counts", list(zero.columns)),
        ("probabilities", interval_cols),
        ("ratios", interval_cols),
        ("tail_prob_2025", ["station", "statistic", "status", "u", "probability"]),
    ]
    for suffix, columns in sa6_specs:
        source_table(f"S8_SA6_{suffix}",
                     f"sensitivity_SA6_{suffix}.csv", columns)

    source_table("S9_interannual_acf", "interannual_acf.csv",
                 ["stage", "station", "n_years", "n_pairs", "acf1", "status"])
    source_table("S10_frozen_trend_scores", "oos_frozen_trend.csv",
                 ["station", "year", "statistic", "model", "rps"])
    frozen_sections = []
    for label, df, source in [
        ("Predictive sets", coverage, "oos_coverage.csv"),
        ("PIT bands and decisions", pit, "oos_pit_bands.csv"),
        ("Zero-mass misses", zero, "oos_pit_zero_mass_counts.csv"),
    ]:
        frozen_sections.append((
            label, df[df.model.eq("frozen_trend")], [source],
            "model='frozen_trend'; all source statistics and block lengths/levels."
        ))
    table("S10_frozen_trend_diagnostics", frozen_sections)
    source_table("S11_tail_prob_2025", "tail_prob_2025.csv",
                 ["station", "statistic", "status", "u", "probability"])
    source_table("S12_model_selection", "model_selection.csv",
                 ["station", "K", "interaction", "m"])
    source_table("S13_mc_truth_precision", "mc_truth.csv", [
        "scenario", "N", "target", "truth", "truth_se", "validated", "source",
        "trajectories_per_target_year", "coverage_R", "coverage_se",
        "truth_se_limit",
    ])
    source_table("S14_mc_width_status", "mc_width_status.csv", [
        "stage", "scenario", "N", "method", "target", "scheduled",
        "width_available", "invalid_probability_wald_endpoints", "width_missing",
    ])
    source_table("S15_showcase_other_targets", "probabilities.csv", interval_cols)
    source_table("S16_network_other_ratios", "ratios.csv", interval_cols)

    # Additive summary exports; no source CSVs are modified.
    summary_exports(mc, probabilities, ratios)

    README.extend([
        "",
        "## Display conventions",
        "",
        "- F2: error bars are ±2 exported coverage MCSE; pale nominal bands "
        "use ±2 sqrt(.95*.05/scheduled). These are Monte Carlo diagnostics, "
        "not application confidence intervals. The y-axis spans .70-1.00; "
        "edge triangles identify clipped estimates. CSV columns retain "
        "original values and identify clipping.",
        "- N4: pass/fail uses eligible coverage counts rather than scheduled "
        "counts. F2 bands use scheduled replicates; N4 is the explicit table "
        "for the requested evaluated-count criterion.",
        "- F3: pointwise/simultaneous PIT bands and test wording are copied "
        "from the summary output; sets use actual mean predictive probability. "
        "One legend sits above the panels.",
        "- F4: discrete stems retain the zero spike. The common display "
        "cutoff is the smallest integer with upper-tail mass below 1e-3 "
        "for every displayed PMF. Full support and omitted tail masses "
        "remain in the CSV; probabilities are not renormalised.",
        "- F5: profile intervals use a log PR axis and profile point-estimate "
        "ranks; nonpositive profile values cause an explicit error. "
        "S_F5_network_pr_methods retains log-Wald ranks and two Wald panels "
        "on a shared linear scale. Horizontal segments are source 95% "
        "parameter intervals; station rank is descriptive.",
        "- N1: no positive A3/A4 numerical cutoff is specified in the plan. "
        "Nonpositive/zero diagnostics are reported without inventing one.",
        "- N2: excluded index-years are unavailable from the permitted "
        "sources; missing-day totals are not substituted for index-years.",
        "- N3: unrecorded error types and production CPU hours remain "
        "unavailable. Lipschitz differences are not numerical errors.",
        "- N6: join keys, variant handling, eligibility, interval-class "
        "definitions and station denominators are stated in the table.",
        "- CSVs retain source precision. Markdown missing values use a dash; "
        "D5 truth-dependent performance metrics explicitly say 'not evaluable'.",
        "- Plot data CSVs include source uncertainty values and derived "
        "plotting coordinates. F2 retains clipped points; F4 retains full "
        "support with explicit visibility flags.",
        "",
        "## Verification still required",
        "",
        "Open every exported PNG/PDF at final size to check clipping, "
        "overlap and readability. This script does not establish journal "
        "compliance or replace visual review.",
    ])
    (TAB / "README.md").write_text("\n".join(README) + "\n", encoding="utf-8")
    print("Wrote results displays. Visual verification is still required.")


if __name__ == "__main__":
    main()
