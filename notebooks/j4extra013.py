"""stage13 scientific additions, including stage14 deviation D3(d).

Monte Carlo trajectories remain separate from observed station data.
SA1-SA6 report Wald intervals only. Primary application profiles are unchanged.
"""
from dataclasses import dataclass
import calendar
import json
import time
import traceback

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from j4audit015 import smoke_mode

BASE_DESIGN = None


@dataclass(frozen=True)
class Extended:
    base: object
    arm: str

    @property
    def m(self):
        return self.base.m

    @property
    def K(self):
        return self.base.K

    @property
    def interaction(self):
        return self.base.interaction

    @property
    def names(self):
        return self.base.names + {
            "SA2": ["in_base"],
            "SA3": ["spline2", "spline3"],
            "SA4": ["trend_persistence"],
        }[self.arm]

    @property
    def p(self):
        return len(self.names)


def spline(u):
    # Three trend df including the base model's linear term.
    # Calendar boundaries 1951,2025; internal knots 1975,2000.
    knots = np.array([1., 25., 50., 75.]) / 75

    def d(k):
        return (
            np.maximum(u-knots[k], 0)**3
            - np.maximum(u-knots[-1], 0)**3
        ) / (knots[-1]-knots[k])

    return [d(0)-d(2), d(1)-d(2)]


def extended_design(model, s, u, h):
    if not isinstance(model, Extended):
        return BASE_DESIGN(model, s, u, h)
    z = BASE_DESIGN(model.base, s, u, h)
    _, u, h = np.broadcast_arrays(s, u, h)
    if model.arm == "SA2":
        extra = [
            ((u >= 11/75-1e-12) & (u <= 40/75+1e-12)).astype(float)
        ]
    elif model.arm == "SA3":
        extra = spline(u)
    else:
        extra = [u*(np.asarray(h, int) & 1)]
    return np.concatenate([z, np.stack(extra, axis=-1)], axis=-1)


def central_set(p, level):
    p = np.asarray(p, float)
    median = int(np.searchsorted(np.cumsum(p), .5))
    prefix = np.r_[0., np.cumsum(p)]
    candidates = []
    for size in range(1, len(p)+1):
        candidates = [
            (lo, lo+size-1)
            for lo in range(
                max(0, median-size+1), min(median, len(p)-size)+1
            )
            if prefix[lo+size]-prefix[lo] >= level
        ]
        if candidates:
            break
    if not candidates:
        raise ArithmeticError("central_set_mass")

    lo = hi = median
    # Restrict expansion to globally minimum-cardinality intervals.
    # Prefer larger added mass; ties use the next outward mass, then left.
    while hi-lo+1 < size:
        left = [
            (a, b) for a, b in candidates if a <= lo-1 and b >= hi
        ]
        right = [
            (a, b) for a, b in candidates if a <= lo and b >= hi+1
        ]
        choose_left = bool(left) and (
            not right
            or (
                p[lo-1], p[lo-2] if lo >= 2 else -1.
            ) >= (
                p[hi+1], p[hi+2] if hi+2 < len(p) else -1.
            )
        )
        if choose_left:
            lo -= 1
            candidates = left
        else:
            hi += 1
            candidates = right
    return lo, hi, float(p[lo:hi+1].sum())


def install_engine(e):
    global BASE_DESIGN
    if BASE_DESIGN is None:
        BASE_DESIGN = e.jl.design
        e.jl.design = extended_design

    old = e.diagnostics

    def diagnostics(p, value):
        ans = old(p, value)
        for level in (.8, .95):
            lo, hi, mass = central_set(p, level)
            ans["central_sets"][str(level)] = dict(
                lower=lo, upper=hi, probability=mass,
                contains=bool(lo <= value <= hi),
            )
        return ans

    e.diagnostics = diagnostics
    original_oos = e.real_oos
    original_final = e.real_final

    def oos(station, series):
        ans = original_oos(station, series)
        model = ans["model"]
        fit, _, _, _ = e.fit_series(series, model, 54, 2004)
        ans["annual_pearson"] = pearson(
            series, fit["theta_full"], model, 54,
            range(2005, 2026), True,
        )
        return ans

    def final(series, model):
        ans = original_final(series, model)
        ans["annual_pearson"] = pearson(
            series, ans["fit"]["theta"], model, 75,
            range(1951, 2026), False,
        )
        return ans

    e.real_oos = oos
    e.real_final = final


def count_moments(theta, model, year, u, xi):
    import j4engine013 as e

    n = 366 if calendar.isleap(year) else 365
    p, _ = e.jl._daily_tables(
        theta, model, (np.arange(n)+.5)/n, np.full(n, u)
    )
    H = 1 << model.m
    h = np.arange(H)
    zero = (2*h) & (H-1)
    one = zero | 1
    v = np.array(xi)
    a = np.zeros(H)
    b = np.zeros(H)

    for pt in p:
        # v=P(H), a=E[C 1_H], b=E[C^2 1_H].
        # Retain serial covariance in the annual count variance.
        v0 = v*(1-pt)
        v1 = v*pt
        an = np.bincount(zero, a*(1-pt), minlength=H)
        an += np.bincount(one, (a+v)*pt, minlength=H)
        bn = np.bincount(zero, b*(1-pt), minlength=H)
        bn += np.bincount(one, (b+2*a+v)*pt, minlength=H)
        v = np.bincount(zero, v0, minlength=H)
        v += np.bincount(one, v1, minlength=H)
        a, b = an, bn

    mean = float(a.sum())
    variance = float(b.sum()-mean*mean)
    if variance <= 0 or not np.isfinite(variance):
        raise ArithmeticError("annual_count_variance")
    return mean, variance


def pearson(series, theta, model, N, years, predictive):
    import j4engine013 as e

    rows = []
    for year in years:
        sub = series.loc[str(year)]
        row = dict(
            year=year, observed=None, mean=None, variance=None,
            residual=None, missing_days=int(sub.isna().sum()),
        )
        if sub.isna().any():
            row["status"] = "incomplete_observed_year"
        else:
            try:
                u = (year-1950)/N
                if predictive:
                    xi = e.initial(series, year, theta, model, N)[0]
                else:
                    xi = e.jl.periodic_law(
                        theta, model, u,
                        366 if calendar.isleap(year) else 365,
                    )[0]
                mean, variance = count_moments(
                    theta, model, year, u, xi
                )
                count = int(sub.sum())
                row.update(
                    status="ok", observed=count, mean=mean,
                    variance=variance,
                    residual=float((count-mean)/np.sqrt(variance)),
                )
            except ValueError as exc:
                row.update(
                    status="initial_history_unavailable",
                    message=str(exc),
                )
        rows.append(row)
    return rows


def raw_station(station):
    import j4engine013 as e

    e.read_station(station)
    f = pd.read_parquet(
        e.FROZEN_PATH, filters=[("station", "==", station)]
    )
    t = pd.Series(
        f.tmax_tenths_C.where(f.valid).to_numpy(float),
        index=pd.DatetimeIndex(f.date),
    ).sort_index()
    return t.reindex(pd.date_range("1950-12-01", "2025-12-31"))


def rethreshold(t, omit):
    import j4engine013 as e

    base = t.loc["1961":"1990"]
    base = base[
        (base.index.year != omit)
        & ~((base.index.month == 2) & (base.index.day == 29))
    ]
    days = np.array([e.cd(d) for d in base.index])
    values = base.to_numpy()
    thresholds = {}
    for day in range(1, 366):
        delta = np.abs(days-day)
        sample = values[
            (np.minimum(delta, 365-delta) <= 2)
            & np.isfinite(values)
        ]
        if not len(sample):
            raise ArithmeticError("empty_jackknife_threshold")
        thresholds[day] = float(
            np.quantile(sample, .9, method="median_unbiased")
        )
    c = np.array([thresholds[e.cd(d)] for d in t.index])
    series = pd.Series(
        np.where(t.notna(), t.to_numpy() > c, np.nan),
        index=t.index,
    )
    return series, thresholds


def pettitt(series):
    annual = []
    for year in range(1951, 2026):
        x = series.loc[str(year)]
        if x.notna().all():
            annual.append((year, int(x.sum())))
    if len(annual) < 3:
        return dict(
            status="insufficient_complete_years",
            n=len(annual), p=None, excluded=False,
        )
    y, values = zip(*annual)
    n = len(values)
    U = 2*np.cumsum(rankdata(values))-np.arange(1, n+1)*(n+1)
    k = int(np.argmax(np.abs(U[:-1])))
    K = float(abs(U[k]))
    p = float(min(1., 2*np.exp(-6*K*K/(n**3+n**2))))
    return dict(
        status="ok", n=n, years=list(y),
        change_after=int(y[k]), K=K, p=p, excluded=p < .01,
        p_method="Pettitt_exponential_approximation_ties_average_rank",
    )


def sensitivity(unit, dependency):
    import j4engine013 as e

    _, station, arm, variant = unit
    series, _ = e.read_station(station)
    if arm == "SA6":
        return dict(screen=pettitt(series))
    if dependency["status"] != "completed":
        return dict(status="excluded_selection_failed")

    base = e.jl.Model(**dependency["model"])
    if arm == "SA1":
        series, thresholds = rethreshold(raw_station(station), int(variant))
        model = base
    elif arm == "SA5":
        model = e.jl.Model(int(variant), base.K, base.interaction)
    else:
        model = Extended(base, arm)

    fit, y, Z, idx = e.fit_series(series, model, 75, 2025)
    # D3(d): sensitivity inference computes Wald intervals only.
    result = e.inference(
        fit["theta"], model, fit["covariance"], y, Z, fit,
        profiles=False,
    )
    result.pop("pmfs", None)
    if any(
        "profile" in item
        for group in ("intervals", "ratios")
        for item in result[group].values()
    ):
        raise AssertionError("D3(d): sensitivity contains profile results")

    ans = dict(
        status="ok", result=result,
        model=dict(m=model.m, K=model.K, interaction=model.interaction),
        design_names=model.names,
        complete_transitions=len(y),
        dropped_transitions=len(series.loc["1951":"2025"])-3-len(y),
    )
    if arm == "SA1":
        ans["omitted_base_year"] = int(variant)
        ans["thresholds"] = thresholds
    return ans


def truth_block(unit):
    import j4engine013 as e

    _, ui, block = unit
    counts = np.zeros(4, np.int64)
    start = time.perf_counter()
    chunks = 10 if smoke_mode() else 100
    for chunk in range(chunks):
        e.budget_guard()
        random = np.random.default_rng(np.random.SeedSequence(
            e.MASTER,
            spawn_key=(
                e.SCENARIOS["truth"], int(ui), int(block), chunk
            ),
        ))
        state = random.multivariate_normal(
            [0., 0.], e.AR_COV, size=10000
        )
        z1, z2 = state[:, 0], state[:, 1]
        run = np.zeros(10000, np.int32)
        W = np.zeros_like(run)
        warm_run, R, Smax, mask = [
            np.zeros_like(run) for _ in range(4)
        ]
        u = (1/3, 1.)[ui]
        for t in range(730):
            z = (
                .7*z1-.1*z2
                + random.normal(
                    0., np.sqrt(e.innovation_variance), 10000
                )
            )
            z2, z1 = z1, z
            if t < 365:
                continue
            day = t-365
            hot = (
                z+.5*np.cos(2*np.pi*(e.S[day]-.55))+.3*u
                > e.q_s4
            )
            run = np.where(hot, run+1, 0)
            W += np.where(run == 6, 6, run > 6)
            if 120 <= day <= 272:
                warm_run = np.where(hot, warm_run+1, 0)
                R = np.maximum(R, warm_run)
                mask = ((mask << 1) | hot.astype(np.int32)) & 127
                if day >= 126:
                    pop = sum((mask >> k) & 1 for k in range(7))
                    Smax = np.maximum(Smax, pop)
        counts += np.array([
            (W >= 6).sum(), (W >= 20).sum(),
            (R >= 10).sum(), (Smax >= 5).sum(),
        ])
    return dict(
        n=chunks*10000, counts=counts.tolist(),
        seconds=time.perf_counter()-start,
    )


def custom_execute(unit):
    import j4shards013 as s
    import j4engine013 as e

    path = s.checkpoint_path(unit)
    if path.exists():
        prior = s.verify(json.loads(path.read_text()))
        if prior["unit"] != list(unit):
            raise ValueError("checkpoint_unit")
        if prior["status"] in s.TERMINAL:
            return s.unit_id(unit)

    start = time.perf_counter()
    e.FAILURES.clear()
    row = dict(unit=list(unit), status="completed", value=None)
    try:
        e.budget_guard()
        if unit[0] == "T":
            value = truth_block(unit)
        else:
            value = sensitivity(
                unit, s.WORK["dependencies"][unit[1]]
            )
        if value.get("status") == "excluded_selection_failed":
            row["status"] = "excluded_selection_failed"
        row["value"] = s.clean(value)
    except TimeoutError as exc:
        row.update(status="skipped_budget", message=str(exc))
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        row.update(
            status="fit_failed", message=str(exc),
            traceback=traceback.format_exc(),
        )
    except Exception as exc:
        row.update(
            status="fatal_error", message=str(exc),
            traceback=traceback.format_exc(),
        )
    row.update(
        seconds=time.perf_counter()-start,
        failures=s.clean(e.FAILURES),
    )
    s.atomic(path, s.encoded(s.signed(row)))
    return s.unit_id(unit)


def truth_export(stages, blocks):
    if smoke_mode():
        blocks = 1
    import j4engine013 as e
    import j4summaries013 as q

    rows = []
    total = {}
    for ui in (0, 1):
        records = [
            r for r in stages["05d_mc_truth"].values()
            if r["unit"][1] == ui
        ]
        if (
            len(records) != blocks
            or any(r["status"] != "completed" for r in records)
        ):
            raise ValueError("Incomplete S4 truth")
        n = sum(r["value"]["n"] for r in records)
        counts = np.sum(
            [r["value"]["counts"] for r in records], axis=0
        )
        p = counts/n
        se = np.sqrt(p*(1-p)/n)
        valid = (counts > 0) & (counts < n)
        total[ui] = (p, se, valid, n)

    limit = .1*np.sqrt(.95*.05/1000)
    for arm in (*e.SCENARIOS.keys(), "S4-sel"):
        if arm == "truth":
            continue
        Ns = (50,) if arm.endswith("-sel") else (30, 50, 75)
        for N in Ns:
            values, errors, validity = {}, {}, {}
            if arm in ("S4", "S4-BIC", "S4-sel"):
                for ui, u in enumerate((1/3, 1.)):
                    p, se, valid, n = total[ui]
                    for k, name in enumerate(e.TARGETS):
                        key = f"{u}:{name}"
                        values[key] = p[k]
                        errors[key] = se[k]
                        validity[key] = valid[k]
                p0, s0, v0, _ = total[0]
                p1, s1, v1, _ = total[1]
                for k, name in enumerate(e.TARGETS):
                    key = "PR:"+name
                    if p0[k] > 0:
                        values[key] = float(p1[k]/p0[k])
                        errors[key] = float(np.sqrt(
                            (s1[k]/p0[k])**2
                            + (p1[k]*s0[k]/p0[k]**2)**2
                        ))
                    else:
                        values[key] = None
                        errors[key] = None
                    validity[key] = bool(v0[k] and v1[k])
                source = (
                    "SMOKE_ONLY_reduced_MC_not_validated_for_production"
                    if smoke_mode()
                    else "labelled_MC_stationary_AR2_365_burn"
                )
                trajectories = total[0][3]
            else:
                model, theta = e.truth_spec(arm)
                events = {
                    u: e.jl.estimands(theta, model, u)
                    for u in (1/3, 1.)
                }
                for u in (1/3, 1.):
                    for name in e.TARGETS:
                        values[f"{u}:{name}"] = float(
                            events[u][name][0]
                        )
                for name in e.TARGETS:
                    values["PR:"+name] = float(
                        events[1.][name][0]/events[1/3][name][0]
                    )
                errors = dict.fromkeys(values, 0.)
                validity = dict.fromkeys(values, True)
                source = "exact_FMCI_periodic_law"
                trajectories = 0

            for target in q.TARGETS:
                se = errors[target]
                rows.append(dict(
                    scenario=arm, N=N, target=target,
                    truth=values[target], truth_se=se,
                    validated=bool(
                        validity[target] and se is not None and se < limit
                    ),
                    source=source,
                    trajectories_per_target_year=trajectories,
                    coverage_R=1000,
                    coverage_se=np.sqrt(.95*.05/1000),
                    truth_se_limit=limit,
                ))
    q.csv("mc_truth.csv", rows)
    unexpected = [
        (r["scenario"], r["N"], r["target"])
        for r in rows
        if not r["validated"]
        and not q.d5_truth_allowed(r["scenario"], r["target"])
    ]
    if not smoke_mode() and unexpected:
        raise ArithmeticError(
            f"Truth precision failed outside D5 allowlist: {unexpected}"
        )


def correlation(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def extra_exports(stages, config):
    import j4summaries013 as q

    components, acf = [], []
    for stage in ("06_fit_oos", "07_application"):
        poolx, pooly = [], []
        for rec in stages[stage]:
            station = rec["unit"][1]
            rows = []
            if rec["status"] == "completed":
                if stage == "06_fit_oos":
                    rows = rec["value"].get("annual_pearson", [])
                else:
                    rows = rec["value"]["result"].get("annual_pearson", [])
                if not rows:
                    raise ValueError("Missing annual Pearson components")
            components.extend(
                dict(stage=stage, station=station, **r) for r in rows
            )
            good = {
                r["year"]: r["residual"]
                for r in rows if r["status"] == "ok"
            }
            pairs = [
                (good[y-1], good[y])
                for y in sorted(good) if y-1 in good
            ]
            x = np.array([p[0] for p in pairs])
            y = np.array([p[1] for p in pairs])
            value = correlation(x, y)
            acf.append(dict(
                stage=stage, station=station,
                n_years=len(good), n_pairs=len(pairs), acf1=value,
                status="ok" if value is not None else "unavailable",
            ))
            if len(pairs):
                mean = np.mean(list(good.values()))
                poolx.extend(x-mean)
                pooly.extend(y-mean)
        acf.append(dict(
            stage=stage, station="POOLED", n_years=None,
            n_pairs=len(poolx), acf1=correlation(poolx, pooly),
            status="within_station_centered_consecutive_pairs",
        ))
    q.csv("annual_pearson_components.csv", components)
    q.csv("interannual_acf.csv", acf)

    primary = {
        r["unit"][1]: dict(q.interval_items(r["value"]["result"]))
        for r in stages["07_application"]
        if r["status"] == "completed"
    }
    sensitivities = stages["07b_sensitivity"]

    for arm in ("SA1", "SA2", "SA3", "SA4", "SA5", "SA6"):
        rows = []
        for rec in sensitivities:
            unit = rec["unit"]
            if unit[2] != arm:
                continue
            base = dict(
                station=unit[1], analysis=arm, variant=unit[3],
                status=rec["status"],
            )
            value = (
                rec["value"] if rec["status"] == "completed" else None
            )
            if value is None:
                rows.append(dict(**base, message=rec.get("message")))
            elif arm == "SA6":
                rows.append(dict(
                    **base,
                    **{"screen_"+k: v for k, v in value["screen"].items()},
                ))
            else:
                for target, item in q.interval_items(value["result"]):
                    if "profile" in item:
                        raise ValueError(
                            "D3(d): sensitivity input contains profiles"
                        )
                    # Logit-Wald for probabilities; log-Wald for PRs.
                    # Also retain the untransformed Wald comparison.
                    for method in (
                        q.method_name(target), "probability_wald"
                    ):
                        estimate, lo, hi, status, eligible = q.interval_row(
                            item, method
                        )
                        reference = primary.get(unit[1], {}).get(target, {})
                        baseline = reference.get("estimate")
                        delta = (
                            float(estimate-baseline)
                            if q.finite(estimate) and q.finite(baseline)
                            else None
                        )
                        rows.append(dict(
                            **base, target=target, method=method,
                            primary_estimate=baseline, estimate_change=delta,
                            estimate=estimate, lower=lo, upper=hi,
                            interval_status=status, eligible=eligible,
                            conditional_on_selected_structure=True,
                            design_names=",".join(value["design_names"]),
                        ))
        if not rows and smoke_mode():
            rows = pd.DataFrame(columns=[
                "station", "analysis", "variant", "status"
            ])
        q.csv(f"sensitivity_{arm}.csv", rows)

    screens = {
        r["unit"][1]: r
        for r in sensitivities if r["unit"][2] == "SA6"
    }
    if set(screens) != {
        r["unit"][1] for r in stages["07_application"]
    }:
        raise ValueError("Missing SA6 station screens")

    retained = set()
    for station, rec in screens.items():
        if (
            rec["status"] != "completed"
            or rec["value"]["screen"]["status"] != "ok"
        ):
            raise ValueError(
                "SA6 screen unavailable; cannot silently retain station"
            )
        if not rec["value"]["screen"]["excluded"]:
            retained.add(station)

    q.csv(
        "sensitivity_SA6_network_membership.csv",
        [
            dict(station=s, retained=s in retained)
            for s in sorted(screens)
        ],
    )
    filtered = {**stages}
    for stage in ("06_fit_oos", "07_application"):
        filtered[stage] = [
            r for r in stages[stage] if r["unit"][1] in retained
        ]

    if not retained:
        q.csv(
            "sensitivity_SA6_empty_network.csv",
            [dict(
                retained=0,
                status="all_stations_flagged_no_estimable_network",
            )],
        )
    else:
        original_csv = q.csv
        original_profile_targets = q.PROFILE_TARGETS

        def prefixed(name, rows):
            frame = (
                rows.copy() if isinstance(rows, pd.DataFrame)
                else pd.DataFrame(rows)
            )
            # application_exports has a separate, explicit profile loop
            # for network_pr.csv. Filter that output too.
            if "method" in frame.columns:
                frame = frame.loc[frame["method"] != "profile"].copy()
            return original_csv("sensitivity_SA6_"+name, frame)

        q.csv = prefixed
        q.PROFILE_TARGETS = set()
        try:
            # Reuse existing primary fits and forecasts; no new profiles.
            q.oos_exports(filtered, config)
            q.application_exports(filtered, config)
        finally:
            q.PROFILE_TARGETS = original_profile_targets
            q.csv = original_csv

    detail = pd.read_csv(q.OUT / "mc_results.csv")
    detail["invalid_probability_wald_endpoints"] = (
        detail.method.str.endswith("probability_wald")
        & detail.eligible.eq(1)
        & (~detail.lower.gt(0) | ~detail.upper.lt(1))
        & ~detail.target.str.startswith("PR:")
    ).astype(int)
    q.csv(
        "mc_width_status.csv",
        detail.groupby(
            ["stage", "scenario", "N", "method", "target"], dropna=False
        ).agg(
            scheduled=("transformed_width", "size"),
            width_available=("transformed_width", "count"),
            invalid_probability_wald_endpoints=(
                "invalid_probability_wald_endpoints", "sum"
            ),
        ).reset_index().assign(
            width_missing=lambda f: f.scheduled-f.width_available
        ),
    )


def smoke():
    """Deterministic synthetic fixtures, never study observations."""
    import j4engine013 as e
    import j4shards013 as s

    tests = []
    for p, level, size in [
        ([.1, .4, .4, .1], .8, 2),
        ([.2, .25, .1, 0., .45], .8, 4),
        ([.2, .3, .3, .2], .8, 3),
    ]:
        lo, hi, mass = central_set(p, level)
        assert hi-lo+1 == size
        assert mass >= level
        tests.append(dict(check="central_set", status="PASS"))

    for arm in ("SA2", "SA3", "SA4"):
        model = Extended(e.jl.Model(2, 1), arm)
        theta = np.linspace(-.1, .1, model.p)
        xi, D, _, _ = e.jl.periodic_law(theta, model, 1/3)
        assert abs(xi.sum()-1) < 1e-10
        assert np.max(np.abs(D.sum(axis=0))) < 1e-8
        for j in range(model.p):
            step = np.zeros(model.p)
            step[j] = 1e-5
            plus = e.jl.periodic_law(theta+step, model, 1/3)[0]
            minus = e.jl.periodic_law(theta-step, model, 1/3)[0]
            assert np.max(np.abs((plus-minus)/2e-5-D[:, j])) < 1e-5
        tests.append(dict(
            check=arm+"_periodic_gradient", status="PASS"
        ))

    model = e.jl.Model(1, 0)
    p = .2
    theta = np.array([np.log(p/(1-p)), 0., 0.])
    mean, variance = count_moments(
        theta, model, 2005, 1., [.8, .2]
    )
    assert abs(mean-365*p) < 1e-8
    assert abs(variance-365*p*(1-p)) < 1e-7
    tests.append(dict(
        check="annual_count_independent", status="PASS"
    ))

    from j4merge013 import csv_bytes
    s.publish(
        "stage13_smoke.csv", csv_bytes(tests),
        "Deterministic synthetic implementation checks",
    )
    print("PASS stage13 smoke", len(tests))
