# Labelled Monte Carlo evaluation and a separate observed-data pilot.
# No Monte Carlo values are represented as observations.
import os
ROOT = os.environ.get("PAPER_ROOT", "/content/j4-mcap")
from pathlib import Path
ROOT = Path(ROOT).expanduser().resolve()

import sys, json, time, hashlib, pickle, calendar, platform, traceback
from datetime import date
from urllib.request import Request, urlopen
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import scipy
from scipy import linalg
from scipy.special import expit
from scipy.optimize import brentq
from scipy.stats import norm
import scipy.optimize as opt

OUT, PRIOR, CHECK = [ROOT / q for q in
                     ("outputs", "prior_outputs", "checkpoints")]
RAW = ROOT / "data/raw/ghcnd"
for directory in (OUT, CHECK, RAW):
    directory.mkdir(parents=True, exist_ok=True)

helper = next((p for p in (
    ROOT/"notebooks/j4lib.py", ROOT/"j4lib.py") if p.is_file()), None)
if helper is None:
    raise FileNotFoundError("Runner must upload notebooks/j4lib.py")
sys.path.insert(0, str(helper.parent))
import j4lib as jl

NOTEBOOK = "04_pilot_CPU.ipynb"
MASTER = 20261105
SCENARIOS = {
    "S1": 1, "S2": 2, "S3a": 3, "S3b": 4,
    "S4": 5, "S5": 6, "S4-BIC": 7, "S2-sel": 8,
    "truth": 9,
}
TARGETS = {"g_A": ("W", 6), "g_B": ("W", 20),
           "g_C": ("R", 10), "g_D": ("S", 5)}
print("ROOT", ROOT, "runtime CPU standard")
print("SeedSequence master", MASTER, "scenario codes", SCENARIOS)
print("Versions", {p: metadata.version(p)
                   for p in ("numpy", "scipy", "pandas", "pyarrow")})
print("Python", platform.python_version())

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for b in iter(lambda: stream.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def need(name):
    path = PRIOR/name
    if not path.is_file():
        raise FileNotFoundError(f"Supply --input outputs/{name}")
    return path

def atomic_bytes(path, value):
    temp = path.with_name(path.name+".part")
    temp.write_bytes(value)
    temp.replace(path)

def atomic_json(path, value):
    atomic_bytes(path, json.dumps(value, sort_keys=True, indent=2,
        default=lambda z: z.tolist() if isinstance(z, np.ndarray)
        else z.item() if isinstance(z, np.generic) else str(z)).encode())

def manifest(name, description):
    path = OUT/"MANIFEST.md"
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            fields = [v.strip() for v in line.split("|")[1:-1]]
            if len(fields) == 4 and fields[0] not in ("file", "---"):
                rows[fields[0]] = fields
    rows[name] = [name, NOTEBOOK, "pilot", description]
    text = "| file | notebook | cell | description |\n|---|---|---|---|\n"
    text += "".join("| "+" | ".join(rows[k])+" |\n" for k in sorted(rows))
    atomic_bytes(path, text.encode())

def csvout(rows, name, columns=None):
    frame = pd.DataFrame(rows, columns=columns)
    temp = OUT/(name+".part")
    frame.to_csv(temp, index=False)
    temp.replace(OUT/name)
    manifest(name, "Pilot measurements; not full-study results")

def rng(name, N, replicate, substream=0):
    # Stable integer mapping; never Python hash(), never spawn-order keys.
    return np.random.default_rng(np.random.SeedSequence(
        MASTER, spawn_key=(SCENARIOS[name], int(N),
                           int(replicate), int(substream))))



PILOT_STARTED = time.perf_counter()
PILOT_BUDGET_SECONDS = float(os.environ.get("PILOT_BUDGET_SECONDS", 10800))
if not 0 < PILOT_BUDGET_SECONDS <= 10800:
    raise ValueError("Pilot budget must be in (0,10800] seconds")
PILOT_DEADLINE = PILOT_STARTED + PILOT_BUDGET_SECONDS
jl.PROFILE_DEADLINE = PILOT_DEADLINE

def budget_guard():
    if time.perf_counter() >= PILOT_DEADLINE:
        raise TimeoutError("pilot_wall_clock_budget")

class DependencyUnavailable(Exception):
    pass

def unavailable(reason):
    raise DependencyUnavailable(reason)

# Freeze identity before any analysis. Hash verification is performed lazily
# inside read_station, so a bad real-data input cannot suppress MC units.
FROZEN_SHA256 = (
    "5c68ffe288eb9683f57b2ed9db2a96e52"
    "baa86db9dade6c82e8c30d39de5a7e4"
)
FROZEN_PATH = PRIOR/"tmax_eligible.parquet"
REFERENCE_PATH = ROOT/"data/pilot_ref/stage8_reference.zip"

# Install the stage8 solver with boundary handling and final-endpoint audits.
# Preserve the installed implementation; refuse an unexpected source layout.
import inspect
profile_source = inspect.getsource(jl.profile_interval)

def edit_profile(old, new):
    global profile_source
    if profile_source.count(old) != 1:
        raise ValueError("Unexpected installed profile solver: "+old[:80])
    profile_source = profile_source.replace(old, new, 1)

edit_profile("def profile_interval(", "def _profile_core(")
edit_profile(
    "    xhat, dhat = transformed(theta_hat)",
    """    estimate_at_mle, _ = target(theta_hat)
    if (scale == "logit" and estimate_at_mle in (0., 1.)):
        return dict(
            status="boundary_undefined", estimate=float(estimate_at_mle),
            lower=None, upper=None, scale=scale, level=float(level),
            coverage_eligible=False, endpoint_audits=[])
    xhat, dhat = transformed(theta_hat)"""
)
edit_profile(
    "    diagnostics = []",
    "    diagnostics = []\n    endpoint_audits = []"
)
edit_profile(
    "    def constrained(x):",
    "    def constrained(x, audit=False):"
)
edit_profile(
    """        if x in cache:
            return cache[x]""",
    """        if x in cache and not audit:
            return cache[x]
        accepted = cache.get(x)
        audited = []"""
)
edit_profile(
    "                cache[x] = answer",
    """                if not audit:
                    cache[x] = answer"""
)
edit_profile(
    """                return answer
            except (ArithmeticError, ValueError, FloatingPointError) as exc:""",
    """                if not audit:
                    return answer
                audited.append(dict(
                    start_index=len(seen)-1, loglik=float(ll),
                    constraint_error=residual, kkt=kkt))
            except (ArithmeticError, ValueError, FloatingPointError) as exc:"""
)
edit_profile(
    '        raise ArithmeticError(f"profile_constrained_fit_failed: {errors}")',
    """        if audit:
            if accepted is None:
                raise ArithmeticError("profile_audit_missing_endpoint")
            accepted_ll = ll_hat-accepted["lr"]/2
            differences = [
                row["loglik"]-accepted_ll for row in audited]
            maximum = max([0.] + differences)
            report = dict(
                transformed_target=x, accepted_loglik=float(accepted_ll),
                max_loglik_improvement=float(maximum),
                successful_starts=audited, errors=errors,
                unique_starts=len(seen))
            endpoint_audits.append(report)
            print("PROFILE_ENDPOINT_AUDIT", report, flush=True)
            if maximum > 5e-5:  # loglik; adds up to 1e-4 LR on top of the endpoint residual budget
                raise ArithmeticError(
                    "profile_endpoint_other_start_better: "+str(report))
            # An unsuccessful distinct alternate start leaves the audit
            # inconclusive. Do not label that endpoint as checked.
            if len(audited) != len(seen):
                raise ArithmeticError(
                    "profile_endpoint_audit_incomplete: "+str(report))
            return accepted
        raise ArithmeticError(f"profile_constrained_fit_failed: {errors}")"""
)
edit_profile(
    "        endpoints.append(inverse(root))",
    """        # With root cached, warm is its accepted theta; the other
        # starts are the Wald-direction start and unrestricted MLE.
        constrained(root, audit=True)
        endpoints.append(inverse(root))"""
)
edit_profile(
    "        constrained_fits=len(diagnostics), diagnostics=diagnostics,",
    """        status="ok", coverage_eligible=True,
        endpoint_audits=endpoint_audits,
        max_endpoint_loglik_improvement=max(
            [0.] + [r["max_loglik_improvement"]
                    for r in endpoint_audits]),
        constrained_fits=len(diagnostics), diagnostics=diagnostics,"""
)
ast_module = __import__("ast")
ast_module.parse(profile_source)
exec(compile(profile_source, "<stage9-profile>", "exec"), jl.__dict__)
jl.profile_interval = jl._profile_core


threshold_large = True
threshold_path = PRIOR / "thresholds.parquet"
FAILURES = []

def fail(step, key, reason, fatal=False):
    FAILURES.append(dict(
        step=step, key=str(key), reason=str(reason), fatal=bool(fatal)))

def validate_pmf(p, D=None):
    p = np.asarray(p)
    if (not np.isfinite(p).all() or p.min() < -1e-12
            or abs(p.sum()-1) > 1e-10):
        raise ArithmeticError("Invalid pmf")
    if D is not None and (not np.isfinite(D).all()
                           or np.max(np.abs(D.sum(axis=0))) > 1e-8):
        raise ArithmeticError("Invalid pmf derivative")

def cd(d):
    if d.month == 2 and d.day == 29:
        return 59
    return date(2001, d.month, d.day).timetuple().tm_yday

def read_station(station):
    global FROZEN_VERIFIED
    if not globals().get("FROZEN_VERIFIED", False):
        if digest(FROZEN_PATH) != FROZEN_SHA256:
            raise ArithmeticError("Frozen eligible parquet SHA-256 mismatch")
        import pyarrow.parquet as pq
        if pq.ParquetFile(FROZEN_PATH).metadata.num_rows != 7349227:
            raise ArithmeticError("Frozen eligible parquet row-count mismatch")
        FROZEN_VERIFIED = True

    frame = pd.read_parquet(
        FROZEN_PATH, filters=[("station", "==", station)],
        columns=["station", "date", "tmax_tenths_C", "valid"])
    if frame.empty or frame.duplicated(["station", "date"]).any():
        raise ArithmeticError("Empty/duplicate frozen station: "+station)
    if not pd.api.types.is_datetime64_any_dtype(frame.date):
        raise TypeError("Frozen date column must be datetime64")
    if frame.valid.isna().any() or not pd.api.types.is_bool_dtype(frame.valid):
        raise TypeError("Frozen valid column must be nonmissing bool")
    frame["tmax"] = frame.tmax_tenths_C.where(frame.valid).astype(float)
    frame = frame.set_index("date")[["tmax"]].sort_index()
    dates = pd.date_range("1950-12-01", "2025-12-31")
    frame = frame.reindex(dates)
    if threshold_large:
        base = frame.loc["1961":"1990"]
        keep = ~((base.index.month == 2) & (base.index.day == 29))
        base = base.loc[keep]
        day = np.array([cd(d) for d in base.index])
        value = base.tmax.to_numpy()
        thresholds = {}
        for d in pd.date_range("2001-01-01", "2001-12-31"):
            distance = abs(day-cd(d))
            sample = value[(np.minimum(distance, 365-distance) <= 2)
                           & np.isfinite(value)]
            if not len(sample):
                raise ValueError("Empty threshold sample")
            thresholds[(d.month, d.day)] = float(np.quantile(
                sample, .9, method="median_unbiased"))
        thresholds[(2, 29)] = thresholds[(2, 28)]
    else:
        tf = pd.read_parquet(threshold_path,
                             filters=[("station", "==", station)])
        if tf.duplicated(["month", "day"]).any():
            raise ValueError("Duplicate threshold day")
        thresholds = {(int(r.month), int(r.day)):
                      float(r.threshold_tenths_C)
                      for r in tf.itertuples()}
    threshold = np.array([thresholds[(d.month, d.day)] for d in dates])
    if not np.isfinite(threshold).all():
        raise ValueError("Nonfinite thresholds")
    x = np.where(np.isfinite(frame.tmax), frame.tmax.to_numpy()>threshold,
                 np.nan).astype(float)
    return pd.Series(x, index=dates), thresholds

def covariates(dates, N):
    dates = pd.DatetimeIndex(dates)
    ny = np.where(dates.is_leap_year, 366, 365)
    return ((dates.dayofyear.to_numpy()-.5)/ny,
            (dates.year.to_numpy()-1950)/N)

def fit_series(series, model, N, stop, omit=()):
    sub = series.loc["1951":str(stop)]
    s, u = covariates(sub.index, N)
    y, ss, uu, h, idx = jl.common_sample(sub.to_numpy(), s, u)
    Z = jl.design(model, ss, uu, h)
    keep = np.array([name not in omit for name in model.names])
    fit = jl.fit_irls(y, Z[:, keep])
    if not keep.all():
        theta = np.zeros(model.p)
        theta[keep] = fit["theta"]
        fit["theta_full"] = theta
    else:
        fit["theta_full"] = fit["theta"].copy()
    return fit, y, Z[:, keep], idx

def observed(series, year, stat):
    sub = series.loc[f"{year}-01-01":f"{year}-12-31"]
    if stat != "W":
        sub = sub.loc[f"{year}-05-01":f"{year}-09-30"]
    if not len(sub) or sub.isna().any():
        return None
    return jl.observed_statistic(sub.to_numpy(dtype=int), stat)

def initial(series, year, theta, model, N, frozen=False):
    end = pd.Timestamp(year-1, 12, 31)
    dates = pd.date_range(end-pd.Timedelta(days=29), end)
    s, u = covariates(dates, N)
    if frozen:
        u = np.minimum(u, 1.)
    return jl.forward_filter(theta, model, s, u,
                             series.reindex(dates).to_numpy())

def diagnostics(p, value):
    cdf = np.cumsum(p)
    left = float(cdf[value-1]) if value else 0.
    right = float(cdf[value])
    pit = []
    # Fractional/non-randomised PIT mass for ten equal-width bins.
    for b in range(10):
        lo, hi = b/10, (b+1)/10
        pit.append(max(0., min(right, hi)-max(left, lo))/(right-left)
                   if right > left else float(lo <= right < hi))
    sets = {}
    for level in (.8, .95):
        lower = int(np.searchsorted(cdf, (1-level)/2))
        upper = int(np.searchsorted(cdf, 1-(1-level)/2))
        sets[str(level)] = dict(
            lower=lower, upper=upper,
            probability=float(p[lower:upper+1].sum()),
            contains=bool(lower <= value <= upper))
    rps = float(np.sum((cdf[:-1] -
                       (np.arange(len(p)-1) >= value))**2))
    return dict(observed=value, rps=rps, pit_mass=pit, central_sets=sets)

def real_oos(station, series):
    train = series.loc["1951":"2004"]
    s, u = covariates(train.index, 54)
    best, candidates, errors = jl.select_bic(
        train.to_numpy(), s, u,
        failure=lambda r: fail("bic_candidate", station, r), key=station)
    model = best["model"]
    r1model = jl.Model(1, 0)
    r1, _, _, _ = fit_series(series, r1model, 54, 2004, ("beta",))
    r2, _, _, _ = fit_series(series, model, 54, 2004, ("beta",))
    empirical = {}
    for stat in ("W", "R", "S"):
        values = [observed(series, year, stat) for year in range(1951, 2005)]
        values = [v for v in values if v is not None]
        if not values:
            raise ArithmeticError("No complete R3 training years")
        support = {"W": 367, "R": 154, "S": 8}[stat]
        empirical[stat] = np.bincount(values, minlength=support)/len(values)

    forecasts, excluded = [], []
    for year in range(2005, 2026):
        sub = series.loc[f"{year}-01-01":f"{year}-12-31"]
        usable = int(sub.isna().sum()) <= 10
        n = 366 if calendar.isleap(year) else 365
        specifications = [
            ("model", model, best["theta"], False),
            ("frozen_trend", model, best["theta"], True),
            ("R1", r1model, r1["theta_full"], False),
            ("R2", model, r2["theta_full"], False)]
        for label, mm, theta, frozen in specifications:
            try:
                xi, D = initial(series, year, theta, mm, 54, frozen)
            except ValueError as exc:
                excluded.append(dict(year=year, model=label,
                                     reason=str(exc)))
                continue
            for stat in ("W", "R", "S"):
                p, _ = jl.annual_pmf(
                    theta, mm, 1. if frozen else (year-1950)/54,
                    stat, n=n, xi=xi, D0=D, gradient=False)
                validate_pmf(p)
                value = observed(series, year, stat)
                score = diagnostics(p, value) if usable and value is not None else None
                forecasts.append(dict(year=year, model=label, statistic=stat,
                                      pmf=p, diagnostics=score,
                                      usable=usable))
        for stat in ("W", "R", "S"):
            p = empirical[stat].copy()
            support = n+1 if stat == "W" else len(p)
            if len(p) > support and p[support:].sum() > 0:
                raise ArithmeticError("R3 support exceeds forecast support")
            p = p[:support]
            validate_pmf(p)
            value = observed(series, year, stat)
            forecasts.append(dict(
                year=year, model="R3", statistic=stat, pmf=p,
                usable=usable, diagnostics=diagnostics(p, value)
                if usable and value is not None else None))
    return dict(model=model, candidates=candidates, forecasts=forecasts,
                exclusions=excluded)

def target_functions(model):
    funcs = {}
    for u in (1/3, 1.):
        for name, (stat, threshold) in TARGETS.items():
            funcs[(u, name)] = jl.annual_event_target(
                model, u, stat, threshold, n=365)
    return funcs

def inference(theta, model, covariance, y, Z, fit, profiles=False):
    values, pmfs, intervals, ratios = {}, {}, {}, {}
    for u in (1/3, 1.):
        xi, D0, _, _ = jl.periodic_law(theta, model, u, n=365)
        for stat in ("W", "R", "S"):
            p, D = jl.annual_pmf(theta, model, u, stat, n=365,
                                 xi=xi, D0=D0)
            validate_pmf(p, D)
            pmfs[f"{u}:{stat}"] = dict(pmf=p, gradient=D)
            for name, (st, threshold) in TARGETS.items():
                if st == stat:
                    values[(u, name)] = jl.event(p, D, threshold)
    funcs = target_functions(model)
    for (u, name), (g, dg) in values.items():
        key = f"{u}:{name}"
        interval = jl.logit_wald(g, dg, covariance)
        se = float(np.sqrt(max(0., dg @ covariance @ dg)))
        interval["wald_probability"] = [float(g-1.959963984540054*se),
                                       float(g+1.959963984540054*se)]
        if profiles and name == "g_A":
            interval["profile"] = jl.profile_interval_checked(
                y, Z, fit, funcs[(u, name)], scale="logit", maxiter=1000)
        intervals[key] = interval
    for name in TARGETS:
        g0, d0 = values[(1/3, name)]
        g1, d1 = values[(1., name)]
        if g0 <= 0 or g1 <= 0:
            ratios[name] = dict(
                status="boundary_undefined", coverage_eligible=False,
                estimate=None, lower=None, upper=None,
                wald_probability=[None, None])
            if profiles and name == "g_A":
                ratios[name]["profile"] = dict(
                    status="boundary_undefined",
                    coverage_eligible=False,
                    estimate=None, lower=None, upper=None,
                    scale="log", level=.95, maxiter=1000,
                    interval_evaluated=False,
                    message="PR undefined because a component probability is zero",
                )
            continue
        ratio = jl.probability_ratio(g0, d0, g1, d1, covariance)
        dratio = d1/g0 - g1*d0/(g0*g0)
        variance = float(dratio @ covariance @ dratio)
        if not np.isfinite(variance) or variance < -1e-12:
            raise ArithmeticError("invalid_ratio_delta_variance")
        se_ratio = float(np.sqrt(max(0., variance)))
        ratio["wald_probability"] = [
            float(ratio["estimate"]-1.959963984540054*se_ratio),
            float(ratio["estimate"]+1.959963984540054*se_ratio)]
        ratio["status"] = "ok"
        ratio["coverage_eligible"] = True
        if profiles and name == "g_A":
            ratio["profile"] = jl.profile_interval_checked(
                y, Z, fit,
                jl.ratio_target(funcs[(1., name)], funcs[(1/3, name)]),
                scale="log", maxiter=1000)
        ratios[name] = ratio
    return dict(pmfs=pmfs, intervals=intervals, ratios=ratios)

def real_final(series, model):
    fit, y, Z, idx = fit_series(series, model, 75, 2025)
    result = inference(fit["theta"], model, fit["covariance"],
                       y, Z, fit, profiles=True)
    result["fit"] = fit
    result["complete_common_transitions"] = len(y)
    result["dropped_transitions"] = len(series.loc["1951":"2025"])-3-len(y)
    result["design_eigen_min"] = float(linalg.eigvalsh(Z.T @ Z)[0])
    result["tail_observed_2025"] = {}
    for stat in ("W", "R", "S"):
        value = observed(series, 2025, stat)
        if value is None:
            result["tail_observed_2025"][stat] = dict(
                status="unavailable_incomplete_window")
        else:
            result["tail_observed_2025"][stat] = {
                str(u): float(result["pmfs"][f"{u}:{stat}"]["pmf"][value:].sum())
                for u in (1/3, 1.)}
    return result

# ---- Labelled Monte Carlo: seven primary arms x three N = 21 cells. ----
# Seven arms = S1,S2,S3a,S3b,S4(fixed m=2),S5,S4-BIC.
# S2-sel and S4-BIC at N=50 provide the two selection timing arms.
# K=1 and no interaction are fixed for S2/S3/S4-fixed/S5;
# the gamma12 coefficient is estimated and has generating value zero.

S = (np.arange(365)+.5)/365
true_model = jl.Model(2, 1)
base_theta = np.zeros(true_model.p)
for name, value in {"a1": .3, "b1": 0., "phi1": 2.5,
                    "phi2": .5, "phi12": 0.}.items():
    base_theta[true_model.names.index(name)] = value

def average_rate(a0):
    theta = base_theta.copy()
    theta[0] = a0
    xi, _, _, _ = jl.periodic_law(theta, true_model, 0., 365)
    total = 0.
    for s in S:
        p, _ = jl.probabilities(theta, true_model, s, 0.)
        total += xi @ p
        T, _ = jl.history_matrix(theta, true_model, s, 0.)
        xi = xi @ T
    return total/365

base_theta[0] = brentq(lambda a: average_rate(a)-.1, -12., 0.)
q_s4 = brentq(
    lambda q: np.mean(norm.sf(q-.5*np.cos(2*np.pi*(S-.55))))-.1,
    -2., 5.)
AR = np.array([[.7, -.1], [1., 0.]])
rho1 = .7/1.1
innovation_variance = 1-(.7*rho1-.1*(.7*rho1-.1))
AR_COV = np.array([[1., rho1], [rho1, 1.]])
if np.max(np.abs(AR @ AR_COV @ AR.T
                 + np.diag([innovation_variance, 0.])-AR_COV)) > 1e-12:
    print("FAILURE: AR(2) stationary covariance")
    raise AssertionError("AR(2) covariance")

def truth_spec(name):
    if name == "S1":
        model = jl.Model(1, 0)
        theta = np.array([np.log(.05/.95), 0.,
                         np.log(.55/.45)-np.log(.05/.95)])
        return model, theta
    if name in ("S4", "S4-BIC"):
        return None, None
    theta = base_theta.copy()
    theta[true_model.names.index("beta")] = {
        "S2": 0., "S2-sel": 0., "S3a": .5, "S3b": 1., "S5": 2.}[name]
    return true_model, theta

def simulate_markov(model, theta, N, random):
    """Three full burn-in years at year-1 u, then N consecutive years."""
    h, mask = 0, (1 << model.m)-1
    years = []
    for year in range(-2, N+1):
        u = max(1, year)/N
        z = jl.design(model, S[:, None], u,
                      np.arange(1 << model.m)[None, :])
        p = expit(z @ theta)
        draws = random.random(365)
        bits = np.empty(365, dtype=np.int8)
        for t in range(365):
            bit = int(draws[t] < p[t, h])
            bits[t] = bit
            h = ((h << 1) | bit) & mask
        if year >= 1:
            years.append(bits)
    return np.asarray(years).reshape(-1).astype(float)

def simulate_s4(N, random):
    state = random.multivariate_normal(np.zeros(2), AR_COV)
    total = 365*(N+1)
    noise = random.normal(0., np.sqrt(innovation_variance), total)
    values = np.empty(365*N)
    for t in range(total):
        current = .7*state[0]-.1*state[1]+noise[t]
        state[:] = current, state[0]
        if t >= 365:
            j = t-365
            u = (j//365+1)/N
            mu = .5*np.cos(2*np.pi*(S[j % 365]-.55))+.3*u
            values[j] = current+mu > q_s4
    return values

def fit_mc(x, N, name):
    s = np.tile(S, N)
    u = np.repeat(np.arange(1, N+1)/N, 365)
    if name in ("S4-BIC", "S2-sel"):
        best, fits, errors = jl.select_bic(
            x, s, u, failure=lambda r: fail("mc_candidate", (name, N), r))
        model = best["model"]
        y, ss, uu, h, idx = jl.common_sample(x, s, u)
        Z = jl.design(model, ss, uu, h)
        return best, model, y, Z, idx
    model = jl.Model(1, 0) if name == "S1" else jl.Model(2, 1)
    # Fixed-model arms condition only on the first m days, not three days.
    idx = np.arange(model.m, len(x))
    h = sum(x[idx-lag].astype(int) << (lag-1)
            for lag in range(1, model.m+1))
    y = x[idx]
    Z = jl.design(model, s[idx], u[idx], h)
    return jl.fit_irls(y, Z), model, y, Z, idx

def mc_main(name, N, rep):
    random = rng(name, N, rep)
    model0, theta0 = truth_spec(name)
    x = (simulate_s4(N, random) if model0 is None else
         simulate_markov(model0, theta0, N, random))
    fit, model, y, Z, idx = fit_mc(x, N, name)
    result = inference(fit["theta"], model, fit["covariance"],
                       y, Z, fit, profiles=False)
    if name in ("S4", "S4-BIC"):
        # Year-cluster score sandwich, with no validity theorem claimed.
        score = Z*(y-expit(Z @ fit["theta"]))[:, None]
        groups = idx//365
        scores = np.array([score[groups == year].sum(axis=0)
                           for year in range(N)])
        bread = fit["covariance"]
        sandwich = bread @ (scores.T @ scores) @ bread * N/(N-1)
        result["sandwich"] = inference(
            fit["theta"], model, sandwich, y, Z, fit, profiles=False)
    return dict(x=x, fit=fit, model=model, result=result,
                scenario=name, N=N, replicate=rep)

def mc_profile(bundle):
    name, N = bundle["scenario"], bundle["N"]
    x, fit, model = bundle["x"], bundle["fit"], bundle["model"]
    s = np.tile(S, N)
    u = np.repeat(np.arange(1, N+1)/N, 365)
    if name in ("S4-BIC", "S2-sel"):
        y, ss, uu, h, idx = jl.common_sample(x, s, u)
        Z = jl.design(model, ss, uu, h)
    else:
        idx = np.arange(model.m, len(x))
        h = sum(x[idx-lag].astype(int) << (lag-1)
                for lag in range(1, model.m+1))
        y, Z = x[idx], jl.design(model, s[idx], u[idx], h)
    return inference(fit["theta"], model, fit["covariance"],
                     y, Z, fit, profiles=True)

def bootstrap_unit(bundle):
    """B=199 fitted-model parametric bootstrap; conditional fitted structure."""
    name, N, rep = bundle["scenario"], bundle["N"], bundle["replicate"]
    model, theta = bundle["model"], bundle["fit"]["theta"]
    draws, errors = [], []
    for b in range(199):
        random = rng(name, N, rep, b+1)
        x = simulate_markov(model, theta, N, random)
        try:
            # Fixed m,K,I; no reselection in the parametric-bootstrap arm.
            s, u = np.tile(S, N), np.repeat(np.arange(1, N+1)/N, 365)
            idx = np.arange(model.m, len(x))
            h = sum(x[idx-lag].astype(int) << (lag-1)
                    for lag in range(1, model.m+1))
            Z = jl.design(model, s[idx], u[idx], h)
            fit = jl.fit_irls(x[idx], Z)
            events = {v: jl.estimands(fit["theta"], model, v)
                      for v in (1/3, 1.)}
            values = [float(events[v][target][0])
                      for v in (1/3, 1.) for target in TARGETS]
            values += [float(events[1.][target][0] /
                             events[1/3][target][0]) for target in TARGETS]
            draws.append(values)
        except Exception as exc:
            errors.append(dict(b=b, reason=str(exc)))
            fail("bootstrap_fit", (name, N, rep, b), exc)
    # No silently reduced B; incomplete bootstrap has no reported interval.
    return dict(B_requested=199, B_success=len(draws), failures=errors,
                percentile=np.quantile(draws, [.025, .975], axis=0)
                if len(draws) == 199 else None,
                target_order=[f"{v}:{t}" for v in (1/3, 1.) for t in TARGETS]
                + [f"PR:{t}" for t in TARGETS])


from j4extra013 import install_engine
install_engine(__import__(__name__))

# stage15: retain one explicit row per scheduled OOS forecast.
from j4audit015 import normalize_oos
_real_oos_before015 = real_oos

def real_oos(station, series):
    return normalize_oos(
        _real_oos_before015(station, series), series, observed
    )
