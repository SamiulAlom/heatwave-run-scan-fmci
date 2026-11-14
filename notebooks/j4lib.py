"""J4 logistic Markov and FMCI methods; the analysis plan §§3–6.

History integers use the least significant bit for yesterday. All derivatives
have their parameter axis last. Calendar inputs use zero-based array positions.
Public numerical functions require NumPy/SciPy only.

The graph contains reachable states at each time, rather than allocating the
rectangular upper bounds in Proposition 1. Structural zeros remain in every pmf.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy import linalg, sparse
from scipy.special import expit
from scipy.stats import norm


@dataclass(frozen=True)
class Model:
    """Specification of M(m,K), the analysis plan §3."""

    m: int
    K: int
    interaction: bool = False

    def __post_init__(self):
        """Validate the candidate family, the analysis plan §§3,8."""
        if self.m not in (1, 2, 3) or self.K not in (0, 1, 2, 3):
            raise ValueError("Require m=1,2,3 and K=0,1,2,3")

    @property
    def p(self):
        """Parameter count in the documented order, the analysis plan §3."""
        return 2 + 2*self.K + self.m + int(self.m >= 2) + int(self.interaction)

    @property
    def names(self):
        """Names matching design-matrix columns, the analysis plan §3."""
        names = ["a0"]
        for k in range(1, self.K + 1):
            names.extend([f"a{k}", f"b{k}"])
        names += ["beta"] + [f"phi{j}" for j in range(1, self.m + 1)]
        if self.m >= 2:
            names += ["phi12"]
        if self.interaction:
            names += ["lambda"]
        return names


def design(model, s, u, histories):
    """Build z(s,u,h), with yesterday in bit zero; plan §3."""
    s, u, h = np.broadcast_arrays(s, u, np.asarray(histories, dtype=int))
    cols = [np.ones_like(s, dtype=float)]
    for k in range(1, model.K + 1):
        cols += [np.cos(2*np.pi*k*s), np.sin(2*np.pi*k*s)]
    cols += [u]
    lag = [((h >> j) & 1).astype(float) for j in range(model.m)]
    cols += lag
    if model.m >= 2:
        cols += [lag[0]*lag[1]]
    if model.interaction:
        cols += [lag[0]*np.cos(2*np.pi*s)]
    return np.stack(cols, axis=-1)


def logistic(eta):
    """Analytic logistic, retaining complex-step perturbations; plan §4 T1."""
    eta = np.asarray(eta)
    if np.iscomplexobj(eta):
        return 1 / (1 + np.exp(-eta))
    return expit(eta)


def probabilities(theta, model, s, u):
    """Daily probabilities and exact derivatives for every history; plan §§3–4."""
    z = design(model, s, u, np.arange(1 << model.m))
    p = logistic(z @ np.asarray(theta))
    return p, p[:, None]*(1-p[:, None])*z


def point_history(m, history=0, p=0):
    """Fixed initial law and zero D0; plan §4 A5."""
    if not 0 <= history < (1 << m):
        raise ValueError("History outside state space")
    xi = np.zeros(1 << m)
    xi[history] = 1
    return xi, np.zeros((1 << m, p))


def history_matrix(theta, model, s, u):
    """Dense history kernel and derivative; only 2^m states; plan §4."""
    p, dp = probabilities(theta, model, s, u)
    H = 1 << model.m
    h = np.arange(H)
    zero = (2*h) & (H-1)
    one = zero | 1
    T = np.zeros((H, H), dtype=np.result_type(theta, float))
    DT = np.zeros((H, H, model.p), dtype=T.dtype)
    T[h, zero] += 1-p
    T[h, one] += p
    DT[h, zero] -= dp
    DT[h, one] += dp
    return T, DT


def propagate_history(theta, model, s, u, xi, D0=None):
    """Propagate a law and its parameter derivative; plan §4 T1(b)."""
    xi = np.asarray(xi, dtype=np.result_type(theta, xi, float)).copy()
    D = (np.zeros((len(xi), model.p), dtype=xi.dtype)
         if D0 is None else np.array(D0, dtype=xi.dtype, copy=True))
    s, u = np.broadcast_arrays(s, u)
    for st, ut in zip(s.ravel(), u.ravel()):
        T, DT = history_matrix(theta, model, st, ut)
        D = T.T @ D + np.einsum("h,hjp->jp", xi, DT)
        xi = xi @ T
    return xi, D


def periodic_law(theta, model, u, n=365):
    """QR periodic law and exact D0, with vectorized daily kernels.

    Complex-step calculations retain the equivalent row-replaced solve.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    H = 1 << model.m
    dtype = np.result_type(theta, float)
    p, dp = _daily_tables(
        theta, model, (np.arange(n)+.5)/n, np.full(n, u))
    h = np.arange(H)
    zero = (2*h) & (H-1)
    one = zero | 1
    T = np.zeros((n, H, H), dtype=dtype)
    DT = np.zeros((n, H, H, model.p), dtype=dtype)
    day = np.arange(n)[:, None]
    T[day, h[None, :], zero[None, :]] = 1-p
    T[day, h[None, :], one[None, :]] = p
    DT[day, h[None, :], zero[None, :]] = -dp
    DT[day, h[None, :], one[None, :]] = dp

    A = np.eye(H, dtype=dtype)
    DA = np.zeros((H, H, model.p), dtype=dtype)
    for t in range(n):
        # Parameter-leading batched matrix products avoid daily einsum setup.
        DA = (DA.transpose(2, 0, 1) @ T[t]
              + A @ DT[t].transpose(2, 0, 1)).transpose(1, 2, 0)
        A = A @ T[t]

    if np.iscomplexobj(theta):
        C = A.T-np.eye(H, dtype=dtype)
        C[-1, :] = 1
        rhs = np.zeros(H, dtype=dtype)
        rhs[-1] = 1
        xi = linalg.solve(C, rhs)
        derivative_rhs = -(xi @ DA.transpose(2, 0, 1)).T
        derivative_rhs[-1, :] = 0
        D = linalg.solve(C, derivative_rhs)
    else:
        B = np.vstack((A.T-np.eye(H), np.ones((1, H))))
        rhs = np.r_[np.zeros(H), 1.]
        Q, R = linalg.qr(B, mode="economic")
        xi = linalg.solve_triangular(R, Q.T @ rhs)
        derivative_rhs = np.vstack((
            -(xi @ DA.transpose(2, 0, 1)).T,
            np.zeros((1, model.p))))
        D = linalg.solve_triangular(R, Q.T @ derivative_rhs)
    return xi, D, A, DA





def forward_filter(theta, model, s, u, observed):
    """Condition on all observed days after a complete recent history; plan §4.

    Inputs describe the last at most 30 days ending on 31 December, oldest first.
    NaN denotes missingness. Return (xi,D0), or raise when no complete m-history
    exists. The latest complete history is used; earlier observations cannot
    affect the conditional future once that complete history is known.
    """
    obs = np.asarray(observed, dtype=float)
    s, u = np.broadcast_arrays(np.asarray(s), np.asarray(u))
    if not (len(obs) == len(s) == len(u)) or len(obs) > 30:
        raise ValueError("Provide aligned arrays covering at most 30 days")
    if np.any(np.isfinite(obs) & ~np.isin(obs, [0, 1])):
        raise ValueError("Observed outcomes must be 0,1,NaN")
    ends = [j for j in range(model.m-1, len(obs))
            if np.all(np.isfinite(obs[j-model.m+1:j+1]))]
    if not ends:
        raise ValueError("missing_history_no_complete_block_30d")
    j = ends[-1]
    h = sum(int(obs[j-k]) << k for k in range(model.m))
    xi, D = point_history(model.m, h, model.p)
    for t in range(j+1, len(obs)):
        xi, D = propagate_history(
            theta, model, [s[t]], [u[t]], xi, D)
        if np.isfinite(obs[t]):
            mask = ((np.arange(len(xi)) & 1) == int(obs[t]))
            xi = xi*mask
            D = D*mask[:, None]
            c, dc = xi.sum(), D.sum(axis=0)
            if c <= 0:
                raise ArithmeticError("zero_filter_likelihood")
            D = (D*c-xi[:, None]*dc)/c**2
            xi = xi/c
    return xi, D


def common_sample(x, s, u):
    """One common complete three-lag sample for all 18 candidates; plan §§3,8.

    x must be consecutive daily observations across year boundaries; absent
    calendar dates must first be inserted as NaN, never deleted.
    """
    x, s, u = np.asarray(x, float), np.asarray(s), np.asarray(u)
    if x.ndim != 1 or not (len(x) == len(s) == len(u)):
        raise ValueError("Require aligned one-dimensional daily arrays")
    if np.any(np.isfinite(x) & ~np.isin(x, [0, 1])):
        raise ValueError("x must contain only 0,1,NaN")
    idx = np.arange(3, len(x))
    keep = np.isfinite(x[idx])
    for lag in range(1, 4):
        keep &= np.isfinite(x[idx-lag])
    keep &= np.isfinite(s[idx]) & np.isfinite(u[idx])
    idx = idx[keep]
    h = sum(x[idx-lag].astype(int) << (lag-1) for lag in range(1, 4))
    return x[idx], s[idx], u[idx], h, idx


def fit_irls(y, Z, maxiter=50, tol=1e-9):
    """Unpenalised Newton/IRLS with line search; plan §§5,8.

    Separation is assessed at accepted iterates; probabilities below 1e-8 or
    above 1-1e-8 exclude a candidate. Fifty iterations is a hard upper bound.
    """
    y, Z = np.asarray(y, float), np.asarray(Z, float)
    if len(y) <= Z.shape[1] or np.linalg.matrix_rank(Z) < Z.shape[1]:
        raise ArithmeticError("rank_deficient")
    theta = np.zeros(Z.shape[1])
    converged = False
    for iteration in range(1, min(maxiter, 50)+1):
        eta = Z @ theta
        p = expit(eta)
        if np.any((p < 1e-8) | (p > 1-1e-8)):
            raise ArithmeticError("separation")
        score = Z.T @ (y-p)
        J = Z.T @ ((p*(1-p))[:, None]*Z)
        step = linalg.solve(J, score, assume_a="pos")
        ll = np.sum(y*eta-np.logaddexp(0, eta))
        scale = 1.
        while scale >= 2**-30:
            candidate = theta+scale*step
            ec = Z @ candidate
            lc = np.sum(y*ec-np.logaddexp(0, ec))
            if lc >= ll-1e-12:
                break
            scale *= .5
        if scale < 2**-30:
            raise ArithmeticError("line_search_failed")
        theta = candidate
        pc = expit(ec)
        if np.any((pc < 1e-8) | (pc > 1-1e-8)):
            raise ArithmeticError("separation")
        if (np.max(np.abs(scale*step)) <= tol*(1+np.max(np.abs(theta)))
                and np.max(np.abs(Z.T @ (y-pc))) <= 1e-7):
            converged = True
            break
    if not converged:
        raise ArithmeticError("non_convergence_50")
    p = expit(Z @ theta)
    J = Z.T @ ((p*(1-p))[:, None]*Z)
    ll = np.sum(y*(Z @ theta)-np.logaddexp(0, Z @ theta))
    return dict(theta=theta, information=J,
                covariance=linalg.inv(J), loglik=float(ll),
                bic=float(-2*ll+Z.shape[1]*np.log(len(y))),
                iterations=iteration, n=len(y),
                eigen_min=float(linalg.eigvalsh(J)[0]))


def select_bic(x, s, u, failure=None, key=""):
    """Fit all 18 candidates on identical rows; plan §§5,8,11.

    failure, when provided, is called with a dictionary for each excluded
    candidate. The caller writes these records to outputs/failures.csv.
    """
    y, ss, uu, h, idx = common_sample(x, s, u)
    results, errors = [], []
    for m in (1, 2, 3):
        for K in (1, 2, 3):
            for interaction in (False, True):
                model = Model(m, K, interaction)
                try:
                    fit = fit_irls(y, design(model, ss, uu, h))
                    fit.update(model=model, rows=idx)
                    results.append(fit)
                except (ArithmeticError, ValueError, linalg.LinAlgError) as exc:
                    row = dict(key=key, m=m, K=K, interaction=interaction,
                               reason=str(exc))
                    errors.append(row)
                    if failure is not None:
                        failure(row)
    if not results:
        raise ArithmeticError("all_18_candidates_failed")
    results.sort(key=lambda r: (r["bic"], r["model"].m, r["model"].K,
                                r["model"].interaction))
    return results[0], results, errors


def state_bound(statistic, m, n=365, L=6, w=7):
    """Rectangular Proposition 1 bound, not a reachable-state count; plan §4."""
    if statistic == "W":
        if m > L or n < L:
            raise ValueError("W bound requires m<=L<=n")
        return ((1 << m)+L-m)*(n-L+2)
    if statistic == "R":
        return ((1 << m)+n-m)*(n+1)
    if statistic == "S":
        if w-1 < m:
            raise ValueError("S bound requires w-1>=m")
        return (1 << (w-1))*(w+1)
    raise ValueError("Unknown statistic")


def _successor(state, bit, statistic, m, L, w):
    """Two deterministic successor maps of Proposition 1; plan §§3–4."""
    mask = (1 << m)-1
    h = ((state[0] << 1) | bit) & mask
    if statistic in ("W", "R"):
        _, run, q = state
        if statistic == "W":
            increment = L if bit and run == L-1 else int(bit and run == L)
            return h, min(run+1, L) if bit else 0, q+increment
        run = run+1 if bit else 0
        return h, run, max(q, run)
    _, buffer, length, maximum = state
    count = buffer.bit_count()+bit
    maximum = max(maximum, count) if length == w-1 else maximum
    return h, ((buffer << 1) | bit) & ((1 << (w-1))-1), \
        min(length+1, w-1), maximum


@lru_cache(maxsize=12)
def graph(statistic, m, n, L=6, w=7):
    """Cache sparse reachable transition structure; plan §§4–5.

    Initial statistic memory is zero for every possible pre-window history.
    Thus no pre-window hot day contributes to W, R, or an S window.
    """
    if statistic not in ("W", "R", "S") or n < 1:
        raise ValueError("Invalid statistic/horizon")
    if statistic == "S" and (w < 2 or w-1 < m):
        raise ValueError("Require w>=2 and w-1>=m")
    states = ([(h, 0, 0) for h in range(1 << m)]
              if statistic != "S"
              else [(h, 0, 0, 0) for h in range(1 << m)])
    layers = []
    peak = len(states)
    for t in range(n):
        target, next_states = {}, []
        dest = np.empty((len(states), 2), dtype=np.int64)
        history = np.fromiter((st[0] for st in states), int, len(states))
        for i, st in enumerate(states):
            for bit in (0, 1):
                ns = _successor(st, bit, statistic, m, L, w)
                if ns not in target:
                    target[ns] = len(next_states)
                    next_states.append(ns)
                dest[i, bit] = target[ns]
        layers.append((history, dest, len(next_states)))
        states = next_states
        peak = max(peak, len(states))
    values = np.fromiter((st[-1] for st in states), int, len(states))
    support = (w+1 if statistic == "S" else n+1)
    return tuple(layers), values, support, peak


def _weighted_transpose(dest, weights, nnext):
    """Sparse transpose of one two-successor transition; plan §5."""
    rows = dest.ravel()
    cols = np.repeat(np.arange(len(dest)), 2)
    return sparse.csr_matrix((weights.ravel(), (rows, cols)),
                             shape=(nnext, len(dest)))


def fmci(theta, model, s, u, statistic, xi, D0=None,
         L=6, w=7, gradient=True):
    """Reachable-state FMCI with exact vectorized forward derivatives.

    Columns contain probability followed by its parameter derivatives.
    Two fixed CSR multiplications advance all columns in each daily step.
    """
    s, u = np.broadcast_arrays(np.asarray(s), np.asarray(u))
    if s.ndim != 1 or not len(s):
        raise ValueError("Require nonempty one-dimensional calendar arrays")
    plan, selector, _ = _scatter_plan(
        statistic, model.m, len(s), L, w)
    ph, dh = _daily_tables(theta, model, s, u)
    dtype = np.result_type(theta, xi, float)
    xi = np.asarray(xi, dtype=dtype)
    H = 1 << model.m
    if xi.shape != (H,) or not np.all(np.isfinite(xi)):
        raise ValueError("Invalid initial law")
    if abs(xi.sum()-1) > 1e-10 or np.min(xi.real) < -1e-12:
        raise ValueError("Initial law must be a probability distribution")
    if D0 is None:
        D0 = np.zeros((H, model.p), dtype=dtype)
    else:
        D0 = np.asarray(D0, dtype=dtype)
    if D0.shape != (H, model.p) or not np.all(np.isfinite(D0)):
        raise ValueError("Invalid initial-law derivative")

    if gradient:
        packed = np.column_stack((xi, D0))
        for t, (history, B0, B1) in enumerate(plan):
            p = ph[t, history, None]
            forcing = packed[:, :1]*dh[t, history]
            cold = packed*(1-p)
            hot = packed*p
            cold[:, 1:] -= forcing
            hot[:, 1:] += forcing
            packed = B0 @ cold + B1 @ hot
        result = selector @ packed
        return result[:, 0], result[:, 1:]

    v = xi.copy()
    for t, (history, B0, B1) in enumerate(plan):
        p = ph[t, history]
        v = B0 @ ((1-p)*v) + B1 @ (p*v)
    return selector @ v, None





def adjoint(theta, model, s, u, statistic, xi, payoff,
            D0=None, L=6, w=7):
    """Scalar exact gradient by the adjoint, O(n|E|) storage; plan §§4–5."""
    s, u = np.broadcast_arrays(np.asarray(s), np.asarray(u))
    layers, values, support, peak = graph(statistic, model.m, len(s), L, w)
    payoff = np.asarray(payoff)
    if len(payoff) != support:
        raise ValueError("Payoff must cover the full support")
    v = np.asarray(xi).copy()
    forward = []
    for t, (history, dest, nnext) in enumerate(layers):
        ph, _ = probabilities(theta, model, s[t], u[t])
        p = ph[history]
        forward.append(v)
        v = _weighted_transpose(dest, np.column_stack((1-p, p)), nnext) @ v
    value = v @ payoff[values]
    back = payoff[values].copy()
    g = np.zeros(model.p, dtype=np.result_type(theta, xi, payoff, float))
    for t in reversed(range(len(layers))):
        history, dest, nnext = layers[t]
        ph, dh = probabilities(theta, model, s[t], u[t])
        p, dp = ph[history], dh[history]
        difference = back[dest[:, 1]]-back[dest[:, 0]]
        g += (forward[t]*difference) @ dp
        back = (1-p)*back[dest[:, 0]]+p*back[dest[:, 1]]
    if D0 is not None:
        g += back @ np.asarray(D0)
    return value, g


def annual_pmf(theta, model, u, statistic, n=365, xi=None, D0=None,
               gradient=True):
    """Calendar-year W or May–September R/S, including D0; plan §§3–5.

    n=365 or 366; warm window is [120,273) or [121,274), zero based.
    With supplied xi and omitted D0 the initial law is fixed.
    """
    if n not in (365, 366):
        raise ValueError("Annual calendar requires 365 or 366 days")
    if xi is None:
        xi, D0, _, _ = periodic_law(theta, model, u, n)
    elif D0 is None:
        D0 = np.zeros((1 << model.m, model.p))
    s = (np.arange(n)+.5)/n
    if statistic == "W":
        return fmci(theta, model, s, np.full(n, u), statistic, xi, D0,
                    gradient=gradient)
    if statistic not in ("R", "S"):
        raise ValueError("Unknown statistic")
    start, stop = (120, 273) if n == 365 else (121, 274)
    xi, D0 = propagate_history(theta, model, s[:start],
                              np.full(start, u), xi, D0)
    return fmci(theta, model, s[start:stop], np.full(stop-start, u),
                statistic, xi, D0, gradient=gradient)


def event(pmf, derivative, threshold):
    """Upper-tail probability and gradient, using the smaller probability.

    Complementation uses total mass 1 and total derivative 0, identities
    of a normalized probability law. Preserve complex-step analyticity.
    Do not clip probabilities or move boundary values into the interior.
    """
    pmf = np.asarray(pmf)
    derivative = np.asarray(derivative)
    if (pmf.ndim != 1 or derivative.ndim != 2
            or derivative.shape[0] != len(pmf)):
        raise ValueError("Invalid pmf/derivative shapes")
    if not isinstance(threshold, (int, np.integer)):
        raise TypeError("threshold must be an integer")

    k = min(max(int(threshold), 0), len(pmf))
    upper = np.sum(pmf[k:])
    if np.real(upper) <= .5:
        return upper, np.sum(derivative[k:], axis=0)

    lower = np.sum(pmf[:k])
    return 1-lower, -np.sum(derivative[:k], axis=0)


def estimands(theta, model, u, n=365):
    """Return g_A, g_B, g_C, g_D and gradients; plan §§3–5."""
    xi, D0, _, _ = periodic_law(theta, model, u, n)
    out = {}
    for stat, targets in (
        ("W", (("g_A", 6), ("g_B", 20))),
        ("R", (("g_C", 10),)),
        ("S", (("g_D", 5),)),
    ):
        pmf, D = annual_pmf(theta, model, u, stat, n, xi, D0)
        for name, threshold in targets:
            out[name] = event(pmf, D, threshold)
    return out


def logit_wald(g, dg, covariance, level=.95):
    """Logit-Wald interval; represent boundary targets without losing others."""
    g = float(g)
    dg = np.asarray(dg, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if not 0 < level < 1:
        raise ValueError("level must lie in (0,1)")
    if not np.isfinite(g) or not 0 <= g <= 1:
        raise ArithmeticError("invalid_event_probability")
    if not np.all(np.isfinite(dg)):
        raise ArithmeticError("nonfinite_event_gradient")

    if g in (0., 1.):
        return dict(
            status="boundary_undefined", estimate=g,
            lower=None, upper=None, se_logit=None,
            gradient_norm=float(np.linalg.norm(dg)),
            coverage_eligible=False)

    # Form the transformed gradient before its quadratic form.
    dlogit = dg/(g*(1-g))
    variance = float(dlogit @ covariance @ dlogit)
    if not np.isfinite(variance) or variance < -1e-12:
        raise ArithmeticError("invalid_delta_variance")
    se = np.sqrt(max(variance, 0.))
    z = norm.ppf((1+level)/2)
    eta = np.log(g)-np.log1p(-g)
    return dict(
        status="ok", coverage_eligible=True, estimate=g,
        lower=float(expit(eta-z*se)),
        upper=float(expit(eta+z*se)), se_logit=float(se),
        gradient_norm=float(np.linalg.norm(dg)))


def probability_ratio(g1, d1, g2, d2, covariance, level=.95):
    """PR=g2/g1 and log-scale delta interval, including covariance; plan §§3–5."""
    if g1 <= 0 or g2 <= 0:
        raise ArithmeticError("ratio_boundary_log_undefined")
    dlog = np.asarray(d2)/g2-np.asarray(d1)/g1
    variance = float(dlog @ covariance @ dlog)
    if variance < -1e-12:
        raise ArithmeticError("negative_delta_variance")
    se = np.sqrt(max(variance, 0))
    z = norm.ppf((1+level)/2)
    logpr = np.log(g2)-np.log(g1)
    return dict(estimate=float(np.exp(logpr)),
                lower=float(np.exp(logpr-z*se)),
                upper=float(np.exp(logpr+z*se)), se_log=float(se),
                gradient_norm=float(np.linalg.norm(dlog)))


def observed_statistic(bits, statistic, L=6, w=7):
    """Direct sequence definition, independent of the FMCI state; plan §§3,6."""
    x = np.asarray(bits, dtype=int)
    if statistic == "S":
        return (0 if len(x) < w else
                int(np.convolve(x, np.ones(w, dtype=int), "valid").max()))
    padded = np.r_[0, x, 0]
    difference = np.diff(padded)
    lengths = np.flatnonzero(difference == -1)-np.flatnonzero(difference == 1)
    if statistic == "R":
        return int(lengths.max(initial=0))
    if statistic == "W":
        return int(lengths[lengths >= L].sum())
    raise ValueError("Unknown statistic")


def enumerate_pmfs(theta, model, s, u, initial=0, L=6, w=7,
                   chunk=65536):
    """Enumerate every one of 2^n sequences, n<=20; plan §6 V1.

    Bit arrays and probabilities are processed in bounded chunks. This is
    exhaustive deterministic enumeration, not Monte Carlo.
    """
    n = len(s)
    if not 1 <= n <= 20:
        raise ValueError("Enumeration requires 1<=n<=20")
    result = {"W": np.zeros(n+1), "R": np.zeros(n+1),
              "S": np.zeros(w+1)}
    tables = [probabilities(theta, model, s[t], u[t])[0] for t in range(n)]
    shifts = np.arange(n, dtype=np.uint64)
    for first in range(0, 1 << n, chunk):
        integers = np.arange(first, min(first+chunk, 1 << n), dtype=np.uint64)
        bits = ((integers[:, None] >> shifts) & 1).astype(np.int8)
        h = np.full(len(bits), initial, dtype=int)
        probability = np.ones(len(bits))
        for t in range(n):
            p = tables[t][h]
            probability *= np.where(bits[:, t], p, 1-p)
            h = ((h << 1) | bits[:, t]) & ((1 << model.m)-1)
        run = np.zeros(len(bits), dtype=int)
        longest = np.zeros(len(bits), dtype=int)
        W = np.zeros(len(bits), dtype=int)
        # Directly credit complete runs when they end, not pending-run release.
        for t in range(n+1):
            bit = bits[:, t] if t < n else np.zeros(len(bits), dtype=int)
            end = bit == 0
            W += np.where(end & (run >= L), run, 0)
            run = np.where(end, 0, run+1)
            longest = np.maximum(longest, run)
        if n >= w:
            cs = np.column_stack((np.zeros(len(bits), dtype=int),
                                  np.cumsum(bits, axis=1)))
            S = (cs[:, w:]-cs[:, :-w]).max(axis=1)
        else:
            S = np.zeros(len(bits), dtype=int)
        for key, value in (("W", W), ("R", longest), ("S", S)):
            result[key] += np.bincount(
                value, weights=probability, minlength=len(result[key]))
    return result


def absorbing_run_tails(n, p01, p11, initial_hot=0., maximum=None):
    """Independent homogeneous order-1 absorbing chains; plan §6 V1b.

    One chain per threshold k. Nonabsorbing state r=0 denotes last outcome
    cold, while r>0 records the current in-window run. Initial history affects
    only the first transition; its hot day is not part of the window.
    """
    maximum = n if maximum is None else min(maximum, n)
    answer = np.zeros(maximum)
    first_hot = (1-initial_hot)*p01+initial_hot*p11
    for k in range(1, maximum+1):
        v = np.zeros(k)
        absorbed = 0.
        v[0] = 1-first_hot
        if k == 1:
            absorbed = first_hot
        else:
            v[1] = first_hot
        for t in range(1, n):
            p = np.r_[p01, np.full(k-1, p11)]
            nxt = np.zeros(k)
            nxt[0] = v @ (1-p)
            if k > 1:
                nxt[1:] = v[:-1]*p[:-1]
            absorbed += v[-1]*p[-1]
            v = nxt
        answer[k-1] = absorbed
    return answer


def homogeneous_W_renewal(n, L, p01, p11, initial_hot=0.):
    """Independent homogeneous W distribution by renewal decomposition; §6 V2.

    This reference decomposes paths at cold days. A hot block contributes its
    whole length iff at least L. It is not labelled as a transcription of a
    numbered Fu et al. equation; see notebook's V2 limitation.
    """
    # F[t,q]: paths of length t ending cold, with q qualified hot days.
    F = np.zeros((n+1, n+1))
    first_hot = (1-initial_hot)*p01+initial_hot*p11
    if n == 0:
        F[0, 0] = 1
        return F[0]
    F[1, 0] = 1-first_hot
    for t in range(2, n+1):
        F[t] += (1-p01)*F[t-1]
        # A leading hot block of length t-1 followed by the first cold day.
        ell = t-1
        q = ell if ell >= L else 0
        F[t, q] += first_hot*p11**(ell-1)*(1-p11)
        # A previous cold day, then ell hot days, then a cold day.
        for ell in range(1, t-1):
            q = ell if ell >= L else 0
            weight = p01*p11**(ell-1)*(1-p11)
            F[t, q:] += weight*F[t-ell-1, :n+1-q]
    out = F[n].copy()
    # Final hot block; no terminating cold day.
    for ell in range(1, n):
        q = ell if ell >= L else 0
        weight = p01*p11**(ell-1)
        out[q:] += weight*F[n-ell, :n+1-q]
    q = n if n >= L else 0
    out[q] += first_hot*p11**(n-1)
    return out


def lipschitz_bound(delta, model, s, u, initial_tv=0.):
    """T1(c) coupling bound with logistic derivative <=1/4; plan §§4,6 V4."""
    total = float(initial_tv)
    for st, ut in zip(s, u):
        z = design(model, st, ut, np.arange(1 << model.m))
        total += .25*np.max(np.abs(z @ delta))
    return min(1., total)


def forgetting_bound(epsilon, m, burn):
    """Lemma 1 Dobrushin bound after burn days; plan §4."""
    if not 0 < epsilon <= .5:
        raise ValueError("Require 0<epsilon<=1/2")
    return (1-(1 << m)*epsilon**m)**(burn//m)


def _daily_tables(theta, model, s, u):
    """Vectorized daily/history probabilities and exact derivatives."""
    s, u = np.broadcast_arrays(np.asarray(s), np.asarray(u))
    if s.ndim != 1 or not len(s):
        raise ValueError("Require nonempty one-dimensional calendar arrays")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(u)):
        raise ValueError("Calendar covariates must be finite")
    theta = np.asarray(theta)
    if theta.shape != (model.p,) or not np.all(np.isfinite(theta)):
        raise ValueError("Invalid parameter vector")
    z = design(model, s[:, None], u[:, None],
               np.arange(1 << model.m)[None, :])
    p = logistic(z @ theta)
    return p, p[..., None]*(1-p[..., None])*z




@lru_cache(maxsize=1)
def _scatter_plan(statistic, m, n, L=6, w=7):
    """Cache fixed CSR scatter operators; build no sparse matrices per day."""
    layers, values, support, peak = graph(statistic, m, n, L, w)
    compiled = []
    for history, dest, nnext in layers:
        cols = np.arange(len(history))
        ones = np.ones(len(history))
        B0 = sparse.csr_matrix(
            (ones, (dest[:, 0], cols)), shape=(nnext, len(history)))
        B1 = sparse.csr_matrix(
            (ones, (dest[:, 1], cols)), shape=(nnext, len(history)))
        compiled.append((history, B0, B1))
    selector = sparse.csr_matrix(
        (np.ones(len(values)), (values, np.arange(len(values)))),
        shape=(support, len(values)))
    return tuple(compiled), selector, peak




def profile_interval(y, Z, fit, target, level=.95, scale="logit",
                     constraint_tol=2e-7, kkt_tol=2e-4, maxiter=300):
    """Checked profile LR interval using safeguarded signed-root iteration.

    A successful local constrained optimum is required at every evaluation.
    Failed starts are retried; failed optimizations never yield an interval.
    PROFILE_DEADLINE, when set, is an absolute time.perf_counter deadline.
    """
    import time
    from scipy.optimize import minimize, brentq
    from scipy.special import logit
    from scipy.stats import chi2

    def guard():
        deadline = globals().get("PROFILE_DEADLINE")
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError("profile_wall_clock_budget")

    y, Z = np.asarray(y, float), np.asarray(Z, float)
    theta_hat = np.asarray(fit["theta"], float)
    if (Z.ndim != 2 or y.shape != (len(Z),)
            or theta_hat.shape != (Z.shape[1],)
            or not len(y)
            or not np.all(np.isfinite(Z))
            or not np.all(np.isfinite(y))
            or not np.all(np.isin(y, [0., 1.]))):
        raise ValueError("Invalid conditional Bernoulli likelihood inputs")
    if not 0 < level < 1:
        raise ValueError("level must lie in (0,1)")
    if scale not in ("logit", "log", "identity"):
        raise ValueError("Unknown profile scale")

    N = len(y)
    cutoff = float(chi2.ppf(level, 1))
    root_cutoff = np.sqrt(cutoff)
    covariance = np.asarray(fit["covariance"], float)

    # Across x as well as across constraint fun/jac calls. Bounded to avoid
    # retaining every parameter vector from a difficult profile.
    target_cache = {}
    likelihood_cache = {}
    counters = dict(target_calls=0, target_cache_hits=0, optimizer_calls=0)

    def likelihood(theta):
        guard()
        key = np.asarray(theta, float).tobytes()
        if key not in likelihood_cache:
            eta = Z @ theta
            answer = (
                float(np.sum(y*eta-np.logaddexp(0., eta))),
                Z.T @ (y-expit(eta)),
            )
            if len(likelihood_cache) >= 256:
                likelihood_cache.clear()
            likelihood_cache[key] = answer
        return likelihood_cache[key]

    def transformed(theta):
        guard()
        theta = np.asarray(theta, float)
        key = theta.tobytes()
        if key in target_cache:
            counters["target_cache_hits"] += 1
            return target_cache[key]
        counters["target_calls"] += 1
        value, grad = target(theta)
        value, grad = float(value), np.asarray(grad, float)
        if grad.shape != theta_hat.shape or not np.all(np.isfinite(grad)):
            raise ArithmeticError("profile_invalid_target_gradient")
        if not np.isfinite(value):
            raise ArithmeticError("profile_nonfinite_target")
        if scale == "logit":
            if not 0 < value < 1:
                raise ArithmeticError("profile_probability_boundary")
            answer = float(logit(value)), grad/(value*(1-value))
        elif scale == "log":
            if value <= 0:
                raise ArithmeticError("profile_nonpositive_target")
            answer = float(np.log(value)), grad/value
        else:
            answer = value, grad
        if not np.all(np.isfinite(answer[1])):
            raise ArithmeticError("profile_invalid_transformed_gradient")
        if len(target_cache) >= 512:
            target_cache.clear()
        target_cache[key] = answer
        return answer

    def inverse(value):
        if scale == "logit":
            return float(expit(value))
        if scale == "log":
            with np.errstate(over="raise"):
                return float(np.exp(value))
        return float(value)

    ll_hat, score_hat = likelihood(theta_hat)
    if abs(ll_hat-float(fit["loglik"])) > 1e-7*(1+abs(ll_hat)):
        raise ArithmeticError("profile_fit_likelihood_mismatch")
    if np.max(np.abs(score_hat))/N > 1e-6:
        raise ArithmeticError("profile_unconverged_unrestricted_fit")
    xhat, dhat = transformed(theta_hat)
    variance = float(dhat @ covariance @ dhat)
    if not np.isfinite(variance) or variance <= 0:
        raise ArithmeticError("profile_degenerate_target")

    se = np.sqrt(variance)
    direction = covariance @ dhat / variance
    cache = {float(xhat): dict(lr=0., theta=theta_hat.copy(),
                              multiplier=0.)}
    diagnostics = []

    def constrained(x):
        x = float(x)
        if x in cache:
            return cache[x]

        nearest = min(cache, key=lambda q: abs(q-x))
        previous = cache[nearest]["theta"]
        _, previous_gradient = transformed(previous)
        norm2 = float(previous_gradient @ previous_gradient)

        # Project the warm start onto the new constraint to first order,
        # using the unrestricted covariance as a metric.
        metric_gradient = covariance @ previous_gradient
        denominator = float(previous_gradient @ metric_gradient)
        warm = previous.copy()
        if np.isfinite(denominator) and denominator > 1e-24:
            warm += metric_gradient*((x-nearest)/denominator)

        starts = (warm, theta_hat+direction*(x-xhat), theta_hat)
        errors, seen = [], set()

        def objective(theta):
            ll, score = likelihood(theta)
            return -ll/N, -score/N

        def equality(theta):
            return transformed(theta)[0]-x

        def equality_jac(theta):
            return transformed(theta)[1]

        for start in starts:
            key = np.asarray(start, float).tobytes()
            if key in seen:
                continue
            seen.add(key)
            try:
                guard()
                counters["optimizer_calls"] += 1
                result = minimize(
                    objective, np.asarray(start).copy(), jac=True,
                    method="SLSQP",
                    constraints=[dict(type="eq", fun=equality,
                                      jac=equality_jac)],
                    options=dict(ftol=1e-11, maxiter=maxiter, disp=False),
                )
                ll, score = likelihood(result.x)
                achieved, grad = transformed(result.x)
                residual = float(abs(achieved-x))
                grad_norm2 = float(grad @ grad)
                if not np.isfinite(grad_norm2) or grad_norm2 <= 1e-24:
                    raise ArithmeticError("profile_zero_constraint_gradient")
                multiplier = float(score @ grad)/grad_norm2
                kkt = float(np.max(np.abs(score-multiplier*grad)))/N
                lr = float(2*(ll_hat-ll))
                if (not result.success or not np.isfinite(lr)
                        or not np.isfinite(residual)
                        or not np.isfinite(kkt)
                        or residual > constraint_tol
                        or kkt > kkt_tol or lr < -1e-6):
                    errors.append(dict(
                        success=bool(result.success),
                        message=str(result.message),
                        constraint_error=residual, kkt=kkt, lr=lr))
                    continue

                answer = dict(lr=max(0., lr), theta=result.x.copy(),
                              multiplier=multiplier)
                cache[x] = answer
                diagnostics.append(dict(
                    transformed_target=x, lr=answer["lr"],
                    constraint_error=residual, kkt=kkt,
                    iterations=int(result.nit),
                    attempted_starts=len(seen)))
                return answer
            except (ArithmeticError, ValueError, FloatingPointError) as exc:
                errors.append(str(exc))

        raise ArithmeticError(f"profile_constrained_fit_failed: {errors}")

    endpoints = []
    for sign in (-1., 1.):
        # Positive distance t from xhat; signed root is sign*sqrt(LR).
        lo, flo = 0., -root_cutoff
        hi, fhi = None, None
        t = root_cutoff*se
        previous_t, previous_f = 0., -root_cutoff
        root = None

        def equation(distance):
            answer = constrained(xhat+sign*distance)
            return np.sqrt(answer["lr"])-root_cutoff

        for iteration in range(24):
            answer = constrained(xhat+sign*t)
            lr = answer["lr"]
            f = np.sqrt(lr)-root_cutoff
            if abs(lr-cutoff) <= 1e-6:
                root = xhat+sign*t
                break

            if f < 0:
                if t > lo:
                    lo, flo = t, f
            elif hi is None or t < hi:
                hi, fhi = t, f

            # Envelope theorem: LR'(x)=-2*lambda, where
            # score=lambda*gradient(target).
            slope = None
            if lr > 1e-12:
                slope = -sign*answer["multiplier"]/np.sqrt(lr)
            proposal = None
            if slope is not None and np.isfinite(slope) and slope > 0:
                proposal = t-f/slope

            # Secant fallback; the initial pair is the exact MLE and
            # the Wald endpoint.
            if proposal is None or not np.isfinite(proposal):
                denominator = f-previous_f
                if abs(denominator) > 1e-14:
                    proposal = t-f*(t-previous_t)/denominator

            previous_t, previous_f = t, f
            if hi is None:
                if (proposal is None or not np.isfinite(proposal)
                        or proposal <= lo
                        or proposal > max(4*t, 4*root_cutoff*se)):
                    proposal = max(1.6*t, t+root_cutoff*se)
            else:
                width = hi-lo
                if (proposal is None or not np.isfinite(proposal)
                        or not lo < proposal < hi):
                    proposal = lo+(hi-lo)*(-flo)/(fhi-flo)
                # Avoid numerical stagnation close to a bracket edge.
                margin = max(1e-12, 1e-5*width)
                if not lo+margin < proposal < hi-margin:
                    proposal = (lo+hi)/2
            t = float(proposal)

        if root is None:
            # Retain a fully checked bracketing fallback.
            if hi is None:
                for _ in range(18):
                    t = max(t, lo*1.6, root_cutoff*se)
                    f = equation(t)
                    if f >= 0:
                        hi, fhi = t, f
                        break
                    lo, flo = t, f
                    t *= 1.6
            if hi is None:
                raise ArithmeticError("profile_endpoint_not_bracketed")
            distance = brentq(equation, lo, hi, xtol=1e-10,
                              rtol=1e-12, maxiter=100)
            root = xhat+sign*distance

        if abs(constrained(root)["lr"]-cutoff) > 1e-4:
            raise ArithmeticError("profile_endpoint_lr_residual")
        endpoints.append(inverse(root))

    estimate, _ = target(theta_hat)
    return dict(
        estimate=float(estimate), lower=endpoints[0], upper=endpoints[1],
        level=float(level), cutoff=cutoff, scale=scale,
        constrained_fits=len(diagnostics), diagnostics=diagnostics,
        **counters)




def annual_event_target(model, u, statistic, threshold, n=365):
    """Callback for a periodic-law annual event, including its exact D0."""
    def target(theta):
        pmf, derivative = annual_pmf(theta, model, u, statistic, n=n)
        return event(pmf, derivative, threshold)
    return target




def ratio_target(numerator, denominator):
    """Callback for a probability ratio; use profile scale='log'."""
    def target(theta):
        a, da = numerator(theta)
        b, db = denominator(theta)
        if a <= 0 or b <= 0:
            raise ArithmeticError("profile_ratio_boundary")
        return a/b, np.asarray(da)/b-a*np.asarray(db)/b**2
    return target




def scan_pmf_compact(theta, model, s, u, xi, w=15):
    """Exact scan pmf using bounded rolling memory; feasibility timing only.

    Stores (w-1)-bit buffer and running maximum. Does not store all time
    layers or compute derivatives. Initial-history days never enter a window.
    """
    s, u = np.broadcast_arrays(np.asarray(s), np.asarray(u))
    if s.ndim != 1 or not len(s):
        raise ValueError("Invalid scan calendar")
    if not isinstance(w, (int, np.integer)) or not model.m <= w-1 <= 14:
        raise ValueError("Require m <= w-1 <= 14")
    if np.iscomplexobj(theta) or np.iscomplexobj(xi):
        raise ValueError("Compact feasibility implementation is real-valued")
    H = 1 << model.m
    xi = np.asarray(xi, float)
    if (xi.shape != (H,) or not np.all(np.isfinite(xi))
            or xi.min() < -1e-12 or abs(xi.sum()-1) > 1e-10):
        raise ValueError("Invalid initial law")
    p, _ = _daily_tables(theta, model, s, u)
    n = len(s)
    if n < w:
        return np.r_[1., np.zeros(w)]

    prefix = w-1
    B = 1 << prefix
    buffer = np.arange(B, dtype=np.int64)
    prefix_probability = np.zeros(B)
    # Bit zero is the latest day, matching the library's history convention.
    for initial in range(H):
        if xi[initial] == 0:
            continue
        history = np.full(B, initial, dtype=np.int64)
        weight = np.full(B, xi[initial])
        for t in range(prefix):
            bit = (buffer >> (prefix-1-t)) & 1
            ph = p[t, history]
            weight *= np.where(bit, ph, 1-ph)
            history = ((history << 1) | bit) & (H-1)
        prefix_probability += weight

    width = w+1
    v = np.zeros((B, width))
    v[:, 0] = prefix_probability
    count = np.fromiter(
        (int(b).bit_count() for b in buffer), int, count=B)
    maximum = np.arange(width)[None, :]
    destinations = []
    for bit in (0, 1):
        new_buffer = ((buffer << 1) | bit) & (B-1)
        new_maximum = np.maximum(maximum, count[:, None]+bit)
        destinations.append(
            (new_buffer[:, None]*width+new_maximum).ravel())
    histories = buffer & (H-1)
    for t in range(prefix, n):
        ph = p[t, histories, None]
        cold = np.bincount(
            destinations[0], weights=(v*(1-ph)).ravel(),
            minlength=B*width)
        hot = np.bincount(
            destinations[1], weights=(v*ph).ravel(),
            minlength=B*width)
        v = (cold+hot).reshape(B, width)
    return v.sum(axis=0)


def profile_interval_checked(y, Z, fit, target, level=.95, scale="logit",
                             constraint_tol=2e-7, kkt_tol=2e-4,
                             maxiter=1000):
    """Return numerical profile failure as a target-specific finding.

    Requires the stage9 audited core. Timeouts propagate to the unit runner;
    invalid configuration and programming errors are not converted to findings.
    """
    import traceback

    core = globals().get("_profile_core")
    if core is None:
        raise RuntimeError("stage9 audited profile core is not installed")

    try:
        answer = core(
            y, Z, fit, target, level=level, scale=scale,
            constraint_tol=constraint_tol, kkt_tol=kkt_tol,
            maxiter=maxiter)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        return dict(
            status="profile_failed",
            coverage_eligible=False,
            estimate=None, lower=None, upper=None,
            level=float(level), scale=scale,
            message=str(exc),
            exception_type=type(exc).__name__,
            traceback=traceback.format_exc(),
            maxiter=int(maxiter))

    answer.setdefault("status", "ok")
    answer["coverage_eligible"] = (
        answer["status"] == "ok"
        and answer.get("coverage_eligible", True))
    answer["maxiter"] = int(maxiter)
    return answer
