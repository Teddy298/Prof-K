"""Parameters (S, t, M) of Prof-K: exact optimal ones (Theorem 4, requires scipy) and the
closed-form surrogates of Algorithm 1. The failure budget eps is split equally between
insufficient recall and buffer overflow."""
import math

import torch


def _cost_ratio(k, alpha=4.29, beta=0.594):
    """Calibrated r(k), the cost of sampling one element relative to selecting one buffer
    element (RTX 3060): 1/r = beta * log2(k) - alpha, and r = inf for small k."""
    v = beta * math.log2(k) - alpha
    return 1.0 / v if v > 0 else float('inf')


def _sample_size(N, k, z, r=None, S_min=None, S_max=None):
    """Proposition 7: S = clip(max(S1, S2), S_min, S_max) with S1 = (z / r)^(2/3) (kN)^(1/3)
    and S2 = sqrt(kappa N / r), kappa = z^2 + 1/2. Above a retained fraction of 2^-10 the
    selection over the sample dominates, and the floor S_min is used."""
    if S_max is None:
        S_max = min(N // 32, 2**18)
    if S_min is None:
        S_min = min(2**14, N // 128)
    if r is None:
        r = _cost_ratio(k)
    if r == float('inf') or k / N > 2.0**-10:
        return int(S_min)
    kappa = z * z + 0.5
    S1 = (z / r) ** (2 / 3) * (k * N) ** (1 / 3)
    S2 = math.sqrt(kappa * N / r)
    return int(max(S_min, min(S_max, max(S1, S2))))


def _compute_params(N, k, eps=1e-3, S_min=None, S_max=None, r=None):
    """Exact optimal (S, t*, M*) of Theorem 4 for the sample size of Proposition 7."""
    try:
        from scipy.stats import hypergeom, norm
    except ImportError as err:
        raise ImportError("the exact parameters need scipy (pip install scipy); "
                          "prof_topk uses the closed-form parameters instead") from err
    z = norm.ppf(1 - eps / 2)
    S = _sample_size(N, k, z, r, S_min, S_max)
    # t* = F^{-1}_{N,k-1,S}(1 - eps/2) + 1
    t = 1 + int(hypergeom.ppf(1 - eps / 2, N, k - 1, S))
    # M* = min{M >= k : F_{N,M,S}(t* - 1) <= eps/2}, by binary search (G is nonincreasing in M)
    lo, hi = k, N
    while lo < hi:
        mid = (lo + hi) // 2
        if hypergeom.cdf(t - 1, N, mid, S) < eps / 2:
            hi = mid
        else:
            lo = mid + 1
    return S, t, lo


def _norminv(p):
    """Standard normal quantile by the rational approximation of Acklam
    (relative error below 1.15e-9)."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    def tail(q):
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1
        return num / den

    p_low = 0.02425
    if p < p_low:
        return tail(math.sqrt(-2 * math.log(p)))
    if p > 1 - p_low:
        return -tail(math.sqrt(-2 * math.log(1 - p)))
    q = p - 0.5
    s = q * q
    num = (((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5]) * q
    den = ((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1
    return num / den


def _compute_params_approx(N, k, eps=1e-3, S_min=None, S_max=None, r=None):
    """Closed-form (S, t, M) of Algorithm 1, conservative in every configuration tested."""
    z = _norminv(1 - eps / 2)
    S = _sample_size(N, k, z, r, S_min, S_max)
    mu = (k - 1) * S / N

    # threshold rank t (Equations 10 and 11)
    if mu >= 15.0:
        # normal approximation of Hypergeometric(N, k-1, S) with the Cornish-Fisher skew term
        sigma = math.sqrt(mu * (1.0 - (k - 1) / N) * (N - S) / (N - 1))
        t = math.ceil(mu + z * sigma + (z * z - 1) / 6) + 1
    else:
        # Poisson(mu) quantile, accumulated term by term
        p = math.exp(-mu)
        cdf, j = p, 0
        while cdf < 1.0 - eps / 2:
            j += 1
            p *= mu / j
            cdf += p
        t = j + 1

    # buffer capacity M: Wilson-Hilferty quantile of (N + 1)/(S + 1) Gamma(t) (Equation 12)
    h = 1.0 / (9.0 * t)
    q = t * (1.0 - h + z * math.sqrt(h)) ** 3
    M = math.ceil((N + 1.0) / (S + 1.0) * q)
    return S, int(t), M


def _compute_params_approx_rows(N, S, k, eps):
    """(t, M) of Algorithm 1 for many rows at once: row i selects k of N[i] elements from a
    sample of S[i] of them. N and S are integer tensors; the rules are those of
    _compute_params_approx, elementwise. A row with S[i] = 0 gets t = 1 > S[i]."""
    z = _norminv(1 - eps / 2)
    N, S = N.double(), S.double()
    mu = (k - 1) * S / N
    var = mu * (1.0 - (k - 1) / N) * (N - S) / (N - 1).clamp_min(1)
    t_normal = torch.ceil(mu + z * var.clamp_min(0).sqrt() + (z * z - 1) / 6) + 1
    # Poisson(mu) quantile, the first j with cdf(j) >= 1 - eps/2 as in _compute_params_approx;
    # for mu < 15 the float64 cdf reaches 1 within 160 terms
    j = torch.arange(160, dtype=torch.float64, device=N.device)
    m = mu.clamp_min(1e-300).unsqueeze(-1)
    cdf = torch.cumsum(torch.exp(j * m.log() - m - torch.lgamma(j + 1)), dim=-1)
    t_poisson = (cdf < 1.0 - eps / 2).sum(dim=-1).double() + 1
    t = torch.where(mu >= 15.0, t_normal, t_poisson)
    h = 1.0 / (9.0 * t)
    M = torch.ceil((N + 1.0) / (S + 1.0) * t * (1.0 - h + z * h.sqrt()) ** 3)
    return t.long(), M.long()
