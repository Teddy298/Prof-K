"""
Tests of the streamed selection (profk.stream): agreement with torch.topk per row and over
all scores, rows of different lengths, dtypes, ties, NaN, failed checks, the threshold
element, the counts, and the checks on the calls. Requires a CUDA GPU.

    pytest tests -q
"""
import random

import pytest
import torch

import profk.stream as stream
from profk import GlobalStream, RowStream, stream_topk, stream_topk_global
from profk.params import _compute_params_approx, _compute_params_approx_rows

DEVICE = 'cuda'


def stored(x):
    """score() of a matrix that is stored, so the reference sees the same values."""
    def score(rows, cols):
        y = x if rows is None else x[rows]
        return y[:, cols].contiguous()
    return score


def stored_at(x):
    return lambda rows, cols: x[rows, cols]


def masked(x, lengths):
    cols = torch.arange(x.shape[1], device=x.device)
    return x.masked_fill(cols[None, :] >= lengths[:, None], -float('inf'))


def assert_rows(x, k, vals, idx, sorted=True, lengths=None):
    """vals/idx are the top-k of every row of x (columns below lengths only)."""
    ref = torch.topk(x if lengths is None else masked(x, lengths), k, dim=1).values
    got = vals if sorted else vals.sort(dim=1, descending=True).values
    assert vals.dtype == x.dtype and idx.dtype == torch.int64
    assert vals.shape == idx.shape == (x.shape[0], k)
    assert torch.equal(got, ref)
    assert torch.equal(x.gather(1, idx), vals)
    assert (idx.sort(dim=1).values.diff(dim=1) > 0).all(), 'duplicate indices'
    if lengths is not None:
        assert (idx < lengths[:, None]).all()


def assert_global(x, k, vals, idx, sorted=True):
    flat = x.flatten()
    got = vals if sorted else vals.sort(descending=True).values
    assert vals.shape == idx.shape == (k,) and idx.dtype == torch.int64
    assert torch.equal(got, torch.topk(flat, k).values)
    assert torch.equal(flat[idx], vals)
    assert idx.unique().numel() == k


def one_pass(st, x, chunk):
    """The pass of the drivers on a stored x, without the recomputation."""
    if isinstance(st, RowStream):
        st.set_threshold(x[:, st.sample()])
    else:
        st.set_threshold(x[st.sample()])
    for c0 in range(0, x.shape[1], chunk):
        st.push(x[:, c0:c0 + chunk], c0)
    return st.result()


# ---------------------------------------------------------------------------
# Top-k of every row
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sorted', [True, False])
@pytest.mark.parametrize('chunk', [None, 1000, 1 << 14])
@pytest.mark.parametrize('n_rows, n_cols, k', [
    (64, 1 << 16, 1),
    (64, 1 << 16, 128),
    (16, 151936, 64),         # not a power of two
    (8, 1 << 16, 1 << 12),    # high pass rate
    (8, 300, 100),            # shorter than the buffer: everything is kept
])
def test_rows_match_torch_topk(sorted, chunk, n_rows, n_cols, k):
    torch.manual_seed(0)
    x = torch.randn(n_rows, n_cols, device=DEVICE)
    vals, idx = stream_topk(stored(x), n_rows, n_cols, k, chunk_cols=chunk, sorted=sorted)
    assert_rows(x, k, vals, idx, sorted)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_rows_low_precision(dtype):
    torch.manual_seed(1)
    x = torch.randn(32, 50_000, device=DEVICE).to(dtype)
    vals, idx = stream_topk(stored(x), 32, 50_000, 64, chunk_cols=3000)
    assert_rows(x, 64, vals, idx)


@pytest.mark.parametrize('k', [8, 256])
def test_rows_of_different_lengths(k):
    # causal prefill: row i of the last Q queries sees L - Q + i + 1 keys
    torch.manual_seed(2)
    Q, L = 48, 40_000
    x = torch.randn(Q, L, device=DEVICE)
    lengths = torch.arange(L - Q + 1, L + 1, device=DEVICE)
    vals, idx = stream_topk(stored(x), Q, L, k, lengths=lengths, chunk_cols=5000)
    assert_rows(x, k, vals, idx, lengths=lengths)


def test_short_rows_keep_everything():
    torch.manual_seed(3)
    k = 16
    x = torch.randn(8, 30_000, device=DEVICE)
    lengths = torch.tensor([k, k + 1, 100, 500] + [30_000] * 4, device=DEVICE)
    st = RowStream(8, 30_000, k, lengths=lengths)
    _, _, ok = one_pass(st, x, 7000)
    assert ok.all()
    fits = lengths <= st.cap                    # these rows keep every element
    assert fits[:3].all() and not fits[4:].any()
    assert torch.equal(st.count[fits].long(), lengths[fits])
    vals, idx = stream_topk(stored(x), 8, 30_000, k, lengths=lengths)
    assert_rows(x, k, vals, idx, lengths=lengths)


def _tie_rows(n_cols):
    g = torch.Generator(device=DEVICE).manual_seed(11)
    return torch.stack([
        torch.zeros(n_cols, device=DEVICE),
        torch.randint(0, 4, (n_cols,), device=DEVICE, generator=g).float(),
        torch.randn(n_cols, device=DEVICE, generator=g).clamp_min_(0),     # half zeros
        torch.randn(n_cols, device=DEVICE, generator=g),
    ])


@pytest.mark.parametrize('k', [1, 100, 1 << 12])
def test_ties_pass_the_check(k):
    # the threshold element breaks ties by index, so these rows pass k <= R <= M in one pass
    # like continuous ones, instead of keeping every tied element
    torch.manual_seed(4)
    x = _tie_rows(1 << 18)
    vals, idx, ok = one_pass(RowStream(4, 1 << 18, k), x, 50_000)
    assert ok.all()
    assert_rows(x, k, vals, idx)


def test_nan_ranks_last():
    # as in prof_topk: NaN is selected only when a row has fewer than k other elements
    torch.manual_seed(5)
    x = torch.randn(6, 1 << 15, device=DEVICE)
    x[:, ::3] = float('nan')
    x[1] = float('nan')                    # all NaN
    x[2, 10:] = float('nan')               # 6 other elements
    x[3, :] = -float('inf')
    x[3, ::2] = float('nan')               # -inf ranks above NaN
    k = 64
    vals, idx = stream_topk(stored(x), 6, 1 << 15, k)
    for r in range(6):
        other = x[r][~x[r].isnan()]
        n = min(k, other.numel())
        assert torch.equal(vals[r, :n], torch.topk(other, n).values)
        assert vals[r, n:].isnan().all()
        assert torch.equal(x[r, idx[r]].isnan(), vals[r].isnan())
        assert torch.equal(x[r, idx[r]][:n], vals[r, :n])
        assert idx[r].unique().numel() == k


@pytest.mark.parametrize('rule', ['overflow', 'underfill'])
def test_failed_rows_are_recomputed(rule, monkeypatch):
    # a buffer of k slots overflows, and a threshold at the largest sampled score keeps
    # fewer than k elements: every row fails the check and is recomputed exactly
    real = stream._compute_params_approx

    def forced(N, k, eps, **kw):
        S, t, M = real(N, k, eps, **kw)
        return (S, t, k) if rule == 'overflow' else (S, 1, M)

    monkeypatch.setattr(stream, '_compute_params_approx', forced)
    torch.manual_seed(6)
    x = torch.randn(16, 1 << 15, device=DEVICE)
    _, _, ok = one_pass(RowStream(16, 1 << 15, 64, S=4096), x, 10_000)
    assert not ok.any()
    calls = []
    score = stored(x)

    def counting(rows, cols):
        calls.append(rows)
        return score(rows, cols)

    vals, idx = stream_topk(counting, 16, 1 << 15, 64, S=4096)
    assert_rows(x, 64, vals, idx)
    assert any(r is not None and r.numel() == 16 for r in calls)


def test_gemm_scorer():
    # the use case: x @ W^T per chunk. Small integers keep every fp32 GEMM exact, whatever
    # its blocking, so a reference from the full product is exact too
    torch.manual_seed(7)
    x = torch.randint(-3, 4, (128, 64), device=DEVICE).float()
    w = torch.randint(-3, 4, (1 << 15, 64), device=DEVICE).float()

    def score(rows, cols):
        return (x if rows is None else x[rows]) @ w[cols].T

    full = x @ w.T
    vals, idx = stream_topk(score, 128, 1 << 15, 32, chunk_cols=4096)
    assert_rows(full, 32, vals, idx)
    vals, idx = stream_topk_global(score, lambda r, c: (x[r] * w[c]).sum(1), 128, 1 << 15, 4096,
                                   chunk_cols=4096, sample_cost=64 / 50)
    assert_global(full, 4096, vals, idx)


# ---------------------------------------------------------------------------
# Top-k of all scores
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sorted', [True, False])
@pytest.mark.parametrize('chunk', [None, 3000])
@pytest.mark.parametrize('k', [1, 100, 8192])
def test_global_matches_torch_topk(sorted, chunk, k):
    torch.manual_seed(k)
    x = torch.randn(256, 1 << 14, device=DEVICE)
    vals, idx = stream_topk_global(stored(x), stored_at(x), 256, 1 << 14, k, chunk_cols=chunk,
                                   sorted=sorted)
    assert_global(x, k, vals, idx, sorted)


def test_global_relu_passes_the_check():
    # BatchTopK after relu: most scores are 0, and k reaches into them. Without the
    # tie-break every zero would pass the filter and overflow the buffer
    torch.manual_seed(8)
    x = torch.randn(128, 1 << 14, device=DEVICE).sub_(2.5).clamp_min_(0)
    k = int((x > 0).sum()) + 1000
    st = GlobalStream(128, 1 << 14, k)
    vals, idx, ok = one_pass(st, x, 3000)
    assert ok and int(st.count) <= st.M
    assert_global(x, k, vals, idx)


def test_global_failure_falls_back(monkeypatch):
    real = stream._compute_params_approx
    monkeypatch.setattr(stream, '_compute_params_approx',
                        lambda N, k, eps, **kw: (*real(N, k, eps, **kw)[:2], k))
    torch.manual_seed(9)
    x = torch.randn(64, 1 << 14, device=DEVICE)
    _, _, ok = one_pass(GlobalStream(64, 1 << 14, 64), x, 4000)
    assert not ok
    vals, idx = stream_topk_global(stored(x), stored_at(x), 64, 1 << 14, 64)
    assert_global(x, 64, vals, idx)


def test_global_small_matrix():
    torch.manual_seed(10)
    x = torch.randn(3, 50, device=DEVICE)
    vals, idx = stream_topk_global(stored(x), stored_at(x), 3, 50, 20)
    assert_global(x, 20, vals, idx)


# ---------------------------------------------------------------------------
# Threshold element, counts, and the contract of a fused scorer
# ---------------------------------------------------------------------------

def test_threshold_element_and_counts():
    # (tau, i_tau) is the t-th largest sampled element in the order (value desc, column asc),
    # and the count is the number of elements at or above it in that order, beyond cap too
    torch.manual_seed(12)
    x = _tie_rows(1 << 16)
    st = RowStream(4, 1 << 16, 32, S=4096)
    cols = st.sample()
    st.set_threshold(x[:, cols])
    for c0 in range(0, 1 << 16, 7000):
        st.push(x[:, c0:c0 + 7000], c0)
    t = _compute_params_approx(1 << 16, 32, 1e-3, S_min=4096, S_max=4096)[1]
    for r in range(4):
        v = x[r, cols]
        order = torch.sort(v, descending=True, stable=True).indices   # ties stay in column order
        assert v[order[t - 1]] == st.thresholds[r] and cols[order[t - 1]] == st.thr_idx[r]
    ar = torch.arange(1 << 16, device=DEVICE)
    tau, i_tau = st.thresholds[:, None], st.thr_idx[:, None]
    expected = ((x > tau) | ((x == tau) & (ar <= i_tau))).sum(dim=1)
    assert torch.equal(st.count.long(), expected)
    for r in range(4):
        n = min(int(expected[r]), st.cap)
        kept = st.idx[r, :n].long()
        assert kept.unique().numel() == n and torch.equal(x[r, kept], st.vals[r, :n])


def test_fused_scorer_contract():
    # a scorer that filters in its own kernel fills the buffer and the counts and calls
    # mark_filled(); emulated here with torch
    torch.manual_seed(13)
    x = torch.randn(16, 1 << 15, device=DEVICE)
    st = RowStream(16, 1 << 15, 64)
    st.set_threshold(x[:, st.sample()])
    ar = torch.arange(1 << 15, device=DEVICE)
    for r in range(16):
        keep = ((x[r] > st.thresholds[r]) | ((x[r] == st.thresholds[r]) & (ar <= st.thr_idx[r])))
        keep = keep.nonzero().squeeze(1)
        st.count[r] = keep.numel()
        n = min(keep.numel(), st.cap)
        st.vals[r, :n] = x[r, keep[:n]]
        st.idx[r, :n] = keep[:n].int()
    st.mark_filled()
    vals, idx, ok = st.result()
    assert ok.all()
    assert_rows(x, 64, vals, idx)


def test_invalid_calls():
    x = torch.randn(4, 10_000, device=DEVICE)
    with pytest.raises(ValueError):
        RowStream(4, 10_000, 10_001)
    with pytest.raises(ValueError):
        GlobalStream(4, 10_000, 8, eps=1e-20)
    with pytest.raises(ValueError):
        RowStream(4, 10_000, 8, lengths=torch.tensor([5, 10_000, 10_000, 10_000], device=DEVICE))
    st = RowStream(4, 10_000, 8)
    with pytest.raises(RuntimeError):
        st.push(x, 0)                                   # before set_threshold
    st.set_threshold(x[:, st.sample()])
    with pytest.raises(ValueError):
        st.push(x[:, :6000], 5000)                      # beyond the last column
    with pytest.raises(ValueError):
        st.push(x[:, :5000].half(), 0)                  # another dtype
    st.push(x[:, :5000], 0)
    with pytest.raises(RuntimeError):
        st.result()                                     # columns missing
    st.push(x[:, :5000], 0)
    st.push(x[:, 5000:], 5000)
    with pytest.raises(RuntimeError):
        st.result()                                     # columns pushed twice


def test_row_params_match_scalar_rule():
    for k, eps in ((64, 1e-2), (64, 1e-4), (2048, 1e-3), (2048, 1e-6)):
        rng = random.Random(k)
        N = [rng.randint(4 * k, 1 << 20) for _ in range(100)]
        S = [rng.randint(1, min(n // 2, 1 << 17)) for n in N]
        t, M = _compute_params_approx_rows(torch.tensor(N), torch.tensor(S), k, eps)
        for n, s, ti, Mi in zip(N, S, t.tolist(), M.tolist()):
            _, tr, Mr = _compute_params_approx(n, k, eps, S_min=s, S_max=s)
            assert (ti, Mi) == (tr, Mr), (n, s)
