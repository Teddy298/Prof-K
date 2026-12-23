"""
Tests of Prof-K: agreement with torch.topk for both filter paths and the automatic choice,
sorted and unsorted output, approximate and both exact modes, shapes, dtypes, tiny rows,
ties, the tie-broken variant, the radix-select fallback, CUDA graphs, torch.compile and
autograd. Requires a CUDA GPU.

    pytest tests -q
"""
import pytest
import torch
import triton

import profk.core as core
from profk import ProfTopK, _prof_topk_kernel, prof_topk

DEVICE = 'cuda'


def assert_topk(x, k, vals, idx, sorted):
    """vals/idx are the top-k of x along the last dim (in descending order if sorted)."""
    ref = torch.topk(x, k, dim=-1).values
    got = vals if sorted else vals.sort(dim=-1, descending=True).values
    assert vals.dtype == x.dtype and idx.dtype == torch.int64
    assert vals.shape == (*x.shape[:-1], k) and idx.shape == vals.shape
    assert torch.equal(got, ref)
    assert torch.equal(x.gather(-1, idx), vals)
    assert (idx.sort(dim=-1).values.diff(dim=-1) > 0).all(), "duplicate indices"


@pytest.mark.parametrize('path', ['values', 'index', 'auto'])
@pytest.mark.parametrize('sorted', [True, False])
@pytest.mark.parametrize('approx', [False, True])
@pytest.mark.parametrize('shape, k', [
    ((1 << 20,), 64),
    ((1 << 22,), 1 << 16),        # high pass rate
    ((16, 1 << 18), 1 << 10),     # batch
    ((3, 5, 1 << 16), 32),        # leading dimensions
    ((4, 151936), 64),            # a vocabulary-sized row, not a power of two
])
def test_matches_torch_topk(path, sorted, approx, shape, k):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE)
    vals, idx = prof_topk(x, k, approx=approx, sorted=sorted, path=path)
    assert_topk(x, k, vals, idx, sorted)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('path', ['values', 'index'])
def test_low_precision(dtype, path):
    torch.manual_seed(1)
    x = torch.randn(8, 1 << 20, device=DEVICE).to(dtype)   # 16-bit values: many ties
    vals, idx = prof_topk(x, 1 << 12, approx=False, path=path)
    assert_topk(x, 1 << 12, vals, idx, True)


def test_module_uses_exact_parameters():
    torch.manual_seed(2)
    x = torch.randn(4, 1 << 20, device=DEVICE)
    for path in ('values', 'index'):
        vals, idx = ProfTopK(1 << 20, 256, approx=False, B=4, path=path)(x)
        assert_topk(x, 256, vals, idx, True)


@pytest.mark.parametrize('N, k', [(64, 64), (100, 99), (1000, 900), (128, 1), (5000, 1024)])
def test_tiny_rows_and_large_k(N, k):
    # the parameter rule gives S < t (or S = 0) here; clamping keeps every mode working
    torch.manual_seed(3)
    x = torch.randn(3, N, device=DEVICE)
    for approx in (False, True):
        vals, idx = prof_topk(x, k, approx=approx)
        if not approx:
            assert_topk(x, k, vals, idx, True)


@pytest.mark.parametrize('sync', [False, True])
@pytest.mark.parametrize('name', ['constant', 'few_values'])
def test_ties_terminate_and_stay_exact(name, sync):
    # massive ties make a plain draw fail the check (R = N > M): exact mode must complete
    # the row on the GPU, or with sync=True redraw and eventually fall back to torch.topk,
    # instead of looping forever
    N, k = 1 << 18, 1 << 10
    x = torch.zeros(N, device=DEVICE) if name == 'constant' else \
        torch.randint(0, 4, (N,), device=DEVICE).float()
    for path in ('values', 'index'):
        vals, idx = prof_topk(x, k, approx=False, path=path, sync=sync)
        assert torch.equal(vals, torch.topk(x, k).values)
        assert torch.equal(x[idx], vals)
        assert idx.unique().numel() == k


def test_kernel_api_and_counts():
    torch.manual_seed(4)
    x = torch.randn(1 << 20, device=DEVICE)
    S, t, M = core._params_cached_approx(1 << 20, 128, 1e-3)
    for path in ('values', 'index'):
        vals, idx, counts = _prof_topk_kernel(x, 128, S, t, M, path=path)
        assert vals.shape == (128,) and counts.shape == ()
        assert 128 <= int(counts) <= M
        assert_topk(x, 128, vals, idx, True)
    # a threshold at the sample minimum overflows the buffer; the count still reports R
    _, _, counts = _prof_topk_kernel(x, 128, S, S, M)
    assert int(counts) > M


def _bucket(N, k):
    S, t, M = core._params_cached_approx(N, k, 1e-3)
    return core._pass_bucket(N, core._clamp_params(N, k, S, t, M)[2])


def test_auto_path_is_cached_and_valid():
    torch.manual_seed(5)
    N = 1 << 24
    x = torch.randn(N, device=DEVICE)
    assert _bucket(N, 1 << 16) <= core._INDEX_PATH_MAX_BUCKET < _bucket(N, 16)
    core._PATH_CACHE.clear()
    prof_topk(x, 1 << 16, path='auto')     # high pass rate: both paths timed once
    assert len(core._PATH_CACHE) == 1 and set(core._PATH_CACHE.values()) <= {'values', 'index'}
    prof_topk(x, 1 << 16, path='auto')     # cached
    assert len(core._PATH_CACHE) == 1
    prof_topk(x, 16, path='auto')          # low pass rate: values path, nothing timed
    assert len(core._PATH_CACHE) == 1


def test_invalid_arguments():
    x = torch.randn(1000, device=DEVICE)
    with pytest.raises(ValueError):
        prof_topk(x, 1001)
    with pytest.raises(ValueError):
        prof_topk(x, 10, path='packed')


# ---------------------------------------------------------------------------
# Tie-breaking by index: the order (value descending, index ascending) is total, so the
# count R is the exact rank of the threshold element and the guarantee covers ties
# ---------------------------------------------------------------------------

def _tie_inputs():
    N = 1 << 18
    g = torch.Generator(device=DEVICE).manual_seed(11)
    rows = {
        'constant': torch.zeros(N, device=DEVICE),
        'few_values': torch.randint(0, 4, (N,), device=DEVICE, generator=g).float(),
        'relu': torch.randn(N, device=DEVICE, generator=g).clamp_min_(0),     # half zeros
        'bf16': torch.randn(N, device=DEVICE, generator=g).to(torch.bfloat16),
    }
    rows['batch'] = torch.stack([rows['constant'], rows['few_values'], rows['relu'],
                                 torch.randn(N, device=DEVICE, generator=g)])
    return rows


@pytest.mark.parametrize('path', ['values', 'index'])
@pytest.mark.parametrize('name', ['constant', 'few_values', 'relu', 'bf16', 'batch'])
@pytest.mark.parametrize('k', [1, 100, 1 << 12])
def test_tie_break_one_attempt_passes_the_check(path, name, k):
    # without tie-breaking these inputs overflow the buffer (R ~ N); with it, one attempt
    # passes k <= R <= M like a continuous input
    torch.manual_seed(12)
    x = _tie_inputs()[name]
    N = x.shape[-1]
    B = x.shape[0] if x.ndim == 2 else 1
    S, t, M = core._params_cached_approx(N, k, 1e-3 / B)
    vals, idx, counts = _prof_topk_kernel(x, k, S, t, M, path=path, tie_break=True)
    assert ((counts >= k) & (counts <= M)).all()
    assert_topk(x, k, vals, idx, True)


@pytest.mark.parametrize('name', ['constant', 'few_values', 'relu', 'batch'])
def test_tie_break_count_is_the_rank_of_the_threshold_element(name):
    # (tau, i_tau) is the t-th largest sampled element in the order (value desc, index asc),
    # and the filter counts exactly the elements at or above it in that order
    x = _tie_inputs()[name]
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    B, N = x2.shape
    S, t = 4096, 37
    torch.manual_seed(13)
    tau, i_tau = core._sample_thresholds_tie_break(x2, S, t)
    torch.manual_seed(13)
    cum = torch.empty(S + 1, device=DEVICE).exponential_().cumsum(0, dtype=torch.float64)
    positions = (cum[:S] / cum[S] * N).long().clamp_(max=N - 1)
    for b in range(B):
        v = x2[b, positions]
        order = torch.sort(v, descending=True, stable=True).indices   # ties stay in index order
        assert v[order[t - 1]] == tau[b] and positions[order[t - 1]] == i_tau[b]
    _, _, counts = core._filter(x2, tau, 1 << 10, 'values', i_tau)
    ar = torch.arange(N, device=DEVICE)
    expected = ((x2 > tau[:, None]) | ((x2 == tau[:, None]) & (ar <= i_tau[:, None]))).sum(dim=1)
    assert torch.equal(counts.long(), expected)


def test_tie_break_changes_nothing_without_ties():
    # without ties, the tie-broken filter retains exactly what x >= tau retains
    torch.manual_seed(14)
    x = torch.randn(4, 1 << 20, device=DEVICE)
    S, t, M = core._params_cached_approx(1 << 20, 256, 1e-3 / 4)
    tau, i_tau = core._sample_thresholds_tie_break(x, S, t)
    _, _, plain = core._filter(x, tau, M, 'values')
    _, _, tied = core._filter(x, tau, M, 'values', i_tau)
    assert torch.equal(plain, tied)
    vals, idx, counts = _prof_topk_kernel(x, 256, S, t, M, tie_break=True)
    assert ((counts >= 256) & (counts <= M)).all()
    assert_topk(x, 256, vals, idx, True)


def test_exact_mode_ties_succeed_on_the_tie_broken_redraw(monkeypatch):
    # sync=True, tie_break='auto': the plain first attempt overflows on a constant input, the
    # redraw breaks ties and passes, so the torch.topk fallback is not reached
    calls = []
    real = core._prof_topk_2d

    def spy(*args):
        out = real(*args)
        calls.append((args[-1], int(out[2].min()), int(out[2].max())))
        return out

    monkeypatch.setattr(core, '_prof_topk_2d', spy)
    torch.manual_seed(16)
    x = torch.zeros(1 << 18, device=DEVICE)
    k = 1 << 10
    vals, idx = prof_topk(x, k, approx=False, path='values', sync=True)
    assert [tb for tb, _, _ in calls] == [False, True]
    _, lo, hi = calls[-1]
    assert k <= lo and hi <= core._params_cached_approx(1 << 18, k, 1e-3)[2]
    assert torch.equal(vals, torch.topk(x, k).values) and idx.unique().numel() == k


def test_tie_break_captures_in_a_cuda_graph():
    # the tie-broken threshold needs no host synchronization
    torch.manual_seed(17)
    x = torch.randint(0, 3, (2, 1 << 18), device=DEVICE).float()
    k = 512
    for _ in range(2):   # compile and autotune outside the capture
        prof_topk(x, k, approx=True, path='values', tie_break=True)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        vals, idx = prof_topk(x, k, approx=True, path='values', tie_break=True)
    g.replay()
    torch.cuda.synchronize()
    assert_topk(x, k, vals, idx, True)


def test_invalid_tie_break():
    with pytest.raises(ValueError):
        prof_topk(torch.randn(1000, device=DEVICE), 10, tie_break='index')


def test_sorted_sample_draws_are_sorted_and_uniform():
    # the sorted draws (normalized cumulative exponential spacings) are the order statistics
    # of S iid uniform positions: sorted, and with the uniform CDF
    N, S = 1_000_003, 1 << 16
    torch.manual_seed(18)
    cum = torch.empty(S + 1, dtype=torch.float64, device=DEVICE).exponential_().cumsum_(0)
    vals = torch.empty((1, S), device=DEVICE)
    pos = torch.empty(S, dtype=torch.int64, device=DEVICE)
    x = torch.arange(N, device=DEVICE, dtype=torch.float32)[None]
    core._sorted_sample_gather_kernel[(triton.cdiv(S, core._SAMPLE_BLOCK), 1)](
        x, cum, vals, pos, x.stride(0), N, S, BLOCK=core._SAMPLE_BLOCK, num_warps=4)
    assert (pos.diff() >= 0).all() and pos.min() >= 0 and pos.max() < N
    assert torch.equal(vals[0], pos.float())
    # Kolmogorov-Smirnov distance to the uniform CDF, far below its 1e-3 critical value 0.0076
    ecdf = torch.arange(1, S + 1, device=DEVICE, dtype=torch.float64) / S
    assert (ecdf - (pos.double() + 1) / N).abs().max() < 0.0076


def test_changing_shapes_are_tuned_once_per_bucket():
    # shapes that change from call to call (aux-k in BatchTopK SAEs) share the autotuning of
    # the filter and the path choice within a size bucket, instead of retuning on every call
    k = 1 << 12
    Ns = [300_000 + 7_919 * i for i in range(8)]
    assert len({core._size_bucket(N) for N in Ns}) == 1
    passes = {core._pass_bucket(N, core._clamp_params(N, k, *core._params_cached_approx(N, k, 1e-3))[2])
              for N in Ns}
    core._PATH_CACHE.clear()
    tuned = {name: len(getattr(core, name).cache)
             for name in ('_filter_topk_batched_kernel', '_filter_topk_idx_kernel')}
    for N in Ns:
        x = torch.randn(N, device=DEVICE)
        vals, idx = prof_topk(x, k, approx=False, path='auto')
        assert_topk(x, k, vals, idx, True)
    for name, before in tuned.items():
        assert len(getattr(core, name).cache) - before <= len(passes)
    assert len(core._PATH_CACHE) <= len(passes)


# ---------------------------------------------------------------------------
# Exact mode without host synchronization (sync=False, the default): the check stays on
# the GPU and a failed row gets its exact top-k from a radix select over the row
# ---------------------------------------------------------------------------

def _forced(x, k, how, path='values'):
    """One attempt with parameters that make it fail as asked, completed on the GPU."""
    N = x.shape[-1]
    B = x.shape[0] if x.ndim == 2 else 1
    S, t, M = core._params_cached_approx(N, k, 1e-3 / B)
    t = {'overflow': S, 'recall': 1, 'normal': t}[how]
    return _prof_topk_kernel(x, k, S, t, M, path=path, certify=True)


@pytest.mark.parametrize('path', ['values', 'index'])
@pytest.mark.parametrize('how', ['overflow', 'recall', 'normal'])
@pytest.mark.parametrize('k', [1, 1000, 1 << 14])
def test_fallback_is_exact_whatever_the_attempt(path, how, k):
    torch.manual_seed(20)
    x = torch.randn(1 << 20, device=DEVICE)
    vals, idx, counts = _forced(x, k, how, path)
    if how == 'overflow':
        assert int(counts) > core._params_cached_approx(1 << 20, k, 1e-3)[2]
    order = vals.argsort(descending=True)
    assert_topk(x, k, vals[order], idx[order], True)


@pytest.mark.parametrize('name', ['constant', 'few_values', 'relu', 'bf16', 'batch'])
def test_fallback_handles_ties(name):
    # without tie-breaking these inputs overflow the attempt; the fallback stays exact
    x = _tie_inputs()[name]
    vals, idx, _ = _forced(x, 1 << 10, 'normal')
    assert_topk(x, 1 << 10, vals, idx, False)


@pytest.mark.parametrize('n_above', [0, 1, 100, 999])
def test_fallback_tie_shortcut(n_above):
    # most elements equal the threshold, so the attempt overflows and the k-th largest value
    # is the threshold itself: the shortcut must return the n_above larger elements and
    # k - n_above copies of the tie
    N, k = 1 << 20, 1000
    x = torch.ones(N, device=DEVICE)
    x[torch.randperm(N, device=DEVICE)[:n_above]] = 5.0
    vals, idx, _ = _forced(x, k, 'normal')
    assert_topk(x, k, vals, idx, False)


def test_fallback_orders_signs_infinities_and_nan():
    # the radix keys order negative values and infinities like the floats; NaN comes last,
    # so it is never selected while k other elements exist
    torch.manual_seed(21)
    x = torch.randn(1 << 18, device=DEVICE)
    x[::5] = -x[::5].abs() - 1
    x[::11] = float('-inf')
    x[7::13] = float('nan')
    x[3] = float('inf')
    k = 5000
    vals, idx, _ = _forced(x, k, 'overflow')
    ref = torch.topk(torch.nan_to_num(x, nan=float('-inf'), posinf=float('inf')), k).values
    assert torch.equal(vals.sort(descending=True).values, ref)
    assert not vals.isnan().any() and torch.equal(x[idx], vals)


@pytest.mark.parametrize('sync', [False, True])
def test_exact_modes_match_torch_topk(sync):
    torch.manual_seed(22)
    for shape, k in [((1 << 22,), 1 << 12), ((32, 1 << 16), 100), ((2, 3, 70_001), 7)]:
        x = torch.randn(shape, device=DEVICE)
        vals, idx = prof_topk(x, k, approx=False, sync=sync)
        assert_topk(x, k, vals, idx, True)


def test_exact_mode_is_captured_in_a_cuda_graph_with_the_fallback_inside():
    # a capture fails on any host synchronization; replays on new data must be exact, also
    # when they take the fallback
    N, k = 1 << 20, 256
    static = torch.randn(4, N, device=DEVICE)
    for _ in range(2):   # compile and autotune outside the capture
        prof_topk(static, k, approx=False)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        vals, idx = prof_topk(static, k, approx=False)
    for data in (torch.randn(4, N, device=DEVICE), torch.zeros(4, N, device=DEVICE),
                 torch.randint(0, 3, (4, N), device=DEVICE).float()):
        static.copy_(data)
        g.replay()
        torch.cuda.synchronize()
        assert_topk(static, k, vals, idx, False)


def test_sync_true_switches_to_the_device_check_inside_a_capture():
    N, k = 1 << 18, 64
    static = torch.randn(N, device=DEVICE)
    for _ in range(2):
        prof_topk(static, k, approx=False, sync=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        vals, idx = prof_topk(static, k, approx=False, sync=True)
    static.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert (vals == 0).all() and idx.unique().numel() == k


# ---------------------------------------------------------------------------
# Autograd and torch.compile
# ---------------------------------------------------------------------------

def test_values_are_differentiable():
    torch.manual_seed(23)
    x = torch.randn(3, 1 << 16, device=DEVICE, requires_grad=True)
    vals, idx = prof_topk(x, 50, approx=False)
    (vals ** 2).sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x).scatter_(-1, idx, 2 * vals.detach()))


@pytest.mark.parametrize('mode', ['default', 'reduce-overhead'])
def test_torch_compile(mode):
    torch._dynamo.reset()
    k = 128

    def f(x):
        vals, idx = prof_topk(x, k, approx=False)
        return vals * 2, idx

    cf = torch.compile(f, fullgraph=True, mode=mode)
    for data in (torch.randn(4, 1 << 18, device=DEVICE), torch.zeros(4, 1 << 18, device=DEVICE),
                 torch.randn(4, 1 << 18, device=DEVICE)):
        vals, idx = cf(data)
        assert_topk(data, k, vals.clone() / 2, idx.clone(), False)


def test_torch_compile_backward():
    torch._dynamo.reset()
    x = torch.randn(2, 1 << 16, device=DEVICE, requires_grad=True)

    def loss(x):
        vals, _ = prof_topk(x, 64, approx=False)
        return (vals ** 2).sum()

    torch.compile(loss, fullgraph=True)(x).backward()
    vals, idx = torch.topk(x.detach(), 64)
    assert torch.allclose(x.grad, torch.zeros_like(x).scatter_(-1, idx, 2 * vals))
