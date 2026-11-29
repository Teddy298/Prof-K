"""Prof-K: probabilistic one-pass filtering for exact top-k selection on GPUs.

One attempt draws a uniform sample of S positions, takes the t-th largest sampled value of
every row as its threshold tau, streams the input once through a Triton kernel that appends
the elements >= tau to a buffer of M slots while counting them, and runs torch.topk on the
buffer. The attempt returns the exact top-k iff the count R satisfies k <= R <= M; exact
mode checks this on every row and redraws the sample on failure.
"""
import math
from functools import lru_cache

import torch
import triton

from .kernels import (_filter_topk_batched_kernel, _filter_topk_idx_kernel, _gather_buffer_kernel,
                      _sorted_sample_gather_kernel, _tie_counts_kernel, _tie_find_kernel,
                      _tie_index_small_kernel)
from .params import _compute_params, _compute_params_approx

_PATHS = ('auto', 'values', 'index')
_TIE_BREAKS = (True, False, 'auto')

# exact mode: attempts before the fallback to torch.topk (reached with probability at most
# eps^6; with tie_break='auto' the redraws break ties, so massive ties do not reach it either)
_MAX_ATTEMPTS = 6

# path='auto' times the index path only at pass rates of at least 2^-10 (M >= N / 2^10):
# below that the filter reads at the memory bandwidth either way
_INDEX_PATH_MAX_BUCKET = 10

_GATHER_BLOCK_SIZE = 1024
_SAMPLE_BLOCK = 1024
_TIE_BLOCK = 4096
_TIE_SMALL_MAX_S = 2**15   # samples up to this size get i_tau from a single launch


def _index_dtype(N):
    """int32 buffer indices whenever the row fits, which halves their traffic."""
    return torch.int32 if N < 2**31 else torch.int64


def _size_bucket(n):
    """round(log2 n): shapes in one bucket share autotuning and the path choice."""
    return max(0, round(math.log2(max(n, 1))))


def _pass_bucket(N, capacity):
    """round(log2(N / M)), the pass-rate regime of a filter call (an autotuning key)."""
    return max(0, round(math.log2(N / max(capacity, 1))))


@lru_cache(maxsize=256)
def _params_cached(N, k, eps):
    return _compute_params(N=N, k=k, eps=eps)


@lru_cache(maxsize=256)
def _params_cached_approx(N, k, eps):
    return _compute_params_approx(N=N, k=k, eps=eps)


def _clamp_params(N, k, S, t, buffer_cap):
    """Tiny rows can get S < t from the parameter rule, and a buffer larger than the row buys
    nothing; the run-time check keeps exact mode exact whatever the clamp."""
    S = max(1, min(S, N))
    return S, max(1, min(t, S)), max(k, min(buffer_cap, N))


# ---------------------------------------------------------------------------- threshold

def _sample_thresholds(x2, S, t):
    """tau of every row of x2: the t-th largest of S positions drawn uniformly with
    replacement, one sample shared by the rows."""
    positions = torch.randint(0, x2.shape[1], (S,), device=x2.device)
    return torch.topk(x2[:, positions], t, dim=1).values[:, -1].contiguous()


def _sample_thresholds_tie_break(x2, S, t):
    """Threshold element (tau, i_tau) of every row: the t-th largest of S uniform draws in
    the order (value descending, index ascending). The sample is drawn in sorted order (see
    _sorted_sample_gather_kernel), so tau comes from torch.topk as in the plain path, and
    i_tau is the position of the r-th sampled value equal to tau, r = t - #(sample > tau).
    No host synchronization, so the call can be captured in a CUDA graph."""
    B, N = x2.shape
    # spacings in float32, accumulated in float64 to resolve every index of long rows
    cum = torch.empty(S + 1, device=x2.device).exponential_().cumsum(0, dtype=torch.float64)
    vals = torch.empty((B, S), dtype=x2.dtype, device=x2.device)
    positions = torch.empty(S, dtype=torch.int64, device=x2.device)
    _sorted_sample_gather_kernel[(triton.cdiv(S, _SAMPLE_BLOCK), B)](
        x2, cum, vals, positions, x2.stride(0), N, S, BLOCK=_SAMPLE_BLOCK, num_warps=4)
    tau = torch.topk(vals, t, dim=1).values[:, -1].contiguous()

    if S <= _TIE_SMALL_MAX_S:
        thr_idx = torch.empty(B, dtype=torch.int64, device=x2.device)
        s_pad = max(16, triton.next_power_of_2(S))
        _tie_index_small_kernel[(B,)](vals, positions, tau, thr_idx, t, S, S_PAD=s_pad,
                                      num_warps=8 if s_pad <= 8192 else 16)
        return tau, thr_idx

    # large samples: per-block counts, then the block holding the r-th tie writes i_tau
    # (-1 remains for a NaN threshold, which retains nothing either way)
    n_blocks = triton.cdiv(S, _TIE_BLOCK)
    counts = torch.empty((B, n_blocks, 2), dtype=torch.int32, device=x2.device)
    thr_idx = torch.full((B,), -1, dtype=torch.int64, device=x2.device)
    _tie_counts_kernel[(n_blocks, B)](vals, tau, counts, S, n_blocks, BLOCK=_TIE_BLOCK,
                                      num_warps=8)
    _tie_find_kernel[(n_blocks, B)](vals, positions, tau, counts, thr_idx, t, S, n_blocks,
                                    NB_PAD=max(16, triton.next_power_of_2(n_blocks)),
                                    BLOCK=_TIE_BLOCK, num_warps=8)
    return tau, thr_idx


# ------------------------------------------------------------------------------- filter

def _filter(x2, thresholds, buffer_cap, path, thr_idx=None):
    """One pass over x2 of shape (B, N): the buffer (B, M) of retained values and indices
    (empty slots hold -inf) and the count R of every row. path='values' stores values and
    indices in the pass; path='index' stores only indices and then gathers the M values,
    which relieves the pass at high pass rates at the price of a random read per slot.
    thr_idx (B,), if given, breaks ties at the threshold by index."""
    B, N = x2.shape
    device = x2.device
    out_idx = torch.empty((B, buffer_cap), dtype=_index_dtype(N), device=device)
    counts = torch.zeros(B, dtype=torch.int32, device=device)
    grid = lambda meta: (triton.cdiv(N, meta['BLOCK_SIZE']), B)
    tie_break = thr_idx is not None
    thr_idx = thr_idx if tie_break else thresholds   # not read without TIE_BREAK
    buckets = (_size_bucket(N), _pass_bucket(N, buffer_cap))
    if path == 'values':
        out_vals = torch.full((B, buffer_cap), -float('inf'), dtype=x2.dtype, device=device)
        _filter_topk_batched_kernel[grid](
            x2, out_vals, out_idx, counts, thresholds, thr_idx,
            x2.stride(0), out_vals.stride(0), N, buffer_cap, *buckets, TIE_BREAK=tie_break)
    else:
        out_vals = torch.empty((B, buffer_cap), dtype=x2.dtype, device=device)
        _filter_topk_idx_kernel[grid](
            x2, out_idx, counts, thresholds, thr_idx,
            x2.stride(0), out_idx.stride(0), N, buffer_cap, *buckets, TIE_BREAK=tie_break)
        _gather_buffer_kernel[(triton.cdiv(buffer_cap, _GATHER_BLOCK_SIZE), B)](
            x2, out_idx, out_vals, counts, x2.stride(0), out_idx.stride(0), buffer_cap,
            BLOCK_SIZE=_GATHER_BLOCK_SIZE, num_warps=4)
    return out_vals, out_idx, counts


# ----------------------------------------------------------------------------- pipeline

def _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path, tie_break=False):
    """One attempt on a contiguous (B, N) tensor: sample, threshold, filter, refinement."""
    if tie_break:
        thresholds, thr_idx = _sample_thresholds_tie_break(x2, S, t)
    else:
        thresholds, thr_idx = _sample_thresholds(x2, S, t), None
    out_vals, out_idx, counts = _filter(x2, thresholds, buffer_cap, path, thr_idx)
    top_values, local_indices = torch.topk(out_vals, k, dim=1, sorted=sorted)
    return top_values, out_idx.gather(1, local_indices).long(), counts


_PATH_CACHE = {}


def _choose_path(x2, k, S, t, buffer_cap, sorted):
    """path='auto': the values path at low pass rates; at high pass rates the faster of the
    two paths on this GPU, timed once per (device, dtype, size buckets of N and B, pass-rate
    bucket) and cached.
    The choice changes only the speed, never the result."""
    B, N = x2.shape
    bucket = _pass_bucket(N, buffer_cap)
    if bucket > _INDEX_PATH_MAX_BUCKET:
        return 'values'
    key = (x2.device, x2.dtype, _size_bucket(N), _size_bucket(B), bucket)
    if key not in _PATH_CACHE:
        if torch.cuda.is_current_stream_capturing():
            return 'values'   # no timing inside a CUDA graph capture
        timings = {}
        for path in ('values', 'index'):
            run = lambda: _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path)
            for _ in range(2):   # compilation and autotuning
                run()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            for _ in range(5):
                run()
            end.record()
            torch.cuda.synchronize()
            timings[path] = start.elapsed_time(end)
        _PATH_CACHE[key] = min(timings, key=timings.get)
    return _PATH_CACHE[key]


def _run(x, k, S, t, buffer_cap, approx, sorted, path, tie_break='auto'):
    if path not in _PATHS:
        raise ValueError(f"path must be one of {_PATHS}, got {path!r}")
    if not any(tie_break is v for v in _TIE_BREAKS):
        raise ValueError(f"tie_break must be one of {_TIE_BREAKS}, got {tie_break!r}")
    lead_shape, N = x.shape[:-1], int(x.shape[-1])
    if not 1 <= k <= N:
        raise ValueError(f"k must be in [1, N] = [1, {N}], got {k}")
    x2 = x.reshape(-1, N).contiguous()
    S, t, buffer_cap = _clamp_params(N, k, S, t, buffer_cap)
    if path == 'auto':
        path = _choose_path(x2, k, S, t, buffer_cap, sorted)
    for attempt in range(1 if approx else _MAX_ATTEMPTS):
        # tie_break='auto': the first attempt is plain, a redraw breaks ties by index
        tb = tie_break is True or (tie_break == 'auto' and attempt > 0)
        vals, indices, counts = _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path, tb)
        # exact mode: the run-time check k <= R <= M on every row (one host sync)
        if approx or ((counts >= k) & (counts <= buffer_cap)).all().item():
            break
    else:
        vals, indices = torch.topk(x2, k, dim=1, sorted=sorted)
    return vals.reshape(*lead_shape, k), indices.reshape(*lead_shape, k)


# ---------------------------------------------------------------------------- interface

def _prof_topk_kernel(x, k, S, t, buffer_cap, sorted=True, path='values', tie_break=False):
    """One attempt with explicit parameters on a 1-D or 2-D tensor. Returns the top-k values,
    their indices and the count R of every row; the attempt is exact iff k <= R <= M."""
    squeezed = x.ndim == 1
    x2 = (x.unsqueeze(0) if squeezed else x).contiguous()
    N = x2.shape[1]
    S, t, buffer_cap = _clamp_params(N, k, S, t, buffer_cap)
    if path == 'auto':
        path = _choose_path(x2, k, S, t, buffer_cap, sorted)
    vals, indices, counts = _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path, bool(tie_break))
    if squeezed:
        return vals.squeeze(0), indices.squeeze(0), counts.squeeze(0)
    return vals, indices, counts


class ProfTopK(torch.nn.Module):
    """Top-k along the last dimension for a fixed row length N, with the exact optimal
    parameters of Theorem 4 (computed once, requires scipy). For B rows the per-call budget
    eps is split as eps / B per row."""

    def __init__(self, N, k, eps=1e-3, approx=True, B=1, sorted=True, path='auto',
                 tie_break='auto'):
        super().__init__()
        self.k = k
        self.S, self.t, self.buffer_cap = _compute_params(N=N, k=k, eps=eps / B)
        self.approx = approx
        self.sorted = sorted
        self.path = path
        self.tie_break = tie_break

    def forward(self, x):
        return _run(x, self.k, self.S, self.t, self.buffer_cap, self.approx, self.sorted,
                    self.path, self.tie_break)


def prof_topk(x, k, eps=1e-3, approx=True, sorted=True, path='auto', tie_break='auto'):
    """Top-k values and indices of x along its last dimension, as
    torch.topk(x, k, dim=-1, sorted=sorted), with the closed-form parameters of Algorithm 1.

    eps:       failure budget per call, split across the rows of a batch.
    approx:    True returns after one attempt, which is exact with probability >= 1 - eps;
               False checks every row (one host sync), redraws on failure and falls back
               to torch.topk after six failed attempts, so the result is always exact.
    sorted:    whether the values are sorted in descending order.
    path:      'values', 'index' or 'auto' (see _filter and _choose_path).
    tie_break: rank elements by (value descending, index ascending), so that the guarantee
               holds for inputs with ties. True: every attempt; False: never (massive ties
               then overflow every attempt); 'auto': only the redraws of exact mode, so
               inputs without massive ties pay nothing.

    NaN entries are never retained.
    """
    N = int(x.shape[-1])
    B = int(x.numel() // N) if x.ndim > 1 else 1
    S, t, buffer_cap = _params_cached_approx(N, k, eps / B)
    return _run(x, k, S, t, buffer_cap, approx, sorted, path, tie_break)
