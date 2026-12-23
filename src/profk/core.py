"""Prof-K: probabilistic one-pass filtering for exact top-k selection on GPUs.

One attempt draws a uniform sample of S positions, takes the t-th largest sampled value of
every row as its threshold tau, streams the input once through a Triton kernel that appends
the elements >= tau to a buffer of M slots while counting them, and runs torch.topk on the
buffer. The attempt returns the exact top-k iff the count R satisfies k <= R <= M. Exact mode
checks this on every row. By default the check stays on the GPU, and a row that fails gets
its exact top-k from a radix select over the row, so exact mode never waits for the host;
with sync=True the host checks the counts and redraws the sample instead.
"""
import math
from functools import lru_cache

import torch
import triton

from .kernels import (WS_SIZE, _fallback_collect_kernel, _fallback_digit_kernel,
                      _filter_topk_batched_kernel, _filter_topk_idx_kernel, _gather_buffer_kernel,
                      _sorted_sample_gather_kernel, _tie_counts_kernel, _tie_find_kernel,
                      _tie_index_small_kernel)
from .params import _compute_params, _compute_params_approx

_PATHS = ('auto', 'values', 'index')
_TIE_BREAKS = (True, False, 'auto')

# exact mode with sync=True: attempts before the fallback to torch.topk (reached with
# probability at most eps^6; with tie_break='auto' the redraws break ties, so massive ties
# do not reach it either)
_MAX_ATTEMPTS = 6

# path='auto' times the index path only at pass rates of at least 2^-10 (M >= N / 2^10):
# below that the filter reads at the memory bandwidth either way
_INDEX_PATH_MAX_BUCKET = 10

_GATHER_BLOCK_SIZE = 1024
_SAMPLE_BLOCK = 1024
_TIE_BLOCK = 4096
_TIE_SMALL_MAX_S = 2**15   # samples up to this size get i_tau from a single launch
_FALLBACK_BLOCK = 1024
_FALLBACK_PROGRAMS_PER_SM = 8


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
    # R can reach N: 64-bit counts for rows of 2^31 elements or more
    counts = torch.zeros(B, dtype=_index_dtype(N), device=device)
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


# ----------------------------------------------------------------------- exact fallback

@lru_cache(maxsize=None)
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _certify_on_device(x2, out_vals, out_idx, counts, thresholds, k, buffer_cap):
    """Makes the buffer of every row hold its exact top-k, with no host synchronization.
    Rows that passed k <= R <= M are left alone (each kernel returns at once for them), the
    others get their top-k from a radix select over the row (see kernels.py). The launches
    are the same on every call, so the call can be captured in a CUDA graph."""
    B, N = x2.shape
    ws = torch.zeros((B, WS_SIZE.value), dtype=torch.int64, device=x2.device)
    n_progs = max(1, min(triton.cdiv(N, _FALLBACK_BLOCK),
                         _FALLBACK_PROGRAMS_PER_SM * _num_sms(x2.device.index) // B))
    grid = (n_progs, B)
    sizes = (k, buffer_cap, x2.stride(0), out_vals.stride(0), N, n_progs)
    for p in range(4):
        _fallback_digit_kernel[grid](x2, counts, thresholds, ws, out_vals, *sizes,
                                     PASS=p, BLOCK=_FALLBACK_BLOCK, num_warps=4)
    _fallback_collect_kernel[grid](x2, counts, ws, out_vals, out_idx, *sizes,
                                   BLOCK=_FALLBACK_BLOCK, num_warps=4)


# ----------------------------------------------------------------------------- pipeline

def _attempt(x2, S, t, buffer_cap, path, tie_break=False):
    """Sample, threshold and filter on a contiguous (B, N) tensor. Returns the buffer, the
    count R of every row and the thresholds."""
    if tie_break:
        thresholds, thr_idx = _sample_thresholds_tie_break(x2, S, t)
    else:
        thresholds, thr_idx = _sample_thresholds(x2, S, t), None
    return (*_filter(x2, thresholds, buffer_cap, path, thr_idx), thresholds)


def _refine(out_vals, out_idx, k, sorted):
    """torch.topk on the buffer, with the indices mapped back to the input."""
    top_values, local_indices = torch.topk(out_vals, k, dim=1, sorted=sorted)
    return top_values, out_idx.gather(1, local_indices).long()


def _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path, tie_break=False):
    """One attempt: sample, threshold, filter, refinement."""
    out_vals, out_idx, counts, _ = _attempt(x2, S, t, buffer_cap, path, tie_break)
    return (*_refine(out_vals, out_idx, k, sorted), counts)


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


def _run(x, k, S, t, buffer_cap, approx, sorted, path, tie_break='auto', sync=False):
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
    if approx or not sync or torch.cuda.is_current_stream_capturing():
        # one attempt; exact mode completes the rows that fail the check on the GPU
        out_vals, out_idx, counts, thresholds = _attempt(x2, S, t, buffer_cap, path,
                                                         tie_break is True)
        if not approx:
            _certify_on_device(x2, out_vals, out_idx, counts, thresholds, k, buffer_cap)
        vals, indices = _refine(out_vals, out_idx, k, sorted)
    else:
        for attempt in range(_MAX_ATTEMPTS):
            # tie_break='auto': the first attempt is plain, a redraw breaks ties by index
            tb = tie_break is True or (tie_break == 'auto' and attempt > 0)
            vals, indices, counts = _prof_topk_2d(x2, k, S, t, buffer_cap, sorted, path, tb)
            # the check k <= R <= M on every row, one host sync per attempt
            if ((counts >= k) & (counts <= buffer_cap)).all().item():
                break
        else:
            vals, indices = torch.topk(x2, k, dim=1, sorted=sorted)
    return vals.reshape(*lead_shape, k), indices.reshape(*lead_shape, k)


# ---------------------------------------------------------------------------- interface

def _prof_topk_kernel(x, k, S, t, buffer_cap, sorted=True, path='values', tie_break=False,
                      certify=False):
    """One attempt with explicit parameters on a 1-D or 2-D tensor. Returns the top-k values,
    their indices and the count R of every row; the attempt is exact iff k <= R <= M.
    certify=True completes the rows that fail the check on the GPU, as exact mode does."""
    squeezed = x.ndim == 1
    x2 = (x.unsqueeze(0) if squeezed else x).contiguous()
    N = x2.shape[1]
    S, t, buffer_cap = _clamp_params(N, k, S, t, buffer_cap)
    if path == 'auto':
        path = _choose_path(x2, k, S, t, buffer_cap, sorted)
    out_vals, out_idx, counts, thresholds = _attempt(x2, S, t, buffer_cap, path, bool(tie_break))
    if certify:
        _certify_on_device(x2, out_vals, out_idx, counts, thresholds, k, buffer_cap)
    vals, indices = _refine(out_vals, out_idx, k, sorted)
    if squeezed:
        return vals.squeeze(0), indices.squeeze(0), counts.squeeze(0)
    return vals, indices, counts


# torch.compile and autograd see Prof-K as one custom operator. Exact mode inside it is the
# synchronization-free one, so a compiled graph can also be captured in a CUDA graph
# (mode="reduce-overhead").

_TIE_BREAK_NAMES = {True: 'true', False: 'false', 'auto': 'auto'}


@torch.library.custom_op("profk::topk", mutates_args=())
def _topk_op(x: torch.Tensor, k: int, S: int, t: int, buffer_cap: int, approx: bool,
             sorted: bool, path: str, tie_break: str) -> tuple[torch.Tensor, torch.Tensor]:
    tb = {'true': True, 'false': False, 'auto': 'auto'}[tie_break]
    return _run(x, k, S, t, buffer_cap, approx, sorted, path, tb, sync=False)


@_topk_op.register_fake
def _(x, k, S, t, buffer_cap, approx, sorted, path, tie_break):
    shape = (*x.shape[:-1], k)
    return x.new_empty(shape), x.new_empty(shape, dtype=torch.int64)


def _topk_setup_context(ctx, inputs, output):
    ctx.save_for_backward(output[1])
    ctx.x_shape = inputs[0].shape


def _topk_backward(ctx, grad_values, grad_indices):
    # as for torch.topk: every selected element receives the gradient of its value
    indices, = ctx.saved_tensors
    grad_x = grad_values.new_zeros(ctx.x_shape).scatter_(-1, indices, grad_values)
    return grad_x, None, None, None, None, None, None, None, None


_topk_op.register_autograd(_topk_backward, setup_context=_topk_setup_context)


def _dispatch(x, k, S, t, buffer_cap, approx, sorted, path, tie_break, sync):
    """Through the custom operator when torch.compile traces the call or a gradient is
    needed, directly otherwise (the operator adds a little dispatch overhead)."""
    if not any(tie_break is v for v in _TIE_BREAKS):
        raise ValueError(f"tie_break must be one of {_TIE_BREAKS}, got {tie_break!r}")
    if torch.compiler.is_compiling() or (torch.is_grad_enabled() and x.requires_grad):
        return _topk_op(x, k, S, t, buffer_cap, approx, sorted, path,
                        _TIE_BREAK_NAMES[tie_break])
    return _run(x, k, S, t, buffer_cap, approx, sorted, path, tie_break, sync)


class ProfTopK(torch.nn.Module):
    """Top-k along the last dimension for a fixed row length N, with the exact optimal
    parameters of Theorem 4 (computed once, requires scipy). For B rows the per-call budget
    eps is split as eps / B per row. The other arguments are those of prof_topk."""

    def __init__(self, N, k, eps=1e-3, approx=True, B=1, sorted=True, path='auto',
                 tie_break='auto', sync=False):
        super().__init__()
        self.k = k
        self.S, self.t, self.buffer_cap = _compute_params(N=N, k=k, eps=eps / B)
        self.approx = approx
        self.sorted = sorted
        self.path = path
        self.tie_break = tie_break
        self.sync = sync

    def forward(self, x):
        return _dispatch(x, self.k, self.S, self.t, self.buffer_cap, self.approx, self.sorted,
                         self.path, self.tie_break, self.sync)


def prof_topk(x, k, eps=1e-3, approx=True, sorted=True, path='auto', tie_break='auto',
              sync=False):
    """Top-k values and indices of x along its last dimension, as
    torch.topk(x, k, dim=-1, sorted=sorted), with the closed-form parameters of Algorithm 1.

    eps:       failure budget per call, split across the rows of a batch.
    approx:    True returns after one attempt, which is exact with probability >= 1 - eps.
               False always returns the exact top-k: every row is checked, and a row that
               fails is completed by a radix select over the row (see sync).
    sync:      exact mode only. False: the check and the completion stay on the GPU, so the
               call never waits for the host and can be captured in a CUDA graph; a failed
               row costs about one torch.topk of the row. True: the host checks the counts,
               redraws the sample on failure and falls back to torch.topk after six failed
               attempts.
    sorted:    whether the values are sorted in descending order.
    path:      'values', 'index' or 'auto' (see _filter and _choose_path).
    tie_break: rank elements by (value descending, index ascending), so that the guarantee
               holds for inputs with ties. True: every attempt; False: never; 'auto': only
               the redraws of exact mode with sync=True, so inputs without massive ties pay
               nothing. With sync=False, massive ties make the attempt overflow and the row
               is completed on the GPU; for inputs known to be tie-heavy, tie_break=True
               avoids this at a small cost on every call.

    The values are differentiable (with the gradient of torch.topk), and the call works
    under torch.compile, including fullgraph=True and mode="reduce-overhead"; there exact
    mode always uses sync=False. NaN entries are selected only when a row has fewer than k
    other elements.
    """
    N = int(x.shape[-1])
    B = int(x.numel() // N) if x.ndim > 1 else 1
    # under torch.compile the parameters are computed once, at tracing time
    params = _compute_params_approx if torch.compiler.is_compiling() else _params_cached_approx
    S, t, buffer_cap = params(N, k, eps / B)
    return _dispatch(x, k, S, t, buffer_cap, approx, sorted, path, tie_break, sync)
