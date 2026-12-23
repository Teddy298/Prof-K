"""Prof-K on scores that are computed in chunks and never stored.

The scores form a matrix of n_rows x n_cols that the caller produces a block of columns at a
time, for example by a GEMM. Prof-K's threshold comes from a uniform sample and its buffer
size from (N, k, eps) alone, so both are fixed before the first chunk exists. Every chunk then
goes through the filter and can be discarded, and the memory is one chunk plus the buffer
instead of the whole matrix.

1. sample:  the caller scores a uniform sample of positions; the threshold element
            (tau, i_tau) is the t-th largest of them in the order (value descending, index
            ascending), the order of tie_break=True in prof_topk.
2. filter:  every chunk is filtered against it into a buffer of M slots, and every element
            at or above the threshold element is counted, also beyond M.
3. select:  torch.topk over the buffer.
4. check:   k <= R <= M proves the result exact. A row that fails (probability at most eps,
            whatever the scores, ties included) is scored again and selected without the
            filter; for GlobalStream, the whole pass.

RowStream selects the top-k of every row, like prof_topk on the full matrix; rows may have
fewer valid columns than n_cols (lengths), as in causal attention. GlobalStream selects the
top-k of all scores together, as BatchTopK does. stream_topk and stream_topk_global run the
whole pass from one function that computes blocks of scores.

NaN scores rank below every other score, as in prof_topk.
"""
import torch
import triton

from .core import _TIE_SMALL_MAX_S
from .kernels import _stream_filter_kernel, _stream_tie_index_kernel
from .params import _compute_params_approx, _compute_params_approx_rows

# Launch configurations (BLOCK_SIZE, num_warps) of the stream filter. Its counters run over all
# chunks of a pass, so Triton's autotuner, which runs the kernel on the real arguments, cannot
# be used. The fastest configuration is timed once per chunk shape on scratch counters instead.
_STREAM_CONFIGS = [(1024, 4), (2048, 4), (2048, 8), (4096, 8), (8192, 8)]
_STREAM_CONFIG_CACHE = {}

# chunks of about 2^27 scores (512 MB in float32) by default
_CHUNK_ELEMENTS = 1 << 27


def _launch(cfg, chunk, col0, n_cols, lengths, thresholds, thr_idx, count, vals, idx, cap,
            per_row):
    block, warps = cfg
    n_rows, width = chunk.shape
    _stream_filter_kernel[(triton.cdiv(width, block), n_rows)](
        chunk, lengths if lengths is not None else count, thresholds, thr_idx, count, vals,
        idx, chunk.stride(0), width, col0, n_cols, cap,
        PER_ROW=per_row, HAS_LEN=lengths is not None, BLOCK_SIZE=block, num_warps=warps)


def _stream_config(args):
    chunk, lengths, per_row = args[0], args[3], args[-1]
    key = (chunk.device, chunk.shape, chunk.dtype, per_row, lengths is not None)
    if key in _STREAM_CONFIG_CACHE:
        return _STREAM_CONFIG_CACHE[key]
    if torch.cuda.is_current_stream_capturing():   # timing needs a synchronization
        return (4096, 8)
    count, vals, idx = args[6:9]
    trial = (*args[:6], torch.zeros_like(count), torch.empty_like(vals), torch.empty_like(idx),
             *args[9:])
    best = None
    for cfg in _STREAM_CONFIGS:
        if cfg[0] > max(1024, triton.next_power_of_2(chunk.shape[1])):
            continue
        _launch(cfg, *trial)   # compile
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            _launch(cfg, *trial)
        end.record()
        end.synchronize()
        if best is None or start.elapsed_time(end) < best[0]:
            best = (start.elapsed_time(end), cfg)
    _STREAM_CONFIG_CACHE[key] = best[1]
    return best[1]


def _threshold_element(sample, positions, t, t_max):
    """(tau, i_tau) of every row of sample (n_rows, S): its t-th largest element in the order
    (value descending, position ascending). positions (S,) must be ascending, t (n_rows,) at
    most t_max <= S. NaN ranks with -inf here; the filter never retains it."""
    sample = sample.float().masked_fill(sample.isnan(), -float('inf')).contiguous()
    n_rows, S = sample.shape
    top = torch.topk(sample, t_max, dim=1).values
    tau = top.gather(1, (t - 1).view(-1, 1).expand(n_rows, 1)).squeeze(1).contiguous()
    # i_tau is the position of the r-th sampled value equal to tau, r = t - #(sample > tau)
    if S <= _TIE_SMALL_MAX_S:
        thr_idx = torch.empty(n_rows, dtype=torch.int64, device=sample.device)
        s_pad = max(16, triton.next_power_of_2(S))
        _stream_tie_index_kernel[(n_rows,)](
            sample, positions, tau, t.to(torch.int64).contiguous(), thr_idx, S, S_PAD=s_pad,
            num_warps=8 if s_pad <= 8192 else 16)
        return tau, thr_idx
    r = t - (sample > tau[:, None]).sum(dim=1)
    ties = (sample == tau[:, None]).cumsum(dim=1, dtype=torch.int32)
    return tau, positions[(ties < r[:, None]).sum(dim=1)]


_KEY_INVALID = torch.iinfo(torch.int32).min   # columns beyond a row's length
_KEY_NAN = _KEY_INVALID + 1                     # below -inf, whose key is -2^31 + 2^23 - 1


def _ordered_key(s):
    """int32 keys that order like the float scores, with NaN below -inf (the order of
    kernels._ordered_key), for the exact recomputation."""
    bits = s.float().view(torch.int32)
    key = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return key.masked_fill(s.isnan(), _KEY_NAN)


class _Stream:
    """The pass shared by both selections: threshold, filter, buffer, check."""
    per_row = None

    def __init__(self, n_rows, n_cols, k, eps):
        if min(n_rows, n_cols) < 1:
            raise ValueError(f'empty score matrix: {n_rows} x {n_cols}')
        if not 0 < eps < 1 or 1 - eps / 2 == 1:   # the parameters need 1 - eps / 2 < 1
            raise ValueError(f'eps must lie between 1e-15 and 1, got {eps}')
        self.n_rows, self.n_cols, self.k, self.eps = n_rows, n_cols, k, eps
        self.thresholds = self.thr_idx = self.count = self.vals = self.idx = None
        self.cap = None
        self._done = []

    def _allocate(self, tau, i_tau, cap, buffer_shape, count_dtype, idx_dtype, dtype, device):
        self.cap = int(cap)
        self.thresholds = tau.float().contiguous()
        self.thr_idx = i_tau.to(torch.int64).contiguous()
        self.count = torch.zeros(self.thresholds.numel(), dtype=count_dtype, device=device)
        self.vals = torch.empty(buffer_shape, dtype=dtype, device=device)
        self.idx = torch.empty(buffer_shape, dtype=idx_dtype, device=device)
        self._done = []

    def push(self, chunk, col0, config=None):
        """Filter chunk, the scores of columns col0 .. col0 + chunk.shape[1] - 1 of every row.
        config (BLOCK_SIZE, num_warps) overrides the timed launch configuration."""
        if self.thresholds is None:
            raise RuntimeError('set_threshold() must come before push()')
        if chunk.dim() != 2 or chunk.shape[0] != self.n_rows:
            raise ValueError(f'a chunk has shape ({self.n_rows}, width), '
                             f'got {tuple(chunk.shape)}')
        width = chunk.shape[1]
        if not 0 <= col0 <= self.n_cols - width:
            raise ValueError(f'columns {col0} .. {col0 + width - 1} lie outside '
                             f'0 .. {self.n_cols - 1}')
        if chunk.dtype != self.vals.dtype or chunk.device != self.vals.device:
            raise ValueError(f'chunk is {chunk.dtype} on {chunk.device}, the buffer '
                             f'{self.vals.dtype} on {self.vals.device}')
        if width == 0:
            return
        if chunk.stride(1) != 1:
            chunk = chunk.contiguous()
        args = (chunk, col0, self.n_cols, getattr(self, 'lengths', None), self.thresholds,
                self.thr_idx, self.count, self.vals, self.idx, self.cap, self.per_row)
        _launch(config or _stream_config(args), *args)
        self._done.append((col0, col0 + width))

    def mark_filled(self):
        """For a scorer that filters in its own kernel: every column has been through the
        filter. Such a kernel keeps x > tau, or x == tau and index <= i_tau (see push), claims
        slots in vals and idx by an atomic add on count, and counts every element it keeps,
        also beyond cap."""
        self._done = [(0, self.n_cols)]

    def _check_complete(self):
        end = 0
        for c0, c1 in sorted(self._done):
            if c0 != end:
                raise RuntimeError(f'column {min(c0, end)} is pushed twice or not at all')
            end = c1
        if end != self.n_cols:
            raise RuntimeError(f'columns {end} .. {self.n_cols - 1} have not been pushed')


class RowStream(_Stream):
    """The top-k of every row of the score matrix.

    lengths: optional integer tensor (n_rows,) on the device of the scores. Row i then has
             the valid columns 0 .. lengths[i] - 1, with k <= lengths[i] <= n_cols.
    eps:     failure probability of each row; the rows that fail are recomputed exactly.
    S:       sampled columns, shared by the rows (default n_cols / 32, between 2048 and
             16384, which adds about 3% to the scoring).

        st = RowStream(n_rows, n_cols, k)
        st.set_threshold(score(None, st.sample()))     # (n_rows, S)
        for c0 in range(0, n_cols, w):
            st.push(score(None, slice(c0, c0 + w)), c0)
        vals, idx, ok = st.result()                    # rows with ok False are not exact
    """
    per_row = True

    def __init__(self, n_rows, n_cols, k, lengths=None, eps=1e-3, S=None):
        super().__init__(n_rows, n_cols, k, eps)
        if not 1 <= k <= n_cols:
            raise ValueError(f'k must be in [1, n_cols] = [1, {n_cols}], got {k}')
        if lengths is not None:
            lengths = lengths.to(torch.int64).contiguous()
            if lengths.shape != (n_rows,):
                raise ValueError(f'lengths must have shape ({n_rows},), '
                                 f'got {tuple(lengths.shape)}')
            lo, hi = torch.stack([lengths.min(), lengths.max()]).tolist()
            if lo < k or hi > n_cols:
                raise ValueError(f'lengths must lie in [k, n_cols] = [{k}, {n_cols}]')
        self.lengths = lengths
        self.S = min(S or max(2048, min(16384, n_cols // 32)), n_cols)
        self.cols = None

    def sample(self, device=None, generator=None):
        """The sampled columns (S,), ascending: without replacement up to 2^24 columns, with
        replacement beyond."""
        if device is None:
            device = self.lengths.device if self.lengths is not None else 'cuda'
        if self.n_cols <= 1 << 24:
            cols = torch.randperm(self.n_cols, device=device, generator=generator)[:self.S]
        else:
            cols = torch.randint(0, self.n_cols, (self.S,), device=device, generator=generator)
        self.cols = cols.sort().values
        return self.cols

    def set_threshold(self, sample, dtype=None):
        """sample (n_rows, S): the scores of the sampled columns. Allocates the buffer on the
        device of sample, for chunks of the given dtype (default: that of sample)."""
        if self.cols is None:
            raise RuntimeError('sample() must come before set_threshold()')
        S, k, device = self.cols.numel(), self.k, sample.device
        if sample.shape != (self.n_rows, S):
            raise ValueError(f'sample has shape ({self.n_rows}, {S}), got {tuple(sample.shape)}')
        if self.lengths is None:
            _, t, M = _compute_params_approx(self.n_cols, k, self.eps, S_min=S, S_max=S)
            t_max = max(1, min(t, S))
            t = torch.full((self.n_rows,), t_max, device=device)
            cap = max(k, min(M, self.n_cols))
            fits = torch.full((self.n_rows,), self.n_cols <= cap, device=device)
            valid = torch.ones(self.n_rows, dtype=torch.bool, device=device)
        else:
            # row i sees the sampled columns below lengths[i]
            S_row = torch.searchsorted(self.cols, self.lengths)
            t, M = _compute_params_approx_rows(self.lengths, S_row, k, self.eps)
            valid = t <= S_row
            t = torch.where(valid, t, torch.ones_like(t))
            # one synchronization, for the buffer size
            M_max, t_max = torch.stack([M.max(), t.max()]).tolist()
            cap = max(k, min(M_max, self.n_cols))
            fits = self.lengths <= cap
            sample = sample.masked_fill(
                torch.arange(S, device=device)[None, :] >= S_row[:, None], -float('inf'))
        tau, i_tau = _threshold_element(sample, self.cols, t, t_max)
        # a row no longer than the buffer keeps everything, a row with too small a sample
        # keeps nothing and fails the check
        inf = torch.full_like(tau, float('inf'))
        tau = torch.where(fits, -inf, torch.where(valid, tau, inf))
        i_tau = torch.where(fits, self.n_cols, torch.where(valid, i_tau, -1))
        wide = self.n_cols >= 1 << 31
        self._allocate(tau, i_tau, cap, (self.n_rows, cap),
                       torch.int64 if wide else torch.int32, torch.int64 if wide else torch.int32,
                       dtype or sample.dtype, device)

    def result(self, sorted=True):
        """(vals, idx, ok): the top-k values and columns (int64) of every row, both
        (n_rows, k), and ok (n_rows,), False for the rows that failed the check. No host
        synchronization."""
        self._check_complete()
        slots = torch.arange(self.cap, device=self.vals.device)
        vals = self.vals.masked_fill(slots[None, :] >= self.count[:, None], -float('inf'))
        vals, j = torch.topk(vals, self.k, dim=1, sorted=sorted)
        ok = (self.count >= self.k) & (self.count <= self.cap)
        return vals, self.idx.gather(1, j).long(), ok


class GlobalStream(_Stream):
    """The top-k of all n_rows x n_cols scores together, as flat positions
    row * n_cols + column.

    eps:         failure probability of the pass.
    S:           sampled positions (default: Proposition 7 with sample_cost).
    sample_cost: cost of one sampled score relative to one buffer slot, about d / 50 when a
                 score is a dot product of length d (default: the calibration of prof_topk,
                 for scores that are read from memory).
    """
    per_row = False

    def __init__(self, n_rows, n_cols, k, eps=1e-3, S=None, sample_cost=None):
        super().__init__(n_rows, n_cols, k, eps)
        N = n_rows * n_cols
        if not 1 <= k <= N:
            raise ValueError(f'k must be in [1, n_rows * n_cols] = [1, {N}], got {k}')
        kw = dict(S_min=S, S_max=S) if S else {}
        S, t, M = _compute_params_approx(N, k, eps, r=sample_cost, **kw)
        self.S = max(1, min(S, N))
        self.t, self.M = max(1, min(t, self.S)), max(k, min(M, N))
        self.positions = None

    def sample(self, device='cuda', generator=None):
        """(rows, cols), each (S,): the sampled positions, uniform with replacement, in
        ascending order of position."""
        N = self.n_rows * self.n_cols
        self.positions = torch.randint(0, N, (self.S,), device=device,
                                       generator=generator).sort().values
        return self.positions // self.n_cols, self.positions % self.n_cols

    def set_threshold(self, sample, dtype=None):
        """sample (S,): the scores of the sampled positions."""
        if self.positions is None:
            raise RuntimeError('sample() must come before set_threshold()')
        if sample.shape != (self.S,):
            raise ValueError(f'sample has shape ({self.S},), got {tuple(sample.shape)}')
        device = sample.device
        if self.n_rows * self.n_cols <= self.M:
            tau = torch.full((1,), -float('inf'), device=device)
            i_tau = torch.full((1,), self.n_rows * self.n_cols, device=device)
        else:
            t = torch.full((1,), self.t, device=device)
            tau, i_tau = _threshold_element(sample.view(1, -1), self.positions, t, self.t)
        self._allocate(tau, i_tau, self.M, (self.M,), torch.int64, torch.int64,
                       dtype or sample.dtype, device)

    def result(self, sorted=True):
        """(vals, idx, ok): the top-k values and flat positions (int64), both (k,), and ok, a
        0-dim bool tensor. No host synchronization."""
        self._check_complete()
        slots = torch.arange(self.cap, device=self.vals.device)
        vals = self.vals.masked_fill(slots >= self.count, -float('inf'))
        vals, j = torch.topk(vals, self.k, sorted=sorted)
        ok = ((self.count >= self.k) & (self.count <= self.cap)).squeeze(0)
        return vals, self.idx[j], ok


# -------------------------------------------------------------------------- exact paths

def _chunks(n_rows, n_cols, chunk_cols):
    w = chunk_cols or min(n_cols, max(256, _CHUNK_ELEMENTS // n_rows // 256 * 256))
    return [(c0, min(c0 + w, n_cols)) for c0 in range(0, n_cols, w)]


def _merge(best, new, k, dim):
    """Keep the k largest keys of two (key, value, index) triples along dim."""
    if best is not None:
        new = tuple(torch.cat([a, b], dim) for a, b in zip(best, new))
    if new[0].shape[dim] <= k:
        return new
    j = torch.topk(new[0], k, dim=dim, sorted=False).indices
    return tuple(a.gather(dim, j) for a in new)


def _finish(key, vals, idx, sorted, dim):
    if sorted:
        j = torch.sort(key, dim=dim, descending=True).indices
        vals, idx = vals.gather(dim, j), idx.gather(dim, j)
    return vals, idx


def exact_rows(score, rows, n_cols, k, lengths=None, chunk_cols=None, sorted=True):
    """The exact top-k of some rows (int64 tensor), streamed: a torch.topk per chunk and a
    running merge, in the order of the stream (NaN lowest)."""
    best = None
    for c0, c1 in _chunks(rows.numel(), n_cols, chunk_cols):
        s = score(rows, slice(c0, c1))
        key = _ordered_key(s)
        if lengths is not None:
            cols = torch.arange(c0, c1, device=s.device)
            key = key.masked_fill(cols[None, :] >= lengths[rows][:, None], _KEY_INVALID)
        kk = min(k, c1 - c0)
        key, j = torch.topk(key, kk, dim=1, sorted=False)
        best = _merge(best, (key, s.gather(1, j), j + c0), k, 1)
    return _finish(*best, sorted, 1)


def exact_global(score, n_rows, n_cols, k, chunk_cols=None, sorted=True):
    """The exact top-k of all scores (flat positions), streamed like exact_rows."""
    best = None
    for c0, c1 in _chunks(n_rows, n_cols, chunk_cols):
        s = score(None, slice(c0, c1)).reshape(-1)
        key, j = torch.topk(_ordered_key(s), min(k, s.numel()), sorted=False)
        row, col = j // (c1 - c0), j % (c1 - c0)
        best = _merge(best, (key, s[j], row * n_cols + c0 + col), k, 0)
    return _finish(*best, sorted, 0)


# ------------------------------------------------------------------------------ drivers

def stream_topk(score, n_rows, n_cols, k, lengths=None, eps=1e-3, chunk_cols=None, S=None,
                sorted=True, generator=None):
    """Top-k values and column indices of every row of a score matrix that is computed in
    chunks and never stored, as torch.topk(scores, k, dim=1, sorted=sorted).

    score(rows, cols) returns a block of scores, shape (len(rows), len(cols)): rows is None
    (every row) or an int64 tensor, cols a slice or an int64 tensor. It is called once for
    the sampled columns, once per chunk of chunk_cols columns (default: about 2^27 scores),
    and for the rows that fail the check (probability at most eps each). The result is
    always exact. One host synchronization finds the failed rows. lengths, eps and S are
    those of RowStream.
    """
    st = RowStream(n_rows, n_cols, k, lengths=lengths, eps=eps, S=S)
    device = lengths.device if lengths is not None else 'cuda'
    sample = score(None, st.sample(device, generator))
    chunks = _chunks(n_rows, n_cols, chunk_cols)
    first = score(None, slice(*chunks[0]))
    st.set_threshold(sample, dtype=first.dtype)
    del sample
    st.push(first, 0)
    del first
    for c0, c1 in chunks[1:]:
        st.push(score(None, slice(c0, c1)), c0)
    vals, idx, ok = st.result(sorted)
    failed = (~ok).nonzero().squeeze(1)
    if failed.numel():
        vals[failed], idx[failed] = exact_rows(score, failed, n_cols, k, st.lengths, None,
                                               sorted)
    return vals, idx


def stream_topk_global(score, score_at, n_rows, n_cols, k, eps=1e-3, chunk_cols=None, S=None,
                       sample_cost=None, sorted=True, generator=None):
    """Top-k values and flat positions (row * n_cols + column) of all scores of a matrix that
    is computed in chunks and never stored, as torch.topk(scores.flatten(), k).

    score is that of stream_topk; score_at(rows, cols) returns the scores at the positions
    (rows[i], cols[i]), shape (S,). A pass that fails the check (probability at most eps) is
    followed by an exact streamed pass. sample_cost and S are those of GlobalStream.
    """
    st = GlobalStream(n_rows, n_cols, k, eps=eps, S=S, sample_cost=sample_cost)
    sample = score_at(*st.sample('cuda', generator))
    chunks = _chunks(n_rows, n_cols, chunk_cols)
    first = score(None, slice(*chunks[0]))
    st.set_threshold(sample, dtype=first.dtype)
    del sample
    st.push(first, 0)
    del first
    for c0, c1 in chunks[1:]:
        st.push(score(None, slice(c0, c1)), c0)
    vals, idx, ok = st.result(sorted)
    if not ok:
        return exact_global(score, n_rows, n_cols, k, chunk_cols, sorted)
    return vals, idx
