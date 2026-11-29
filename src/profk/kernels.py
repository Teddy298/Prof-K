"""Triton kernels of Prof-K: the filter pass, the gather of the index path, and the
threshold element of the tie-broken variant."""
import triton
import triton.language as tl


# Launch configurations of the filter. The best one depends on the order of magnitude of
# the row length and on the pass rate: when most blocks hold retained elements, the in-block
# compaction rather than the memory read limits the kernel. The autotuning keys are the size
# bucket round(log2 N) and the pass bucket round(log2(N / M)), not the exact sizes, so that
# shapes changing from call to call (aux-k in BatchTopK SAEs) are tuned once per bucket.
_FILTER_CONFIGS = [
    triton.Config({'BLOCK_SIZE': 512}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=3),
    triton.Config({'BLOCK_SIZE': 1024}, num_warps=8, num_stages=3),
    triton.Config({'BLOCK_SIZE': 2048}, num_warps=4, num_stages=4),
    triton.Config({'BLOCK_SIZE': 2048}, num_warps=8, num_stages=4),
    triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=4),
    triton.Config({'BLOCK_SIZE': 4096}, num_warps=16, num_stages=4),
    triton.Config({'BLOCK_SIZE': 8192}, num_warps=8, num_stages=4),
    triton.Config({'BLOCK_SIZE': 8192}, num_warps=16, num_stages=4),
    triton.Config({'BLOCK_SIZE': 16384}, num_warps=16, num_stages=4),
]


@triton.jit
def _passes(x, thresh, thr_idx_ptr, offsets, TIE_BREAK: tl.constexpr):
    """Filter test of a block: x >= tau. With TIE_BREAK the elements are ranked by
    (value descending, index ascending), a total order, and an element passes iff it is at
    or above the threshold element (tau, i_tau): x > tau, or x == tau and index <= i_tau.
    The count R is then the exact rank of the threshold element, ties included.
    Compared in float32, which is exact for 16-bit inputs."""
    xf = x.to(tl.float32)
    th = thresh.to(tl.float32)
    if TIE_BREAK:
        return (xf > th) | ((xf == th) & (offsets <= tl.load(thr_idx_ptr)))
    return xf >= th


@triton.autotune(configs=_FILTER_CONFIGS, key=['size_bucket', 'pass_bucket'],
                 reset_to_zero=['count_ptr'])
@triton.jit
def _filter_topk_batched_kernel(
    x_ptr, out_vals_ptr, out_idx_ptr, count_ptr, thresholds_ptr, thr_idx_ptr,
    stride_xb: tl.int64, stride_ob: tl.int64, n_elements: tl.int64, buffer_cap,
    size_bucket, pass_bucket,   # autotuning keys only
    TIE_BREAK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The filter pass (Listing 1): one program per block of a row; the retained values and
    indices are appended to the row's buffer, and every retained element is counted."""
    pid_chunk = tl.program_id(axis=0)
    pid_batch = tl.program_id(axis=1)

    # 64-bit offsets: rows may exceed 2^31 elements
    block_start = pid_chunk.to(tl.int64) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    read_mask = offsets < n_elements

    x_offset = pid_batch.to(tl.int64) * stride_xb + offsets
    x = tl.load(x_ptr + x_offset, mask=read_mask, other=-float('inf'))
    thresh = tl.load(thresholds_ptr + pid_batch)

    pass_mask = _passes(x, thresh, thr_idx_ptr + pid_batch, offsets, TIE_BREAK) & read_mask
    pass_int = pass_mask.to(tl.int32)
    n_pass = tl.sum(pass_int)

    if n_pass > 0:
        # one atomic per block reserves n_pass slots; the counter also counts the elements
        # beyond the buffer capacity, so after the pass it holds the exact R
        global_offset = tl.atomic_add(count_ptr + pid_batch, n_pass)
        local_offset = tl.cumsum(pass_int) - 1
        write_idx = global_offset + local_offset
        write_mask = pass_mask & (write_idx < buffer_cap)

        out_offset = pid_batch * stride_ob + write_idx
        tl.store(out_vals_ptr + out_offset, x, mask=write_mask)
        tl.store(out_idx_ptr + out_offset, offsets.to(out_idx_ptr.dtype.element_ty),
                 mask=write_mask)


@triton.autotune(configs=_FILTER_CONFIGS, key=['size_bucket', 'pass_bucket'],
                 reset_to_zero=['count_ptr'])
@triton.jit
def _filter_topk_idx_kernel(
    x_ptr, out_idx_ptr, count_ptr, thresholds_ptr, thr_idx_ptr,
    stride_xb: tl.int64, stride_ob: tl.int64, n_elements: tl.int64, buffer_cap,
    size_bucket, pass_bucket,   # autotuning keys only
    TIE_BREAK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The filter pass of the index path: only the indices are stored (one store instead
    of two, which is what limits the pass at high pass rates); _gather_buffer_kernel then
    fetches the values of the M buffer slots."""
    pid_chunk = tl.program_id(axis=0)
    pid_batch = tl.program_id(axis=1)

    block_start = pid_chunk.to(tl.int64) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    read_mask = offsets < n_elements
    x = tl.load(x_ptr + pid_batch.to(tl.int64) * stride_xb + offsets,
                mask=read_mask, other=-float('inf'))
    thresh = tl.load(thresholds_ptr + pid_batch)

    pass_mask = _passes(x, thresh, thr_idx_ptr + pid_batch, offsets, TIE_BREAK) & read_mask
    pass_int = pass_mask.to(tl.int32)
    n_pass = tl.sum(pass_int)

    if n_pass > 0:
        global_offset = tl.atomic_add(count_ptr + pid_batch, n_pass)
        write_idx = global_offset + tl.cumsum(pass_int) - 1
        write_mask = pass_mask & (write_idx < buffer_cap)
        # the slot offset is formed as one 64-bit tensor before the pointer addition, which
        # the H100 runs markedly faster than adding the two terms to the pointer separately
        out_offset = pid_batch * stride_ob + write_idx
        tl.store(out_idx_ptr + out_offset, offsets.to(out_idx_ptr.dtype.element_ty),
                 mask=write_mask)


@triton.jit
def _gather_buffer_kernel(
    x_ptr, idx_ptr, vals_ptr, count_ptr,
    stride_xb: tl.int64, stride_ob: tl.int64, buffer_cap,
    BLOCK_SIZE: tl.constexpr,
):
    """Slot j of row b gets x[b, idx[b, j]] if it was filled (j < min(R, M)), -inf otherwise."""
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    slots = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_buffer = slots < buffer_cap
    filled = slots < tl.load(count_ptr + row)
    idx = tl.load(idx_ptr + row * stride_ob + slots, mask=in_buffer & filled, other=0)
    vals = tl.load(x_ptr + row * stride_xb + idx, mask=in_buffer & filled, other=-float('inf'))
    tl.store(vals_ptr + row * stride_ob + slots, vals, mask=in_buffer)


# Threshold element of the tie-broken variant. The sample is drawn in sorted order: with
# E_1, ..., E_{S+1} iid exponential and C their cumulative sums, (C_1, ..., C_S) / C_{S+1}
# has the law of the order statistics of S iid uniforms, so floor(N C_j / C_{S+1}) are S iid
# uniform positions in increasing order. The columns of the sample are then in index order,
# and the r-th sampled value equal to tau, r = t - #(sample > tau), gives i_tau.

@triton.jit
def _sorted_sample_gather_kernel(
    x_ptr, cum_ptr, vals_ptr, pos_ptr,
    stride_xb: tl.int64, n_elements: tl.int64, n_samples,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    in_sample = j < n_samples
    u = tl.load(cum_ptr + j, mask=in_sample, other=0.0) / tl.load(cum_ptr + n_samples)
    pos = tl.minimum((u * n_elements.to(tl.float64)).to(tl.int64), n_elements - 1)
    v = tl.load(x_ptr + row * stride_xb + pos, mask=in_sample, other=0.0)
    tl.store(vals_ptr + row * n_samples + j, v, mask=in_sample)
    if row == 0:
        tl.store(pos_ptr + j, pos, mask=in_sample)


@triton.jit
def _tie_index_small_kernel(
    vals_ptr, pos_ptr, tau_ptr, thr_idx_ptr, t, n_samples,
    S_PAD: tl.constexpr,
):
    """i_tau of a row whose sample fits one block, in one launch."""
    row = tl.program_id(axis=0).to(tl.int64)
    j = tl.arange(0, S_PAD)
    m = j < n_samples
    tau = tl.load(tau_ptr + row).to(tl.float32)
    v = tl.load(vals_ptr + row * n_samples + j, mask=m, other=-float('inf')).to(tl.float32)
    r = t - tl.sum((v > tau).to(tl.int32))
    eq = ((v == tau) & m).to(tl.int32)
    hit = (eq == 1) & (tl.cumsum(eq, axis=0) == r)
    p = tl.load(pos_ptr + j, mask=m, other=0)
    tl.store(thr_idx_ptr + row, tl.max(tl.where(hit, p, -1), axis=0))


@triton.jit
def _tie_counts_kernel(
    vals_ptr, tau_ptr, counts_ptr, n_samples, n_blocks,
    BLOCK: tl.constexpr,
):
    """First stage of i_tau for large samples: #(v > tau) and #(v == tau) per block."""
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    m = j < n_samples
    tau = tl.load(tau_ptr + row).to(tl.float32)
    v = tl.load(vals_ptr + row * n_samples + j, mask=m, other=-float('inf')).to(tl.float32)
    out = counts_ptr + (row * n_blocks + pid) * 2
    tl.store(out, tl.sum((v > tau).to(tl.int32)))
    tl.store(out + 1, tl.sum(((v == tau) & m).to(tl.int32)))


@triton.jit
def _tie_find_kernel(
    vals_ptr, pos_ptr, tau_ptr, counts_ptr, thr_idx_ptr, t, n_samples, n_blocks,
    NB_PAD: tl.constexpr, BLOCK: tl.constexpr,
):
    """Second stage: the block holding the r-th tie writes its position."""
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    b = tl.arange(0, NB_PAD)
    in_range = b < n_blocks
    counts = counts_ptr + row * n_blocks * 2
    gt = tl.load(counts + b * 2, mask=in_range, other=0)
    eq = tl.load(counts + b * 2 + 1, mask=in_range, other=0)
    r = t - tl.sum(gt)
    before = tl.sum(tl.where(b < pid, eq, 0))
    mine = tl.sum(tl.where(b == pid, eq, 0))
    if (r > before) & (r <= before + mine):
        j = pid * BLOCK + tl.arange(0, BLOCK)
        m = j < n_samples
        tau = tl.load(tau_ptr + row).to(tl.float32)
        v = tl.load(vals_ptr + row * n_samples + j, mask=m, other=-float('inf')).to(tl.float32)
        e = ((v == tau) & m).to(tl.int32)
        hit = (e == 1) & (before + tl.cumsum(e, axis=0) == r)
        p = tl.load(pos_ptr + j, mask=m, other=0)
        tl.store(thr_idx_ptr + row, tl.max(tl.where(hit, p, -1), axis=0))
