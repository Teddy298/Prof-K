"""Triton kernels of Prof-K: the filter pass, the gather of the index path, the threshold
element of the tie-broken variant, the radix select that completes failed rows in exact
mode, and the filter of the streamed selection (stream.py)."""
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
        global_offset = tl.atomic_add(count_ptr + pid_batch,
                                      n_pass.to(count_ptr.dtype.element_ty))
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
        global_offset = tl.atomic_add(count_ptr + pid_batch,
                                      n_pass.to(count_ptr.dtype.element_ty))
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


# Exact mode without host synchronization. The check k <= R <= M stays on the GPU: every
# kernel below first reads the count R of its row and returns at once if the attempt passed,
# so the host launches the same short sequence on every call. A failed row gets an exact
# radix select over the whole row: four passes find the k-th largest key one 8-bit digit at a
# time, and a collect pass writes exactly the top-k into the row's buffer. The grid is sized
# to the GPU and every program loops over its share of the row, so a skipped fallback costs
# only the launches and a taken one runs at the memory bandwidth.
#
# Ties get a shortcut. Pass 0 also counts the elements above and equal to the threshold tau
# of the attempt. If fewer than k lie above tau and at least k at or above it, the k-th
# largest value is tau itself: passes 1-3 are skipped and the collect pass takes everything
# above tau and as many copies of tau as needed. Massive ties, which made the attempt
# overflow in the first place, then cost two passes instead of five.
#
# Workspace of a row (int64, zeroed by the caller):
#   [0] key prefix of the k-th largest element, one digit per pass (the full key at the end)
#   [1] number of elements known to lie above it
#   [2:6] tickets of the four passes, [6] output slots taken, [7] ties taken
#   [8] elements above tau, [9] elements equal to tau, [10] set if the tie shortcut applies
#   [16:272] digit histogram of the current pass

_WS_HIST = tl.constexpr(16)
WS_SIZE = tl.constexpr(16 + 256)


@triton.jit
def _ordered_key(x):
    """32-bit key, as int64 in [0, 2^32), that orders like the float32 value. NaN maps to 0,
    below -inf, so it is selected only when a row has fewer than k other elements."""
    v = x.to(tl.float32)
    bits = v.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    key = tl.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits + 0x80000000)
    return tl.where(v == v, key, 0)


@triton.jit
def _passed(counts_ptr, row, k, cap):
    r = tl.load(counts_ptr + row)
    return (r >= k) & (r <= cap)


@triton.jit(do_not_specialize=['k', 'cap', 'n_elements', 'n_progs'])
def _fallback_digit_kernel(
    x_ptr, counts_ptr, thresholds_ptr, ws_ptr, vals_ptr, k, cap,
    stride_xb: tl.int64, stride_ob: tl.int64, n_elements: tl.int64, n_progs,
    PASS: tl.constexpr, BLOCK: tl.constexpr,
):
    """Pass PASS of the radix select: the histogram of digit PASS over the elements whose
    higher digits match the prefix found so far. The last program of the row to finish
    turns it into the next digit."""
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    if _passed(counts_ptr, row, k, cap):
        return
    ws = ws_ptr + row * WS_SIZE
    if PASS > 0:
        if tl.load(ws + 10) != 0:   # resolved by the tie shortcut of pass 0
            return
    if PASS == 0:
        # the collect pass writes the exact top-k into this buffer: clear it first
        for start in range(pid * BLOCK, cap, n_progs * BLOCK):
            s = start + tl.arange(0, BLOCK)
            tl.store(vals_ptr + row * stride_ob + s, float('-inf'), mask=s < cap)

    shift: tl.constexpr = 24 - 8 * PASS
    prefix = tl.load(ws)
    tau_key = _ordered_key(tl.load(thresholds_ptr + row))
    bins = tl.arange(0, 256)
    hist = tl.zeros([256], dtype=tl.int32)
    n_above_tau = tl.zeros((), dtype=tl.int64)
    n_at_tau = tl.zeros((), dtype=tl.int64)
    for start in range(pid.to(tl.int64) * BLOCK, n_elements, n_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < n_elements
        key = _ordered_key(tl.load(x_ptr + row * stride_xb + offs, mask=valid, other=0.0))
        match = valid
        if PASS == 0:
            n_above_tau += tl.sum((valid & (key > tau_key)).to(tl.int64), axis=0)
            n_at_tau += tl.sum((valid & (key == tau_key)).to(tl.int64), axis=0)
        if PASS > 0:
            match = match & ((key >> (shift + 8)) == prefix)
        n_match = tl.sum(match.to(tl.int32), axis=0)
        if n_match > 0:   # after the first pass, few blocks hold a matching element
            # block histogram in registers (global atomics per element are 4-5x slower);
            # elements that do not match land in bin 0 and are taken out again
            digit = tl.where(match, (key >> shift) & 255, 0).to(tl.int32)
            hist += tl.histogram(digit, 256) - tl.where(bins == 0, BLOCK - n_match, 0)
    tl.atomic_add(ws + _WS_HIST + bins, hist.to(tl.int64), mask=hist > 0)
    if PASS == 0:
        tl.atomic_add(ws + 8, n_above_tau)
        tl.atomic_add(ws + 9, n_at_tau)

    # the last program of the row picks the digit that holds the k-th largest key
    if tl.atomic_add(ws + 2 + PASS, 1) == n_progs - 1:
        h = tl.atomic_xchg(ws + _WS_HIST + bins, 0)   # read, and clear for the next pass
        above_known = tl.load(ws + 1)
        at_or_above = tl.cumsum(h, axis=0, reverse=True)
        d = tl.max(tl.where(at_or_above >= k - above_known, bins, -1), axis=0)
        strictly_above = tl.sum(tl.where(bins == d, at_or_above - h, 0), axis=0)
        new_prefix = prefix * 256 + d
        new_above = above_known + strictly_above
        if PASS == 0:
            above_tau = tl.atomic_add(ws + 8, 0)
            at_tau = tl.atomic_add(ws + 9, 0)
            if (above_tau < k) & (above_tau + at_tau >= k):   # the k-th largest value is tau
                new_prefix = tau_key
                new_above = above_tau
                tl.store(ws + 10, 1)
        tl.store(ws, new_prefix)
        tl.store(ws + 1, new_above)


@triton.jit(do_not_specialize=['k', 'cap', 'n_elements', 'n_progs'])
def _fallback_collect_kernel(
    x_ptr, counts_ptr, ws_ptr, vals_ptr, idx_ptr, k, cap,
    stride_xb: tl.int64, stride_ob: tl.int64, n_elements: tl.int64, n_progs,
    BLOCK: tl.constexpr,
):
    """Writes the exact top-k of a failed row into its buffer: every element above the k-th
    largest key, and as many elements equal to it as are still needed."""
    pid = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)
    if _passed(counts_ptr, row, k, cap):
        return
    ws = ws_ptr + row * WS_SIZE
    kth = tl.load(ws)
    ties_needed = k - tl.load(ws + 1)
    for start in range(pid.to(tl.int64) * BLOCK, n_elements, n_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < n_elements
        x = tl.load(x_ptr + row * stride_xb + offs, mask=valid, other=0.0)
        key = _ordered_key(x)
        gt = valid & (key > kth)
        eq = (valid & (key == kth)).to(tl.int32)
        n_gt = tl.sum(gt.to(tl.int32), axis=0)
        n_eq = tl.sum(eq, axis=0)
        if n_gt + n_eq > 0:   # only the few blocks that hold part of the top-k go further
            ties_before = tl.zeros((), dtype=tl.int64)
            if n_eq > 0:
                ties_before = tl.atomic_add(ws + 7, n_eq.to(tl.int64))
            take = gt | ((eq == 1) & (ties_before + tl.cumsum(eq, axis=0) <= ties_needed))
            take_i = take.to(tl.int32)
            slot = (tl.atomic_add(ws + 6, tl.sum(take_i, axis=0).to(tl.int64))
                    + tl.cumsum(take_i, axis=0) - 1)
            dst = row * stride_ob + slot
            tl.store(vals_ptr + dst, x, mask=take)
            tl.store(idx_ptr + dst, offs.to(idx_ptr.dtype.element_ty), mask=take)


# ------------------------------------------------------------------------------- stream

@triton.jit
def _stream_tie_index_kernel(
    vals_ptr, pos_ptr, tau_ptr, t_ptr, thr_idx_ptr, n_samples,
    S_PAD: tl.constexpr,
):
    """_tie_index_small_kernel with a rank t per row: rows of different lengths see
    different numbers of sampled columns, so their t differ."""
    row = tl.program_id(axis=0).to(tl.int64)
    j = tl.arange(0, S_PAD)
    m = j < n_samples
    tau = tl.load(tau_ptr + row).to(tl.float32)
    v = tl.load(vals_ptr + row * n_samples + j, mask=m, other=-float('inf')).to(tl.float32)
    r = tl.load(t_ptr + row).to(tl.int32) - tl.sum((v > tau).to(tl.int32))
    eq = ((v == tau) & m).to(tl.int32)
    hit = (eq == 1) & (tl.cumsum(eq, axis=0) == r)
    p = tl.load(pos_ptr + j, mask=m, other=0)
    tl.store(thr_idx_ptr + row, tl.max(tl.where(hit, p, -1), axis=0))


@triton.jit(do_not_specialize=['width', 'col0', 'n_cols', 'cap'])
def _stream_filter_kernel(
    x_ptr, len_ptr, thresholds_ptr, thr_idx_ptr, count_ptr, vals_ptr, idx_ptr,
    stride_xb: tl.int64, width, col0, n_cols, cap,
    PER_ROW: tl.constexpr, HAS_LEN: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    """The filter pass over one chunk of scores, columns col0 .. col0 + width - 1 of every row.
    The test is that of _passes with the tie-break. PER_ROW: every row has its own threshold
    element, counter and buffer row of cap slots, and the index is the column. Otherwise one
    threshold element, one counter and one buffer for all rows, and the index is the flat
    position row * n_cols + column. The counters run over all chunks of a pass."""
    pid_chunk = tl.program_id(axis=0)
    row = tl.program_id(axis=1).to(tl.int64)

    offsets = pid_chunk.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    read_mask = offsets < width
    cols = col0 + offsets
    if HAS_LEN:
        read_mask = read_mask & (cols < tl.load(len_ptr + row))
    x = tl.load(x_ptr + row * stride_xb + offsets, mask=read_mask, other=-float('inf'))

    if PER_ROW:
        thresh = tl.load(thresholds_ptr + row)
        thr_ptr = thr_idx_ptr + row
        cnt_ptr = count_ptr + row
        buf = row * cap
        index = cols
    else:
        thresh = tl.load(thresholds_ptr)
        thr_ptr = thr_idx_ptr
        cnt_ptr = count_ptr
        buf = row * 0
        index = row * n_cols + cols

    pass_mask = _passes(x, thresh, thr_ptr, index, True) & read_mask
    pass_int = pass_mask.to(tl.int32)
    n_pass = tl.sum(pass_int)

    if n_pass > 0:
        global_offset = tl.atomic_add(cnt_ptr, n_pass.to(count_ptr.dtype.element_ty))
        write_idx = global_offset.to(tl.int64) + (tl.cumsum(pass_int) - 1).to(tl.int64)
        write_mask = pass_mask & (write_idx < cap)
        tl.store(vals_ptr + buf + write_idx, x, mask=write_mask)
        tl.store(idx_ptr + buf + write_idx, index.to(idx_ptr.dtype.element_ty),
                 mask=write_mask)
