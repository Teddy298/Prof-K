"""Select the top-k of x @ W^T without storing it, against storing it and calling torch.topk.
Write one CSV row per method: latency and peak extra GPU memory."""
import argparse
import csv
import statistics
import sys

import torch
import triton

from profk import stream_topk, stream_topk_global


def latency_ms(operation, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def peak_mb(operation):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    operation()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - before) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096, help="rows of x, e.g. tokens")
    parser.add_argument("--cols", type=int, default=1 << 16, help="rows of W, e.g. latents")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--k", type=int, default=64, help="per row; k * rows for --select all")
    parser.add_argument("--select", choices=["rows", "all"], default="rows")
    parser.add_argument("--chunk", type=int, default=8192, help="columns per chunk")
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not 1 <= args.k <= args.cols or min(args.rows, args.dim, args.chunk) < 1:
        parser.error("sizes must be positive and k at most --cols")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    x = torch.randn(args.rows, args.dim, device="cuda")
    w = torch.randn(args.cols, args.dim, device="cuda") / args.dim ** 0.5

    def score(rows, cols):
        return (x if rows is None else x[rows]) @ w[cols].T

    def score_at(rows, cols):
        return (x[rows] * w[cols]).sum(1)

    if args.select == "rows":
        k = args.k
        operations = {
            "stream": lambda: stream_topk(score, args.rows, args.cols, k, eps=args.eps,
                                          chunk_cols=args.chunk, sorted=False),
            "torch": lambda: torch.topk(x @ w.T, k, dim=1, sorted=False),
        }
    else:
        k = args.k * args.rows
        operations = {
            "stream": lambda: stream_topk_global(score, score_at, args.rows, args.cols, k,
                                                 eps=args.eps, chunk_cols=args.chunk,
                                                 sample_cost=args.dim / 50, sorted=False),
            "torch": lambda: torch.topk((x @ w.T).flatten(), k, sorted=False),
        }

    # the two must select the same positions; the reference uses the chunked product of the
    # stream, since cuBLAS rounds the full product differently
    full = torch.cat([x @ w[c0:c0 + args.chunk].T for c0 in range(0, args.cols, args.chunk)], 1)
    if args.select == "rows":
        expected = torch.topk(full, k, dim=1).indices.sort(dim=1).values
        got = operations["stream"]()[1].sort(dim=1).values
    else:
        expected = torch.topk(full.flatten(), k).indices.sort().values
        got = operations["stream"]()[1].sort().values
    del full
    if not torch.equal(got, expected):
        raise RuntimeError("the streamed selection differs from torch.topk")

    times = {name: [] for name in operations}
    for trial in range(args.trials):
        order = list(operations)
        if trial % 2:
            order.reverse()
        for name in order:
            operations[name]()
            torch.cuda.synchronize()
            times[name].append(latency_ms(operations[name], args.iterations))

    writer = csv.DictWriter(sys.stdout, fieldnames=[
        "method", "select", "rows", "cols", "dim", "k", "chunk", "eps", "ms", "peak_mb", "gpu",
        "torch_version", "triton_version", "trials", "iterations", "seed"])
    writer.writeheader()
    for name, operation in operations.items():
        writer.writerow(dict(
            method=name, select=args.select, rows=args.rows, cols=args.cols, dim=args.dim, k=k,
            chunk=args.chunk, eps=args.eps, ms=round(statistics.median(times[name]), 3),
            peak_mb=round(peak_mb(operation), 1), gpu=torch.cuda.get_device_name(),
            torch_version=torch.__version__, triton_version=triton.__version__,
            trials=args.trials, iterations=args.iterations, seed=args.seed))


if __name__ == "__main__":
    main()
