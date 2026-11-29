"""Compare exact, unsorted top-k on a single GPU. Write one CSV row per size."""
import argparse
import csv
import statistics
import sys

import torch
import triton

from profk import prof_topk


def latency_ms(operation, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def benchmark(n, args):
    x = torch.empty(n, device="cuda", dtype=torch.float32)
    operations = {
        "profk": lambda: prof_topk(x, args.k, approx=False, sorted=False, eps=args.eps),
        "torch": lambda: torch.topk(x, args.k, sorted=False),
    }
    times = {name: [] for name in operations}
    for trial in range(args.trials):
        torch.manual_seed(args.seed + trial)
        x.normal_()
        values, indices = operations["profk"]()
        reference = operations["torch"]().values
        if not (torch.equal(values.sort().values, reference.sort().values)
                and torch.equal(x[indices], values)
                and indices.unique().numel() == args.k):
            raise RuntimeError(f"top-k mismatch at N={n}, trial={trial}")
        order = list(operations)
        if trial % 2:
            order.reverse()
        for name in order:
            operations[name]()
            torch.cuda.synchronize()
            times[name].append(latency_ms(operations[name], args.iterations))
    prof_ms = statistics.median(times["profk"])
    torch_ms = statistics.median(times["torch"])
    return dict(n=n, k=args.k, eps=args.eps, profk_ms=round(prof_ms, 5),
                torch_ms=round(torch_ms, 5), speedup=round(torch_ms / prof_ms, 3),
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                triton_version=triton.__version__, cuda=torch.version.cuda,
                dtype="float32", mode="exact", sorted=False, trials=args.trials,
                iterations=args.iterations, seed=args.seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--powers", type=int, nargs="+", default=[18, 20, 22, 24, 26, 28],
                        help="input sizes as powers of two")
    parser.add_argument("--k", type=int, default=1024)
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if min(args.powers) < 0 or not 1 <= args.k <= 2 ** min(args.powers):
        parser.error("all sizes must be positive integers at least as large as k")
    if min(args.trials, args.iterations) < 1 or not 0 < args.eps < 1:
        parser.error("trials and iterations must be positive and eps must be in (0, 1)")
    if not torch.cuda.is_available():
        parser.error("the benchmark requires a CUDA GPU")
    writer = None
    for power in args.powers:
        row = benchmark(2 ** power, args)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
