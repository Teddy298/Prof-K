<h1 align="center">Prof-K</h1>
<p align="center"><strong>Probabilistic One-Pass Filtering for Efficient Top-k Selection</strong></p>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.9 or newer" src="https://img.shields.io/badge/Python-3.9%2B-38698C?style=flat-square"></a>
  <a href="pyproject.toml"><img alt="PyTorch 2.4 or newer" src="https://img.shields.io/badge/PyTorch-2.4%2B-A34B30?style=flat-square"></a>
  <a href="src/profk/kernels.py"><img alt="Triton kernels" src="https://img.shields.io/badge/Kernels-Triton-625499?style=flat-square"></a>
</p>

<p align="center">
  <img width="610" src="docs/assets/fast_top-k_teaser.png" alt="Three views of the same scores show the true top-k boundary, a threshold estimated from a random sample, and the candidates kept by the threshold filter.">
</p>

<p align="center">
  <a href="#installation"><strong>Installation</strong></a> ·
  <a href="#quick-start"><strong>Quick start</strong></a> ·
  <a href="#how-it-works"><strong>How it works</strong></a> ·
  <a href="#streaming-scores"><strong>Streaming</strong></a> ·
  <a href="#prof-k-in-action"><strong>Results</strong></a> ·
  <a href="#benchmarks"><strong>Benchmarks</strong></a>
</p>

Prof-K finds the largest values along the last dimension of a GPU tensor. A small random sample sets a threshold. A Triton kernel streams through the input once and writes the scores that pass into a compact buffer. PyTorch selects the final top-k from that buffer.

**On a DGX H100, Prof-K selected the largest 16,384 of 2³⁰ FP32 scores in 1.7 ms in exact mode.** RadiK took 5.4 ms and `torch.topk` took 25.0 ms. [See the benchmark](#benchmarks)

## Installation

Use Linux with an NVIDIA GPU and CUDA-enabled PyTorch. Clone the repository and install the package.

```bash
git clone https://github.com/Teddy298/Prof-K.git
cd Prof-K
python -m pip install .
```

## Quick start

```python
import torch
from profk import prof_topk

scores = torch.randn(2**24, device="cuda")
values, indices = prof_topk(scores, k=1024, approx=False)

assert torch.equal(values, torch.topk(scores, 1024).values)
assert torch.equal(scores[indices], values)
```

Use `approx=False` for a result that is always exact. Each row is checked on the GPU, and a row that fails is finished there with a radix select, so the call never waits on the CPU. The default, `approx=True`, returns after one unchecked attempt. Inputs can be FP32, FP16 or BF16. For a batch shaped `[batch, heads, scores]`, the outputs are both shaped `[batch, heads, k]`, with int64 indices.

Both modes work inside CUDA graphs and under `torch.compile`, including `fullgraph=True` and `mode="reduce-overhead"`. Gradients flow to the selected values, as with `torch.topk`.

Calls on small inputs, up to a few million scores, are limited by kernel launches rather than by the GPU. Capturing them in a CUDA graph, or compiling with `mode="reduce-overhead"`, made them up to 3 times faster in our tests.

## How it works

1) A uniform sample of `S` out of `N` scores contains `S × k / N` of the true top `k` on average. Prof-K picks a threshold a little farther down the sample ranking, so the filter is unlikely to discard a top score.
2) Prof-K chooses the sample rank and buffer size together. For distinct scores sampled without replacement, **all top `k` survive and all candidates fit** with probability at least 1-ε.
3) A Triton kernel counts candidates as it collects them in one pass. If at least `k` pass and all fit, no discarded score can beat the `k`-th largest candidate. Exact mode then returns `torch.topk` on the buffer. Otherwise the GPU finds the exact top `k` of that row with a radix select.

[The `prof_topk` function](src/profk/core.py#L355) · [GPU kernels in Triton](src/profk/kernels.py)

<details>
<summary><strong>Prof-K settings</strong></summary>

| Option | What it does |
| --- | --- |
| `sorted=False` | Skip sorting if you only need the top values and their indices. By default, the largest value comes first. |
| `eps=1e-3` | Sets the target probability that the first pass keeps fewer than `k` candidates or overflows the buffer. The default target is 0.1%. |
| `sync=False` | In exact mode, the check and the fallback stay on the GPU. Set `True` to check on the CPU and retry with a fresh sample instead, which is slightly faster for eager calls on small inputs. |
| `tie_break='auto'` | On a retry with `sync=True`, the filter favors earlier positions when scores tie at the cutoff. Set `True` to do this on the first pass too, which helps inputs with many tied scores. |
| `path='auto'` | Prof-K chooses whether to save each candidate’s value immediately or save its index and fetch the value later. It reuses that choice for similar inputs. |

The GPU can sample the same position more than once. For batched inputs, `prof_topk` divides `eps` across the score vectors in the batch.

If your input length and `k` stay the same across calls, you can compute the settings once and reuse them. Install SciPy support with `python -m pip install ".[exact]"`, then create a single `ProfTopK(N, k, B=rows, approx=False)` instance. [How the settings are calculated](src/profk/params.py)

</details>

## Streaming scores

Prof-K fixes its threshold and buffer size before it reads the scores. It can therefore select from scores that are computed a block at a time and never stored, such as the output of a large matrix product. Pass a function that returns a block of scores.

```python
import torch
from profk import stream_topk

x = torch.randn(4096, 768, device="cuda")     # tokens
w = torch.randn(65536, 768, device="cuda")    # dictionary

def score(rows, cols):
    return (x if rows is None else x[rows]) @ w[cols].T

values, indices = stream_topk(score, 4096, 65536, k=64)
```

`rows` is `None` for every row or a tensor of row indices, and `cols` is a slice or a tensor of column indices. The pass holds one block of scores and the buffer, not the whole 4096 × 65536 matrix. The result is exact: a row that fails the check is scored again and selected without the filter. Ties are broken by index, so many tied scores, such as zeros after a ReLU, do not overflow the buffer.

`stream_topk_global` selects the top `k` of all scores together, as BatchTopK does. It also needs the scores at single positions, for its sample. With `lengths`, the rows of `stream_topk` can have different lengths, as in causal attention. If you write your own scoring kernel, `RowStream` and `GlobalStream` expose the threshold and the buffer, so the kernel can filter the scores as it computes them. [The streaming module](src/profk/stream.py)

## Prof-K in action

The paper reports these results on an NVIDIA H100.

- <strong><img align="absmiddle" src="docs/assets/highlights/sae-speedup.svg" alt="Up to 2.18× faster sparse autoencoder training steps."></strong> On GPT-2 XL activations, the BatchTopK encoder used Prof-K to select candidates as it computed scores, replacing a `torch.topk` merge across chunks.

- <strong><img align="absmiddle" src="docs/assets/highlights/attention-speedup.svg" alt="Up to 1.75× faster sparse-attention indexing."></strong> DeepSeek-V3.2’s indexer selected keys as it scored them. At one million keys and 8,192 queries, that cut extra GPU memory from <strong><img align="absmiddle" src="docs/assets/highlights/attention-memory.svg" alt="32.44 GiB to 0.96 GiB"></strong>.

- <strong><img align="absmiddle" src="docs/assets/highlights/gradient-speedup.svg" alt="1.38× faster GPT-2 XL fine-tuning steps"></strong> with gradient sparsification. Step time fell from <strong><img align="absmiddle" src="docs/assets/highlights/gradient-step-time.svg" alt="172 to 125 ms"></strong>, and Prof-K kept exactly the same top 0.1% of gradient entries as `torch.topk` at every step.

## Benchmarks

![Latency in milliseconds versus input length for Prof-K, torch.topk and RadiK on a DGX H100 and an RTX 3060 Laptop.](docs/assets/latency_vs_N.png)

**Top-k latency.** Time to select the largest 16,384 values from an FP32 vector, with sorted output. The panels show a DGX H100 (left) and an RTX 3060 Laptop (right). Prof-K runs in exact mode with ε = 0.001. Error bars show one standard deviation across trials.

<details>
<summary><strong>Auxiliary memory on H100</strong></summary>

![Peak auxiliary GPU memory in MB for five methods at k = 1,024 on a DGX H100.](docs/assets/memory_bars.png)

The bars show peak additional memory on the DGX H100 at k = 1,024. The dotted line marks the size of the FP32 input. RadiK and Dr. Top-k cannot run at N = 2³¹.

</details>

<details>
<summary><strong>Run a benchmark on your GPU</strong></summary>

Compare Prof-K in exact mode with `torch.topk` and save the timings to CSV.

```bash
python benchmarks/latency.py > latency.csv
```

For a smaller sweep, specify the input sizes as powers of two.

```bash
python benchmarks/latency.py --powers 20 22 24 > latency.csv
```

With Matplotlib installed, render your results with `python benchmarks/plot.py latency.csv latency.png`.

Compare the streamed selection with storing `x @ w.T` and calling `torch.topk`. Use `--select all` for the top `k` of all scores.

```bash
python benchmarks/stream.py > stream.csv
```

</details>

<details>
<summary><strong>Run the GPU test suite</strong></summary>

```bash
python -m pip install ".[test]"
python -m pytest tests -q
```

The tests compare against PyTorch across both filter paths, ties, batched inputs and low-precision tensors. They also cover the fallback on the GPU, CUDA graph capture, `torch.compile`, gradients and the streamed selection. [Test suite](tests)

</details>
