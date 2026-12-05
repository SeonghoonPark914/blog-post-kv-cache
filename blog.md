# The KV Cache Paradox: Trading Memory for Speed

*How remembering past tokens speeds decoding—and what that memory costs.*

Ever deleted **cache files** to free laptop storage? A cache saves work, but occupies space. Sam Altman observed that “the cost of AI will converge to the cost of energy.” In *Principles of Deep Learning*, we studied **KV Cache**: an LLM stores past attention keys and values in GPU memory to avoid recomputation, while GQA can shrink that storage. **Is this a free shortcut—or a trade of computation for memory?**

Source: [OpenAI, *Electrons Are Destiny* (2025)](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman.

## 1. Why does the past get recomputed?

A causal Transformer maps each token to a query (Q), key (K), and value (V). The newest query compares itself with past keys and mixes their values:

$$
y_t = \operatorname{softmax}\!\left(\frac{q_t K_{\le t}^{\top}}{\sqrt{d_k}}\right)V_{\le t}.
$$

Causal masking prevents past positions from seeing the future. Their K/V vectors therefore remain valid when a token is appended. A naïve decoder nevertheless reruns the entire prefix.

Generating “The cat sat on” repeatedly processes overlapping prefixes. Could we reuse what is unchanged?

## 2. Cache the keys and values, not the whole past

**KV Cache** retains K/V vectors **at every layer**. After prompt *prefill*, each decode step processes only the next input token, appends its K/V, and attends to stored K/V.

It avoids repeated token processing—not attention over past tokens, and not by storing attention matrices.

**Figure 1:** Trace input, GPU computation, HBM reads, and layer-wise K/V writes. The cached path finishes first and waits for the full-prefix path.

Interactive Figure 1: SVG animation contrasts prefix recomputation with cached K/V reads and writes.

The lecture compares per-step compute for width *D* and context length *N*:

| Decode strategy | Approximate computation per new token |
| --- | --- |
| Rerun the full prefix | $O(ND^2 + N^2D)$ |
| Reuse a KV cache | $O(D^2 + ND)$ |

Less arithmetic does not guarantee proportional latency savings; memory traffic and implementation matter.

## 3. The paradox: memory becomes the bill

Stored results occupy memory. Approximately:

$$
M_{KV}=2\,B\,L\,N\,H_{KV}\,d_h\,s \quad \text{bytes},
$$

Here B is batch size, L layers, N stored positions, HKV KV heads, dh head width, and s bytes/value; 2 counts K and V.

Cache occupancy grows with context and concurrent requests. Think of one token's K/V as having a **lifetime**: computed once, kept resident, then read by later queries. The figure tracks that residency—not memory bandwidth.

So what does one additional token **save in computation** while it remains **resident in memory**?

Interactive Figure 2: Abstract saved-work units versus K/V memory residency, measured in slot-steps.

## 4. Can we remember less?

The lecture's **MHA → GQA → MQA** progression reduces KV head count. With four query heads, GQA can share two KV heads; MQA uses one. Holding other dimensions fixed, one instead of four KV heads quarters raw cache storage. Unlike a runtime toggle, this changes the model architecture.

Beyond lecture, **KV quantization** reduces bytes per stored value. For example, INT8 K/V with FP32 scales saves space but adds rounding error and dequantization work. Our GPU experiment compares only no cache and FP16 cache; it does not test INT8 or reproduce methods such as [KIVI](https://proceedings.mlr.press/v235/liu24bz.html).

**GQA changes how many KV vectors exist; quantization changes how each is represented.**

![Colab storyboard: MHA and GQA head layout, the prompt, decoding, and cache storage](KV_Cache_Blog_Style_Preview.svg)

Figure 3. Structural comparison (not a speed measurement).

## 5. Test the trade-off yourself

Explore the architecture, head sharing, precision, and theoretical cache size here. The accompanying Colab notebook measures actual PyTorch decoding.

Interactive Explorer: Change layers, KV heads, precision and sequence length to see how KV storage changes.

**GPU Experiment — latency versus retained K/V memory.** A companion [Colab GPU experiment](https://colab.research.google.com/github/SeonghoonPark914/blog-post-kv-cache/blob/main/KV_Cache_GPU_Experiment.ipynb) holds architecture, model weights, prompt, and continuation fixed while varying the number of generated predictions. It records synchronized CUDA latency and persistent K/V bytes, then exports `gpu_benchmark.json`.

**Measured on Tesla T4 (FP16; 4 layers, width 256, batch 1, prompt 128):** At 8 predictions, caching saved **4.36 ms** while retaining **0.527 MiB** of K/V; at 64, it saved **121.02 ms** (275.73 → 154.70 ms) with **0.746 MiB**. The prompt accounts for 0.5 MiB; each additional cached token adds 4 KiB in this toy model. Both graphs use the [GPU measurements](gpu_benchmark.json). This experiment does **not** test memory pressure or eviction.

The focused question is: **how much redundant work can we avoid by keeping K/V in memory?** The toy model uses forced continuation tokens to compare computations rather than generated language quality.

## 6. What did we actually buy?

Like cache files on a laptop, stored K/V saves work while occupying memory. On our T4, caching 64 predictions saved **121.02 ms** but retained **0.746 MiB** of K/V. We did not test long-context memory pressure or memory bandwidth.

**When is remembering worth its cost?** As more past tokens accumulate, **could storing and repeatedly reading them eventually outweigh the computation KV Cache saves?**

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”