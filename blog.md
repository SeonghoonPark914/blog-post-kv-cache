# The KV Cache Paradox: Trading Memory for Speed

*How LLMs avoid redundant computation—and why memory becomes the next bottleneck.*

The 2017 Transformer made scaling AI remarkably effective. As increasingly capable models became everyday tools, however, their inference costs exposed a new constraint: hardware. Sam Altman observed that “the cost of AI will converge to the cost of energy.” That shift—from capability alone to efficiency—motivated my choice of **KV Cache** from our *Principles of Deep Learning* course. It speeds up generation by remembering intermediate results, but remembering itself consumes memory. **When is that trade worthwhile?**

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

**Interactive Figure 1:** SVG animation contrasts full-prefix recomputation with layer-wise K/V caching and HBM reads.

The lecture compares per-step compute for width *D* and context length *N*:

| Decode strategy | Approximate computation per new token |
| --- | --- |
| Rerun the full prefix | \(O(ND^2 + N^2D)\) |
| Reuse a KV cache | \(O(D^2 + ND)\) |

Less arithmetic does not guarantee proportional latency savings; memory traffic and implementation matter.

## 3. The paradox: memory becomes the bill

Stored results occupy memory. Approximately:

$$
M_{KV}=2\,B\,L\,N\,H_{KV}\,d_h\,s \quad \text{bytes},
$$

Here B is batch size, L layers, N stored positions, HKV KV heads, dh head width, and s bytes/value; 2 counts K and V.

Cache occupancy grows with context and concurrent requests. Each decode step must also **read** past K/V, potentially creating a bandwidth bottleneck.

So what does one additional token **save in computation** while it remains **resident in memory**?

**Interactive Figure 2:** Saved token-forwards versus the number of cache slot-steps over time, an illustrative—not physical—cost metric.

## 4. Can we remember less?

The lecture's **MHA → GQA → MQA** progression reduces KV head count. With four query heads, GQA can share two KV heads; MQA uses one. Holding other dimensions fixed, one instead of four KV heads quarters raw cache storage. Unlike a runtime toggle, this changes the model architecture.

Beyond lecture, **KV quantization** reduces bytes per stored value. Our toy notebook stores INT8 K/V with FP32 scales: less storage, but numerical error and dequantization overhead. It does not reproduce more advanced methods such as [KIVI](https://proceedings.mlr.press/v235/liu24bz.html).

**GQA changes how many KV vectors exist; quantization changes how each is represented.**

![Colab storyboard: MHA and GQA head layout, the prompt, decoding, and cache storage](KV_Cache_Blog_Style_Preview.svg)

Figure 3. Structural comparison (not a speed measurement).

## 5. Test the trade-off yourself

Explore the architecture, head sharing, precision, and theoretical cache size here. The accompanying Colab notebook measures actual PyTorch decoding.

**Interactive Explorer:** Adjust layers, sequence length, KV heads, and precision to update the diagram and storage estimate. The linked Colab notebook measures actual latency.

![Measured toy Transformer CPU results: as prompt length and tokens generated increase, KV cache speedup and cache memory both grow.](kv_cache_measured_tradeoff.svg)

**Figure 4 · Measured trade-off (CPU).** With a 128-token prompt and 64 predictions, caching changed total latency from **210.1 to 39.4 ms (5.34×)** while retaining **0.373 MiB** of K/V. This raises a hypothesis, not yet a GPU result: at high concurrency, retaining and reading caches could limit throughput even if one request becomes faster.

In Colab, compare no cache vs FP cache (same weights and logits), GQA head counts (memory), and FP vs INT8 (memory, error, latency).

The model is randomly initialized; forced tokens isolate the mechanisms, **not text quality**. Tiny-model Python overhead may dominate timings.

## 6. What did we actually buy?

Caching replaces redundant computation with persistent K/V storage and reads. GQA and quantization reduce that memory cost, with their own compromises.

**Efficient inference chooses which resource to spend; it does not make work free.** Could faster single-user decoding eventually reduce the number of concurrent users that fit in GPU memory? That is the next experiment.

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”