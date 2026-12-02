# The KV Cache Paradox: Trading Memory for Speed

*How LLMs avoid redundant computation—and why memory becomes the next bottleneck.*

In 2017, *Attention Is All You Need* introduced the Transformer and opened a new paradigm for AI. Since then, the field has pushed relentlessly for better performance, producing ever larger models that are now used as everyday tools. But as model quality improved, the hardware bill became impossible to ignore: inference now depends not only on model intelligence, but also on computation, memory, and bandwidth. That shift is one reason I chose **KV Cache** from the many topics in our *Principles of Deep Learning* course. It sits exactly at the intersection between model quality and systems efficiency. As Sam Altman has argued, **"The cost of AI will converge to the cost of energy."** If that is true, then improving AI is no longer only about making models stronger — it is also about making them cheaper to run. Among the optimization techniques introduced in lecture, KV Cache stood out to me because it speeds up autoregressive decoding by storing intermediate results, creating a clear and intuitive trade-off between memory and computation. But what happens when memory itself becomes the bottleneck?

*Source: Sam Altman, quoted in OpenAI, **Electrons Are Destiny** (2025).*

## 1. Why does the past get recomputed?

In a decoder-only Transformer, each token produces a **query (Q)**, **key (K)**, and **value (V)**. A query compares itself with keys, then mixes the corresponding values. For the newest token at position $t$:

$$
y_t = \operatorname{softmax}\!\left(\frac{q_t K_{\le t}^{\top}}{\sqrt{d_k}}\right)V_{\le t}.
$$

The crucial detail is **causal attention**: an earlier token cannot attend to tokens that have not appeared yet. Consequently, when a new token arrives, the earlier tokens' K and V vectors do not change. Without a cache, a naïve decoding implementation nevertheless reruns the entire growing prefix through the network.

Imagine processing *“The cat sat”*, then *“The cat sat on”*, then *“The cat sat on the.”* Most of those computations overlap. Can we keep the reusable part?

## 2. Cache the keys and values, not the whole past

**KV Cache** stores the K and V vectors of previous tokens **at every Transformer layer**. First, the model processes the prompt in a **prefill** pass. During subsequent **decode** steps, only the newly arriving token needs fresh Transformer computation; its query still attends to **all** previous keys and mixes their values.

The cache does **not** store the full attention matrix, and it does **not** eliminate attention over earlier tokens. It eliminates redundant processing of those earlier tokens.

Figure 1 follows the prefix through a GPU schematic. The left chip recomputes it; the right processes only its newest token, writing K/V to HBM and reading past K/V for attention. The lifetime strip tracks each token's later reads.

**Figure 1 — Interactive (in HTML):** GPU dataflow, layer-wise K/V tiles, arrows, and token lifetime. Each 3-second frame is illustrative work, not GPU time.


For a simplified Transformer of width $D$ and current length $N$, the lecture gives the following per-step costs:

| Decode strategy | Approximate computation per new token |
|---|---|
| Rerun the full prefix | $O(ND^2 + N^2D)$ |
| Reuse a KV cache | $O(D^2 + ND)$ |

That is a substantial reduction in arithmetic. But is *less computation* always the same as *less time*? Not necessarily: kernel launches, memory traffic, and software overhead still matter.

## 3. The paradox: memory becomes the bill

Saving a previous result requires keeping it somewhere. For a KV cache, its persistent storage is approximately

$$
M_{KV}=2\,B\,L\,N\,H_{KV}\,d_h\,s \quad \text{bytes},
$$

where $B$ is batch size, $L$ the number of layers, $N$ the stored sequence length, $H_{KV}$ the number of KV heads, $d_h$ the dimension of each head, and $s$ the bytes per element. The factor **2** counts both **K** and **V**.

This equation exposes the trade-off: cache memory grows **linearly with context length and concurrent requests**. Every decoding step also reads stored K/V data. At sufficiently large scale, memory capacity or bandwidth may limit throughput even after redundant computation has been removed.

The paradox is not a contradiction. **We have exchanged one bottleneck for another.** Here is a question worth asking: if a token saves work now but occupies a cache slot during every later decoding step, what is the cost of remembering it?

**Figure 2 — Interactive (in HTML): The Cost of One More Token.** Change the length of a hypothetical prefix and compare saved token-forward units with cumulative KV residency measured in *slot-steps*. This is a new teaching metric, not a measurement of bytes transferred or physical GPU cost.


## 4. Can we remember less?

The lecture's **MHA → GQA → MQA** progression offers one answer. Standard **multi-head attention (MHA)** gives each query head its own K/V head. **Grouped-query attention (GQA)** lets multiple query heads share a K/V head; **multi-query attention (MQA)** uses just one shared K/V head. With four query heads, moving from four KV heads to one quarters the KV head storage, assuming the other dimensions are fixed. This is an **architectural change**, not a free switch on an unchanged model. [Ainslie et al. (2023)](https://aclanthology.org/2023.emnlp-main.298/) study this trade-off.

A second answer, extending beyond the lecture, is **KV Cache Quantization**. Instead of storing each K/V value in floating point, we can store a lower-precision approximation. Our playground implements **INT8 K/V tensors plus per-token, per-head scales**. Fewer bytes are stored, but quantization introduces numerical error and dequantization overhead. More sophisticated methods, such as [KIVI](https://proceedings.mlr.press/v235/liu24bz.html), make different choices for keys and values; our simple INT8 experiment is **not** a reproduction of KIVI.

These approaches solve different parts of the same memory equation: **GQA reduces the number of KV heads; quantization reduces bytes per stored value.**

![Configuration-aware KV Cache storyboard generated by our Colab notebook](KV_Cache_Blog_Style_Preview.png)

*Figure 3. The Colab storyboard shows changes to head sharing and cache storage. This is structural, not a measured speedup.*

## 5. Test the trade-off yourself

The **in-page visual explorer** lets you change sequence length, layer count, KV head sharing (MHA/GQA/MQA), and cache precision. Each change updates a Transformer-stack sketch, a head-sharing diagram, a storage-format sketch, and the estimated persistent KV storage immediately. The companion **PyTorch toy causal Transformer** in Colab also lets you change model width and run actual forward-pass timing benchmarks. These in-page calculations are analytical estimates, not measured GPU runtimes.

**Colab lab:** [Download the notebook](KV_Cache_Paradox_Blog_Style.ipynb), [open Colab](https://colab.research.google.com/), upload it, and select **Runtime → Run all**.


Try three comparisons: MHA without versus with caching (logits and latency); four versus one KV heads (storage); and GQA FP versus INT8 cache (bytes, error, latency).

Our weights are **randomly initialized** and continuations are held fixed. These are mechanism tests, not text-quality benchmarks. GQA changes the model architecture, so timing bars cannot establish quality. Python overhead may even outweigh savings on a tiny model.

## 6. What did we actually buy?

KV caching is a compelling engineering bargain: **spend memory once to avoid repeating computation**. But as prompts, batches, and model sizes grow, that saved work leaves behind a larger cache to store and read. GQA and quantization reduce this new cost in different ways, each with its own compromises.

The lesson is broader than Transformers: **efficient inference is not about making costs disappear. It is about choosing which cost to pay.**

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.

5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023, §3.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman on the cost of AI and energy.