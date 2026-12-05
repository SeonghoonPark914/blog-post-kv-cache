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

Generating “The cat sat on” repeats earlier work. Could we reuse it?

## 2. Cache the keys and values, not the whole past

**KV Cache** retains K/V vectors **at every layer**. After prompt *prefill*, each decode step processes only the next input token, appends its K/V, and attends to stored K/V.

It avoids repeated token processing—not attention over past tokens, and not by storing attention matrices.

**Figure 1:** Follow GPU computation and cached K/V reads and writes.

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

A cached token's K/V is computed once, kept resident, and read by later queries. Figure 2 tracks this **memory lifetime**, not bandwidth.

Interactive Figure 2: Abstract saved-work units versus K/V memory residency, measured in slot-steps.

## 4. Can we remember less?

With four query heads, the lecture's **MHA → GQA → MQA** progression uses four, two, or one KV head. MQA can quarter raw KV storage, but changes the model architecture.

**KV quantization** reduces bytes per value (e.g., INT8 instead of FP16), with scaling and numerical overhead. Our GPU experiment compares no cache against FP16 cache; it tests neither GQA nor INT8 methods such as [KIVI](https://proceedings.mlr.press/v235/liu24bz.html).

**Head sharing reduces vectors; quantization reduces bytes per vector.**

![Colab storyboard: MHA and GQA head layout, the prompt, decoding, and cache storage](KV_Cache_Blog_Style_Preview.svg)

Figure 3. Structural comparison (not a speed measurement).

## 5. Test the trade-off yourself

Explore the architecture, head sharing, precision, and theoretical cache size here. The accompanying Colab notebook measures actual PyTorch decoding.

Interactive Explorer: Change layers, KV heads, precision and sequence length to see how KV storage changes.

**GPU Experiment — latency versus retained K/V memory.** A companion [Colab GPU experiment](https://colab.research.google.com/github/SeonghoonPark914/blog-post-kv-cache/blob/main/KV_Cache_GPU_Experiment.ipynb) holds architecture, model weights, prompt, and continuation fixed while varying the number of generated predictions. It records synchronized CUDA latency and persistent K/V bytes, then exports `gpu_benchmark.json`.

**Measured on Tesla T4 (FP16; 4 layers, width 256, batch 1, prompt 128):** The prompt alone occupies **0.500 MiB** of K/V. From 8 to 64 predictions, **time saved** increased from **4.36 to 121.02 ms**, while **retained cache** rose from **0.527 to 0.746 MiB** (4 KiB per stored token). Reusing history becomes more beneficial over longer continuations. Time saved covers a **whole response**; retained memory is a **snapshot**, not a comparable time cost. Both graphs use [GPU measurements](gpu_benchmark.json). This experiment does **not** test memory pressure or bandwidth limits.

The focused question is: **how much redundant work can we avoid by keeping K/V in memory?** The toy model uses forced continuation tokens to compare computations rather than generated language quality.

## 6. What did we actually buy?

Think back to the cache files on a crowded laptop. They save work by occupying space that could serve something else. KV Cache makes the same bargain inside a GPU. Our T4 results show why it helps: a growing continuation can reuse past K/V instead of recomputing them. But that history also stays resident, grows token by token, and must be read again.

We measured the benefit and storage footprint for one short sequence—not for much longer contexts or crowded GPUs. **So when does remembering stop paying off?** Could repeatedly reading an expanding cache eventually limit the speedup gained from avoiding recomputation?

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”