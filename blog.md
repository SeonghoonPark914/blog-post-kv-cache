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

**Why does shrinking matter?** The lecture's final slide gives a real example: LLaMA 2 70B has 80 layers, 64 query heads, but only 8 KV heads. At 4,096 tokens, sharing reduces its FP16 KV cache from roughly **10.7 GB to 1.3 GB**—an eightfold saving. Without sharing, a batch of 16 contexts would need more cache memory than the model's 140 GB of weights.

**GQA** shares K/V across query heads; **MQA** shares a single KV head. **Quantization** instead stores each value with fewer bits, at some precision and processing cost. Our GPU experiment measures only no cache versus FP16 cache. Explore head sharing below.

## 5. From one response to many

First estimate KV storage across active requests. Then compare measured single-request GPU timing. Only the storage scaling—not serving throughput—is modeled for multiple requests.

Interactive Explorer: Change active requests (1, 4, 16), layers, KV heads, precision and sequence length to estimate total KV storage; this is a formula, not a serving benchmark.

**Single-request GPU experiment (B=1):** The [Colab notebook](https://colab.research.google.com/github/SeonghoonPark914/blog-post-kv-cache/blob/main/KV_Cache_GPU_Experiment.ipynb) holds FP16 weights and a 128-token prompt fixed, varies generated predictions, and records synchronized CUDA latency and retained K/V bytes. It does not vary batch size.

**Measured on Tesla T4 (FP16; 4 layers, width 256, B=1):** From 8 to 64 predictions, **time saved** grew from **4.36 to 121.02 ms**, while retained K/V rose from **0.527 to 0.746 MiB**. This establishes a single-request latency benefit, not serving capacity. **Theoretical bridge:** equal-length requests multiply cache bytes by B. The lecture's 4,096-token LLaMA 2 example implies ~**21 GB** for 16 GQA requests versus ~**172 GB** without head sharing. These are calculations, **not measured throughput**. The graphs use [GPU measurements](gpu_benchmark.json); forced tokens isolate the cache mechanism.

## 6. What did we actually buy?

**KV Cache is not free compression: it saves recomputation by reserving memory for each conversation.** Our T4 measurements demonstrate faster decoding for one request. The lecture's LLaMA 2 example shows the consequence at scale: each additional active context brings its own K/V history. GQA shrinks that footprint, but cannot remove it.

**Our unanswered question is about concurrency:** How many conversations can share a GPU before their accumulated K/V limits throughput? The present experiment cannot answer that; it would require varying the number of active requests and measuring both total throughput and memory usage.

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”