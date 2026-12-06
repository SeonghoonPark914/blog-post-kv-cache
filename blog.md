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

## 5. Shrinking the cache across requests

Can GQA and MQA reduce KV storage as concurrent contexts increase? Explore the formula, then test on a GPU.

**Interactive Explorer:** Change batch size and KV heads to estimate storage from the formula.

**Measured T4 GPU experiment:** [MHA/GQA/MQA × batches](https://colab.research.google.com/github/SeonghoonPark914/blog-post-kv-cache/blob/main/KV_Cache_GQA_GPU_Experiment.ipynb) measured FP16 toy models at B=1,4,16. At **B=16**, persistent K/V was **8.94 / 4.47 / 2.23 MiB** and aggregate prediction rates were **5,729 / 5,457 / 5,878 tokens/s**. Head sharing reliably shrank memory, but gave no consistent speed improvement. [GPU results](gqa_gpu_benchmark.json) are measured; model quality and serving capacity are not.

**Lecture example:** LLaMA 2 70B at 4,096 tokens requires ~**10.7 GB** without sharing, ~**1.3 GB** with GQA; for 16 contexts, ~**172 / 21 GB**, calculated. [Earlier measured No Cache comparison](gpu_benchmark.json) demonstrated the single-response speedup.

## 6. What did we learn?

**KV Cache saves computation; head sharing saves memory.** Our T4 results confirm that reducing KV heads halves or quarters storage, even across batched contexts. Yet throughput did not consistently improve. The lecture's larger-model example explains why this matters: less memory per request can leave room for more conversations.

**The next question:** Can a quality-preserving, optimized GQA model turn that headroom into more concurrent requests without hurting latency? Our toy benchmark cannot establish serving capacity or model quality. Memory efficiency and inference speed must be evaluated separately.

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”