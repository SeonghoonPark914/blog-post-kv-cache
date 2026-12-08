# The KV Cache Paradox: Trading Memory for Speed

*How remembering past tokens speeds decoding—and what that memory costs.*

As language models grow, lightweight and efficient inference matters more than ever. Sam Altman observed that “the cost of AI will converge to the cost of energy.” In *Principles of Deep Learning*, we learned that **KV Cache** saves repeated computation by storing past keys and values in GPU memory, while GQA shrinks that footprint. **If shrinking the KV cache saves memory, does it also accelerate inference—or enable more concurrent requests?**

Source: [OpenAI, *Electrons Are Destiny* (2025)](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman.

## 1. Why does the past get recomputed?

A causal Transformer maps each token to a query (Q), key (K), and value (V). The newest query compares itself with past keys and mixes their values:

$$
y_t = \operatorname{softmax}\!\left(\frac{q_t K_{\le t}^{\top}}{\sqrt{d_k}}\right)V_{\le t}.
$$

Causal masking prevents past positions from seeing the future. Their K/V vectors therefore remain valid when a token is appended. A naïve decoder nevertheless reruns the entire prefix.

Generating “The cat sat on” repeats earlier work. Could we reuse it?

Autoregressive decoding repeatedly extends the same prefix. Without retained attention inputs, a straightforward decoder processes that growing sequence again whenever it predicts another token. But causal masking means an earlier position never depended on tokens that arrived later. Its keys and values remain valid when the latest position asks a new attention question. This is why caching them can be exact for the same model and sequence, rather than an approximation that sacrifices attention accuracy.

## 2. Cache the keys and values, not the whole past

**KV Cache** retains K/V vectors **at every layer**. After prompt *prefill*, each decode step processes only the next input token, appends its K/V, and attends to stored K/V.

Recomputation disappears; attention over past tokens remains.

The two phases make this clearer. During **prefill**, the model processes the prompt and builds K/V at every attention layer. During **decode**, the new token receives fresh Q, K, and V projections. Its query still attends to earlier positions, but their K/V come from GPU high-bandwidth memory (HBM), not from running the previous tokens through the model again. The current token's new K/V is appended for later steps. What persists is the attention history, **not** the attention matrices or a complete copy of every intermediate activation.

**Figure 1:** Compare “on → the” and “the → mat.” The uncached path rebuilds K/V for each prefix token before computing attention and logits; the cached path reuses earlier K/V, completes first, and waits. Animation timing, predictions, and token-forward units are illustrative—not measured GPU traces.

The lecture compares per-step compute for width *D* and context length *N*:

| Decode strategy | Approximate computation per new token |
| --- | --- |
| Rerun the full prefix | $O(ND^2 + N^2D)$ |
| Reuse a KV cache | $O(D^2 + ND)$ |

Actual latency also depends on memory traffic.

## 3. The paradox: memory becomes the bill

Stored results occupy memory. Approximately:

$$
M_{KV}=2\,B\,L\,N\,H_{KV}\,d_h\,s \quad \text{bytes},
$$

Here B is batch size, L layers, N stored positions, HKV KV heads, dh head width, and s bytes/value; 2 counts K and V.

Each factor has an operational meaning. If the sequence length or the number of simultaneous contexts doubles, the total retained K/V approximately doubles when the model architecture is fixed. Model weights can be shared across requests, but individual conversations cannot share their distinct token histories. Consequently, a cache that looks small for a single short response can become expensive when many conversations remain active at once.

Figure 2 illustrates **memory residency**, not measured bandwidth.

For perspective, our four-layer FP16 toy model with four KV heads of dimension 64 stores **4 KiB for each cached token**. Its 128-token prompt already occupies 0.5 MiB before generation continues. There are also two different hardware costs: **capacity** is the space needed to retain those vectors, while **bandwidth** is the rate at which later queries can read them. Figure 2 visualizes storage over time using abstract slot-steps, not actual HBM traffic or GPU timing.

Interactive Figure 2: Abstract saved-work units versus K/V memory residency, measured in slot-steps.

## 4. Can we remember less?

**Why does shrinking matter?** The lecture's final slide gives a real example: LLaMA 2 70B has 80 layers, 64 query heads, but only 8 KV heads. At 4,096 tokens, sharing reduces its FP16 KV cache from roughly **10.7 GB to 1.3 GB**—an eightfold saving. Without sharing, a batch of 16 contexts would need more cache memory than the model's 140 GB of weights.

**GQA** shares K/V among query heads; **MQA** uses one KV head. Quantization reduces bytes per value. Our GPU experiment tests head sharing, not quantization.

Head sharing keeps the number of queries high while reducing the stored KV heads. In the lecture's LLaMA 2 example, 64 query heads share eight KV heads, requiring roughly one-eighth as many KV entries as a comparable full-head design. But changing the attention architecture can affect model quality; it is not lossless compression of unchanged weights. Quantization instead reduces bytes per entry, with separate numerical and implementation trade-offs.

## 5. Shrinking the cache across requests

Can GQA and MQA reduce KV storage as concurrent contexts increase? Explore the formula, then test on a GPU.

The lecture explains why GQA reduces cache size, but not whether that makes inference proportionally faster. **That became our question.** In the explorer, increasing batch size raises theoretical K/V storage and decreasing KV heads lowers it. The explorer tests this storage relationship, **not** GPU execution or serving throughput. The second question requires measurement.

**Interactive Explorer:** Change batch size and KV heads to estimate storage from the formula.

For an empirical comparison, we ran a **Tesla T4** toy Transformer with four layers, width 256, and four query heads. We varied KV heads between **4 (MHA), 2 (GQA), and 1 (MQA)** and batched contexts between 1, 4, and 16. Each condition used FP16, a 128-token prompt, and 16 fixed predictions; the reported rate derives from the median of five synchronized runs after warm-up. Because tokens were forced, this test isolates inference mechanics rather than text generation quality.

**Measured T4 GPU experiment:** [MHA/GQA/MQA × batches](https://colab.research.google.com/github/SeonghoonPark914/blog-post-kv-cache/blob/main/KV_Cache_GQA_GPU_Experiment.ipynb) measured FP16 toy models at B=1,4,16. Our question: **if sharing heads saves memory, does it also speed inference?** At **B=16**, persistent K/V was **8.94 / 4.47 / 2.23 MiB**, but aggregate prediction rates were **5,729 / 5,457 / 5,878 predictions/s**. Storage fell 2–4× without a comparable, consistent speed gain.

This result is narrower than a general claim about GQA performance. Each head configuration changes the model architecture and randomly initialized projections, while the toy implementation repeats K/V heads instead of using an optimized serving kernel. The aggregate prediction rate includes prefill, not just decoding. Smaller K/V tensors did **not** translate into proportionally faster runs, but these measurements cannot establish equal model quality, production throughput, or which configuration is universally fastest. [GPU results](gqa_gpu_benchmark.json) are measured; model quality and serving capacity are not.

**Lecture example:** LLaMA 2 70B at 4,096 tokens requires ~**10.7 GB** without sharing, ~**1.3 GB** with GQA; for 16 contexts, ~**172 / 21 GB**, calculated. [Earlier measured No Cache comparison](gpu_benchmark.json) demonstrated the single-response speedup.

## 6. Where does the benefit go?

**KV Cache saves computation; head sharing saves memory—not necessarily time.** We went beyond the lecture's storage formula by measuring both K/V bytes and GPU prediction rate. With fewer heads, the cache shrank predictably, yet our toy models were not consistently faster. Smaller tensors alone do not guarantee lower latency.

**So where might the saved memory matter most?** Perhaps it can accommodate more active conversations rather than accelerating one response. Could a quality-matched, optimized GQA model turn that headroom into higher serving throughput without raising latency? Our experiment cannot answer that, but shows why *memory efficiency* and *speed* must be tested separately.

## References

1. Namhoon Lee. *Principles of Deep Learning: Transformers*, POSTECH, Fall 2026, slides 8, 15, 35, 38–40, and 50.
2. Joshua Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/). EMNLP.
3. Noam Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
4. Zirui Liu et al. (2024). [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://proceedings.mlr.press/v235/liu24bz.html). ICML.
5. Woosuk Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023.
6. OpenAI (2025). [Electrons Are Destiny](https://cdn.openai.com/global-affairs/openai-us-infrastructure-blueprint-sep-2025.pdf), quoting Sam Altman: “The cost of AI will converge to the cost of energy.”