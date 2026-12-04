# CPU benchmark: remembering vs recomputing

This is a small controlled experiment based on the same `ToyCausalLM` implemented in `KV_Cache_Paradox_Blog_Style.ipynb`.

- PyTorch 2.10.0+cpu, FP32, CPU (1 thread)
- Model: randomly initialized, 2 Transformer layers, width 128, query heads 4, KV heads 4, batch size 1, seed 42
- Prompt lengths: 32 and 128 tokens; output predictions: 4, 16, and 64
- Identical model weights and forced continuation tokens for cached and uncached runs
- Two warm-up runs and 7 measurement runs per setting; table uses median elapsed wall-clock time, including prefill
- KV memory represents persistent K/V tensors after generation; it excludes model weights and temporary activations
- FP-cache and no-cache maximum absolute logit difference: 8.35e-7 (CPU test)

Run the notebook with the same settings and `benchmark_suite(prompt_len=P, generated=G, dim=128, layers=2, q_heads=4, gqa_kv_heads=4, repeats=7)` for a comparable experiment. Results vary with CPU, threads and execution kernels. This study **does not test GPU HBM bandwidth or serving throughput**.

**Hypothesis, not demonstrated:** In GPU serving, growing per-request KV storage and bandwidth demand may constrain how many requests can run concurrently, even when single-request decoding is faster.
