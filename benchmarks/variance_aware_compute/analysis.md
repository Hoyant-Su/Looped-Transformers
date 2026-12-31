# Analytical note: logical vs. realized work under adaptive recurrence

**Pillars 4 (Inference, Adaptive Halting and Test-Time Compute) and 5 (Systems, KV-Cache Compression and Hardware).** The weight-sharing versus serving-memory trade-off is not determined by a single recursion count. Separate (i) unique weights, (ii) logical token/sequence depth, (iii) actual executed layer/tensor work, and (iv) latency and memory under a specified batching policy.

### Moment correction for variable active sets

Consider a batch or held-out population of B examples with A_it active tokens at recursion t, including zeros for exited examples. For full bidirectional active-only self-attention, the per-example quadratic pair count is the population mean of A_it², i.e. the squared population mean plus population variance. The quadratic part of [bioMoR Eq. 10](https://arxiv.org/html/2608.06727v1#S3) is therefore exact when the count is constant, but if its mean-token notation is used before squaring, the omitted *per-example* term in that convention is 4d times the sum across steps of Var(A_t). Report the actual empirical second moment, use the same denominator including exits, and do not average only surviving examples. This is a clarification of the stated proxy, not a claim that reported empirical gains are wrong. Fixed-capacity expert-choice at fixed lengths can have zero variance. With distinct active queries and retained keys, use E[QK] = E[Q]E[K] + Cov(Q,K); covariance can have either sign. For causal/local/block-sparse masks use the number of permitted query-key pairs instead of this dense bidirectional proxy.

### Controlled microbenchmark

| Prescribed active-set schedule | Exact pair slots | Mean-squared proxy | Padded pair slots (drop zero rows) | Compact / padded CPU median |
|---|---:|---:|---:|---:|
| Equal counts | 87,040 | 87,040 | 87,040 | 11.05 / 8.24 ms |
| Unequal counts, identical step means | 100,480 | 87,040 | 130,048 | 9.58 / 10.08 ms |

The unequal schedule has 15.44% more logical pair slots than the plug-in proxy and 1.63% more total reference-block GEMM FLOPs once linear projections/FFN are included. Thus the relative total effect depends on width and length. The two execution layouts agree on returned state values (max absolute error 4.77e-7). Compact execution can trade wasted padded work for per-example launches/gather/scatter; the timing order need not match the pair-count order. Random weights/prescribed schedules isolate this effect; no learned routing accuracy is inferred.

### Real checkpoint audit

A pinned public [recAMPLIFY release](https://huggingface.co/chandar-lab/recamplify/tree/8cd7242bab2476825f52aacf784882139c309468) provides actual encoder-layer calls. The two sequence batches each have 132 non-padding tokens but lengths (66,66) vs. (34,98) after special tokens. Their per-layer logical attention slots are 8,712 vs. 10,760 (+23.51%); the padded unequal shape implies 19,208 dense pair slots per layer (+78.51% vs its logical slots). These are tensor-shape proxies, not observed kernel FLOP counters. The released fixed model has 154,918,112 unique parameters and 24/34/54 actual encoder-block calls at L=1/2/4, because it executes an additional core readout before the exit blocks. The halt-only checkpoint (132,796,833 parameters), with cap L=6, reports expected cycles 3.543 and 3.542 on the two batches, respectively, while hooks observe six recursive cycles plus an eight-layer readout (60 calls). Its padded implementation freezes halted sequences but runs the shared core on the complete tensor until batch-wide exit or the cap. Probability-weighted expected depth is not a count of executed per-sequence blocks.

| Checkpoint / depth cap | Equal-length median (ms) | Unequal-length median (ms) |
|---|---:|---:|
| Fixed, L=4 | 1,222 | 3,202 |
| Halt-only, L=6 | 1,796 | 3,600 |

Measured on a shared Intel Xeon Platinum 8370C CPU with two PyTorch threads, three timed repetitions after a hooked warm-up per condition. The process-wide CPU RSS high-water was 994,300 and 913,288 KiB respectively, including checkpoint loading; it is not separate activation-memory or KV-cache measurement. Raw latency samples reveal considerable variability, so these observations are not precise speedup estimates.

| Approach | Routing unit | Cost denominator and execution caveat | Evidence |
|---|---|---|---|
| [MoR](https://arxiv.org/abs/2507.10524) | Token; expert-/token-choice | Active Q and retained K/V; packing, router and cache policies matter | Official repo documents released 360M weights on Drive; not profiled here |
| [bioMoR](https://arxiv.org/abs/2608.06727) | Gene/pathway token | Fixed-capacity routing may have zero variance; Eq. 10 requires second moment if counts vary | Survey catalog has no official code/weight link; no released traces located, not profiled |
| [recAMPLIFY](https://arxiv.org/abs/2610.26747), fixed | Sequence-wide repeated state | Depth cap plus actual readout and padded dimensions | Pinned public checkpoint, six measured conditions |
| recAMPLIFY, halt-only GMR | Sequence-level halt mass | Expected depth versus executed full-batch cycles/readout | Pinned public checkpoint, six measured conditions |

**Suggested reporting protocol.** Alongside task performance and unique parameters, report active-count quantiles/first and second moments (or joint Q,K counts), fraction of exited examples, actual layer invocations, retained KV policy/dtype, padded dimensions/permitted pairs, and synchronized wall-clock and peak memory per hardware/batching regime. For biological settings stratify by protein length and family-disjoint or patient-level splits without comparing unlike prediction tasks. Use the released code rather than relying on architecture diagrams to infer layer count. CPU results illustrate the distinction, not GPU/serving speedups or cross-checkpoint quality comparisons. The two public checkpoints differ in architecture and pretraining duration; direct speed rankings are therefore not iso-model comparisons. See raw JSON, code, fixture hashes and verification script for reproduction.
