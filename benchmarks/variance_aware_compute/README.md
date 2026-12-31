# Variance-aware recurrence compute accounting (Pillars 4/5)

Three complementary checks separate logical work, executed tensor shapes, and measured latency:
1. A deterministic trace calculation with exact first/second moments and query-key covariance, including zero counts after exit.
2. A controlled shared-block SDPA microbenchmark (random weights and prescribed routing) comparing compact and padded execution of identical active states.
3. Actual CPU checkpoint profiling of the released fixed-depth and halt-only recAMPLIFY checkpoints, with forward hooks auditing every encoder block invocation. No claims about prediction quality or training FLOPs.

## Reproduction

Run from this directory with Python 3.12, PyTorch 2.16.0 CPU, Transformers 4.57.6, safetensors 0.8.0 and huggingface-hub 0.36.2 (versions used; Python 3.10+ for accounting only).
```bash
python -m unittest discover -s tests -v
python account.py
python profile_layout.py --device cpu --threads 2 --repeats 12 --output results/layout_cpu.json
```

The checkpoint profiler uses a pinned local copy of the official release. It imports the downloaded model code explicitly; inspect those files before execution (no `trust_remote_code` option or dynamic downloads in the profiler). Fetch only named files, not all 11 checkpoints:
```bash
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('chandar-lab/recamplify',
    revision='8cd7242bab2476825f52aacf784882139c309468',
    allow_patterns=['amplify.py','recamplify.py','tokenizer.py',
      'recamplify-1m/config.json','recamplify-1m/model.safetensors',
      'recamplify-1m/tokenizer.json','recamplify-1m/tokenizer_config.json',
      'gmr-halt-only/config.json','gmr-halt-only/model.safetensors',
      'gmr-halt-only/tokenizer.json','gmr-halt-only/tokenizer_config.json'],
    local_dir='/tmp/recamplify-snapshot')
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python profile_checkpoint.py \
  --snapshot /tmp/recamplify-snapshot --model recamplify-1m --depths 1 2 4 \
  --threads 2 --output results/recamplify_cpu.json
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python profile_checkpoint.py \
  --snapshot /tmp/recamplify-snapshot --model gmr-halt-only --depths 2 4 6 \
  --threads 2 --output results/gmr_cpu.json
python verify_results.py
```
Use separate sequential processes for the two checkpoint runs. The released snapshots were loaded with no missing, unexpected or mismatched keys. GPU optional; synchronized CUDA latency and allocated-memory high-water are supported but were not measured here.

The two UniProt reviewed hemoglobin sequences are [P69905](https://www.uniprot.org/uniprotkb/P69905/entry) and [P68871](https://www.uniprot.org/uniprotkb/P68871/entry), CC BY 4.0 (retrieved 2026-12-31). Prefix lengths of 64+64 and 32+96 residues produce exactly equal total valid tokens with BOS/EOS added. One residue per input is masked. These are controlled execution inputs, not a held-out biological accuracy benchmark. Official recAMPLIFY code/checkpoints are MIT; weights are not redistributed. SHA-256 for code, weights, and sequence fixtures recorded in result files.

## Trace convention
A JSON input to `account.py --trace path.json` has `queries` and optional `keys` matrices: rows are the same examples at all steps, columns are recursion steps. Exited samples contribute zero, not missing entries. Counts are full bidirectional attention dimensions; for causal/block-sparse attention, supply actual admitted pair counts in a separate analysis. The general quadratic work is proportional to sum(Q*K), not necessarily sum(Q²). All reported analytical FLOPs count multiply-add as two operations; reference block uses full Q/K/V/O projections and two-linear FFN. The recAMPLIFY proxy instead uses three SwiGLU matrices. Proxies omit normalization, softmax, nonlinearities, bias, routing, gather/scatter, masking, and memory traffic; no claim of hardware-measured FLOPs.

See [the compact analytical note](analysis.md) for the results, exact correction, and survey implications. Each JSON contains the individual latency samples and run metadata. Timings are illustrative single-host medians, not universal speedups; CPU virtual-machine contention is possible. The CPU RSS value is a process-level high-water mark including model loading, not per-condition activation or KV memory. CUDA memory is null for CPU. For MoR/bioMoR released routes, see analytical note: no fabricated traces or checkpoint timings.

## Citation

If you use this benchmark or survey in your research, please cite:

```bibtex
@misc{su2026looped,
  title        = {A Survey of Looped Transformers},
  author       = {Su, Haoyang},
  year         = {2026},
  howpublished = {HAL preprint hal-05922742},
  doi          = {10.6084/m9.figshare.35397742},
  url          = {https://hal.science/hal-05922742}
}
```
