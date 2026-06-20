# RawSafe TRAIL-SSL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `experiments/rawsafe_trail/results/m0_code_smoke_v3`
**Verdict**: **M0-SANITY-PASS**
**Reason**: M0 completed 2/2 data checks and 16/16 train/eval runs.

## Accuracy Gate Summary

| Dataset | Runs | RawSafe | Direct Best | Best Direct Variant | Delta Direct (pp) | Raw X | RawMAE | GraphMAE-lite | Learned PROP | h_raw only | h_trail only |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|

## Strict Gate Rule

- PASS requires macro mean RawSafe minus per-dataset direct best >= +1.0 pp.
- At least 4/5 datasets must be no worse than direct best by more than -0.3 pp.
- Actor RawSafe must not fall below `raw_x` or trained `h_raw_only` by more than -0.3 pp.
- Macro mean must beat `raw_mae` / `graphmae_lite` by >= +1.0 pp.
- `learned_prop_coeff` is reported as a PROP-style pressure test but is not a hard PASS condition in the written M1 criteria.
- `test_acc` is decisive; mechanism metrics cannot override this gate.

## Decision

M0 sanity passed. This is not a Gate0 accuracy verdict; proceed to M1.

## 下一步命令

```text
python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage m1 --results_dir experiments/rawsafe_trail/results/m0_code_smoke_v3 --device cuda:0 --resume
```
