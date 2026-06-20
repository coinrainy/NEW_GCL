# ELPA-GSSL Gate 0 Results

**Date**: 2026-06-20
**Results dir**: `/tmp/elpa_guard_smoke`
**Verdict**: **M0-SANITY-BLOCKED**
**Reason**: M0 has only 0/2 data checks and 0/20 train/eval runs.

## Accuracy Gate Summary

| Dataset | Runs | ELPA Full | SSL Best | Best SSL | Comparable Best | Best Comparable | Delta SSL (pp) | Delta Comparable (pp) | Random | Delta Random (pp) | Raw X | Pseudo CE | Ridge No Grad | NaQ Proto | Content | PPR |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Strict Gate Rule

- PASS requires macro mean `elpa_full` minus strongest SSL control >= +1.0 pp.
- `elpa_full` must beat `pseudo_ce_bank`, `ridge_no_grad`, and `naq_style_proto` by >= +0.5 pp macro mean.
- At least 4/5 datasets must be no worse than strongest comparable control by more than -0.3 pp.
- At least 2/3 heterophily datasets must be non-negative vs strongest SSL control.
- `random_episode_labels` must be clearly worse than `elpa_full`.
- Only frozen embedding + logistic regression `test_acc` decides PASS/FAIL.

## Decision

M0 sanity is blocked or failed. Do not run M1 until the implementation/evaluator issue is fixed.

## 下一步命令

```text
python experiments/elpa_gssl/run_gate0_m0_m1.py --stage auto --results_dir /tmp/elpa_guard_smoke --device cuda:0 --resume
```
