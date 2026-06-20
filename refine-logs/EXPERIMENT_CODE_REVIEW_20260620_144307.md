# RawSafe TRAIL-SSL Experiment Code Review

**Date**: 2026-06-20  
**Reviewer route**: Codex sub-agent via `multi_agent_v1.spawn_agent` / `send_input`  
**Agent id**: `019ee570-cd32-7881-88b7-a25c95e73f95`  
**Reasoning effort**: `xhigh`  
**Final verdict**: **APPROVE**

## Reviewed Files

- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `experiments/rawsafe_trail/rawsafe_trail_pilot.py`
- `experiments/rawsafe_trail/run_gate0_m0_m1.py`
- Reference split/eval code in `experiments/gsc_gcl/` and `experiments/acr_gcl/`

## Initial Blocking Issues

1. PASS/FAIL aggregation did not exactly match the written Gate0 criteria. It first took best controls per dataset/split/seed, then averaged, and treated `learned_prop_coeff` as a hard PASS condition.
2. `X_k` trajectory construction used recurrent row-L2 normalization rather than literal `X_k=P^kX` from the proposal.
3. After fixing literal `P^kX`, direct controls no longer reproduced the cheap-probe ordering because raw `P^kX` blocks were passed to logistic regression without per-block normalization.

## Fixes Applied

- `diffusion_trajectory` now computes literal `X_k=P^kX`; only `R_k` and `D_k` are row-L2 normalized.
- `direct_embedding` now applies row-L2 normalization to each `X_k` block before direct-control concatenation and records `direct_control_block_normalization`.
- Runner verdict logic now aggregates mean `test_acc` per `(dataset, variant)` across 3 seeds, then computes dataset macro deltas against per-dataset best direct and MAE controls.
- `learned_prop_coeff` remains a reported pressure test, not a hard PASS condition.
- JSON records `trajectory_semantics`, projection kind/dim/seed, and `uses_ground_truth_labels_for_eval`.

## Final Reviewer Response

**BLOCKING**: none.

**NON-BLOCKING**:

- `pairs` remains per-run diagnostic, while final verdict uses dataset-level mean aggregation.
- `raw_x` / `trail_x0_4` smoke recovered the expected direct-control scale and outputs the new normalization/trajectory metadata.

**Verdict**: **APPROVE**.

## 下一步命令

```text
python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage auto --device cuda:0 --resume
```
