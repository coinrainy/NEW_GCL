# ELPA-GSSL Gate 0 Code Review Trace

**Date**: 2026-06-20  
**Reviewer backend**: Codex sub-agent  
**Trace source**: `multi_agent_v1.spawn_agent` then `multi_agent_v1.send_input`  
**Reasoning effort**: `xhigh`  
**Files reviewed**:

- `/root/autodl-tmp/NEW_GCL/experiments/elpa_gssl/elpa_gssl_pilot.py`
- `/root/autodl-tmp/NEW_GCL/experiments/elpa_gssl/run_gate0_m0_m1.py`

## Initial Findings

1. `--stage m1` could bypass M0 if called directly.
2. Representation training received a `data` object carrying labels and split masks, even though no direct training-time use was found.
3. M0 random-label sanity was too weak.
4. Ridge solve was per-episode rather than batched.
5. Small pseudo-classes could overlap support/query when sampling with replacement.

## Fixes Applied

- Added an M0-SANITY-PASS guard before direct `--stage m1`.
- Changed training calls to receive an unlabeled `train_data` object containing only `x`, `edge_index`, and `num_nodes`; split construction now happens after representation training, immediately before `linear_eval`.
- Tightened M0 random sanity so random labels must be clearly worse than both `elpa_full` and the best real episode system.
- Added active batched `torch.linalg.solve` for ridge episodes.
- Split small pseudo-class support/query pools where possible and logged overlap max/mean.

## Final Review

No findings. The reviewer verified that the five fixes are present and that `py_compile` passes. The old single-episode ridge helper remains unused and does not affect the active training path.

## 下一步命令

```text
python experiments/elpa_gssl/run_gate0_m0_m1.py --stage m0 --device cuda:0 --resume
```
