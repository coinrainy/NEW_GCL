# GSC-GCL Experiment Code Review

**Date**: 2026-06-20  
**Scope**: `experiments/gsc_gcl/gsc_gcl_pilot.py`, `experiments/gsc_gcl/run_gate0_m0_m1.py`  
**Reviewer backend trace**: attempted Codex sub-agent via `multi_agent_v1.spawn_agent`, agent id `019ee4d6-c3cc-7680-83c1-af3797f3701a`, reasoning effort `xhigh`. The sub-agent errored before producing a review because the account hit the Codex usage limit. No Claude MCP was called. Fallback review below is local-only.

## BLOCKING Issues

- None remaining after local review.

## Fixed During Review

- `run_gate0_m0_m1.py`: fixed resume completeness logic by adding explicit parentheses-equivalent variables for completed train and completed sanity outputs.
- `gsc_gcl_pilot.py`: added explicit `mode` fields to `data_sanity` and `train` JSON outputs so resume can safely identify completed sanity runs.

## Local Correctness Checks

- GSC loss changes only denominator / negative calibration:
  - `base` calls `nce_loss(..., exclude_mask=None, lambda_var=0.0)`.
  - `gsc` builds an unsupervised mask from raw-feature kNN and propagated-feature kNN, with diagonal cleared so positive pairs are not masked.
  - Labels are used only in diagnostics after training, not in mask construction or loss.
- Evaluation uses dataset ground-truth labels:
  - `linear_eval` receives `data.y` and train/val/test masks.
  - JSON outputs include `uses_ground_truth_labels_for_eval: true`.
- Split protocol:
  - Cora/CiteSeer use stratified random 10/10/80 splits from seed/split id.
  - Actor/Chameleon/Squirrel use existing Geom-GCN split files.
- Gate logic:
  - `analyze_rows` computes verdict only from `test_acc` deltas.
  - Mechanism fields such as negative variance, kNN purity, and excluded negative ratio are logged but never used in PASS/FAIL.

## Smoke Evidence

- `python -m py_compile experiments/gsc_gcl/gsc_gcl_pilot.py experiments/gsc_gcl/run_gate0_m0_m1.py` passed.
- `gsc_gcl_pilot.py --mode data_sanity --dataset citeseer` produced valid node/edge/feature/class and split sizes.
- 1-epoch Cora `base` and `gsc` smoke runs both produced `test_acc`; `gsc` logged a nonzero `excluded_negative_ratio`.

## Overall Recommendation

Deploy M0/M1 Gate 0 pilot locally. If M1 accuracy gate fails, stop GSC-GCL without diagnostic or negative-paper continuation.
