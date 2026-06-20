---
type: idea
node_id: idea:probesketch_ssl
title: "ProbeSketch-SSL: Linear-Probe-Preserving Sketching for Graph Self-Supervised Learning"
stage: stopped_after_gate0
outcome: gate0_fail
created: 2026-06-21
updated: 2026-06-21
based_on:
  - paper:less_is_more_gcl
  - paper:graphmae
  - paper:poly_gcl
  - paper:lightgcl
target_gaps:
  - GCL-GAP-005
---

# ProbeSketch-SSL

## Status

Current verdict: **Gate0-FAIL / stopped after Cora M1 partial**.

ProbeSketch is no longer the active positive-method candidate. It entered Gate0 after COMPASS/LCD compatibility distillation failed its no-training sanity test, but the current implementation failed the accuracy-first Gate0 and should not be expanded into full M1, strong baseline matrices, diagnostic supplements, or a paper route.

## Gate0 Result

M0 passed: high-dimensional `basis_concat_lr` remained much stronger than compact PCA/AE controls, making a compact sketching method worth a strict pilot.

M1 was stopped early after all Cora split0/1/2 variants completed. The result is already decisive under the stop rule:

- `probesketch_full`: 0.6381 mean test acc
- `basis_concat_lr`: 0.8196, full delta -18.158pp
- `basis_autoencoder_256_lr`: 0.7588, full delta -12.069pp
- best lightweight SSL control `grace_lite`: 0.8037, full delta -16.559pp
- same-dim ablation `probesketch_rank_only`: 0.7257, +8.764pp over full

Decision: stop ProbeSketch-SSL and pivot to a new positive-method idea.

## Core Thesis

Train a compact graph self-supervised encoder to preserve the linear-probe-relevant geometry of a strong high-dimensional, label-free multi-basis teacher. The method should beat both the teacher's fixed representation and generic compression controls under frozen logistic-regression node classification.

## Method Summary

1. Precompute standardized basis blocks: `X`, `AX`, `A^2X`, `PPRX`, `X - AX`, and simple degree / ego features.
2. Build label-free teacher sketches using random probe responses, anchor kernel rows, and block-dropout consensus ranks.
3. Train a compact student embedding with probe-response matching, anchor-rank preservation, and VICReg-style redundancy control.
4. Discard teacher sketches and heads; evaluate the frozen student embedding with logistic regression.

## Gate0 Pass Rule

ProbeSketch may continue only if:

- dimension <= 512
- macro mean beats `basis_concat_lr` by >= +1.0 pp
- macro mean beats `basis_pca_512_lr` by >= +0.7 pp
- at least 4/5 datasets are no worse than `max(raw_x_lr, basis_concat_lr)` by more than -0.5 pp
- Actor is not below `raw_x_lr` by more than -0.3 pp
- `basis_autoencoder_256_lr`, PCA, and random projection controls do not explain the gains

## Stop Rule

If Gate0 fails, stop ProbeSketch. Do not design diagnostic supplements or large baseline matrices. Pivot to a new positive method idea.

## Related Files

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `refine-logs/EXPERIMENT_RESULTS.md`
- `experiments/probesketch_ssl/probesketch_ssl_pilot.py`
- `experiments/probesketch_ssl/run_gate0_m0_m1.py`
- `experiments/probesketch_ssl/results/gate0_20260621_m0/`
- `experiments/probesketch_ssl/results/gate0_20260621_m1/`
- `experiments/lcd_gssl/no_training_sanity.json`
- `.aris/traces/idea-discovery/2026-06-21_run01/`
