# Experiment Tracker: ProbeSketch-SSL Gate0

**Date**: 2026-06-21  
**Status**: Gate0-FAIL  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`

| ID | Stage | Run | Datasets / splits | Status | Output | Notes |
|---|---|---|---|---|---|---|
| S0-R001 | sanity | LCD/COMPASS no-training sanity | Cora, CiteSeer, Actor, Chameleon, Squirrel split0 | DONE | `experiments/lcd_gssl/no_training_sanity.json` | Killed compatibility route; `basis_concat_lr` mean 0.605 vs `compat_feature_lr` mean 0.404. |
| M0-R001 | baseline | `raw_x_lr`, `basis_concat_lr` | all five, seed/split 0 | DONE | `experiments/probesketch_ssl/results/gate0_20260621_m0/` | M0 passed; macro `basis_concat_lr` 0.6058. |
| M0-R002 | baseline | PCA and random projection controls | all five, seed/split 0 | DONE | `experiments/probesketch_ssl/results/gate0_20260621_m0/` | Macro `basis_pca_512_lr` 0.4857; concat-PCA gap 12.009 pp. |
| M0-R003 | baseline | basis autoencoder and best single block | all five, seed/split 0 | DONE | `experiments/probesketch_ssl/results/gate0_20260621_m0/` | Macro `basis_autoencoder_256_lr` 0.5421; concat-AE gap 6.362 pp. |
| M1-R001 | method | `probesketch_dim128` | Cora splits 0,1,2 | DONE-PARTIAL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.6730 on Cora; below `basis_concat_lr`. |
| M1-R002 | method | `probesketch_dim256` | Cora splits 0,1,2 | DONE-PARTIAL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.6610 on Cora; below `basis_concat_lr`. |
| M1-R003 | method | `probesketch_full` | Cora splits 0,1,2 | FAIL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.6381; -18.158 pp vs `basis_concat_lr`, -12.069 pp vs AE, -16.559 pp vs `grace_lite`. |
| M1-R004 | ablation | `probesketch_probe_only` | Cora splits 0,1,2 | DONE-PARTIAL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.6024; probe response alone weak. |
| M1-R005 | ablation | `probesketch_rank_only` | Cora splits 0,1,2 | DONE-PARTIAL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.7257; beats full, so combined objective fails C4. |
| M1-R006 | ablation | `probesketch_no_vicreg` | Cora splits 0,1,2 | DONE-PARTIAL | `experiments/probesketch_ssl/results/gate0_20260621_m1/` | Mean 0.6473; full does not beat same-dim ablations. |
| GATE | decision | Gate0 go/no-go | partial aggregate | FAIL | `refine-logs/EXPERIMENT_RESULTS.md` | Stopped early after Cora 3 splits; do not continue ProbeSketch route. |

## Current Decision

ProbeSketch-SSL Gate0 failed after M0 + Cora three-split M1. Stop this route and return to positive-method idea discovery.
