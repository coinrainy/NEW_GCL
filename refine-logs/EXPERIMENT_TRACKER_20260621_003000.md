# Experiment Tracker: ProbeSketch-SSL Gate0

**Date**: 2026-06-21  
**Status**: planned  
**Plan**: `refine-logs/EXPERIMENT_PLAN.md`

| ID | Stage | Run | Datasets / splits | Status | Output | Notes |
|---|---|---|---|---|---|---|
| S0-R001 | sanity | LCD/COMPASS no-training sanity | Cora, CiteSeer, Actor, Chameleon, Squirrel split0 | DONE | `experiments/lcd_gssl/no_training_sanity.json` | Killed compatibility route; `basis_concat_lr` mean 0.605 vs `compat_feature_lr` mean 0.404. |
| M0-R001 | baseline | `raw_x_lr`, `basis_concat_lr` | all five, seed/split 0 | TODO | TBD | Reproduce in ProbeSketch runner before training. |
| M0-R002 | baseline | PCA and random projection controls | all five, seed/split 0 | TODO | TBD | Include 256 and 512 PCA. |
| M0-R003 | baseline | basis autoencoder and best single block | all five, seed/split 0 | TODO | TBD | Stop if generic compression closes the gap. |
| M1-R001 | method | `probesketch_dim128` | all five, 3 splits/seeds | TODO | TBD | Compact pilot. |
| M1-R002 | method | `probesketch_dim256` | all five, 3 splits/seeds | TODO | TBD | Main compact candidate. |
| M1-R003 | method | `probesketch_full` | all five, 3 splits/seeds | TODO | TBD | Must satisfy strict pass gate. |
| M1-R004 | ablation | `probesketch_probe_only` | all five, 3 splits/seeds | TODO | TBD | Probe response only. |
| M1-R005 | ablation | `probesketch_rank_only` | all five, 3 splits/seeds | TODO | TBD | Anchor/rank only. |
| M1-R006 | ablation | `probesketch_no_vicreg` | all five, 3 splits/seeds | TODO | TBD | Check collapse/redundancy contribution. |
| GATE | decision | Gate0 go/no-go | aggregate | TODO | TBD | Run `/result-to-claim` only if M1 appears positive. |

## Current Decision

ProbeSketch has not yet passed Gate0. It is only approved for M0/M1 implementation and pilot runs.
