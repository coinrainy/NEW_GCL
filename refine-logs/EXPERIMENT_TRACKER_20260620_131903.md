# Experiment Tracker: GateMix-GCL Gate 0

**Date**: 2026-06-20
**Current verdict**: M1-INCOMPLETE

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| GM-M0 | M0 sanity | Cora/Actor | all 6 variants | DONE | sanity-first stage executed or resume-loaded |
| GM-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | all 6 variants | PENDING | M1 extension blocked because prior verdict is M1-INCOMPLETE. Extension is allowed only after Gate0-BORDERLINE. |
| GM-M1-DECISION | decision | aggregate | all | PENDING | mean delta vs base NA pp |
| GM-M1-ABL | deletion ablation | conditional | deletion variants | SKIPPED | only allowed after PASS/BORDERLINE and not run in this bridge |

## 下一步命令

```text
python experiments/gatemix_gcl/run_gate0_m0_m1.py --stage m1 --results_dir experiments/gatemix_gcl/results/gate0_20260620_131401 --device cuda:0 --resume
```
