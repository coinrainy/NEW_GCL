# Experiment Tracker: ELPA-GSSL Gate 0

**Date**: 2026-06-20
**Current verdict**: M0-SANITY-BLOCKED

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| ELPA-M0 | M0 sanity | Cora/Actor | 10 systems | BLOCKED | implementation, solver, random-label sanity |
| ELPA-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | 11 systems | BLOCKED | M0 has only 0/2 data checks and 0/20 train/eval runs. |
| ELPA-M1-DECISION | decision | aggregate | all | PENDING | macro vs SSL NA pp |
| ELPA-M1-OPTIONAL-ROLE | role episode probe | conditional | role variants | NOT-RUN | only after Gate0 PASS; forbidden after FAIL |

## 下一步命令

```text
python experiments/elpa_gssl/run_gate0_m0_m1.py --stage auto --results_dir /tmp/elpa_guard_smoke --device cuda:0 --resume
```
