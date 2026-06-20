# Experiment Tracker: ELPA-GSSL Gate 0

**Date**: 2026-06-20
**Current verdict**: M0-SANITY-FAIL

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| ELPA-M0 | M0 sanity | Cora/Actor | 10 systems | BLOCKED | implementation, solver, random-label sanity |
| ELPA-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | 11 systems | BLOCKED | M0 sanity failed: actor elpa_full below raw_x by -7.829 pp; actor random_episode_labels within 0.5 pp of best real episode system; actor random_episode_labels not clearly worse than elpa_full |
| ELPA-M1-DECISION | decision | aggregate | all | PENDING | macro vs SSL NA pp |
| ELPA-M1-OPTIONAL-ROLE | role episode probe | conditional | role variants | NOT-RUN | only after Gate0 PASS; forbidden after FAIL |

## 下一步命令

```text
python experiments/elpa_gssl/run_gate0_m0_m1.py --stage m0 --results_dir /root/autodl-tmp/NEW_GCL/experiments/elpa_gssl/results/gate0_20260620_161134 --device cuda:0 --resume
```
