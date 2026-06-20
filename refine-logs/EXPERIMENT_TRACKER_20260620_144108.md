# Experiment Tracker: RawSafe TRAIL-SSL Gate 0

**Date**: 2026-06-20
**Current verdict**: M0-SANITY-PASS

| Run ID | Block | Dataset | Variant | Status | Notes |
|---|---|---|---|---|---|
| RST-M0 | M0 sanity | Cora/Actor | 8 systems | DONE | sanity-first stage |
| RST-M1 | M1 accuracy pilot | Cora/CiteSeer/Actor/Chameleon/Squirrel | 10 systems | PENDING | M0 completed 2/2 data checks and 16/16 train/eval runs. |
| RST-M1-DECISION | decision | aggregate | all | PENDING | mean vs direct NA pp |
| RST-M1-ABL | novelty ablation | conditional | branch/bottleneck variants | NOT-RUN | outside requested M0/M1 pilot; only after PASS/result-to-claim |

## 下一步命令

```text
python experiments/rawsafe_trail/run_gate0_m0_m1.py --stage m1 --results_dir experiments/rawsafe_trail/results/m0_code_smoke_v2 --device cuda:0 --resume
```
