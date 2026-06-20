# Experiment Tracker: RawSafe TRAIL-SSL Gate 0

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| RT-M0-SANITY | M0 | data/evaluator sanity | all M0 systems | Cora/Actor split0 | test_acc | MUST | TODO | no route verdict |
| RT-M0-CONTROLS | M0 | reproduce no-training controls | raw/prop/SIGN/trail | Cora/Actor split0 | test_acc | MUST | TODO | verify cheap probe ordering |
| RT-M1-NOTRAIN | M1 | direct controls | raw_x, prop_x1, sign_x012, trail_x0_4, trail_plus_diff, raw_plus_trail_diff | 5 datasets x 3 | test_acc | MUST | TODO | decisive baseline ceiling |
| RT-M1-LEARNED | M1 | learned controls | raw_mae, graphmae_lite, learned_prop_coeff | 5 datasets x 3 | test_acc | MUST | TODO | same evaluator |
| RT-M1-TRAIL | M1 | final method | rawsafe_trail | 5 datasets x 3 | test_acc | MUST | TODO | must beat direct controls |
| RT-M1-DECISION | M1 | accuracy gate | aggregate | canonical | test_acc | MUST | TODO | PASS/FAIL only after complete matrix |
| RT-M1-ABL | M1-Abl | novelty isolation | branch/deletion ablations | conditional | test_acc | CONDITIONAL | BLOCKED | only after PASS/borderline |

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于 RawSafe TRAIL-SSL Gate 0 EXPERIMENT_PLAN，实现并运行 M0/M1 pilot
```
