# Experiment Tracker

**日期**：2026-06-20
**范围**：GSC-GCL Gate 0 accuracy-first M0/M1 pilot。
**当前 verdict**：Gate0-FAIL

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| GSC-R001 | M0 | 数据和 split 自检 | data loader | Cora/CiteSeer/Actor/Chameleon/Squirrel | sizes、class count | MUST | DONE | 评估使用 ground-truth label |
| GSC-R002-R005 | M0 | smoke | `base/gsc` | Cora/Chameleon/Squirrel | test_acc、NaN/OOM | MUST | DONE | M0 已执行或被 resume 读取 |
| GSC-R006-R010 | M1 | accuracy pilot | `base` vs `gsc` | Cora/CiteSeer/Actor/Chameleon/Squirrel | test_acc、delta_acc_pp | MUST | DONE | Accuracy-first gate failed; mechanism metrics cannot justify continuation. |
| GSC-R011 | M1-decision | Gate verdict | aggregate | all M1 results | PASS/FAIL/BORDERLINE | MUST | DONE | mean delta 0.011515719951020001 |
