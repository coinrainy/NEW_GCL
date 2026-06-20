# Experiment Tracker

**日期**：2026-06-20  
**范围**：GSC-GCL Gate 0 accuracy-first M0/M1 pilot。  
**硬约束**：主判据只看节点分类 `test_acc`；机制指标只记录，不作为继续推进理由；不跑全量主实验、强基线矩阵或诊断/负结果补充。  

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| GSC-R001 | M0 | 数据和 split 自检 | data loader | Cora/CiteSeer seeds0; Actor/Chameleon/Squirrel split0 | sizes、class count | MUST | TODO | 只检查 ground-truth label 和 mask |
| GSC-R002 | M0 | base smoke | `base` | Cora seed0, 5 epoch | test_acc、loss sanity | MUST | TODO | 同一 evaluator |
| GSC-R003 | M0 | GSC smoke | `gsc` | Cora seed0, 5 epoch | test_acc、loss sanity、excluded_negative_ratio | MUST | TODO | 不看机制指标作 gate |
| GSC-R004 | M0 | heterophily smoke | `base/gsc` | Chameleon split0, 5 epoch | test_acc、NaN/OOM | MUST | TODO | 检查中等图显存 |
| GSC-R005 | M0 | Squirrel memory smoke | `base/gsc` | Squirrel split0, 3-5 epoch | returncode、test_acc | MUST | TODO | 若 OOM 则先修 batched loss |
| GSC-R006 | M1 | Cora accuracy pilot | `base` vs `gsc` | random 10/10/80 seeds 0-2 | test_acc、delta_acc_pp | MUST | TODO | Gate 0 decisive |
| GSC-R007 | M1 | CiteSeer accuracy pilot | `base` vs `gsc` | random 10/10/80 seeds 0-2 | test_acc、delta_acc_pp | MUST | TODO | Gate 0 decisive |
| GSC-R008 | M1 | Actor accuracy pilot | `base` vs `gsc` | Geom-GCN splits 0-2 | test_acc、delta_acc_pp | MUST | TODO | Heterophily smoke |
| GSC-R009 | M1 | Chameleon accuracy pilot | `base` vs `gsc` | Geom-GCN splits 0-2 | test_acc、delta_acc_pp | MUST | TODO | Heterophily smoke |
| GSC-R010 | M1 | Squirrel accuracy pilot | `base` vs `gsc` | Geom-GCN splits 0-2 | test_acc、delta_acc_pp | MUST | TODO | Heterophily smoke |
| GSC-R011 | M1-decision | Gate verdict | aggregate | all M1 results | PASS/FAIL/BORDERLINE | MUST | TODO | FAIL 后停止 GSC |
| GSC-R012 | M1-extension | Borderline-only extension | `base` vs `gsc` | optional extra seeds/datasets | test_acc only | NICE | BLOCKED | 只有 BORDERLINE 时允许一次 |

## 第一批执行命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于当前 GSC-GCL Gate 0 EXPERIMENT_PLAN 和 EXPERIMENT_TRACKER，实现并运行 M0/M1 pilot：新增 `experiments/gsc_gcl/gsc_gcl_pilot.py` 与 `experiments/gsc_gcl/run_gate0_m0_m1.py`，先跑 M0 sanity，再跑 M1 accuracy pilot；主判据只看节点分类 `test_acc`，结果写入 `refine-logs/EXPERIMENT_RESULTS.md`，如果 Gate0-FAIL 立即停止 GSC 并输出切换下一 idea 的命令，不要运行全量主实验、强基线矩阵或诊断/负结果补充。
```
