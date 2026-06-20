# Experiment Tracker

> **STOP / SUPERSEDED**  
> 2026-06-20 用户已明确项目目标必须是“方法改进 + 实验结果更好 + 发新方法论文”。因此，下面的 G1 诊断/负结果补充 runs 不再执行。ACR-GCL 当前路线停止；下一步应回到新的方法型 idea discovery。

**日期**：2026-06-20  
**范围**：ACR-GCL 诊断/负结果最小补充。只验证 Chameleon/Squirrel 解耦、Squirrel geometry 和 experiment audit。  
**硬约束**：不恢复 broad method claim；不跑 10 splits 主表；不跑强基线矩阵；不跑 `E_far`/soft gate 调参网格；不进入方法救火实验。  
**状态说明**：TODO 表示待执行；DONE 表示结果已入日志；BLOCKED 表示依赖前置代码或结果。

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| G1-R001 | G1-M0 | 扩展解耦 runner | `run_gate0_decouple_smoke.py` 支持 `--datasets` 和 G1 run id | Chameleon/Squirrel split0 | field completeness、mode flags | MUST | TODO | 不改变旧 Actor 结果文件 |
| G1-R002 | G1-M0 | 解耦 smoke | `both/loss_only/graph_only/off`, `E_far=off` | Chameleon split0, 5 epoch | returncode、loss_sem、mode flags | MUST | TODO | 4/4 成功才进入正式 run |
| G1-R003 | G1-M0 | 解耦 smoke | `both/loss_only/graph_only/off`, `E_far=off` | Squirrel split0, 5 epoch | returncode、loss_sem、mode flags | MUST | TODO | 检查 Squirrel 显存和速度 |
| G1-R004 | G1-M1 | Chameleon 解耦正式诊断 | `both/loss_only/graph_only/off`, `E_far=off` | Chameleon split0, 60 epoch | acc、macro-F1、kNN purity、cosine gap、endpoint cosine、loss | MUST | TODO | 判断 Chameleon 是否复现 Actor 失败模式 |
| G1-R005 | G1-M1 | Squirrel 解耦正式诊断 | `both/loss_only/graph_only/off`, `E_far=off` | Squirrel split0, 60 epoch | acc、macro-F1、kNN purity、cosine gap、endpoint cosine、loss | MUST | TODO | 判断 Squirrel 阳性是否来自 graph/loss 机制 |
| G1-R006 | G1-M2 | Squirrel control geometry | `single_x/single_g/emb_knn` | Squirrel splits 0-2, 60 epoch | acc、kNN purity、cosine gap、self-confirmation | MUST | TODO | 作为 Squirrel 正例来源对照 |
| G1-R007 | G1-M2 | Squirrel ACR soft_topk geometry | `soft_topk_far005` | Squirrel splits 0-2, 60 epoch | acc、kNN purity、cosine gap、self-confirmation | MUST | TODO | 与旧 Squirrel 阳性参照对齐 |
| G1-R008 | G1-M2 | Squirrel ACR soft_gate geometry | `soft_gate_far005` | Squirrel splits 0-2, 60 epoch | acc、kNN purity、cosine gap、self-confirmation | MUST | TODO | 检查 gate 是否只是删边 |
| G1-R009 | G1-M3 | 诊断汇总 | analysis report | Actor/Chameleon/Squirrel | cross-dataset table、failure taxonomy | MUST | TODO | 汇总 G0+G1，不新增训练 |
| G1-R010 | G1-M3 | 实验完整性审计 | `/experiment-audit` | ACR-GCL Gate 0/G1 results | integrity_status、result existence、scope check | MUST | TODO | 生成 `EXPERIMENT_AUDIT.json` |
| G1-R011 | G1-M4 | 最终诊断 claim gate | `/result-to-claim` | 全部 G0+G1+audit | claim_supported、route、paper_go_decision | MUST | TODO | 只判断诊断/负结果论文是否可写 |
| G1-R012 | Appendix | 可选多 split 解耦 | Chameleon/Squirrel split1-2 | split1-2 | acc、kNN purity、cosine gap | NICE | TODO | 仅当 G1-R004/005 结论冲突或 reviewer 要求 |

## 第一批执行命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于当前 EXPERIMENT_PLAN 和 EXPERIMENT_TRACKER，只实现并运行 G1-R001 到 G1-R009：扩展 decouple/geometry runner 支持 Chameleon/Squirrel，先做 smoke，再跑 Chameleon/Squirrel split0 semantic_usage_mode 解耦和 Squirrel splits0-2 表示几何诊断，最后输出诊断汇总；不要运行 10 splits 主表、强基线矩阵、E_far 网格或任何方法救火实验。
```
