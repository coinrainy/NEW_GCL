---
type: idea
node_id: idea:gatemix_gcl_feature_graph_reliability_gate
title: "GateMix-GCL: Feature-Graph Reliability Gated Graph Contrastive Learning"
stage: stopped_gate0_failed
outcome: gate0_fail_accuracy_first
created: 2026-06-20
updated: 2026-06-20
based_on:
  - paper:yang2025_universal_graph_selfcontrastive
  - paper:anonymous2025_less_is_more_simple_gcl
  - paper:chen2025_beyond_homophily_graph
  - paper:guo2026_propgcl_unleashing_propagation
  - paper:shan2026_spgcl_revisiting_positive_samples
target_gaps:
  - GCL-GAP-002
  - GCL-GAP-005
---

# GateMix-GCL: Feature-Graph Reliability Gated Graph Contrastive Learning

## 状态

Stopped after Gate 0 M0/M1. The accuracy-first M1 verdict is **Gate0-FAIL**, so this route should not proceed to full main experiments, strong baseline matrices, diagnostic supplements, or a negative-result paper.

Reviewer trace for implementation review: Codex sub-agent `019ee529-bd36-7930-9105-79eb72b21d33`, `multi_agent_v1.spawn_agent/send_input`, reasoning effort `xhigh`, final verdict **APPROVE** after fixes.

## 核心假设

异配或局部结构不可靠节点上，graph view 可能伤害表示。相比语义重连或 negative calibration，节点级 feature/graph reliability gate 可以更直接避免 harmful message passing，同时保留同配节点的结构收益。

## 方法摘要

1. 同时训练 feature-only MLP view 与 graph-propagation view。
2. 用 graph-view stability、neighbor feature disagreement、branch agreement、EMA entropy、degree 估计每个节点的 graph view 可靠度。
3. 用低容量 gate `g_i` 同时控制最终表示中的 graph branch 权重和 graph-related loss 权重。
4. 最终 embedding 使用 per-node gated mixture，并以 frozen embedding + logistic regression accuracy 判定是否继续。

## Gate 0 计划

- 数据集：Cora、CiteSeer、Actor、Chameleon、Squirrel。
- 对照：`base_grace`, `feature_only`, `graph_only`, `concat`, `global_mix`, `gatemix`。
- 主判据：frozen embedding + logistic regression `test_acc`。
- PASS：5 数据至少 4 个非负，平均提升 >= +0.5 pp；异配 3 数据至少 2 个提升；GateMix 超过 concat/global_mix。
- FAIL：未达 accuracy gate，或 concat/global_mix 与 GateMix 持平，或需要 test-tuned 超参。

## 停止条件

若只显示 gate 与局部指标相关，但 Actor/Chameleon/Squirrel 或总体 accuracy 无稳定提升，停止该路线。机制指标不能把 GateMix 转成诊断/负结果论文。

## Gate 0 结果

- 实验目录：`experiments/gatemix_gcl/results/gate0_20260620_131401`
- 固定报告：`refine-logs/EXPERIMENT_RESULTS.md`
- M1 覆盖：15/15 data sanity，90/90 train runs。
- 主判据：frozen embedding + logistic regression `test_acc`。
- Verdict：**Gate0-FAIL**。
- 平均 vs `base_grace`：-2.138 pp。
- 平均 vs `concat`：-4.527 pp。
- 平均 vs `global_mix`：-1.596 pp。
- 数据集级结果：Actor +5.417 pp，Chameleon +4.313 pp，Squirrel +0.736 pp，但 Cora -5.120 pp，CiteSeer -16.038 pp。

结论：异配图信号不够抵消同配图与 CiteSeer 的大幅下降；且 GateMix 平均输给 capacity/global-mix controls。按项目硬约束停止 GateMix，下一步回到新的正向方法型 idea discovery。

## 相关文件

- `idea-stage/IDEA_REPORT.md`
- `refine-logs/FINAL_PROPOSAL.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/EXPERIMENT_TRACKER.md`
- `.aris/traces/idea-discovery/2026-06-20_run02/`
