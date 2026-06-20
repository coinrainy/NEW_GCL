---
type: idea
node_id: idea:gsc_gcl_graph_similarity_calibrated
title: "GSC-GCL: Graph Similarity-Calibrated Graph Contrastive Learning"
stage: gate0_failed
outcome: stopped_accuracy_gate0_fail
created: 2026-06-20
based_on:
  - paper:niu2023_affinity_uncertaintybased_hard
  - paper:zhao2025_negative_metric_learning
  - paper:li2025_uncertaintyguided_graph_contrastive
  - paper:xu2024_why_does_dropping
target_gaps:
  - GCL-GAP-003
  - GCL-GAP-005
---

# GSC-GCL: Graph Similarity-Calibrated Graph Contrastive Learning

## 状态

Gate 0 已失败，停止作为正向方法论文推进。最新结果见 `refine-logs/EXPERIMENT_RESULTS.md`：Actor -0.066pp、Chameleon +0.000pp、CiteSeer +0.189pp、Cora +0.031pp、Squirrel -0.096pp，未达到 accuracy-first gate。下一步 pivot 到 GateMix-GCL。

## 核心假设

节点级 GCL 的一部分瓶颈来自 denominator 几何失控：false negative、局部过相似节点和 mini-batch negative similarity variance 使线性分类边界不稳。与其继续改图或语义重连，不如在同一 backbone、同一增强下校准可靠负样本集合、温度和负样本相似度分布。

## 方法摘要

1. 保留 GRACE/GCA/EDA 风格的两视图训练，不更换 backbone，不新增语义边。
2. 为每个 anchor 构造可靠 negative set，排除 raw-feature kNN、近邻传播高相似和 EMA 不确定节点。
3. 在 InfoNCE denominator 中加入 negative similarity variance regularizer、within-view negatives 和 anchor-wise temperature。
4. 下游仍采用 frozen embedding + logistic regression，主判据只看节点分类 accuracy。

## Gate 0

- 同配 smoke：Cora、CiteSeer、PubMed、Amazon-Photo、Amazon-Computers、Wiki-CS。
- 异配 smoke：Actor、Chameleon、Squirrel。
- 对照：同一 split、encoder、augmentation 下比较 `GRACE/GCA` 与 `GRACE/GCA + GSC`。
- 成功阈值：3 seeds 下 6 个同配数据至少 4 个提升，平均提升 >= 0.5 pp，任一数据集下降不超过 0.5 pp；异配 smoke 至少 2/3 提升 >= 0.8 pp。
- 停止条件：如果只改善 negative variance、alignment、uniformity 或 kNN purity，但 accuracy 未达阈值，立即停止。

## 相关文件

- `idea-stage/IDEA_REPORT.md`
- `.aris/traces/idea-discovery/2026-06-20_run01/001-gsc-gcl-idea-review.response.md`
- `refine-logs/EXPERIMENT_RESULTS.md`
