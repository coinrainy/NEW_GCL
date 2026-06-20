---
type: claim
node_id: claim:acr_gcl_semantic_loss_or_graph_effective
title: "ACR-GCL semantic loss or semantic graph message passing is effective"
status: invalidated
confidence: medium
last_updated: 2026-06-20
---

# ACR-GCL semantic loss 或 semantic graph message passing 有效

## Claim

ACR-GCL 的 semantic loss 或 semantic graph message passing 至少有一个能对表示或节点分类带来正贡献。

## Verdict

Gate 0 当前不支持，判定为 invalidated。

## Evidence Against

Actor split0 解耦 smoke 中统一关闭 `E_far` 后：

- Current both：accuracy 0.263，final kNN purity 0.231。
- Loss-only：accuracy 0.266，final kNN purity 0.234，几乎等于 Original-only。
- Graph-only：accuracy 0.259，final kNN purity 0.229，四组最差。
- Original-only：accuracy 0.266，final kNN purity 0.234。

`Loss-only - Original-only` accuracy 为 -0.0007，`Graph-only - Original-only` accuracy 为 -0.0079。当前证据显示 semantic loss 没有明显正贡献，semantic graph message passing 疑似伤害分类表示。

## Boundary

该结论只覆盖 Actor split0 smoke。若要写诊断/负结果论文，需要在 Chameleon 和 Squirrel 上做最小复核；但它已经不支持把当前配置作为正向方法核心。
