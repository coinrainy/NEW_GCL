---
type: claim
node_id: claim:acr_gcl_broad_accuracy_improvement
title: "ACR-GCL broadly improves node classification"
status: not_supported
confidence: high
last_updated: 2026-06-20
---

# ACR-GCL 通用提升节点分类

## Claim

ACR-GCL 在异配图、稀疏图、噪声边图中普遍提升节点分类。

## Verdict

当前不支持。

## Evidence Against

- B1 要求至少 3/4 设置同时超过 Single-X、Single-G、Emb-KNN；当前严格只有 Squirrel 通过。
- Actor：ACR 26.56 < Single-X 27.19。
- Chameleon：M1 ACR 28.29 < Emb-KNN 31.36、Single-G 30.41、Single-X 30.19。
- Cora-50%：ACR 52.14 < Single-X 54.67。
- 噪声边图 setting 尚未运行。
- Gate 0 进一步削弱该 claim：Actor/Chameleon 上低 self-confirmation 和更高离线边纯度没有稳定转化为 final kNN purity、cosine gap 或 accuracy。
- Actor split0 解耦显示 semantic loss 单独几乎等于 Original-only，semantic graph message passing 反而疑似有害。

## Boundary

该 claim 不能写入论文主结论。Gate 0 后不建议继续为该 claim 扩展主实验；若未来有全新机制而非当前 ACR-GCL 配置，可重新打开。
