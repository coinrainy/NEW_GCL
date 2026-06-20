---
type: claim
node_id: claim:acr_gcl_reduces_self_confirmation
title: "ACR-GCL reduces semantic rewiring self-confirmation"
status: supported
confidence: high
last_updated: 2026-06-20
---

# ACR-GCL 降低语义重连自确认率

## Claim

ACR-GCL 的异源候选边构造能显著降低 Emb-KNN 式语义重连的自确认率。

## Evidence

M1 中 ACR-GCL-min 在 4/4 设置上自确认率明显低于 Emb-KNN：

- Actor：9.28% vs 96.15%
- Chameleon：31.83% vs 90.23%
- Cora-50%：27.77% vs 98.00%
- Squirrel：17.50% vs 92.08%

Gate 0 中该现象仍成立：Actor ACR soft_topk/soft_gate 的 self-confirmation 约 0.069-0.070，显著低于 Emb-KNN 的 0.962；Chameleon ACR 为 0.347-0.444，低于 Emb-KNN 的 0.902。

## Boundary

该 claim 只说明自确认率下降，不自动推出节点分类 accuracy 提升。Gate 0 显示这条因果链目前断裂：低 self-confirmation 没有稳定带来更好的 final kNN purity、cosine gap 或 accuracy。
