---
type: claim
node_id: claim:acr_gcl_conditional_sparse_squirrel_signal
title: "ACR-GCL has conditional positive signals on Squirrel and sparse Cora"
status: partial
confidence: medium
last_updated: 2026-06-20
---

# ACR-GCL 的条件性阳性信号

## Claim

ACR-GCL 在 Squirrel 和部分稀疏图设置上有潜在收益。

## Evidence

- Squirrel：M1 ACR 28.15，高于 Emb-KNN 27.03、Single-G 27.41、Single-X 23.47；targeted fix 2 的 `soft_gate_far005` 到 29.55。
- Cora-50%：M1 ACR 52.14，高于 Emb-KNN 51.69、Single-G 38.78、Random 45.82，但低于 Single-X 54.67。

## Boundary

这是条件性和 pilot 级别证据，不足以支撑统一方法 claim。Gate 0 后，该 claim 只能作为诊断/负结果论文中的“例外或阳性参照”保留；需要 Squirrel 表示几何诊断和 loss/message-passing 解耦解释其来源。
