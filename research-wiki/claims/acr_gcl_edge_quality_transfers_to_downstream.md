---
type: claim
node_id: claim:acr_gcl_edge_quality_transfers_to_downstream
title: "ACR-GCL edge quality transfers to downstream representation and accuracy"
status: invalidated
confidence: medium
last_updated: 2026-06-20
---

# ACR-GCL 边质量可转化为下游收益

## Claim

ACR-GCL 降低 self-confirmation 或提升 semantic edge purity 后，会带来更好的 final kNN purity、cosine gap 或节点分类 accuracy。

## Verdict

Gate 0 当前不支持，判定为 invalidated。

## Evidence Against

- Actor：ACR soft_topk/soft_gate self-confirmation 只有约 0.069-0.070，但 accuracy 0.264-0.265，低于 Single-X 0.272；final kNN purity 0.230-0.233，低于 Single-G 0.236。
- Chameleon：G0-M1 中 ACR soft_gate 的离线边纯度 0.586，高于 best control 0.536；但 G0-M2 中 ACR accuracy 0.308，低于 Emb-KNN 0.317，final kNN purity 0.538，低于 Single-G 0.544。
- Actor 内 self-confirmation 与 test accuracy 的 Spearman 相关为 -0.084，semantic purity 与 final kNN purity 的相关为 -0.423，说明局部机制链条没有成立。

## Boundary

该结论基于 Gate 0 诊断，不是完整主表。它足够阻止继续按 broad method claim 扩展主实验，但若未来提出全新机制，需要重新验证。
