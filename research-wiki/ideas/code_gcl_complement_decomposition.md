---
type: idea
node_id: idea:code_gcl_complement_decomposition
title: "CoDe-GCL: Complement Decomposition Graph Contrastive Learning"
stage: backup_paper_only
outcome: backup_not_selected
created: 2026-06-20
based_on:
  - paper:anonymous2025_less_is_more_simple_gcl
  - paper:guo2026_propgcl_unleashing_propagation
target_gaps:
  - GCL-GAP-002
  - GCL-GAP-005
---

# CoDe-GCL: Complement Decomposition Graph Contrastive Learning

## 状态

Backup idea from GateMix idea-discovery. Not selected for immediate Gate 0 because GateMix is cheaper and more directly tied to the ACR/GSC failure lessons.

## 核心假设

异配图上的有用信息常在“不能被邻域解释”的 ego residual 里。把表示分解成 structure-predictable component 与 ego residual component，可能比固定 graph view 或简单 concat 更适合 node classification。

## 方法摘要

1. 用 propagation branch 预测或解释一部分 feature/embedding。
2. 用 residual branch 保留不能被邻域解释的 ego signal。
3. graph branch 只对 predictable component 做 contrast，residual branch 用 CCA/VICReg-style objective 保持非平滑信息。

## 风险

与 residual GNN、decoupled propagation、GraphACL/PROPGCL 接近；如果不能超过 MLP+GCN concat 或 Less-is-More-style two-view，不能作为主线。
