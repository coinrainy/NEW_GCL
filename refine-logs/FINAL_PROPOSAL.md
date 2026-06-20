# BPMC Final Proposal

**Method**: Boundary-Preserving Message Coarsening for Node Classification  
**Verdict**: Weak Go / strict Gate0-only  
**Date**: 2026-06-21

## Problem Anchor

节点分类中的 message passing 经常在两类区域失败：同配区域里大量邻居消息冗余，导致过平滑和重复证据；异配或类别边界区域里，少量高差异消息可能是关键分类证据，但会被均值聚合或普通 attention 稀释。

## Method Thesis

Node classification needs a bounded local evidence set, not every neighbor message. BPMC compresses redundant homophilic messages into consensus prototypes while explicitly preserving high-discrepancy boundary messages that averaging would erase.

## Method

1. 对每个节点构造 incoming message tokens：`m_ij = phi(x_i, x_j, structural_stats_ij)`。
2. 在每个 ego-network 内聚类/合并冗余消息，得到少量 consensus tokens。
3. 根据 message-to-center discrepancy、message-to-consensus discrepancy 和 structural statistics 保留少量 boundary tokens。
4. 用轻量 attention/readout 聚合 center token、consensus tokens 和 boundary tokens，输出节点表示或分类 logits。

## Dominant Contribution

BPMC 的贡献是 **boundary-preserving local message budget**：它不是普通 token pruning、不是固定多 hop tokenization、不是 edge/message dropout，而是在节点局部证据层面同时做 redundancy compression 和 boundary preservation。

## Explicitly Rejected Complexity

- 不使用 label-derived homophily 或 test label。
- 不引入 compatibility matrix。
- 不做 semantic rewiring、node-wise reliability gate、probe-preserving basis sketch。
- 不把方法包装成 generic graph Transformer。
- 不把 efficiency 作为主 claim；accuracy-first。

## Claims Allowed Only If Gate0 Passes

1. BPMC improves node classification by preserving boundary evidence while compressing redundant messages.
2. Boundary preservation is necessary: `bpmc_no_boundary` and `random_merge` should underperform full BPMC.
3. BPMC is not just larger attention: full-attention / matched-parameter controls should not explain gains.

## Main Risks

- Novelty risk: Tokenphormer, NAGphormer, SwapGT, Redundancy-Free Message Passing.
- Baseline risk: `basis_concat_lr` and simple full attention may match or exceed BPMC.
- Dataset risk: gains may occur only on heterophily or only on homophily.
- Ablation risk: boundary token preservation may not matter.

## Gate Policy

Proceed only to cheap Gate0. If Gate0 misses a hard condition in `refine-logs/EXPERIMENT_PLAN.md`, do not immediately discard the route. First run a bounded triage: identify whether the miss is caused by implementation/training instability, an unfair or mismatched control, or a single fixable method choice. Allow at most 2 minimal rescue iterations with predeclared hypotheses and the same Gate0 comparison set.

Stop or pivot if the rescue still cannot beat direct controls/full attention, if boundary preservation remains irrelevant, if gains require dataset-specific tuning, or if the evidence only supports diagnostics/efficiency rather than accuracy-first method improvement.
