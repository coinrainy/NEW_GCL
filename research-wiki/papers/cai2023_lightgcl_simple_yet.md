---
type: paper
node_id: paper:cai2023_lightgcl_simple_yet
title: "LightGCL: Simple Yet Effective Graph Contrastive Learning for Recommendation"
authors: ["Xuheng Cai", "Chao Huang", "Lianghao Xia", "Xubin Ren"]
year: 2023
venue: "ICLR 2023"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "recommendation", "svd"]
added: 2026-06-17T17:04:42Z
---

# LightGCL: Simple Yet Effective Graph Contrastive Learning for Recommendation

## One-line thesis
Uses SVD-based global collaborative augmentation for sparse graph recommendation.

## Problem / Gap
GCL recommenders often create views through stochastic node/edge perturbations or heuristic user clustering. These augmentations can damage intrinsic user-item semantics and be biased by noise, especially under sparse interactions.

## Method
LightGCL uses singular value decomposition to construct a global collaborative augmentation for graph recommendation. The SVD view refines the interaction structure without random perturbation, then contrastive learning aligns local graph-convolution signals with the global collaborative signal. The design keeps the recommender lightweight while targeting robustness to sparsity and popularity bias.

## Key Results
- Reported to improve over state-of-the-art recommendation baselines on several benchmark datasets.
- Further analyses report stronger robustness against data sparsity and popularity bias.
- Exact improvement numbers are not stated in the source snippet available here.

## Assumptions
- User-item interaction graphs contain useful low-rank collaborative structure recoverable by SVD.
- Recommendation sparsity/noise is better handled by global structural refinement than by random graph perturbation.
- The target domain is recommendation rather than general node classification.

## Limitations / Failure Modes
- The method is specialized to bipartite user-item recommendation graphs.
- Low-rank SVD views may miss local, rare, or long-tail signals not captured in leading components.
- The available source does not state behavior on heterophilic node-classification benchmarks.

## Reusable Ingredients
- SVD or low-rank collaborative views as deterministic, augmentation-free contrastive partners.
- Robustness checks for sparsity and popularity bias.
- A useful control for any GCL idea that claims low-rank/basis information is enough.

## Open Questions
- Can low-rank global views transfer from recommendation graphs to citation or heterophily node-classification graphs?
- How should SVD rank be chosen when downstream accuracy, robustness, and efficiency conflict?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant mainly as a low-rank view-generation ingredient and killer baseline for new method ideas; the project should adapt it only if it yields stable node-classification gains over simple PCA/SVD controls.
