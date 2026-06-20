---
type: paper
node_id: paper:zeng2022_imgcl_revisiting_graph
title: "ImGCL: Revisiting Graph Contrastive Learning on Imbalanced Node Classification"
authors: ["Liang Zeng", "Lanqing Li", "Ziqi Gao", "Peilin Zhao", "Jian Li"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2205.11332"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "class-imbalance", "sampling"]
added: 2026-06-17T17:13:16Z
---

# ImGCL: Revisiting Graph Contrastive Learning on Imbalanced Node Classification

## One-line thesis
Improves imbalanced node classification through progressively balanced sampling and graph contrastive learning.

## Problem / Gap
_TODO._

## Method
_TODO._

## Key Results
_TODO._

## Assumptions
_TODO._

## Limitations / Failure Modes
_TODO._

## Reusable Ingredients
_TODO._

## Open Questions
_TODO._

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
_TODO._

## Abstract (original)

> Graph contrastive learning (GCL) has attracted a surge of attention due to its superior performance for learning node/graph representations without labels. However, in practice, the underlying class distribution of unlabeled nodes for the given graph is usually imbalanced. This highly imbalanced class distribution inevitably deteriorates the quality of learned node representations in GCL. Indeed, we empirically find that most state-of-the-art GCL methods cannot obtain discriminative representations and exhibit poor performance on imbalanced node classification. Motivated by this observation, we propose a principled GCL framework on Imbalanced node classification (ImGCL), which automatically and adaptively balances the representations learned from GCL without labels. Specifically, we first introduce the online clustering based progressively balanced sampling (PBS) method with theoretical rationale, which balances the training sets based on pseudo-labels obtained from learned representations in GCL. We then develop the node centrality based PBS method to better preserve the intrinsic structure of graphs, by upweighting the important nodes of the given graph. Extensive experiments on multiple imbalanced graph datasets and imbalanced settings demonstrate the effectiveness of our proposed framework, which significantly improves the performance of the recent state-of-the-art GCL methods. Further experimental ablations and analyses show that the ImGCL framework consistently improves the representation quality of nodes in under-represented (tail) classes.

