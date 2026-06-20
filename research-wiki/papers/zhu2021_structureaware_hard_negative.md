---
type: paper
node_id: paper:zhu2021_structureaware_hard_negative
title: "Structure-Aware Hard Negative Mining for Heterogeneous Graph Contrastive Learning"
authors: ["Yanqiao Zhu", "Yichen Xu", "Hejie Cui", "Carl Yang", "Qiang Liu", "Shu Wu"]
year: 2021
venue: "arXiv"
external_ids:
  arxiv: "2108.13886"
  doi: null
  s2: null
tags: ["gcl", "hard-negative", "heterogeneous-graph", "structure-aware"]
added: 2026-06-17T17:13:20Z
---

# Structure-Aware Hard Negative Mining for Heterogeneous Graph Contrastive Learning

## One-line thesis
Mines structure-aware hard negatives in heterogeneous graph contrastive learning.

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

> Recently, heterogeneous Graph Neural Networks (GNNs) have become a de facto model for analyzing HGs, while most of them rely on a relative large number of labeled data. In this work, we investigate Contrastive Learning (CL), a key component in self-supervised approaches, on HGs to alleviate the label scarcity problem. We first generate multiple semantic views according to metapaths and network schemas. Then, by pushing node embeddings corresponding to different semantic views close to each other (positives) and pulling other embeddings apart (negatives), one can obtain informative representations without human annotations. However, this CL approach ignores the relative hardness of negative samples, which may lead to suboptimal performance. Considering the complex graph structure and the smoothing nature of GNNs, we propose a structure-aware hard negative mining scheme that measures hardness by structural characteristics for HGs. By synthesizing more negative nodes, we give larger weights to harder negatives with limited computational overhead to further boost the performance. Empirical studies on three real-world datasets show the effectiveness of our proposed method. The proposed method consistently outperforms existing state-of-the-art methods and notably, even surpasses several supervised counterparts.

