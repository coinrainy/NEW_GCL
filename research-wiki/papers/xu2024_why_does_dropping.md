---
type: paper
node_id: paper:xu2024_why_does_dropping
title: "Why Does Dropping Edges Usually Outperform Adding Edges in Graph Contrastive Learning?"
authors: ["Yanchen Xu", "Siqi Huang", "Hongyuan Zhang", "Xuelong Li"]
year: 2024
venue: "arXiv"
external_ids:
  arxiv: "2412.08128"
  doi: null
  s2: null
tags: ["gcl", "edge-augmentation", "theory", "aaai"]
added: 2026-06-17T17:04:46Z
---

# Why Does Dropping Edges Usually Outperform Adding Edges in Graph Contrastive Learning?

## One-line thesis
Explains why edge dropping often beats edge adding through Error Passing Rate and proposes adaptive edge add/drop augmentation.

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

> Graph contrastive learning (GCL) has been widely used as an effective self-supervised learning method for graph representation learning. However, how to apply adequate and stable graph augmentation to generating proper views for contrastive learning remains an essential problem. Dropping edges is a primary augmentation in GCL while adding edges is not a common method due to its unstable performance. To our best knowledge, there is no theoretical analysis to study why dropping edges usually outperforms adding edges. To answer this question, we introduce a new metric, namely Error Passing Rate (EPR), to quantify how a graph fits the network. Inspired by the theoretical conclusions and the idea of positive-incentive noise, we propose a novel GCL algorithm, Error-PAssing-based Graph Contrastive Learning (EPAGCL), which uses both edge adding and edge dropping as its augmentations. To be specific, we generate views by adding and dropping edges based on the weights derived from EPR. Extensive experiments on various real-world datasets are conducted to validate the correctness of our theoretical analysis and the effectiveness of our proposed algorithm. Our code is available at: https://github.com/hyzhang98/EPAGCL.

