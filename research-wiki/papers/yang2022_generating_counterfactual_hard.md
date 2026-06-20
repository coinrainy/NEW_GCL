---
type: paper
node_id: paper:yang2022_generating_counterfactual_hard
title: "Generating Counterfactual Hard Negative Samples for Graph Contrastive Learning"
authors: ["Haoran Yang", "Hongxu Chen", "Sixiao Zhang", "Xiangguo Sun", "Qian Li", "Xiangyu Zhao", "Guandong Xu"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2207.00148"
  doi: null
  s2: null
tags: ["gcl", "hard-negative", "counterfactual", "augmentation"]
added: 2026-06-17T17:13:18Z
---

# Generating Counterfactual Hard Negative Samples for Graph Contrastive Learning

## One-line thesis
Generates counterfactual hard negatives for contrastive graph representation learning.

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

> Graph contrastive learning has emerged as a powerful tool for unsupervised graph representation learning. The key to the success of graph contrastive learning is to acquire high-quality positive and negative samples as contrasting pairs for the purpose of learning underlying structural semantics of the input graph. Recent works usually sample negative samples from the same training batch with the positive samples, or from an external irrelevant graph. However, a significant limitation lies in such strategies, which is the unavoidable problem of sampling false negative samples. In this paper, we propose a novel method to utilize \textbf{C}ounterfactual mechanism to generate artificial hard negative samples for \textbf{G}raph \textbf{C}ontrastive learning, namely \textbf{CGC}, which has a different perspective compared to those sampling-based strategies. We utilize counterfactual mechanism to produce hard negative samples, which ensures that the generated samples are similar to, but have labels that different from the positive sample. The proposed method achieves satisfying results on several datasets compared to some traditional unsupervised graph learning methods and some SOTA graph contrastive learning methods. We also conduct some supplementary experiments to give an extensive illustration of the proposed method, including the performances of CGC with different hard negative samples and evaluations for hard negative samples generated with different similarity measurements.

