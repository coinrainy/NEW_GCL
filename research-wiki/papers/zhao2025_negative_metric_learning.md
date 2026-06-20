---
type: paper
node_id: paper:zhao2025_negative_metric_learning
title: "Negative Metric Learning for Graphs"
authors: ["Yiyang Zhao", "Chengpei Wu", "Lilin Zhang", "Ning Yang"]
year: 2025
venue: "arXiv"
external_ids:
  arxiv: "2505.10307"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "false-negative", "negative-metric", "bilevel"]
added: 2026-06-17T17:16:29Z
---

# Negative Metric Learning for Graphs

## One-line thesis
Learns a negative metric network to mitigate false negatives in graph contrastive learning, useful as a loss-side upgrade for node classification.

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

> Graph contrastive learning (GCL) often suffers from false negatives, which degrades the performance on downstream tasks. The existing methods addressing the false negative issue usually rely on human prior knowledge, still leading GCL to suboptimal results. In this paper, we propose a novel Negative Metric Learning (NML) enhanced GCL (NML-GCL). NML-GCL employs a learnable Negative Metric Network (NMN) to build a negative metric space, in which false negatives can be distinguished better from true negatives based on their distance to anchor node. To overcome the lack of explicit supervision signals for NML, we propose a joint training scheme with bi-level optimization objective, which implicitly utilizes the self-supervision signals to iteratively optimize the encoder and the negative metric network. The solid theoretical analysis and the extensive experiments conducted on widely used benchmarks verify the superiority of the proposed method.

