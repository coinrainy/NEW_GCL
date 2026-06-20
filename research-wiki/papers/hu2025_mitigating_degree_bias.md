---
type: paper
node_id: paper:hu2025_mitigating_degree_bias
title: "Mitigating Degree Bias Adaptively with Hard-to-Learn Nodes in Graph Contrastive Learning"
authors: ["Jingyu Hu", "Hongbo Bo", "Jun Hong", "Xiaowei Liu", "Weiru Liu"]
year: 2025
venue: "arXiv"
external_ids:
  arxiv: "2506.05214"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "degree-bias", "hardness-reweighting"]
added: 2026-06-17T17:13:15Z
---

# Mitigating Degree Bias Adaptively with Hard-to-Learn Nodes in Graph Contrastive Learning

## One-line thesis
Mitigates degree bias in GCL through hard-to-learn node reweighting and label-assisted positives.

## Problem / Gap
Node-classification performance can vary sharply with node degree. Existing GCL approaches can leave low-degree nodes with too few reliable positive pairs and noisy information because positives and negatives are weighted uniformly.

## Method
HAR, the Hardness Adaptive Reweighted contrastive loss, increases positive pairs by leveraging node labels and weights positive and negative pairs by learning hardness. SHARP extends HAR into a broader experimental framework for degree-bias mitigation. The design uses sample hardness to focus contrastive learning on nodes that are difficult to learn, especially low-degree nodes.

## Key Results
- Theoretical analysis and experiments validate SHARP according to the abstract.
- Experiments across four datasets report better performance than baselines at both global and degree levels.
- Exact per-dataset gains are not stated in source.

## Assumptions
- Degree is a meaningful axis of performance bias in the target node-classification graphs.
- Node labels can be leveraged to add positive pairs.
- Learning hardness is a reliable signal for weighting both positives and negatives.

## Limitations / Failure Modes
- Label-assisted positives may limit use in strictly unsupervised settings.
- Hardness estimates can be noisy early in training.
- The abstract does not state whether gains persist under heterophily or distribution shift.

## Reusable Ingredients
- Hardness-adaptive weighting for contrastive positives and negatives.
- Degree-stratified evaluation, not just global accuracy.
- Low-degree node focus as a practical robustness axis for GCL.

## Open Questions
- Can hardness weighting be made label-free without losing the degree-bias benefit?
- Does improving low-degree nodes trade off against high-degree or majority-regime accuracy?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant to reliable hard-negative and node-adaptive GCL ideation. Under the project objective, it is useful only if degree-level improvements also translate into stable global accuracy over strong baselines.

## Abstract (original)

> Graph Neural Networks (GNNs) often suffer from degree bias in node classification tasks, where prediction performance varies across nodes with different degrees. Several approaches, which adopt Graph Contrastive Learning (GCL), have been proposed to mitigate this bias. However, the limited number of positive pairs and the equal weighting of all positives and negatives in GCL still lead to low-degree nodes acquiring insufficient and noisy information. This paper proposes the Hardness Adaptive Reweighted (HAR) contrastive loss to mitigate degree bias. It adds more positive pairs by leveraging node labels and adaptively weights positive and negative pairs based on their learning hardness. In addition, we develop an experimental framework named SHARP to extend HAR to a broader range of scenarios. Both our theoretical analysis and experiments validate the effectiveness of SHARP. The experimental results across four datasets show that SHARP achieves better performance against baselines at both global and degree levels.
