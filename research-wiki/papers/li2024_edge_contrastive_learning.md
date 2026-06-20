---
type: paper
node_id: paper:li2024_edge_contrastive_learning
title: "Edge Contrastive Learning: An Augmentation-Free Graph Contrastive Learning Model"
authors: ["Yujun Li", "Hongyuan Zhang", "Yuan Yuan"]
year: 2024
venue: "arXiv"
external_ids:
  arxiv: "2412.11075"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "augmentation-free", "edge-contrast"]
added: 2026-06-17T17:13:12Z
---

# Edge Contrastive Learning: An Augmentation-Free Graph Contrastive Learning Model

## One-line thesis
Removes graph augmentation by contrasting edge representations; useful as an augmentation-free baseline or loss component under scarce labels.

## Problem / Gap
Most GCL methods treat edges as auxiliary structure while updating node features. Edge-level contrast is underexplored, partly because direct edge-based contrast can be computationally heavy.

## Method
AFECL performs augmentation-free edge-edge contrast. It builds edge features by concatenating embeddings of the two incident nodes, then defines edges connecting the same nodes as positive pairs and other edges as negative pairs. The method avoids explicit graph augmentation while learning edge features efficiently.

## Key Results
- Reported SOTA performance on link prediction and semi-supervised node classification with extremely scarce labels.
- Compared against recent SOTA GCL methods and some supervised GNNs according to the abstract.
- Exact numbers are not stated in source.

## Assumptions
- Edge representations built from incident node embeddings are sufficient for useful edge-level contrast.
- Positive pairs can be defined by repeated views of the same edge without augmentation.
- Edge-level supervision transfers to node classification and link prediction.

## Limitations / Failure Modes
- Negative edges may include semantically related or false-negative structures.
- The abstract does not state performance under heterophily or noisy edges.
- Concatenation-based edge features may be limited for higher-order motifs.

## Reusable Ingredients
- Augmentation-free edge contrast as a baseline or auxiliary loss.
- Edge feature construction via endpoint embedding concatenation.
- Scarce-label semi-supervised evaluation as a useful stress test.

## Open Questions
- Can edge-level contrast avoid false negatives on heterophilic or community-mixed graphs?
- Does edge contrast improve node representations beyond simpler link-prediction pretexts?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful as an augmentation-free comparator and possible loss component. A new node-classification method should test whether edge contrast alone already captures the claimed gain.

## Abstract (original)

> Graph contrastive learning (GCL) aims to learn representations from unlabeled graph data in a self-supervised manner and has developed rapidly in recent years. However, edgelevel contrasts are not well explored by most existing GCL methods. Most studies in GCL only regard edges as auxiliary information while updating node features. One of the primary obstacles of edge-based GCL is the heavy computation burden. To tackle this issue, we propose a model that can efficiently learn edge features for GCL, namely AugmentationFree Edge Contrastive Learning (AFECL) to achieve edgeedge contrast. AFECL depends on no augmentation consisting of two parts. Firstly, we design a novel edge feature generation method, where edge features are computed by embedding concatenation of their connected nodes. Secondly, an edge contrastive learning scheme is developed, where edges connecting the same nodes are defined as positive pairs, and other edges are defined as negative pairs. Experimental results show that compared with recent state-of-the-art GCL methods or even some supervised GNNs, AFECL achieves SOTA performance on link prediction and semi-supervised node classification of extremely scarce labels. The source code is available at https://github.com/YujunLi361/AFECL.
