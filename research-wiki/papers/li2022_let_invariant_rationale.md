---
type: paper
node_id: paper:li2022_let_invariant_rationale
title: "Let Invariant Rationale Discovery Inspire Graph Contrastive Learning"
authors: ["Sihang Li", "Xiang Wang", "An zhang", "Yingxin Wu", "Xiangnan He", "Tat-Seng Chua"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2206.07869"
  doi: null
  s2: null
tags: ["gcl", "rationale", "semantic-augmentation"]
added: 2026-06-17T17:04:40Z
---

# Let Invariant Rationale Discovery Inspire Graph Contrastive Learning

## One-line thesis
Learns rationale-aware graph views to preserve instance-discriminative semantics during contrastive learning.

## Problem / Gap
Random graph augmentations can remove semantic information, while domain-knowledge augmentations do not generalize well. The paper targets augmentation that preserves instance-discriminative salient semantics.

## Method
RGCL connects graph contrastive learning with invariant rationale discovery. An unsupervised rationale generator identifies salient features for graph instance discrimination. The method then creates rationale-aware views and uses them for contrastive pre-training before downstream fine-tuning.

## Key Results
- Visual inspections on MNIST-Superpixel and MUTAG show rationales capturing distinguishing semantic nodes.
- Reported state-of-the-art performance on biochemical molecule and social network benchmark datasets.
- Exact numeric gains are not stated in source.

## Assumptions
- Instance-discriminative rationales can be discovered without supervision.
- Preserving rationales yields better augmentations than random corruption.
- Downstream graph tasks benefit from rationale-aware pretraining.

## Limitations / Failure Modes
- Rationale quality can be hard to verify without labels or domain inspection.
- The abstract focuses on graph-level datasets, so node-classification transfer is not stated.
- The rationale generator may preserve spurious but discriminative shortcuts.

## Reusable Ingredients
- Rationale-aware augmentation as a semantic-preservation mechanism.
- Visual rationale inspection as a qualitative sanity check.
- Separation between salient substructure and non-salient perturbable context.

## Open Questions
- Can rationale discovery be adapted to node-level heterophily without label leakage?
- How can false rationales be detected before they bias contrastive views?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Highly relevant to GCL-GAP-001: it gives a semantic-preserving augmentation template, but project ideas must prove downstream gains rather than only better-looking rationales.

## Abstract (original)

> Leading graph contrastive learning (GCL) methods perform graph augmentations in two fashions: (1) randomly corrupting the anchor graph, which could cause the loss of semantic information, or (2) using domain knowledge to maintain salient features, which undermines the generalization to other domains. Taking an invariance look at GCL, we argue that a high-performing augmentation should preserve the salient semantics of anchor graphs regarding instance-discrimination. To this end, we relate GCL with invariant rationale discovery, and propose a new framework, Rationale-aware Graph Contrastive Learning (RGCL). Specifically, without supervision signals, RGCL uses a rationale generator to reveal salient features about graph instance-discrimination as the rationale, and then creates rationale-aware views for contrastive learning. This rationale-aware pre-training scheme endows the backbone model with the powerful representation ability, further facilitating the fine-tuning on downstream tasks. On MNIST-Superpixel and MUTAG datasets, visual inspections on the discovered rationales showcase that the rationale generator successfully captures the salient features (i.e. distinguishing semantic nodes in graphs). On biochemical molecule and social network benchmark datasets, the state-of-the-art performance of RGCL demonstrates the effectiveness of rationale-aware views for contrastive learning. Our codes are available at https://github.com/lsh0520/RGCL.
