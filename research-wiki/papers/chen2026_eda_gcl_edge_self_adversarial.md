---
type: paper
node_id: paper:chen2026_eda_gcl_edge_self_adversarial
title: "Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning Against Neighborhood Inconsistency"
authors: ["Chunchun Chen", "Xing Wei", "Jiayi Yang", "Chenrun Wang", "Yiwei Fu", "Yuxing Zhang", "Xin Sun", "Rui Fan", "Wei Ye"]
year: 2026
venue: "AAAI"
external_ids:
  arxiv: null
  doi: "10.1609/aaai.v40i24.39085"
  s2: null
tags: ["gcl", "node-classification", "adversarial-augmentation", "heterophily", "robustness"]
added: 2026-06-18T00:00:00Z
---

# Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning Against Neighborhood Inconsistency

## One-line thesis
Edge-level self-adversarial augmentation targets intra-view neighborhood inconsistency, improving GCL robustness and low-homophily performance.

## Reusable Ingredients
- Score adversarial edge perturbations through bidirectional edge-feature discrepancy.
- Generate pairwise adversarial views from the original graph.
- Use the adversarial views in the minimization stage of GCL training.

## Relevance to This Project
High-priority candidate for Actor, Chameleon, Squirrel, and noisy graph variants where random perturbation or homophily-biased propagation fails.

## Source
https://ojs.aaai.org/index.php/AAAI/article/view/39085

