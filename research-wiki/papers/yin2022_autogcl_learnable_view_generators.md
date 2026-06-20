---
type: paper
node_id: paper:yin2022_autogcl_learnable_view_generators
title: "AutoGCL: Automated Graph Contrastive Learning via Learnable View Generators"
authors: ["Yihang Yin", "Qingzhong Wang", "Siyu Huang", "Haoyi Xiong", "Xiang Zhang"]
year: 2022
venue: "AAAI"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "augmentation", "learnable-view-generator", "auto-augmentation"]
added: 2026-06-18T00:00:00Z
---

# AutoGCL: Automated Graph Contrastive Learning via Learnable View Generators

## One-line thesis
Learn graph view generators instead of relying on fixed node/edge perturbation policies.

## Reusable Ingredients
- Learn augmentation distributions conditioned on input graphs.
- Jointly train view generators, graph encoder, and classifier.
- Use view similarity and contrastive losses to encourage semantic preservation with topological variation.

## Relevance to This Project
Useful as a more ambitious replacement for fixed augmentation; adapt carefully because the original paper focuses heavily on graph-level tasks.

## Source
https://siyuhuang.github.io/papers/AAAI-2022-AutoGCL-Automated%20Graph%20Contrastive%20Learning%20via%20Learnable%20View%20Generators.pdf

