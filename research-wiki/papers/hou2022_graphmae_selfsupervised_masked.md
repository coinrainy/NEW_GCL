---
type: paper
node_id: paper:hou2022_graphmae_selfsupervised_masked
title: "GraphMAE: Self-Supervised Masked Graph Autoencoders"
authors: ["Zhenyu Hou", "Xiao Liu", "Yukuo Cen", "Yuxiao Dong", "Hongxia Yang", "Chunjie Wang", "Jie Tang"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2205.10803"
  doi: null
  s2: null
tags: ["graph-ssl", "generative", "masked-autoencoder", "baseline"]
added: 2026-06-17T17:04:41Z
---

# GraphMAE: Self-Supervised Masked Graph Autoencoders

## One-line thesis
Uses masked node-feature reconstruction with scaled cosine error as a generative graph SSL alternative to GCL.

## Problem / Gap
Contrastive graph SSL depends heavily on structural augmentation and complex training strategies. Earlier graph autoencoders had not reached their expected potential due to reconstruction objectives, training robustness, and error metrics.

## Method
GraphMAE masks node features and trains a graph autoencoder to reconstruct the masked features. It avoids reconstructing graph structure and instead uses feature reconstruction with a masking strategy. Scaled cosine error is used as the reconstruction metric to improve robustness.

## Key Results
- Evaluated on 21 public datasets across three graph learning tasks.
- Reported to consistently outperform both contrastive and generative state-of-the-art baselines.
- The abstract does not provide exact aggregate improvement numbers.

## Assumptions
- Node features contain enough semantic signal for masked reconstruction to learn useful representations.
- Reconstructing features is more robust than reconstructing graph structure for graph autoencoders.
- Scaled cosine error better matches graph feature reconstruction than common alternatives.

## Limitations / Failure Modes
- Performance may depend on feature quality and mask ratio.
- The abstract does not state behavior on feature-poor graphs or severe heterophily.
- Reconstruction objectives can learn shortcuts if raw features are already too predictive.

## Reusable Ingredients
- Masked node-feature reconstruction as a strong non-contrastive graph SSL baseline.
- Scaled cosine error for robust feature reconstruction.
- Broad evaluation across multiple graph task types.

## Open Questions
- When does masked feature reconstruction beat contrastive view alignment under frozen linear evaluation?
- How can reconstruction avoid copying raw-feature shortcuts while still improving downstream accuracy?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
GraphMAE is a mandatory killer baseline for positive graph SSL ideas; new methods should demonstrate gains beyond simple masked reconstruction, not only beyond older contrastive baselines.

## Abstract (original)

> Self-supervised learning (SSL) has been extensively explored in recent years. Particularly, generative SSL has seen emerging success in natural language processing and other AI fields, such as the wide adoption of BERT and GPT. Despite this, contrastive learning-which heavily relies on structural data augmentation and complicated training strategies-has been the dominant approach in graph SSL, while the progress of generative SSL on graphs, especially graph autoencoders (GAEs), has thus far not reached the potential as promised in other fields. In this paper, we identify and examine the issues that negatively impact the development of GAEs, including their reconstruction objective, training robustness, and error metric. We present a masked graph autoencoder GraphMAE that mitigates these issues for generative self-supervised graph pretraining. Instead of reconstructing graph structures, we propose to focus on feature reconstruction with both a masking strategy and scaled cosine error that benefit the robust training of GraphMAE. We conduct extensive experiments on 21 public datasets for three different graph learning tasks. The results manifest that GraphMAE-a simple graph autoencoder with careful designs-can consistently generate outperformance over both contrastive and generative state-of-the-art baselines. This study provides an understanding of graph autoencoders and demonstrates the potential of generative self-supervised pre-training on graphs.
