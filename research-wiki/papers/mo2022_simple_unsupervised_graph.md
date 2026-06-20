---
type: paper
node_id: paper:mo2022_simple_unsupervised_graph
title: "Simple Unsupervised Graph Representation Learning"
authors: ["Yujie Mo", "Liang Peng", "Jie Xu", "Xiaoshuang Shi", "Xiaofeng Zhu"]
year: 2022
venue: "AAAI 2022"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "simple-baseline", "unsupervised"]
added: 2026-06-17T17:04:39Z
---

# Simple Unsupervised Graph Representation Learning

## One-line thesis
Uses a multiplet loss over structural and neighbor information for efficient unsupervised graph representation learning.

## Problem / Gap
Graph representation learning needed simple and efficient unsupervised objectives that avoid overly complex contrastive pipelines. The paper targets effective contrastive learning from structural and neighbor information.

## Method
SUGRL introduces a multiplet loss that uses complementary structural and neighbor information. The loss enlarges inter-class variation while adding an upper-bound term to keep positive embeddings at finite distance from anchors. This reduces intra-class variation without relying on a heavy augmentation pipeline.

## Key Results
- The available source describes the method as effective and efficient for unsupervised graph representation learning.
- Exact benchmark numbers are not stated in the available source snippet.

## Assumptions
- Structural information and neighbor information provide complementary signals.
- Positive-anchor distances should be bounded rather than collapsed arbitrarily.
- A simple objective can compete with more complex GCL designs.

## Limitations / Failure Modes
- The available source does not state performance under heterophily, noisy graphs, or distribution shift.
- Simple structural/neighbor objectives may inherit homophily assumptions.
- Exact failure cases are not stated in source.

## Reusable Ingredients
- Multiplet loss combining structural and neighbor information.
- Upper-bound positive-distance regularization to reduce intra-class variation.
- A simplicity baseline for proposed unsupervised graph representation methods.

## Open Questions
- When is a multiplet objective enough compared with learned augmentations?
- Does the objective remain useful when neighbors are mostly cross-class?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Important as a simple baseline: a positive-method paper should beat compact objectives like SUGRL before adding complex adaptive modules.
