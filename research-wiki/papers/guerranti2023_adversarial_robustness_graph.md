---
type: paper
node_id: paper:guerranti2023_adversarial_robustness_graph
title: "On the Adversarial Robustness of Graph Contrastive Learning Methods"
authors: ["Filippo Guerranti", "Zinuo Yi", "Anna Starovoit", "Rafiq Kamel", "Simon Geisler", "Stephan Günnemann"]
year: 2023
venue: "arXiv"
external_ids:
  arxiv: "2311.17853"
  doi: null
  s2: null
tags: ["gcl", "robustness", "adversarial-evaluation"]
added: 2026-06-17T17:04:45Z
---

# On the Adversarial Robustness of Graph Contrastive Learning Methods

## One-line thesis
Evaluates adversarial robustness of graph contrastive learning under adaptive structure attacks.

## Problem / Gap
Contrastive learning can improve adversarial robustness in images and text, but it is unclear whether GCL provides the same benefit on graphs. The paper targets robustness evaluation for GCL under graph-structure attacks.

## Method
The work introduces a robustness evaluation protocol for graph contrastive learning. It subjects GCL models to adaptive adversarial attacks on graph structure in the evasion scenario. The evaluation covers both node and graph classification tasks with multiple real-world datasets and attack strategies.

## Key Results
- Provides a comprehensive adversarial robustness evaluation protocol for GCL models.
- Evaluates node and graph classification under adaptive structural attacks.
- The abstract does not state a single headline accuracy or robustness number.

## Assumptions
- Evasion-time structure attacks are a meaningful threat model for learned graph representations.
- Robustness should be measured across both node-level and graph-level tasks.
- Adaptive attacks are needed to avoid overestimating GCL robustness.

## Limitations / Failure Modes
- The work is primarily evaluative rather than a new positive GCL method.
- The abstract does not identify a universally robust GCL method.
- Results may depend strongly on attack budget, dataset type, and downstream task.

## Reusable Ingredients
- Adaptive structural attack evaluation for GCL.
- Robustness protocol spanning node and graph classification.
- A cautionary check for any method claiming graph augmentation improves robustness.

## Open Questions
- Which GCL objectives improve robustness rather than only clean accuracy?
- Can robustness protocols be made cheap enough for early Gate0 screening?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful mainly as an audit protocol, not a default paper direction. Under the project objective, robustness diagnostics should support a positive method claim rather than become the main contribution by themselves.

## Abstract (original)

> Contrastive learning (CL) has emerged as a powerful framework for learning representations of images and text in a self-supervised manner while enhancing model robustness against adversarial attacks. More recently, researchers have extended the principles of contrastive learning to graph-structured data, giving birth to the field of graph contrastive learning (GCL). However, whether GCL methods can deliver the same advantages in adversarial robustness as their counterparts in the image and text domains remains an open question. In this paper, we introduce a comprehensive robustness evaluation protocol tailored to assess the robustness of GCL models. We subject these models to adaptive adversarial attacks targeting the graph structure, specifically in the evasion scenario. We evaluate node and graph classification tasks using diverse real-world datasets and attack strategies. With our work, we aim to offer insights into the robustness of GCL methods and hope to open avenues for potential future research directions.
