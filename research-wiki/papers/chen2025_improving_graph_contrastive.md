---
type: paper
node_id: paper:chen2025_improving_graph_contrastive
title: "Improving Graph Contrastive Learning with Community Structure"
authors: ["Xiang Chen", "Kun Yue", "Liang Duan", "Lixing Yu"]
year: 2025
venue: "UAI 2025"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "community", "efficiency", "node-classification"]
added: 2026-06-17T17:04:45Z
---

# Improving Graph Contrastive Learning with Community Structure

## One-line thesis
Uses community structures to reduce node-pair contrast cost and capture essential structure information.

## Problem / Gap
GCL can require expensive exhaustive node-pair contrast and repetitive GNN message passing. The paper targets efficiency while preserving the structural information needed for downstream tasks.

## Method
The method exploits community structure to reduce the number of node pairs used in contrastive loss calculation. It treats communities as a structural abstraction for selecting informative contrastive relations. The paper also provides theoretical support that the model captures essential structural information for downstream learning.

## Key Results
- The available source reports significant GCL efficiency improvement by reducing node-pair comparisons.
- The method is reported to preserve essential structure information for downstream tasks.
- Exact speedup or accuracy numbers are not stated in the available source snippet.

## Assumptions
- Community structure is meaningful and recoverable in the target graphs.
- Community-level abstraction can replace many exhaustive node-pair contrasts without losing key supervision.
- Downstream labels correlate with community-level structural signals.

## Limitations / Failure Modes
- Graphs without clear communities may not benefit.
- Community detection quality can become a hidden dependency.
- The available source does not state behavior under heterophily, noisy topology, or weak community-label alignment.

## Reusable Ingredients
- Community-aware pair reduction for efficient GCL objectives.
- Theoretical framing that links contrastive efficiency to retained structural information.
- A scalability baseline for any proposed contrastive objective with many node pairs.

## Open Questions
- When do communities become false positives for contrastive learning?
- Can community-aware contrast be combined with uncertainty filters to avoid harmful pair reduction?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful as an efficiency and structure-preservation reference, but new project ideas should avoid relying on community assumptions unless they show stable accuracy gains under strict baselines.
