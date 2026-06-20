---
type: paper
node_id: paper:li2025_uncertaintyguided_graph_contrastive
title: "Uncertainty-guided Graph Contrastive Learning from a Unified Perspective"
authors: ["Zhiqiang Li", "Jie Wang", "Jianqing Liang", "Junbiao Cui", "Xingwang Zhao", "Jiye Liang"]
year: 2025
venue: "IJCAI 2025"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "uncertainty", "augmentation", "ijcai"]
added: 2026-06-17T17:04:45Z
---

# Uncertainty-guided Graph Contrastive Learning from a Unified Perspective

## One-line thesis
Uses sample uncertainty to guide multi-scale augmentation and weighted contrastive learning.

## Problem / Gap
Current GCL success depends strongly on augmentation choices and contrastive objectives. The paper targets a unified way to coordinate these choices using sample uncertainty.

## Method
UGCL introduces sample uncertainty as a metric for class ambiguity at the individual-sample level. It uses this uncertainty to design a multi-scale data augmentation strategy and a weighted graph contrastive loss. The theory frames uncertainty as a coordinator for the overall optimization objective.

## Key Results
- The available source states that UGCL significantly enhances embedding quality.
- The paper provides theoretical analysis showing uncertainty can coordinate optimization objectives.
- Exact benchmark numbers are not stated in the available source snippet.

## Assumptions
- Sample uncertainty is a reliable proxy for ambiguity and training difficulty.
- Multi-scale augmentation should depend on uncertainty rather than fixed perturbation strength.
- Weighted contrastive losses can reduce harmful uniform treatment of samples.

## Limitations / Failure Modes
- Uncertainty estimates may be unstable early in training.
- The available source does not state how UGCL behaves under severe label scarcity or distribution shift.
- A unified uncertainty mechanism may still need dataset-specific calibration.

## Reusable Ingredients
- Sample-uncertainty scoring for adaptive augmentation.
- Uncertainty-weighted contrastive loss.
- Multi-scale augmentation policy driven by ambiguity rather than random perturbation.

## Open Questions
- How can uncertainty be estimated without leaking labels or overfitting to pseudo-labels?
- Does uncertainty guidance improve hard-negative selection separately from augmentation choice?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Directly relevant to GCL-GAP-003 and node-adaptive GCL. It is a key prior for new ideas using uncertainty, so novelty must come from a distinct mechanism or stronger empirical protocol.
