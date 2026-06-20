---
type: paper
node_id: paper:chen2024_polygcl_graph_contrastive
title: "PolyGCL: Graph Contrastive Learning via Learnable Spectral Polynomial Filters"
authors: ["Jingyu Chen", "Runlin Lei", "Zhewei Wei"]
year: 2024
venue: "ICLR 2024 Spotlight"
external_ids:
  arxiv: null
  doi: null
  s2: null
local_pdf: "../../literature/pdfs/chen2024_polygcl.pdf"
tags: ["graph-contrastive-learning", "spectral", "heterophily"]
added: 2026-06-17T16:24:25Z
---

# PolyGCL: Graph Contrastive Learning via Learnable Spectral Polynomial Filters

## One-line thesis
PolyGCL contrasts learnable low-pass and high-pass spectral views to improve GCL on both homophilic and heterophilic graphs.

## Problem / Gap
Standard GCL pipelines often rely on graph augmentations and low-pass GNN encoders, which can underuse high-frequency information needed for heterophily. The paper asks whether learnable spectral polynomial filters can create better contrastive views.

## Method
PolyGCL builds learnable polynomial graph filters to produce low-pass and high-pass graph views. It contrasts representations from these spectral views instead of depending only on random perturbations. The method is motivated by the need to preserve homophilic smooth signals while also exposing heterophilic high-frequency signals.

## Key Results
- Reported as an ICLR 2024 Spotlight method.
- The available source states improved GCL on both homophilic and heterophilic graphs.
- Exact dataset-level numbers are not stated in the available source snippet.

## Assumptions
- Low-pass and high-pass spectral components correspond to useful complementary semantics.
- Learnable polynomial filters can approximate the needed spectral responses without expensive eigendecomposition.
- Heterophily requires preserving high-frequency information rather than only smoothing neighborhoods.

## Limitations / Failure Modes
- Spectral filtering introduces additional design choices for polynomial order and filter parameterization.
- The available source does not state robustness under noisy features, missing edges, or distribution shift.
- A new method can easily collide with PolyGCL if it merely rebrands low/high-frequency fusion.

## Reusable Ingredients
- Low-pass/high-pass contrastive views as a heterophily-aware GCL template.
- Learnable polynomial filters as a controllable alternative to random augmentations.
- Mandatory spectral controls for any project idea based on propagation trajectories or frequency mixing.

## Open Questions
- Which nodes need high-pass information, and can the policy be made node-adaptive?
- Do learned spectral views outperform simpler fixed filters or feature-only baselines under strict frozen evaluation?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Directly relevant to GCL-GAP-002: any new heterophily-aware method must be distinguished from PolyGCL by node-adaptive policy, stronger controls, or a clearly different mechanism.
