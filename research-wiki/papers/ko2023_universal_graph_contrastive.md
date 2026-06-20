---
type: paper
node_id: paper:ko2023_universal_graph_contrastive
title: "Universal Graph Contrastive Learning with a Novel Laplacian Perturbation"
authors: ["Taewook Ko", "Yoonhyuk Choi", "Chong-Kwon Kim"]
year: 2023
venue: "UAI 2023"
external_ids:
  arxiv: null
  doi: null
  s2: null
tags: ["gcl", "spectral", "laplacian", "uai"]
added: 2026-06-17T17:04:43Z
---

# Universal Graph Contrastive Learning with a Novel Laplacian Perturbation

## One-line thesis
Uses Laplacian perturbation and spectral convolution to support diverse graph types.

## Problem / Gap
Common GCL perturbations such as deleting edges, adding nodes, random walks, or feature masking can be unstable and graph-type-specific. The paper seeks a more universal perturbation mechanism.

## Method
The framework introduces Laplacian perturbation as an indirect graph perturbation method. A spectral graph convolution based on the Laplacian extracts representations from diverse graph types. The contrastive objective learns from perturbed graphs while avoiding direct random edits to nodes or edges.

## Key Results
- The paper reports applicability across diverse graph types.
- The available source states that Laplacian perturbation maintains perturbation effects while providing a more stable approach.
- Exact benchmark numbers are not stated in the available source snippet.

## Assumptions
- Laplacian-space perturbation is more stable than direct graph editing.
- Spectral graph convolution can handle the graph types targeted by the paper.
- Diverse graph mining tasks share enough structure for a universal GCL mechanism.

## Limitations / Failure Modes
- Spectral methods may introduce computational or approximation costs on large graphs.
- The available source does not state behavior on noisy features or heterophily-specific benchmarks.
- Universality claims need careful testing against specialized methods.

## Reusable Ingredients
- Laplacian perturbation as an indirect augmentation mechanism.
- Spectral convolution paired with contrastive learning.
- A universality baseline for methods claiming broad graph-type coverage.

## Open Questions
- When is Laplacian perturbation preferable to learnable spectral filters like PolyGCL?
- Can Laplacian perturbation be made node-adaptive rather than global?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant to spectral and perturbation-based GCL ideas, especially as a baseline for claims about stable graph augmentation across datasets.
