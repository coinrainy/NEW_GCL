---
type: paper
node_id: paper:velikovi2018_deep_graph_infomax
title: "Deep Graph Infomax"
authors: ["Petar Veličković", "William Fedus", "William L. Hamilton", "Pietro Liò", "Yoshua Bengio", "R Devon Hjelm"]
year: 2018
venue: "arXiv"
external_ids:
  arxiv: "1809.10341"
  doi: null
  s2: null
local_pdf: "../../literature/pdfs/1809.10341.pdf"
tags: []
added: 2026-06-17T16:24:24Z
---

# Deep Graph Infomax

## One-line thesis
_TODO: fill in after reading._

## Problem / Gap
_TODO._

## Method
_TODO._

## Key Results
_TODO._

## Assumptions
_TODO._

## Limitations / Failure Modes
_TODO._

## Reusable Ingredients
_TODO._

## Open Questions
_TODO._

## Claims
_TODO._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
_TODO._

## Abstract (original)

> We present Deep Graph Infomax (DGI), a general approach for learning node representations within graph-structured data in an unsupervised manner. DGI relies on maximizing mutual information between patch representations and corresponding high-level summaries of graphs---both derived using established graph convolutional network architectures. The learnt patch representations summarize subgraphs centered around nodes of interest, and can thus be reused for downstream node-wise learning tasks. In contrast to most prior approaches to unsupervised learning with GCNs, DGI does not rely on random walk objectives, and is readily applicable to both transductive and inductive learning setups. We demonstrate competitive performance on a variety of node classification benchmarks, which at times even exceeds the performance of supervised learning.
