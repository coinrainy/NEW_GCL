---
type: paper
node_id: paper:hassani2020_contrastive_multiview_representation
title: "Contrastive Multi-View Representation Learning on Graphs"
authors: ["Kaveh Hassani", "Amir Hosein Khasahmadi"]
year: 2020
venue: "arXiv"
external_ids:
  arxiv: "2006.05582"
  doi: null
  s2: null
local_pdf: "../../literature/pdfs/2006.05582.pdf"
tags: []
added: 2026-06-17T16:24:24Z
---

# Contrastive Multi-View Representation Learning on Graphs

## One-line thesis
MVGRL learns node and graph representations by contrasting first-order neighborhood encodings with graph diffusion views.

## Problem / Gap
Graph SSL needed view designs that work for both node-level and graph-level representations. The paper studies which structural views are actually helpful instead of blindly increasing view count or scale.

## Method
MVGRL contrasts structural graph views produced from first-order neighbors and graph diffusion. It evaluates multi-view and multi-scale contrast but finds that more than two views or multi-scale encodings do not improve performance. The core design aligns encodings from local neighborhood structure and diffusion-based global structure.

## Key Results
- New state-of-the-art results on 8 out of 8 node and graph classification benchmarks under linear evaluation.
- Cora accuracy is reported as 86.8%, a 5.5% relative improvement over previous state-of-the-art.
- Reddit-Binary accuracy is reported as 84.5%, a 2.4% relative improvement; the method outperforms supervised baselines on 4 out of 8 benchmarks.

## Assumptions
- First-order neighborhoods and graph diffusion provide complementary structural views.
- Linear evaluation is a suitable protocol for judging representation quality.
- More views are not necessarily better for graph contrastive learning.

## Limitations / Failure Modes
- The abstract does not discuss heterophily-specific behavior.
- Diffusion views may encode smoothing assumptions that can fail on non-homophilous graphs.
- The method still depends on the chosen diffusion construction.

## Reusable Ingredients
- First-order vs diffusion view contrast as a classic GCL baseline.
- A negative lesson: increasing view count or multi-scale contrast is not automatically useful.
- Linear evaluation protocol spanning node and graph classification.

## Open Questions
- When does diffusion help rather than oversmooth?
- Can node-adaptive diffusion replace a fixed graph diffusion view?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Core baseline for graph-view contrast. New GCL ideas should beat MVGRL-style diffusion/local contrast or explain why their target regime differs.

## Abstract (original)

> We introduce a self-supervised approach for learning node and graph level representations by contrasting structural views of graphs. We show that unlike visual representation learning, increasing the number of views to more than two or contrasting multi-scale encodings do not improve performance, and the best performance is achieved by contrasting encodings from first-order neighbors and a graph diffusion. We achieve new state-of-the-art results in self-supervised learning on 8 out of 8 node and graph classification benchmarks under the linear evaluation protocol. For example, on Cora (node) and Reddit-Binary (graph) classification benchmarks, we achieve 86.8% and 84.5% accuracy, which are 5.5% and 2.4% relative improvements over previous state-of-the-art. When compared to supervised baselines, our approach outperforms them in 4 out of 8 benchmarks. Source code is released at: https://github.com/kavehhassani/mvgrl
