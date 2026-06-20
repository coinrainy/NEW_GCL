---
type: paper
node_id: paper:ju2024_towards_graph_contrastive
title: "Towards Graph Contrastive Learning: A Survey and Beyond"
authors: ["Wei Ju", "Yifan Wang", "Yifang Qin", "Zhengyang Mao", "Zhiping Xiao", "Junyu Luo", "Junwei Yang", "Yiyang Gu", "Dongjie Wang", "Qingqing Long", "Siyu Yi", "Xiao Luo", "Ming Zhang"]
year: 2024
venue: "arXiv"
external_ids:
  arxiv: "2405.11868"
  doi: null
  s2: null
local_pdf: "../../literature/pdfs/2405.11868.pdf"
tags: ["graph-contrastive-learning", "survey"]
added: 2026-06-17T16:24:24Z
---

# Towards Graph Contrastive Learning: A Survey and Beyond

## One-line thesis
A dedicated GCL survey organizes augmentations, contrastive modes, objectives, applications, and future challenges.

## Problem / Gap
Graph SSL had broad surveys, but GCL itself had not been thoroughly isolated and organized. The paper fills that gap by focusing specifically on GCL principles, extensions, applications, and open directions.

## Method
The survey reviews GCL fundamentals, including data augmentation strategies, contrastive modes, and optimization objectives. It then connects GCL to data-efficient graph learning scenarios such as weak supervision and transfer learning. It also surveys applications in drug discovery, genomics, recommender systems, and other domains.

## Key Results
- Provides a dedicated taxonomy of GCL augmentations, contrast modes, and objectives.
- Covers extensions to weakly supervised learning, transfer learning, and related data-efficient settings.
- The source is a survey, so it does not report a single method improvement number.

## Assumptions
- GCL is mature enough to be organized as its own subfield.
- Augmentation, contrast mode, and objective are useful axes for comparing methods.
- Application diversity matters for judging whether GCL design choices generalize.

## Limitations / Failure Modes
- As a survey, it does not validate a new method under a controlled protocol.
- Survey taxonomies can lag behind rapidly changing 2025-2026 GCL papers.
- The abstract does not provide a reproducible benchmark matrix.

## Reusable Ingredients
- Taxonomy for classifying new ideas by augmentation, contrast mode, and objective.
- Checklist of application domains where graph augmentations may have different semantics.
- Future-direction prompts for idea discovery.

## Open Questions
- Which taxonomy axes best predict empirical gains under strict baselines?
- Which listed future directions still remain open after recent heterophily and uncertainty-guided GCL papers?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Useful as a map for idea generation, but it should feed method discovery rather than become a diagnostic survey direction.

## Abstract (original)

> In recent years, deep learning on graphs has achieved remarkable success in various domains. However, the reliance on annotated graph data remains a significant bottleneck due to its prohibitive cost and time-intensive nature. To address this challenge, self-supervised learning (SSL) on graphs has gained increasing attention and has made significant progress. SSL enables machine learning models to produce informative representations from unlabeled graph data, reducing the reliance on expensive labeled data. While SSL on graphs has witnessed widespread adoption, one critical component, Graph Contrastive Learning (GCL), has not been thoroughly investigated in the existing literature. Thus, this survey aims to fill this gap by offering a dedicated survey on GCL. We provide a comprehensive overview of the fundamental principles of GCL, including data augmentation strategies, contrastive modes, and contrastive optimization objectives. Furthermore, we explore the extensions of GCL to other aspects of data-efficient graph learning, such as weakly supervised learning, transfer learning, and related scenarios. We also discuss practical applications spanning domains such as drug discovery, genomics analysis, recommender systems, and finally outline the challenges and potential future directions in this field.
