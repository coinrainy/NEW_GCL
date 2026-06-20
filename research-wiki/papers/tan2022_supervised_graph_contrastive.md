---
type: paper
node_id: paper:tan2022_supervised_graph_contrastive
title: "Supervised Graph Contrastive Learning for Few-shot Node Classification"
authors: ["Zhen Tan", "Kaize Ding", "Ruocheng Guo", "Huan Liu"]
year: 2022
venue: "arXiv"
external_ids:
  arxiv: "2203.15936"
  doi: null
  s2: null
tags: ["gcl", "node-classification", "few-shot", "supervised-contrast"]
added: 2026-06-17T17:13:17Z
---

# Supervised Graph Contrastive Learning for Few-shot Node Classification

## One-line thesis
Uses supervised graph contrastive learning for few-shot node classification; useful when label budget is small.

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

> Graphs are present in many real-world applications, such as financial fraud detection, commercial recommendation, and social network analysis. But given the high cost of graph annotation or labeling, we face a severe graph label-scarcity problem, i.e., a graph might have a few labeled nodes. One example of such a problem is the so-called \textit{few-shot node classification}. A predominant approach to this problem resorts to \textit{episodic meta-learning}. In this work, we challenge the status quo by asking a fundamental question whether meta-learning is a must for few-shot node classification tasks. We propose a new and simple framework under the standard few-shot node classification setting as an alternative to meta-learning to learn an effective graph encoder. The framework consists of supervised graph contrastive learning with novel mechanisms for data augmentation, subgraph encoding, and multi-scale contrast on graphs. Extensive experiments on three benchmark datasets (CoraFull, Reddit, Ogbn) show that the new framework significantly outperforms state-of-the-art meta-learning based methods.

