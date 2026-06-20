---
type: paper
node_id: paper:fang2024_gaugllm_improving_graph
title: "GAugLLM: Improving Graph Contrastive Learning for Text-Attributed Graphs with Large Language Models"
authors: ["Yi Fang", "Dongzhe Fan", "Daochen Zha", "Qiaoyu Tan"]
year: 2024
venue: "arXiv"
external_ids:
  arxiv: "2406.11945"
  doi: null
  s2: null
local_pdf: "../../literature/pdfs/2406.11945.pdf"
tags: []
added: 2026-06-17T16:24:24Z
---

# GAugLLM: Improving Graph Contrastive Learning for Text-Attributed Graphs with Large Language Models

## One-line thesis
GAugLLM uses LLM-generated textual and structural augmentations to improve self-supervised learning on text-attributed graphs.

## Problem / Gap
Text-attributed graphs contain rich semantic node descriptions, but perturbing raw text can easily change meaning. Text attributes and graph structure are also not inherently aligned, making conventional feature or topology perturbations weak for TAGs.

## Method
GAugLLM uses large language models such as Mistral to generate augmented node features through a mixture-of-prompt-expert module. Each prompt expert modifies raw text attributes, and the framework maps these variants into numerical feature space. A collaborative edge modifier then uses both textual and structural commonalities to examine or build node connections for edge augmentation.

## Key Results
- Evaluated across five benchmark datasets spanning multiple domains.
- Reported to improve leading contrastive methods as a plug-in tool.
- The abstract also reports benefits for standard generative methods and popular GNNs.

## Assumptions
- LLM prompt experts can alter text attributes without destroying original semantics.
- Textual commonality and graph structure provide complementary signals for edge augmentation.
- TAG benchmarks are appropriate for testing language-supervised graph augmentation.

## Limitations / Failure Modes
- Prompt sensitivity and hidden supervision/leakage are natural risks for LLM-guided augmentation.
- The method depends on availability and behavior of advanced LLMs such as Mistral.
- The abstract does not specify robustness to hallucinated text augmentations or domain shift.

## Reusable Ingredients
- Mixture-of-prompt-expert augmentation for text-attributed nodes.
- Collaborative edge modification using both text and topology.
- Plug-in evaluation protocol across contrastive, generative, and standard GNN backbones.

## Open Questions
- How can semantic drift from LLM-generated text views be measured before training?
- Which gains remain after leakage checks and non-LLM augmentation controls?

## Claims
_No claims tracked yet — populate via /result-to-claim._

## Connections
_Edges are recorded in `graph/edges.jsonl`; summarize here for human readers._

## Relevance to This Project
Relevant to GCL-GAP-004: it is a strong prior for LLM-guided TAG augmentation, but any new idea must include leakage, prompt-sensitivity, and non-LLM controls before claiming positive method gains.

## Abstract (original)

> This work studies self-supervised graph learning for text-attributed graphs (TAGs) where nodes are represented by textual attributes. Unlike traditional graph contrastive methods that perturb the numerical feature space and alter the graph's topological structure, we aim to improve view generation through language supervision. This is driven by the prevalence of textual attributes in real applications, which complement graph structures with rich semantic information. However, this presents challenges because of two major reasons. First, text attributes often vary in length and quality, making it difficulty to perturb raw text descriptions without altering their original semantic meanings. Second, although text attributes complement graph structures, they are not inherently well-aligned. To bridge the gap, we introduce GAugLLM, a novel framework for augmenting TAGs. It leverages advanced large language models like Mistral to enhance self-supervised graph learning. Specifically, we introduce a mixture-of-prompt-expert technique to generate augmented node features. This approach adaptively maps multiple prompt experts, each of which modifies raw text attributes using prompt engineering, into numerical feature space. Additionally, we devise a collaborative edge modifier to leverage structural and textual commonalities, enhancing edge augmentation by examining or building connections between nodes. Empirical results across five benchmark datasets spanning various domains underscore our framework's ability to enhance the performance of leading contrastive methods as a plug-in tool. Notably, we observe that the augmented features and graph structure can also enhance the performance of standard generative methods, as well as popular graph neural networks. The open-sourced implementation of our GAugLLM is available at Github.
