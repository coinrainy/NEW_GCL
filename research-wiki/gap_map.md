# Gap Map

_Field gaps with stable IDs._

## GCL-GAP-001: Semantic-preserving graph augmentation

Random perturbations can destroy task semantics, especially in molecular, directed, text-attributed, and heterophilic graphs. Need augmentation metrics, rationale-preserving views, and semantic-drift tests.

## GCL-GAP-002: Heterophily-aware and node-adaptive contrastive views

Many GCL pipelines inherit low-pass encoders and homophily-biased positives. AF-GCL, PolyGCL, ROSEN, and GCL-JAM help, but fixed fusion can miss mixed local homophily. Need node-wise spectral policies.

## GCL-GAP-003: Reliable hard negatives for graph contrastive learning

Hard negatives sharpen representations, but structurally close nodes/graphs may share semantics. Need uncertainty-aware mining, semantic filters, and protocols separating hard from false negatives.

## GCL-GAP-004: LLM-guided augmentation for text-attributed graphs

LLM-generated views for text-attributed graphs may introduce drift, hidden supervision, or prompt sensitivity. Need leakage checks, alignment metrics, and non-LLM ablations.

## GCL-GAP-005: Reproducible heterophily evaluation protocols

Recent heterophily-oriented GCL papers differ in splits, backbones, homophily metrics, linear evaluators, and reporting style. Need a protocol that fixes dataset splits, evaluator capacity, augmentation budget, and random seeds before claiming universal or SOTA performance.

## GCL-GAP-006: Cross-domain robustness and distribution shift

Most GCL claims are benchmark-centered. Need stress tests under noisy topology, missing attributes, graph distribution shift, and domain transfer to tell whether learned invariances survive outside curated citation, social, molecular, or recommendation datasets.
