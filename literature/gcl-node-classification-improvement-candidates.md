---
topic: "GCL Node Classification Improvement Candidates"
aliases: ["图对比学习节点分类提分论文", "GCL experiment improvement candidates"]
created: "2026-06-18"
sources_used: ["local-benchmark", "local-wiki", "arxiv", "openreview", "web"]
benchmark_note: "../benchmark/gcl_node_classification_2025_2026_random10_10_80_and_geomgcn.md"
wiki_topic: "../research-wiki/topics/gcl-node-classification-improvement-candidates.md"
paper_count_considered: 57
shortlist_count: 34
---

# GCL Node Classification Improvement Candidates

## Search Receipt

I used the complete `research-lit` flow: local scan first, then external search, then paper-level synthesis, then wiki update.

Local evidence:

- `benchmark/gcl_node_classification_2025_2026_random10_10_80_and_geomgcn.md`: 68 node-classification entries across 10 recent variants.
- `research-wiki/topics/graph-contrastive-learning.md`: 39-paper GCL knowledge base from the previous run.
- `research-wiki/papers/`: expanded from 39 to 57 paper nodes in this run.

External evidence:

- arXiv helper searches for node classification, heterophily, hard negative mining, uncertainty, spectral filters, and graph augmentation.
- OpenReview helper searches for recent GCL/node-classification submissions.
- Web checks against official IJCAI/AAAI/OpenReview pages for high-priority papers.

## Executive Shortlist

The highest-value papers for improving GCL node-classification results are not simply the newest papers. They cluster into six actionable knobs:

1. View construction: UGCL, EPAGCL, EDA-GCL, GCL-JAM, GA2C, AutoGCL, DoG.
2. Loss/objective weighting: UGCL, AUGCL, SHARP/HAR, NML-GCL, OS-GCL, GLATE.
3. Heterophily/spectral handling: M3P-GCL, GRASS, PolyGCL, HLCL, AF-GCL, Less is More, GESN/ACM-style backbones.
4. Positive/negative reliability: ROSEN, AUGCL, NML-GCL, Counterfactual hard negatives, structure-aware hard negative mining.
5. Augmentation-free controls: GRASS, AF-GCL, AFECL, Graph Barlow Twins, Less is More.
6. Setting-specific gains: ImGCL/CM-GCL for class imbalance, SAGCL/GAugLLM for text-attributed graphs, supervised/few-shot GCL when labels are intentionally used.

If the current codebase already has GRACE/GCA/BGRL-style training, the first experiments should be:

- Add UGCL-style sample uncertainty to both augmentation strength and contrastive weights.
- Replace random edge drop/add with EPAGCL or EDA-GCL scoring.
- Add AUGCL/SHARP-style hard negative and hard node reweighting.
- Add a spectral/heterophily branch from PolyGCL/M3P-GCL/HLCL.
- Add an augmentation-free baseline from GRASS/AFECL/Less-is-More to check whether augmentation is hurting.

## Candidate Table

| Priority | Paper / Method | Main knob to borrow | Likely helps on | Cost | Fairness risk |
|---|---|---|---|---|---|
| P0 | UGCL, IJCAI 2025 | Sample uncertainty for multi-scale augmentation and weighted contrastive loss. | Cora/CiteSeer/PubMed, Amazon, Coauthor, Wiki-CS, DBLP. | Medium | Keep evaluator identical; paper reports multiple downstream tasks. |
| P0 | EPAGCL, AAAI 2025 / arXiv | Error Passing Rate for edge dropping and adding. | Homophilic node classification where edge perturbation dominates. | Low-medium | Report EPAGCL and EPAGCL* separately. |
| P0 | EDA-GCL, AAAI 2026 | Edge self-adversarial augmentation against neighborhood inconsistency. | Low-homophily/noisy graphs: Actor, Chameleon, Squirrel, Cornell/Texas/Wisconsin. | Medium-high | Needs careful runtime comparison; adversarial step adds complexity. |
| P0 | GCL-JAM, AAAI 2025 | Joint spectral augmentation of attributes and topology. | Both homophily and heterophily; strong local benchmark entries. | Medium | Must align preprocessing of feature graph construction. |
| P0 | AUGCL, arXiv 2023 | Affinity-uncertainty hard negative weighting. | False-negative-sensitive citation and co-purchase graphs. | Low | It is a plug-in loss enhancement; compare on same base encoder. |
| P0 | SHARP/HAR, arXiv 2025 | Degree-bias mitigation with hard-to-learn node reweighting. | Low-degree nodes and skewed graph degree distributions. | Low-medium | Label-assisted positives must be isolated if using unsupervised protocol. |
| P0 | M3P-GCL, AAAI 2025 | Macro/micro message passing and adaptive propagation. | Heterophily Geom-GCN split. | Medium-high | Bigger architectural change than a loss plug-in. |
| P0 | GRASS, IJCAI 2025 | Node-attribute self-contrast without explicit graph augmentation. | Heterophily and cases where perturbation damages semantics. | Medium | Compare as a separate method, not just augmentation replacement. |
| P1 | PolyGCL, ICLR 2024 | Learnable polynomial spectral filters for low/high-pass views. | Homophily/heterophily mixed benchmark suites. | Medium | Needs spectral computation and stable normalization. |
| P1 | HLCL, arXiv 2023 | Filter-based heterophily-aware contrastive learning. | Actor/Chameleon/Squirrel and WebKB graphs. | Medium | Older but useful ablation reference. |
| P1 | AF-GCL, arXiv 2022 | Augmentation-free GCL and spectral explanation. | Sanity check for harmful augmentations. | Low | Not necessarily top accuracy; important control. |
| P1 | AFECL, arXiv 2024 | Edge-edge contrastive learning without augmentation. | Scarce-label semi-supervised node classification. | Medium | Semi-supervised framing must be separated from pure SSL. |
| P1 | Less is More, OpenReview | Simple GCN+MLP two-view GCL without heavy augmentation/negative sampling. | Heterophily; feature-noise mitigation. | Low | OpenReview status should be noted. |
| P1 | NML-GCL, IJCAI 2025 / arXiv | Negative metric network for false-negative mitigation. | Dense/similar-class graphs where InfoNCE negatives are unreliable. | Medium | Bi-level optimization may be expensive. |
| P1 | OS-GCL, IJCAI 2025 | Probabilistic feature/topology estimation and ProbNCE. | Limited self-supervised signal in node-level InfoNCE. | Medium-high | Objective change; compare against same augmentation. |
| P1 | LR-GCL, OpenReview/TMLR submission | Low-rank prototypical GCL encoder for noisy node classification. | Noisy edges/features; transductive node classification. | Medium | OpenReview page says rejected; use as idea, not citation anchor. |
| P1 | GA2C / Reinforcement Augmentation, IJCAI 2024 | Reinforcement-learned continuous view augmentation. | When fixed GDA parameters are brittle. | High | More moving parts; reward design can overfit. |
| P1 | DoG, arXiv 2025 | Diffusion-generated graph structure augmentation and low-rank regularization. | Structure-learning augmentation for node classification. | Medium-high | Not a standard GCL baseline; use as auxiliary view. |
| P1 | AutoGCL, AAAI 2022 | Learnable view generators and auto augmentation. | Search over view policies instead of fixed drops. | High | Original focus is graph classification; adapt carefully to node-level invariant views. |
| P1 | ROSEN, WWW 2024 | Reliable positive sampling under heterophily. | Heterophily where neighbor positives are unsafe. | Medium | Need exact split/protocol alignment. |
| P1 | Khan-GCL, arXiv 2025 | KAN-based nonlinear contrastive modeling. | Encoder/objective expressiveness. | Medium | Promising but not the first plug-in to test. |
| P2 | ImGCL, AAAI 2023 | Progressively balanced sampling for imbalanced node classification. | Class-imbalanced node datasets. | Low-medium | Only fair if imbalance is part of the setting. |
| P2 | CM-GCL, NeurIPS 2022 | Co-modality contrast for imbalanced node classification. | Text-rich or multimodal imbalanced graphs. | Medium | Multimodal assumptions. |
| P2 | Supervised GCL for Few-shot Node Classification, ECML PKDD 2022 | Supervised contrastive objective with few labels. | Few-shot node classification. | Medium | Uses labels; do not mix with unsupervised ranking. |
| P2 | Counterfactual Hard Negatives, arXiv 2022 | Artificial hard negatives to avoid naive negative sampling. | False-negative-heavy graph SSL. | Medium | More useful as an objective ablation than standalone baseline. |
| P2 | Structure-aware hard negative mining, arXiv 2021 | Hard negatives guided by structural proximity in heterogeneous graphs. | Heterogeneous graph benchmarks. | Medium | Not directly homogeneous citation graph GCL. |
| P2 | G-Censor, CIKM 2023 | Task-oriented counterfactual graph views. | Node property prediction and task-specific augmentation. | Medium | It can leak task assumptions if labels guide view generation. |
| P2 | GLATE / temperature rethinking | Temperature tuning via similarity distribution. | Any InfoNCE-style GCL baseline. | Low | Must tune only on validation, not test. |
| P2 | GAugLLM, KDD 2024 | LLM-assisted graph augmentation for TAGs. | Text-attributed graphs only. | High | Not comparable to raw-feature baselines unless all methods get same LLM features. |
| P2 | SAGCL, AAAI 2026 | Stage-aware contrast and semantic GNN for TAGs. | Text-attributed graph node classification. | High | Same LLM/TAG comparability risk. |
| P2 | Graph Barlow Twins | Redundancy-reduction objective without negatives. | Negative-free control objective. | Low | Usually not enough alone for latest benchmarks. |
| P2 | BGRL | Bootstrap negative-free node SSL. | Large graphs; stable negative-free baseline. | Low | Older but important efficiency baseline. |
| P2 | GCA | Adaptive centrality-aware augmentations. | Classic citation/co-purchase node classification. | Low | Baseline, not frontier. |
| P2 | DGI / MVGRL | Historical local-global and diffusion baselines. | Baseline context and evaluator sanity check. | Low | Not expected to top recent methods. |

## Experiment Recipes

1. `UGCL-lite`: estimate node uncertainty from prediction entropy or embedding neighborhood ambiguity, then use it to scale edge/feature drop probability and InfoNCE weight.
2. `EPAGCL-edge-policy`: replace uniform edge drop/add with EPR-based edge scoring; keep all other GCA/GRACE settings unchanged.
3. `EDA-local-adversary`: add a pairwise edge adversary only for low-homophily datasets first; compare runtime and robustness.
4. `AUGCL-loss`: keep the existing view generator, add affinity-uncertainty hard negative weights to the loss.
5. `HAR-degree-weight`: reweight contrastive terms for low-degree or hard-to-learn nodes; report per-degree accuracy if possible.
6. `PolyGCL-branch`: add low-pass/high-pass spectral views or polynomial filters to a current encoder.
7. `GRASS-control`: run augmentation-free node-attribute self-contrast to test whether current edge/feature perturbations are hurting.
8. `GCL-JAM-view`: construct an attribute-topology joint graph and use spectral perturbation to produce paired views.
9. `DoG-structure-view`: generate a candidate synthetic structure as a third view, then ablate whether low-rank regularization matters.
10. `ImGCL-sampler`: if label distribution is imbalanced, use progressive balanced sampling or class-aware batches only in the supervised probe stage.

## Dataset-Specific Hints

- Cora/CiteSeer/PubMed: start with UGCL, EPAGCL, AUGCL, GCL-JAM, GCA, BGRL.
- Amazon-Photo/Amazon-Computers: IGCL-CS, GCL-JAM, EPAGCL, AUGCL, UGCL are especially relevant because high homophily and feature/topology consistency make augmentation policy matter.
- Coauthor-CS/Physics: IGCL-CS and EPAGCL-style structural policies are likely efficient and strong; degree-aware weighting is worth checking.
- Actor/Chameleon/Squirrel: prioritize M3P-GCL, GRASS, PolyGCL/HLCL, EDA-GCL, Less is More.
- Cornell/Texas/Wisconsin: M3P-GCL and spectral/heterophily-aware encoders should be treated as primary, not auxiliary.
- TAG datasets: only compare SAGCL/GAugLLM if all baselines receive the same text embeddings.

## Sources Checked

- UGCL official IJCAI page: https://www.ijcai.org/proceedings/2025/629
- EDA-GCL official AAAI page: https://ojs.aaai.org/index.php/AAAI/article/view/39085
- GCL-JAM official AAAI page: https://ojs.aaai.org/index.php/AAAI/article/view/35506
- OS-GCL IJCAI PDF: https://www.ijcai.org/proceedings/2025/0330.pdf
- Reinforcement Augmentation IJCAI PDF: https://www.ijcai.org/proceedings/2024/0246.pdf
- AutoGCL AAAI PDF mirror: https://siyuhuang.github.io/papers/AAAI-2022-AutoGCL-Automated%20Graph%20Contrastive%20Learning%20via%20Learnable%20View%20Generators.pdf
- Less is More OpenReview: https://openreview.net/forum?id=RvCkgg7pdt
- LR-GCL OpenReview: https://openreview.net/forum?id=6bR6SRgLxx
- AUGCL arXiv: https://arxiv.org/abs/2301.13340
- AFECL arXiv: https://arxiv.org/abs/2412.11075
- DoG arXiv: https://arxiv.org/abs/2503.12563
- SHARP/HAR arXiv: https://arxiv.org/abs/2506.05214
- ImGCL arXiv: https://arxiv.org/abs/2205.11332
