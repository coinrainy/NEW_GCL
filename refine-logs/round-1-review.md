# Round 1 Review: ELPA-GSSL

**Reviewer route**: Codex sub-agent via `multi_agent_v1.spawn_agent`  
**Agent id**: `019ee5ac-7554-7790-8712-311f193c8e8e`  
**Model**: `gpt-5.5`  
**Reasoning effort**: `xhigh`  
**Claude MCP**: not called

## Scores

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8.5 |
| Method Specificity | 6.8 |
| Contribution Quality | 6.5 |
| Frontier Leverage | 6.5 |
| Feasibility | 7.5 |
| Validation Focus | 8.5 |
| Venue Readiness | 6.0 |

**Overall score**: 7.1 / 10  
**Verdict**: REVISE

## Main Reviewer Concerns

1. ELPA-GSSL is cleaner than the earlier TaskForge framing, but still risks looking like NaQ episode generation plus R2D2/MetaOptNet solver differentiation plus PARETOGNN/AutoSSL-style pretext banking.
2. The episode bank must not become the contribution. The only defensible contribution is the differentiable linear-probe query loss for graph SSL.
3. M0/M1 were not specific enough: pseudo class count, support/query size, confidence threshold, ridge regularization, anti-collapse loss, and solver implementation must be frozen.
4. Role episodes should be removed from the main Gate0 path; otherwise the method looks like multi-pretext aggregation.

## Required Fixes

- Freeze a narrow M0 spec: content k-means plus one PPR propagation source.
- Use batched `torch.linalg.solve` for the ridge probe.
- Make `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, and `random_episode_labels` mandatory controls.
- Treat pseudo-query accuracy, cluster purity, and episode separability as diagnostics only.
- Enter only a Gate0 plan; do not plan a full baseline matrix before Gate0 signal.

<details>
<summary>Raw Reviewer Response</summary>

Reviewer trace: effective review backend was a Codex sub-call, session id `019ee5b0-c7eb-7ba1-88a6-32aa20bf5152`, model `gpt-5.5`, reasoning_effort `xhigh`, `claude_called=false`, `files_edited=false`.

Scores:

| Dimension | Score |
|---|---:|
| Problem Fidelity | 8.5 |
| Method Specificity | 6.8 |
| Contribution Quality | 6.5 |
| Frontier Leverage | 6.5 |
| Feasibility | 7.5 |
| Validation Focus | 8.5 |
| Venue Readiness | 6.0 |

OVERALL SCORE: 7.1 / 10. Verdict: REVISE.

ELPA-GSSL has mostly narrowed TaskForge into one clear contribution: using a differentiable closed-form ridge/linear probe query loss to train a graph encoder so that the SSL objective directly matches frozen LR evaluation. This is cleaner than continuing augmentation/gate/diffusion routes.

It is not READY. The main risk is that reviewers read it as NaQ episode generation plus R2D2/MetaOptNet-style differentiable solver plus AutoSSL/PARETOGNN-style pretext bank. To win, the episode bank must become data construction and the through-probe query loss must be the only contribution center.

Specific weaknesses:

- Method Specificity 6.8: M0/M1 do not freeze pseudo class count, support/query size, confidence threshold, ridge lambda, anti-collapse form, or projection-head usage. Fix: freeze a concrete M0 spec with content k-means + one propagation source, fixed `K_way/N_support/N_query/lambda/beta/episodes_per_epoch`, and batched `torch.linalg.solve`.
- Contribution Quality 6.5: three episode families dilute the main contribution. Fix: claim only probe-aligned objective; content/propagation/role are not contributions. M0 should use content + one propagation source, with role optional.
- Frontier Leverage 6.5: closed-form solver differentiation exists in R2D2/MetaOptNet and episodes are near NaQ/TLP. Fix: frame novelty as turning the final linear-probe interface into a graph SSL training target for ordinary transductive node classification, then prove it with hard ablations.
- Venue Readiness 6.0: still a strong seed idea, not a top-venue-ready package. Fix: Gate0 must beat strong SSL controls and `pseudo_ce_bank` / `ridge_no_grad`.

Simplification Opportunities:

1. M0 only keeps `content_only` and `content+PPR propagation`.
2. Temporarily remove role episodes.
3. No learned task weighting, dataset-specific sampling, edge policy, or reliability gate.
4. Pseudo-query accuracy, cluster purity, and episode separability are diagnostics only.
5. Title should center on differentiable linear-probe query loss for graph SSL.

Modernization Opportunities: NONE.

Drift Warning: high-risk drift is writing ELPA as an episode-bank or pseudo-label engineering paper. Success only comes from frozen embedding + logistic regression `test_acc`.

Proceed to Gate0-only experiment-plan with mandatory controls: `elpa_full`, `pseudo_ce_bank`, `ridge_no_grad`, `naq_style_proto`, `content_only`, `propagation_only`, `random_episode_labels`, raw features, GRACE-lite, BGRL-lite, GraphMAE-lite.

</details>
