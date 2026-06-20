# Research Review: NIR-GCL

**Date**: 2026-06-18  
**Reviewer route**: Claude MCP (`mcp__claude_review`)  
**Claude thread**: `b80ddc6a-c03b-4462-9e46-2a8aaeafdbae`  
**Status**: completed after retry  

## MCP Status

Earlier Claude MCP attempts failed with `503 No available accounts` or long timeout. A later ultra-short review prompt succeeded, followed by a second focused follow-up in the same Claude thread. This indicates the MCP server/tool path is usable; the prior issue was most likely gateway account availability plus long-running prompt timeout, not a local MCP configuration failure.

Trace files:

- `.aris/traces/research-review/2026-06-18_run01/001-nir-gcl-round-1.response.md`
- `.aris/traces/research-review/2026-06-18_run01/002-nir-gcl-round-2.response.md`

## Executive Verdict

Claude's verdict is harsh: **NIR-GCL is currently a borderline reject as a pure method paper**.

- Novelty / publishability: **4.5/10**
- Mock NeurIPS score: **4/10**
- Confidence: **4/5**
- Current go/no-go: **Conditional Go**

The core risk is that NIR-GCL sits directly between ASPECT and EPAGCL: ASPECT already covers node-wise low/high spectral fusion, while EPAGCL already uses EPR as an edge-augmentation signal. Reviewers may read NIR-GCL as "ASPECT's gate replaced by an EPR heuristic."

## Strongest Rejection Reason

The strongest rejection question is:

> Why is EPR-routed positive weighting not just a special or weaker case of ASPECT's node-wise spectral fusion?

If the method only swaps ASPECT's learnable gate for an EPR-inspired heuristic, it will likely be rejected as incremental, and possibly weaker than ASPECT because an end-to-end gate can learn more flexible routing than a fixed diagnostic.

## Real Novelty, If Any

The promising novelty is not "node-wise spectral routing" by itself. The only defensible novelty is:

> Testing whether a closed-form, label-free neighborhood inconsistency signal can explain or replace learned spectral routing.

This turns the paper from "another fusion method" into a diagnostic question:

> Do spectral routing signals need to be learned, or are they mostly recovering local inconsistency / EPR?

That framing can survive even if EPR only matches, rather than beats, a learnable gate, provided it is cheaper and interpretable.

## Minimum Experiment Package

| Priority | Experiment | Dataset | Baseline | Metric | Pass / Fail Threshold | Est. GPU-week |
|---|---|---|---|---|---|---|
| P0 | EPR routing vs learnable gate | Squirrel, Chameleon, Actor | ASPECT-style gate under same backbone | Accuracy, 5 seeds | Pass if heterophily datasets improve by at least +1.0% and significant `p < 0.05`, or match while saving substantial compute | 0.3 |
| P0 | Four-way routing ablation | Same + Cora/CiteSeer | EPR / learned gate / random route / fixed 0.5 | Accuracy | EPR must beat random and be at least as good as fixed 0.5 | 0.2 |
| P1 | Head-to-head full table | 8 standard datasets | ASPECT, EPAGCL, GRACE, BGRL | Acc/F1 | Under same augmentation budget, within 0.5% of SOTA or better | 0.6 |
| P1 | Homophily sweep | Synthetic `h=0.1 -> 0.9` | gate, fixed | Acc vs homophily | Low-homophily region should monotonically benefit from routing | 0.3 |
| P2 | Label / compute efficiency | Full set | ASPECT | Acc@1%/5% labels, wall-clock | Same accuracy with at least 30% lower training cost | 0.2 |
| P2 | Route interpretability case study | Actor/Squirrel | none | EPR-vs-band correlation | Qualitative support only | 0.1 |

Total proposed minimum package: about **1.7 GPU-week**. P0 is the go/no-go gate and should run first.

## Results-To-Claims Matrix

| Outcome | Allowed Claim | Claims To Drop |
|---|---|---|
| EPR routing beats learnable gate broadly | Label-free routing can match or outperform end-to-end gate while avoiding training cost; method-paper story is viable. | Drop conservative "just a heuristic" framing. |
| EPR loses to learnable gate | EPR is a cheap proxy that recovers part of learned gate performance under low-compute or low-label constraints. | Drop SOTA/outperform claims; remove bolded SOTA tables. |
| Only synthetic sweep succeeds | EPR has causal/diagnostic relation to spectral band preference in controlled homophily regimes. | Drop real-world generalization and method superiority claims. |
| Only heterophily datasets improve | NIR-GCL is a heterophilic-GCL routing method. | Drop universal node-classification claims; title/abstract must narrow to heterophily. |
| EPR does not beat random/fixed routes | No method claim. Pivot or kill. | Drop NIR-GCL as a publishable method. |

## Narrative Recommendation

Recommended framing: **diagnostic-leaning hybrid**.

Do not frame this as a pure method paper first. A pure method paper is too close to ASPECT and likely weak unless EPR routing clearly beats ASPECT-style learned gating. Also do not frame it as a benchmark/protocol paper; the scope is not broad enough.

Better story:

> Spectral routing signals in GCL may not need to be learned; local neighborhood inconsistency already explains much of the learned gate.

Then NIR-GCL becomes both a diagnostic probe and a cheap plug-in method.

## Mock NeurIPS Review

**Score**: 4/10, borderline reject  
**Confidence**: 4/5

### Summary

The paper proposes NIR-GCL, a graph contrastive learning method that routes node-level positives between low-pass and high-pass views using a label-free neighborhood inconsistency / EPR signal.

### Strengths

- Targets a real weakness in GCL: global positive-view semantics fail on mixed homophily graphs.
- The reduced one-diagnostic/two-view version is cleaner than the earlier kitchen-sink R2-GCL.
- EPR-style routing is interpretable and potentially cheaper than learned gates.

### Weaknesses

1. Conceptual overlap with ASPECT is severe; node-wise spectral routing is already covered.
2. EPR as the routing signal is borrowed from EPAGCL, so originality lies mainly in combining a known signal with a known routing target.
3. The paper lacks a reason why EPR is the correct routing statistic rather than one of many local graph statistics.
4. The most convincing result, EPR matching or beating learned gating, may not hold empirically.

### Questions

- Is EPR routing actually better than a learned gate under the exact same views, backbone, and parameter budget?
- Does EPR remain useful when feature disagreement is noisy or weakly correlated with labels?
- Are gains concentrated only on heterophilic datasets or low-degree nodes?
- How much training cost is saved compared with ASPECT-style learned routing?

### What Would Move Toward Accept

The reviewer would move toward weak accept if:

1. EPR routing either significantly beats learned gating on heterophily datasets, or matches it while saving at least 30% training cost.
2. EPR beats random/fixed routing, proving the signal itself matters.
3. Synthetic homophily sweep and case studies show a real relationship between EPR and spectral band preference.
4. The paper honestly narrows its framing to diagnostic + efficient heterophily routing, rather than universal SOTA GCL.

## Action Items

1. Run P0 only: EPR vs learned gate vs random vs fixed on Squirrel/Chameleon/Actor plus Cora/CiteSeer.
2. Add ASPECT-style learned gate as a required baseline/control, not just a cited prior.
3. Treat `EPR >= learned gate` or `EPR ~= learned gate with >=30% lower cost` as the first go/no-go gate.
4. Rewrite the proposal framing from "new node-wise router" to "does spectral routing need to be learned?"
