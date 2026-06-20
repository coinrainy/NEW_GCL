# BPMC Review Summary

**Reviewer backend**: Codex sub-agent via `multi_agent_v1.spawn_agent`  
**Reviewer agent id**: `019ee62b-b73a-7e00-ba7a-dca95ceaeac7`  
**Reasoning effort**: `xhigh`  
**Claude MCP**: not used

## Summary

The reviewer found no stable go among the five deep-reviewed candidates. The only candidate worth a strict Gate0 is BPMC, originally named EgoTokenMerge-GNN.

## Scores

| Candidate | Novelty | Positive-method potential | Verdict |
|---|---:|---:|---|
| BPMC / EgoTokenMerge-GNN | 5/10 | 6/10 | Weak Go / strict Gate0 |
| GraphDINO-MultiCrop | 4/10 | 5/10 | Borderline No-Go / tiny pilot only |
| DeltaMAE | 3/10 | 4/10 | No-Go unless empirical surprise |
| Boundary Message Erasing | 2/10 | 3/10 | No-Go |
| GraphFPN-Residual | 2/10 | 5/10 | No-Go as paper |

## Reviewer Guidance

Use the safer thesis:

> Node classification does not need to attend to every neighbor message. It needs a bounded local evidence set: compress redundant homophilic messages into consensus prototypes, while explicitly preserving high-discrepancy boundary messages that averaging would erase.

Do not sell BPMC as generic token pruning or generic oversmoothing solution. Sell it only as boundary-preserving local message budget, and only if Gate0 accuracy passes.
