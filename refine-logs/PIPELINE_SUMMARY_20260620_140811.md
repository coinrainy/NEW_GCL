# Pipeline Summary

**Problem**: GCL 小补丁路线 Gate0 失败后，寻找新的正向节点分类方法 idea。  
**Final Method Thesis**: RawSafe TRAIL-SSL learns a raw-preserving low-dimensional trajectory response code and must beat direct trajectory controls.  
**Final Verdict**: PROCEED_WITH_CAUTION  
**Date**: 2026-06-20

## Final Deliverables

- Idea report: `idea-stage/IDEA_REPORT.md`
- Proposal: `refine-logs/FINAL_PROPOSAL.md`
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md`
- Experiment tracker: `refine-logs/EXPERIMENT_TRACKER.md`

## Contribution Snapshot

- **Dominant contribution**: raw-safe compression of multi-step propagation trajectories.
- **Supporting contribution**: strict direct-control Gate0 that prevents SIGN/PROP repackaging.
- **Rejected complexity**: node-wise gates, semantic rewiring, negative calibration, adversarial edge augmentation, large hyperparameter search.

## Must-Prove Claims

- C1: learned trajectory response code beats direct no-training trajectory controls.
- C2: raw and trajectory branches are complementary and Actor raw channel is preserved.

## First Runs to Launch

1. RT-M0-SANITY: Cora/Actor data sanity and all M0 systems.
2. RT-M1-NOTRAIN: canonical direct feature controls.
3. RT-M1-TRAIL: RawSafe TRAIL against controls only after M0 passes.

## Main Risks

- **Novelty risk**: may be SIGN/PROP + GraphMAE/DGMAE packaging.
- **Actor collapse**: trajectory branch may hurt raw feature separability.
- **Control ceiling**: direct `trail_x0_4` may already be too strong to beat.

## Next Action

Proceed to `/experiment-bridge` for cheap Gate0 only.

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 基于 RawSafe TRAIL-SSL Gate 0 EXPERIMENT_PLAN，实现并运行 M0/M1 pilot
```
