# ACR-GCL-min targeted fix 代码审查记录

**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_targeted_fix.py`

## 本地检查

- `py_compile`：通过。
- `candidate_sanity`：Actor、Chameleon、Squirrel、Cora-50% 通过。
- `run_targeted_fix.py --epochs 1 --splits 0 --seeds 0`：8/8 通过。
- 正式 targeted run：24/24 通过。

## Claude MCP 审查

有效审查 job：
- `93782f8896c143e0bc5e7e7a4f50835a`
- threadId：`78ee3c98-da5c-4e1f-b6b6-a987fc4dccd2`
- trace：`.aris/traces/experiment-bridge/2026-06-20_run01/003-acr-gcl-targeted-fix-code-review`

前置失败：
- `474eac66ee76484aa9d70e104fb52af2` 和 `4dc6b1670ebd4b60898337cf1d350651` 一度失败，错误为 Claude CLI root 权限下拒绝 `--dangerously-skip-permissions`。
- 后续重新尝试 MCP 成功。

## 审查结论

**BLOCKING**：未发现阻塞性问题。

Claude MCP 确认：
- `adaptive_global` 使用无标签 top-k 相似度均值计算 `effective_fusion_alpha`。
- `far_mode=mutual_x` 确实要求 feature teacher 双向近邻。
- `far_mode=off` 会使 `far_edges` 为空且 `lambda_far=0`，因此无 far loss。
- 训练阶段没有使用标签。
- 标签只用于 Cora stratified split、边标签一致率诊断和线性评估。

## 非阻塞提醒

- `effective_fusion_alpha` 目前主要影响 `limit_per_source` 的排序权重，不直接影响 `sem_mask` 候选筛选。
- `mutual_x` 约束较严，应在结果中核对 `far_edges` 非零；本轮已核对。
- runner 遇到失败会中断 sweep，但支持 `--resume`。
- heterophily 数据中 seed 与 split 绑定；这适合 pilot，但不是最终论文级独立多 seed 估计。
