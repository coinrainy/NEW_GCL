# ACR-GCL-min 二次 targeted fix 代码审查记录

**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_targeted_fix.py`

## 本地检查

- `py_compile`：通过。
- `candidate_sanity`：Chameleon 的 `soft_topk` 与 `soft_gate` 均通过。
- `acr_min` 1 epoch smoke：Chameleon `soft_topk` 通过。
- `run_targeted_fix.py --epochs 1 --splits 0 --seeds 0`：16/16 通过。
- 正式 targeted fix 2：48/48 通过。

## Claude MCP 审查

- jobId：`5b278e3d2b4845fab6c16d048e347937`
- threadId：`c88fdbed-c0a5-4428-b51d-9e32e6ce3a78`
- trace：`.aris/traces/experiment-bridge/2026-06-20_run01/004-acr-gcl-targeted-fix2-code-review`

## 审查结论

**BLOCKING**：未发现阻塞性问题。

Claude MCP 确认：
- `consensus`、`soft_gate`、`soft_topk` 三种 `sem_select_mode` 实现正确。
- `soft_score` 在 `soft_gate` 中作为门控，在 `soft_topk` 中作为每源 top-k 排序权重，真实参与语义边选择。
- `parser`、`candidate_sanity`、`train_variant` 和 JSON 输出完整接通 `sem_select_mode` 与 `tau_soft`。
- `lambda_far_mode=overlap_scaled` 完全无标签，只缩放 `loss_far`，并记录 `effective_lambda_far`。
- `run_targeted_fix.py` 只跑四个 targeted `acr_min` 配置，不触发 M2/M3。
- 训练阶段没有使用标签，标签只用于 split、诊断和线性评估。

## 非阻塞提醒

- `soft_topk` 主要通过每源排序生效；若某些源节点候选数不超过 `k_sem`，soft_score 对这些源不起裁剪作用。
- `consensus` 不在本轮 targeted 配置中。
- `overlap_scaled` 的方向是 teacher overlap 越高，far loss 越强；需在方法说明中解释。
- pilot 中 seed 与 split 绑定；最终论文级估计仍需解耦。
