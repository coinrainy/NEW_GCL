# ACR-GCL 实验代码审查

时间：2026-06-20T06:53:01Z  
范围：M0 sanity 与 M1 pilot  
实现文件：

- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_m0_m1.py`

## 外部审查状态

Claude MCP 代码审查已提交，jobId：`931140e1f1254b06928b3cb6e093a95c`。  
初次 Claude MCP 审查 jobId `931140e1f1254b06928b3cb6e093a95c` 因 524 超时失败。按退避后使用更短 prompt 重试，jobId `057af7909178465a8f3d2a2cda5f8967` 成功返回。

外部审查结论：无阻塞问题。确认没有标签泄漏、split/评估/loss 均正确；非阻塞建议是提高 cudnn 确定性、注意 run_id 整洁。cudnn 确定性设置已在 pilot 完成后修复，供后续运行使用。

## 本地阻塞项审查

结论：未发现阻塞问题，允许运行 M0 和 M1 pilot。

已检查：

1. 数据加载使用本地缓存，不依赖在线下载。
2. Actor、Chameleon、Squirrel 使用本地 Geom-GCN split 文件。
3. Cora 使用本地 `baselines/EDA-GCL/datasets/cora.npz`，并按 seed 生成随机 10/10/80 split。
4. 构造语义边时不使用标签；标签只用于线性评估和诊断指标。
5. `base` 变体不构造语义边，避免日志误导。
6. 评估使用数据集真实标签，通过 sklearn logistic regression 比较预测与 ground truth。
7. 所有单次结果保存为 JSON，汇总保存为 CSV。

## 已修复问题

1. `base` 变体原先会记录 ACR 候选边统计，已改为候选边和语义边为 0。
2. 标签一致率从构边函数中移出，改为诊断字段计算，避免被误解为训练泄漏。
3. sanity 行缺少 `run_id` 的问题已修复。

## 本地 smoke test

通过：

- `data_sanity`：Cora。
- `data_sanity`：Actor。
- `candidate_sanity`：Cora、Actor。
- `train base`：Cora 1-3 epoch。
- `train acr_min`：Actor 1 epoch。

## 剩余非阻塞风险

1. M1 使用的是快速 pilot epoch，不应当作为论文最终结果。
2. Actor 的 ACR 语义边标签一致率较低，这可能反映异配图本身的难度，也可能说明教师信号偏弱；需要在 M1 结果中重点观察。
3. `Emb-KNN` 是自确认风险基线，运行时会按当前嵌入刷新语义边，结果波动可能较大。

## 外部审查原文摘要

BLOCKING：无。

NON-BLOCKING：

1. `set_seed` 中原先 `cudnn.deterministic=False` 且 `benchmark=True`，会削弱逐次复现性。已修复为 `deterministic=True`、`benchmark=False`。
2. 审查提到 `run_id` 可能有空格；实际运行日志中的 run_id 为 `R005_actor_s0` 这类形式，未复现该问题。

结论：可以运行 M0/M1 pilot，没有会污染结论的阻塞项。
