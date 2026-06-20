# ACR-GCL Gate 0 Smoke 结果

**日期**：2026-06-20  
**范围**：只实现并运行 Gate 0 的 G0-R001 到 G0-R003。  
**结果目录**：`experiments/acr_gcl/results/gate0_smoke_20260620_095103`  
**汇总表**：`experiments/acr_gcl/results/gate0_smoke_20260620_095103/summary.csv`  
**完成情况**：4/4 runs 完成，returncode 全部为 0。  
**硬约束**：未进入 M2/M3；G0-R003 只跑 20 epoch，是诊断 smoke，不作为性能主结果。

## 实现内容

1. 扩展 `candidate_sanity`：
   - 保留旧字段：`candidate_edges`、`semantic_edges`、`far_edges`、`teacher_overlap` 等。
   - 新增诊断字段：original / semantic / far label consistency、cross-class rate、source class degree imbalance。
   - 新增 soft-score 分桶纯度：`candidate_soft_score_bins`、`semantic_pre_limit_soft_score_bins`。

2. 扩展训练诊断：
   - 新增 `--diagnostic_every`、`--diagnostic_pair_sample`、`--diagnostic_edge_sample`。
   - 输出 embedding kNN label purity、same/different-label cosine gap、semantic endpoint cosine gap。
   - `diagnostic_history` 只保存标量诊断，不保存 embedding 矩阵。

3. 新增 `run_gate0_smoke.py`：
   - 只跑 `G0-R001`、`G0-R002_actor`、`G0-R002_chameleon`、`G0-R003`。
   - 不触发 M2/M3，也不跑完整 Gate 0。

## 外部代码审查

Claude MCP `claude-opus-4-8` 审查完成，jobId `9743f68eccc84926a75f0d662880dda0`，threadId `b412edd0-95d2-4c5e-9b13-8e43c13e5dac`。

审查结论：
- BLOCKING：无。
- 标签泄漏：未发现。标签只进入诊断输出，不进入训练、边选择或 loss。
- runner 范围：确认只跑 G0-R001 到 G0-R003，不会误跑 M2/M3。
- 非阻塞建议：CSV 扁平化、避免重复 `normalize(z)`；已修复。

## Smoke 结果表

| Run | Dataset | 目的 | 关键结果 |
|---|---|---|---|
| G0-R001 | Actor | 扩展离线边诊断 | semantic label consistency 0.231；original label consistency 0.217；teacher overlap 0.0017 |
| G0-R002_actor | Actor | 验证旧字段兼容 | `candidate_edges=254046`、`semantic_edges=118984`、`far_edges=8040` 等旧字段保留 |
| G0-R002_chameleon | Chameleon | 验证旧字段兼容 | semantic label consistency 0.497；original label consistency 0.230；teacher overlap 0.0466 |
| G0-R003 | Actor | 训练中 embedding 诊断 smoke | 20 epoch test acc 0.261；self-confirmation 0.0927；final kNN purity 0.233；final cosine gap 0.0034 |

## 关键诊断信号

### Actor

- original label consistency：0.2167。
- semantic label consistency：0.2313。
- semantic cross-class rate：0.7687。
- self-confirmation rate：G0-R003 为 0.0927。
- final embedding kNN label purity：0.2335。
- final same/different-label cosine gap：0.0034。
- semantic endpoint cosine gap：0.0026。

解释：Actor 上 ACR 的 self-confirmation 很低，但 semantic edge purity 只比原图略高，且表示几何中的类别间隔几乎没有拉开。这支持 Gate 0 的核心怀疑：**低 self-confirmation 不等于语义边正确，也不自动带来分类收益**。

### Chameleon

- original label consistency：0.2299。
- semantic label consistency：0.4966。
- teacher overlap：0.0466。
- soft-score 分桶显示高分边更可靠：
  - 0.6-0.8 bin label consistency：0.4080。
  - 0.8-1.0 bin label consistency：0.6088。

解释：Chameleon 上 soft score 和边纯度存在明显正相关，这与 targeted fix 2 中 Chameleon 可被 `soft_gate` 修复的现象一致。后续 G0-R004 到 G0-R009 应重点比较 Actor 和 Chameleon 的 score-bin purity 差异。

## 判定

**G0-R001 到 G0-R003 通过。**

通过含义仅限于：
- 诊断代码能运行。
- 输出 JSON/CSV 可解析。
- 旧 candidate 字段未被破坏。
- 新增诊断字段足以支持下一步 Gate 0 离线边质量审计。

不代表：
- ACR-GCL 已恢复方法论文 claim。
- Actor/Chameleon 问题已解决。
- `soft_gate` 或 `E_far` 已被证明有效。

## 下一步

继续 Gate 0 的 G0-R004 到 G0-R009：完整离线边质量审计。  
优先回答：

1. Actor 的 semantic edge purity 是否在所有 split 上都接近原图边？
2. Chameleon 的 high soft-score bin purity 是否稳定高于低分边？
3. teacher overlap / soft-score bin purity 能否作为无标签 proxy 预测配置选择？

如果 G0-R004 到 G0-R009 继续显示 Actor 的低 self-confirmation 与语义正确性脱钩，应停止把 Actor 作为当前 ACR-GCL 统一方法 claim 的支撑数据集。

