# ACR-GCL Gate 0 离线边质量审计代码审查

**最新版本**：`EXPERIMENT_CODE_REVIEW_20260620_181121.md`  
**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_gate0_edge_audit.py`

## 本地检查

- `python -m py_compile experiments/acr_gcl/acr_gcl_pilot.py experiments/acr_gcl/run_gate0_edge_audit.py`：通过。
- `candidate_sanity --dataset actor --variant single_x`：通过。
- smoke：`run_gate0_edge_audit.py --splits 0` 完成 14/14。
- 正式：`run_gate0_edge_audit.py --splits 0,1,2` 完成 42/42。

## Claude MCP 审查

- 模型：`claude-opus-4-8`
- 有效复审 job：`315d372e75774e3194467fdedd36f9e1`
- thread：`786b849f-c0b7-4992-bc02-5b73e59d98cf`
- 结论：**无 BLOCKING**。

复审确认：

- runner 只调用 `candidate_sanity`，没有进入训练、G0-R010 以后或 M2/M3 主实验。
- `candidate_sanity` 的 `--variant base -> acr_min` 兼容旧行为，不破坏 G0-R001/G0-R002。
- label consistency 和 score-bin purity 只在边构造之后用于诊断输出，不进入边选择、训练或 loss。
- Actor/Chameleon 的控制组和 ACR 组覆盖用户要求；Squirrel 只作为 NICE 阳性参照。
- 输出足够支持后续 Gate 0 使用。

## 非阻塞建议处理

- 已清理 `analyze` 中的控制组映射逻辑，避免 Actor/Chameleon 分支混淆。
- 已把 G0-R009 的最高纯度配置标为 diagnostic，避免误读为按标签选择方法。
- 已给 proxy 相关性增加样本量 `n`。

## 下一步命令

```text
[$experiment-bridge](/root/aris_repo/skills/skills-codex/experiment-bridge/SKILL.md) 继续 Gate 0，只实现并运行 G0-R010 到 G0-R015：基于当前离线边质量审计结果，做 Actor/Chameleon 的表示几何诊断，比较 Single-X、Single-G、Emb-KNN 与 ACR soft_topk_far005、soft_gate_far005 的 final kNN purity、same/different cosine gap、semantic endpoint cosine gap 和 self-confirmation vs purity；只跑训练动态诊断，不进入 G0-R016 以后，也不进入 M2/M3 主实验。
```
