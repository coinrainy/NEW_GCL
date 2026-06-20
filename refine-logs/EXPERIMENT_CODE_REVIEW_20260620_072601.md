# ACR-GCL-min 机制修复代码审查记录

**日期**：2026-06-20  
**审查对象**：
- `experiments/acr_gcl/acr_gcl_pilot.py`
- `experiments/acr_gcl/run_m0_m1.py`

## 本地检查

- `python -m py_compile experiments/acr_gcl/acr_gcl_pilot.py experiments/acr_gcl/run_m0_m1.py`：通过。
- `candidate_sanity`：Cora、Actor、Squirrel 通过。
- `acr_min` 1 epoch smoke：Actor 通过。
- `run_m0_m1.py --only_m1 --m1_epochs 1 --splits 0 --seeds 0`：20/20 通过。

## Claude MCP 审查

审查尝试：
- `63d2ff7418ee4d36ac667be316995d80`：长 prompt 审查等待后失败，错误为 503 no available accounts。
- `1b6be6216a3b41319d1a19df8bee7687`：短 prompt 但禁用了文件工具，Claude 明确表示无法读取文件，因此不作为有效审查。
- `04c34da1c220458ba97b18192c8efb9f`：带默认文件工具的短审查成功，threadId 为 `197831ad-f800-4c6d-a61b-c9638e513681`。

追踪记录：`.aris/traces/experiment-bridge/2026-06-20_run01/002-acr-gcl-soft-m1-code-review`

## 审查结论

**BLOCKING**：未发现阻塞性错误。

Claude MCP 逐条确认：
- `ACR-GCL-min` 已从硬交集改为 feature teacher 与 structure teacher 的 source-wise percentile 软融合 top-k。
- `E_far` 只对 `acr_min` 生效，定义为 feature 高、structure 低、且非原始图边。
- `random_same` 是近似同数量随机语义边对照，并且不使用 `E_far`。
- `--only_m1` 会跳过 M0，只执行 M1。
- 线性评估仍然使用数据集真实标签 `data.y`。

## 非阻塞提醒

- `E_far` 当前按远程正样本拉近；这符合本轮“远程正样本损失”的设计意图，但后续若 Chameleon 持续退化，需要检查是否跨类拉近过多。
- `random_same` 边数是近似同量，不是逐条严格相等；本轮 smoke 和正式结果显示平均边数已与 ACR 基本对齐。
- `random_same` 分支会先计算再清空 `far_edges`，有少量冗余计算，不影响结果。
- 文件中还有少量未用导入和始终为 `None` 的字段，可在后续清理。
