# 2025–2026 顶会图对比学习论文节点分类实验结果整理（仅 random 10/10/80 与 Geom-GCN 48/32/20）

> 生成日期：2026-06-17  
> 筛选口径：仅保留用户指定数据集中的两类划分：`random 10/10/80` 与 `Geom-GCN 48/32/20`。  
> 原始口径：Graph Contrastive Learning / Graph Self-supervised Contrastive Learning 相关论文中的**节点分类（Node Classification）**结果；默认指标为 Accuracy (%)。

## 0. 筛选范围

### 0.1 保留的数据划分

- `random 10/10/80`：10% train / 10% validation / 80% test，也常写作 1:1:8。
- `Geom-GCN 48/32/20`：异配图常用固定 split，通常为 48% train / 32% validation / 20% test。

### 0.2 数据集范围

**常规同配节点分类：** `Cora`, `CiteSeer`, `PubMed`, `Amazon-Photo`, `Amazon-Computers`, `Coauthor-CS`, `Coauthor-Physics`, `Wiki-CS`, `DBLP`

**异配图 / 低同配图：** `Actor`, `Chameleon`, `Squirrel`, `Cornell`, `Texas`, `Wisconsin`, `Crocodile`

> 注：`Crocodile` 在当前可核验结果中没有 `random 10/10/80` 或 `Geom-GCN 48/32/20` 条目，因此本版没有保留 Crocodile 结果表。

## 1. 读取说明

- 同一数据集只保留目标划分下的结果，非目标划分结果不进入本版表格。
- `random 10/10/80` 主要用于普通同配节点分类主表；`Geom-GCN 48/32/20` 主要用于异配图扩展实验。
- TAG/LLM 管线（如 SAGCL）与传统 raw-feature GCL 的输入信息不同，原则上只应与同设置论文比较。
- 表中 `Runs` 为空表示原整理表未能从主文明确解析到运行次数。

## 2. 覆盖范围概览

- 覆盖论文/方法源：**9** 个。
- 论文/方法变体：**10** 个。
- 可核验节点分类结果条目：**68** 条。
- 涉及数据集：**15** 个。
- 涉及划分类别：**2** 类。

### 2.1 按 Venue 统计

| Venue      |   结果条数 |
|:-----------|-----------:|
| AAAI 2025  |         28 |
| IJCAI 2025 |         21 |
| AAAI 2026  |         14 |
| UAI 2025   |          5 |

### 2.2 按论文/方法统计

| 来源   | 论文/方法      | Venue      |   结果条数 |   数据集数 |   划分类别数 |
|:-------|:---------------|:-----------|-----------:|-----------:|-------------:|
| S05    | Ours / IGCL-CS | UAI 2025   |          5 |          5 |            1 |
| S06    | UGCL           | IJCAI 2025 |          6 |          6 |            1 |
| S07    | SAGCL          | AAAI 2026  |          2 |          2 |            1 |
| S09    | GRASS          | IJCAI 2025 |         12 |         12 |            2 |
| S10    | M3P-GCL        | AAAI 2025  |          4 |          4 |            1 |
| S11    | GCL-JAM        | AAAI 2025  |         12 |         12 |            2 |
| S15    | NML-GCL        | IJCAI 2025 |          3 |          3 |            1 |
| S16    | EPAGCL         | AAAI 2025  |          6 |          6 |            1 |
| S16    | EPAGCL*        | AAAI 2025  |          6 |          6 |            1 |
| S18    | EDA-GCL        | AAAI 2026  |         12 |         12 |            2 |

### 2.3 按数据划分统计

| 划分类别          |   结果条数 |   数据集数 |   方法数 |
|:------------------|-----------:|-----------:|---------:|
| random 10/10/80   |         47 |          9 |        9 |
| Geom-GCN 48/32/20 |         21 |          6 |        4 |

### 2.4 数据集覆盖度

| 数据集           |   结果条数 |   方法数 |   划分类别数 |
|:-----------------|-----------:|---------:|-------------:|
| Cora             |          6 |        6 |            1 |
| CiteSeer         |          6 |        6 |            1 |
| PubMed           |          6 |        6 |            1 |
| Amazon-Photo     |          9 |        9 |            1 |
| Amazon-Computers |          7 |        7 |            1 |
| Coauthor-CS      |          2 |        2 |            1 |
| Coauthor-Physics |          4 |        4 |            1 |
| Wiki-CS          |          6 |        6 |            1 |
| DBLP             |          1 |        1 |            1 |
| Actor            |          4 |        4 |            1 |
| Chameleon        |          3 |        3 |            1 |
| Squirrel         |          3 |        3 |            1 |
| Cornell          |          3 |        3 |            1 |
| Texas            |          4 |        4 |            1 |
| Wisconsin        |          4 |        4 |            1 |

## 3. 数据划分协议归类


| 划分类别          | 典型含义                                                      | 使用提醒                                                                               |
|:------------------|:--------------------------------------------------------------|:---------------------------------------------------------------------------------------|
| random 10/10/80   | 10% train, 10% validation, 80% test；也常写作 1:1:8           | 最接近普通节点分类主线；仍需核对 split seed、linear evaluator 和 epoch selection       |
| Geom-GCN 48/32/20 | 48% train, 32% validation, 20% test；异配图常用固定 10 splits | 适合 Actor/Chameleon/Squirrel/Cornell/Texas/Wisconsin；小图方差较高，必须报告 mean±std |

## 4. 完整结果表：按数据集分类


### 4.1 Cora


| 划分类别        | 数据划分/协议                    | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                           | Runs   | 来源   | 备注                                             |
|:----------------|:---------------------------------|:------------|:-----------|:---------|:-----------|:---------------------------------------------------|:-------|:-------|:-------------------------------------------------|
| random 10/10/80 | random 10%/10%/80%               | EPAGCL      | AAAI 2025  | Accuracy | 86.07±0.32 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EPAGCL*     | AAAI 2025  | Accuracy | 85.04±0.33 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EDA-GCL     | AAAI 2026  | Accuracy | 85.63±0.70 | self-supervised node classification                | 10     | S18    | homophilic                                       |
| random 10/10/80 | random 10%/10%/80%               | GRASS       | IJCAI 2025 | Accuracy | 84.93±1.63 | self-contrastive; logistic classifier              |        | S09    |                                                  |
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL        | IJCAI 2025 | Accuracy | 85.8±0.35  | unsupervised embeddings + logistic regression      |        | S06    | paper reports average across six datasets = 85.8 |
| random 10/10/80 | random 1:1:8 train/val/test      | GCL-JAM     | AAAI 2025  | Accuracy | 85.54±0.53 | 2-layer GCN + logistic classifier                  | 10     | S11    |                                                  |


### 4.2 CiteSeer


| 划分类别        | 数据划分/协议                    | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                           | Runs   | 来源   | 备注                                             |
|:----------------|:---------------------------------|:------------|:-----------|:---------|:-----------|:---------------------------------------------------|:-------|:-------|:-------------------------------------------------|
| random 10/10/80 | random 10%/10%/80%               | EPAGCL      | AAAI 2025  | Accuracy | 71.94±0.57 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EPAGCL*     | AAAI 2025  | Accuracy | 71.97±0.62 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EDA-GCL     | AAAI 2026  | Accuracy | 75.71±0.88 | self-supervised node classification                | 10     | S18    | homophilic                                       |
| random 10/10/80 | random 10%/10%/80%               | GRASS       | IJCAI 2025 | Accuracy | 73.47±0.94 | self-contrastive; logistic classifier              |        | S09    |                                                  |
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL        | IJCAI 2025 | Accuracy | 73.7±1.01  | unsupervised embeddings + logistic regression      |        | S06    | paper reports average across six datasets = 85.8 |
| random 10/10/80 | random 1:1:8 train/val/test      | GCL-JAM     | AAAI 2025  | Accuracy | 73.29±0.39 | 2-layer GCN + logistic classifier                  | 10     | S11    |                                                  |


### 4.3 PubMed


| 划分类别        | 数据划分/协议                    | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                           | Runs   | 来源   | 备注                                             |
|:----------------|:---------------------------------|:------------|:-----------|:---------|:-----------|:---------------------------------------------------|:-------|:-------|:-------------------------------------------------|
| random 10/10/80 | random 10%/10%/80%               | EPAGCL      | AAAI 2025  | Accuracy | 86.77±0.14 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EPAGCL*     | AAAI 2025  | Accuracy | 86.72±0.11 | standard linear evaluation; L2 logistic regression | 5      | S16    | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EDA-GCL     | AAAI 2026  | Accuracy | 86.50±0.39 | self-supervised node classification                | 10     | S18    | homophilic                                       |
| random 10/10/80 | random 10%/10%/80%               | GRASS       | IJCAI 2025 | Accuracy | 85.18±0.76 | self-contrastive; logistic classifier              |        | S09    |                                                  |
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL        | IJCAI 2025 | Accuracy | 87.7±0.20  | unsupervised embeddings + logistic regression      |        | S06    | paper reports average across six datasets = 85.8 |
| random 10/10/80 | random 1:1:8 train/val/test      | GCL-JAM     | AAAI 2025  | Accuracy | 85.46±0.46 | 2-layer GCN + logistic classifier                  | 10     | S11    |                                                  |


### 4.4 Amazon-Photo


| 划分类别        | 数据划分/协议                    | 论文/方法      | Venue      | 指标     | 结果       | 评估设置                                           | Runs     | 来源 | 备注                                             |
| :-------------- | :------------------------------- | :------------- | :--------- | :------- | :--------- | :------------------------------------------------- | :------- | :--- | :----------------------------------------------- |
| random 10/10/80 | random 10%/10%/80%               | EPAGCL         | AAAI 2025  | Accuracy | 93.42±0.12 | standard linear evaluation; L2 logistic regression | 5        | S16  | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EPAGCL*        | AAAI 2025  | Accuracy | 93.05±0.23 | standard linear evaluation; L2 logistic regression | 5        | S16  | two variants reported in Table 2                 |
| random 10/10/80 | random 10%/10%/80%               | EDA-GCL        | AAAI 2026  | Accuracy | 93.08±0.46 | self-supervised node classification                | 10       | S18  | homophilic                                       |
|                 |                                  |                |            |          |            |                                                    |          |      |                                                  |
| random 10/10/80 | random 10%/10%/80%               | GRASS          | IJCAI 2025 | Accuracy | 93.26±0.57 | self-contrastive; logistic classifier              |          | S09  |                                                  |
| random 10/10/80 | random 10%/10%/80%               | Ours / IGCL-CS | UAI 2025   | Accuracy | 93.8±0.2   | frozen representation + logistic regression        | 20       | S05  |                                                  |
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL           | IJCAI 2025 | Accuracy | 93.7±0.31  | unsupervised embeddings + logistic regression      |          | S06  | paper reports average across six datasets = 85.8 |
| random 10/10/80 | random 1:1:8 train/val/test      | GCL-JAM        | AAAI 2025  | Accuracy | 94.35±0.21 | 2-layer GCN + logistic classifier                  | 10       | S11  |                                                  |
| random 10/10/80 | random 1:1:8 train/val/test      | NML-GCL        | IJCAI 2025 | Accuracy | 93.36±0.21 | two-stage eval; LR classifier                      | 10 seeds | S15  |                                                  |


### 4.5 Amazon-Computers


| 划分类别        | 数据划分/协议                    | 论文/方法      | Venue      | 指标     | 结果       | 评估设置                                      | Runs     | 来源 | 备注                                             |
| :-------------- | :------------------------------- | :------------- | :--------- | :------- | :--------- | :-------------------------------------------- | :------- | :--- | :----------------------------------------------- |
| random 10/10/80 | random 10%/10%/80%               | EDA-GCL        | AAAI 2026  | Accuracy | 89.37±0.23 | self-supervised node classification           | 10       | S18  | homophilic                                       |
|                 |                                  |                |            |          |            |                                               |          |      |                                                  |
| random 10/10/80 | random 10%/10%/80%               | GRASS          | IJCAI 2025 | Accuracy | 89.76±0.61 | self-contrastive; logistic classifier         |          | S09  |                                                  |
| random 10/10/80 | random 10%/10%/80%               | Ours / IGCL-CS | UAI 2025   | Accuracy | 90.9±0.1   | frozen representation + logistic regression   | 20       | S05  |                                                  |
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL           | IJCAI 2025 | Accuracy | 88.5±0.26  | unsupervised embeddings + logistic regression |          | S06  | paper reports average across six datasets = 85.8 |
| random 10/10/80 | random 1:1:8 train/val/test      | GCL-JAM        | AAAI 2025  | Accuracy | 90.69±0.28 | 2-layer GCN + logistic classifier             | 10       | S11  |                                                  |
| random 10/10/80 | random 1:1:8 train/val/test      | NML-GCL        | IJCAI 2025 | Accuracy | 89.43±0.25 | two-stage eval; LR classifier                 | 10 seeds | S15  |                                                  |


### 4.6 Coauthor-CS


| 划分类别        | 数据划分/协议      | 论文/方法      | Venue     | 指标     | 结果       | 评估设置                                    |   Runs | 来源   | 备注       |
|:----------------|:-------------------|:---------------|:----------|:---------|:-----------|:--------------------------------------------|-------:|:-------|:-----------|
| random 10/10/80 | random 10%/10%/80% | EDA-GCL        | AAAI 2026 | Accuracy | 92.96±0.09 | self-supervised node classification         |     10 | S18    | homophilic |
| random 10/10/80 | random 10%/10%/80% | Ours / IGCL-CS | UAI 2025  | Accuracy | 94.3±0.3   | frozen representation + logistic regression |     20 | S05    |            |


### 4.7 Coauthor-Physics


| 划分类别        | 数据划分/协议      | 论文/方法      | Venue     | 指标     | 结果       | 评估设置                                           |   Runs | 来源   | 备注                             |
|:----------------|:-------------------|:---------------|:----------|:---------|:-----------|:---------------------------------------------------|-------:|:-------|:---------------------------------|
| random 10/10/80 | random 10%/10%/80% | EPAGCL         | AAAI 2025 | Accuracy | 95.87±0.04 | standard linear evaluation; L2 logistic regression |      5 | S16    | two variants reported in Table 2 |
| random 10/10/80 | random 10%/10%/80% | EPAGCL*        | AAAI 2025 | Accuracy | 95.41±0.03 | standard linear evaluation; L2 logistic regression |      5 | S16    | two variants reported in Table 2 |
| random 10/10/80 | random 10%/10%/80% | EDA-GCL        | AAAI 2026 | Accuracy | 95.70±0.09 | self-supervised node classification                |     10 | S18    | homophilic                       |
| random 10/10/80 | random 10%/10%/80% | Ours / IGCL-CS | UAI 2025  | Accuracy | 96.3±0.1   | frozen representation + logistic regression        |     20 | S05    |                                  |


### 4.8 Wiki-CS


| 划分类别        | 数据划分/协议               | 论文/方法      | Venue      | 指标     | 结果       | 评估设置                                           | Runs     | 来源   | 备注                             |
|:----------------|:----------------------------|:---------------|:-----------|:---------|:-----------|:---------------------------------------------------|:---------|:-------|:---------------------------------|
| random 10/10/80 | random 10%/10%/80%          | EPAGCL         | AAAI 2025  | Accuracy | 81.19±0.11 | standard linear evaluation; L2 logistic regression | 5        | S16    | two variants reported in Table 2 |
| random 10/10/80 | random 10%/10%/80%          | EPAGCL*        | AAAI 2025  | Accuracy | 81.81±0.18 | standard linear evaluation; L2 logistic regression | 5        | S16    | two variants reported in Table 2 |
| random 10/10/80 | random 10%/10%/80%          | GRASS          | IJCAI 2025 | Accuracy | 81.35±1.06 | self-contrastive; logistic classifier              |          | S09    |                                  |
| random 10/10/80 | random 10%/10%/80%          | Ours / IGCL-CS | UAI 2025   | Accuracy | 81.1±0.3   | frozen representation + logistic regression        | 20       | S05    |                                  |
| random 10/10/80 | random 1:1:8 train/val/test | GCL-JAM        | AAAI 2025  | Accuracy | 82.09±0.42 | 2-layer GCN + logistic classifier                  | 10       | S11    |                                  |
| random 10/10/80 | random 1:1:8 train/val/test | NML-GCL        | IJCAI 2025 | Accuracy | 80.32±0.18 | two-stage eval; LR classifier                      | 10 seeds | S15    |                                  |


### 4.9 DBLP


| 划分类别        | 数据划分/协议                    | 论文/方法   | Venue      | 指标     | 结果      | 评估设置                                      | Runs   | 来源   | 备注                                             |
|:----------------|:---------------------------------|:------------|:-----------|:---------|:----------|:----------------------------------------------|:-------|:-------|:-------------------------------------------------|
| random 10/10/80 | random 10%/10%/80% following GCA | UGCL        | IJCAI 2025 | Accuracy | 85.3±0.19 | unsupervised embeddings + logistic regression |        | S06    | paper reports average across six datasets = 85.8 |


### 4.10 Actor


| 划分类别          | 数据划分/协议                           | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                            | Runs   | 来源   | 备注               |
|:------------------|:----------------------------------------|:------------|:-----------|:---------|:-----------|:----------------------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GCL-JAM     | AAAI 2025  | Accuracy | 31.01±0.46 | 2-layer GCN + logistic classifier                   | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | EDA-GCL     | AAAI 2026  | Accuracy | 31.33±0.90 | self-supervised node classification                 | 10     | S18    | heterophilic       |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GRASS       | IJCAI 2025 | Accuracy | 34.94±0.94 | self-contrastive; logistic classifier               |        | S09    | heterophilic table |
| Geom-GCN 48/32/20 | Pei et al. / Geom-GCN heterophily split | M3P-GCL     | AAAI 2025  | Accuracy | 35.48±0.82 | self-supervised embeddings + L2 logistic regression | 5      | S10    | F1=32.55±0.86      |


### 4.11 Chameleon


| 划分类别          | 数据划分/协议        | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                              | Runs   | 来源   | 备注               |
|:------------------|:---------------------|:------------|:-----------|:---------|:-----------|:--------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | GCL-JAM     | AAAI 2025  | Accuracy | 66.37±2.37 | 2-layer GCN + logistic classifier     | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | EDA-GCL     | AAAI 2026  | Accuracy | 69.69±1.83 | self-supervised node classification   | 10     | S18    | heterophilic       |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | GRASS       | IJCAI 2025 | Accuracy | 60.25±2.48 | self-contrastive; logistic classifier |        | S09    | heterophilic table |


### 4.12 Squirrel


| 划分类别          | 数据划分/协议        | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                              | Runs   | 来源   | 备注               |
|:------------------|:---------------------|:------------|:-----------|:---------|:-----------|:--------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | GCL-JAM     | AAAI 2025  | Accuracy | 49.84±0.93 | 2-layer GCN + logistic classifier     | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | EDA-GCL     | AAAI 2026  | Accuracy | 51.39±0.68 | self-supervised node classification   | 10     | S18    | heterophilic       |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20% | GRASS       | IJCAI 2025 | Accuracy | 40.38±2.64 | self-contrastive; logistic classifier |        | S09    | heterophilic table |


### 4.13 Cornell


| 划分类别          | 数据划分/协议                           | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                            | Runs   | 来源   | 备注               |
|:------------------|:----------------------------------------|:------------|:-----------|:---------|:-----------|:----------------------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GCL-JAM     | AAAI 2025  | Accuracy | 61.08±2.43 | 2-layer GCN + logistic classifier                   | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GRASS       | IJCAI 2025 | Accuracy | 70.25±5.66 | self-contrastive; logistic classifier               |        | S09    | heterophilic table |
| Geom-GCN 48/32/20 | Pei et al. / Geom-GCN heterophily split | M3P-GCL     | AAAI 2025  | Accuracy | 85.03±1.23 | self-supervised embeddings + L2 logistic regression | 5      | S10    | F1=76.33±3.46      |


### 4.14 Texas


| 划分类别          | 数据划分/协议                           | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                            | Runs   | 来源   | 备注               |
|:------------------|:----------------------------------------|:------------|:-----------|:---------|:-----------|:----------------------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GCL-JAM     | AAAI 2025  | Accuracy | 65.83±3.61 | 2-layer GCN + logistic classifier                   | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | EDA-GCL     | AAAI 2026  | Accuracy | 68.65±3.86 | self-supervised node classification                 | 10     | S18    | heterophilic       |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GRASS       | IJCAI 2025 | Accuracy | 77.41±2.17 | self-contrastive; logistic classifier               |        | S09    | heterophilic table |
| Geom-GCN 48/32/20 | Pei et al. / Geom-GCN heterophily split | M3P-GCL     | AAAI 2025  | Accuracy | 81.08±0.00 | self-supervised embeddings + L2 logistic regression | 5      | S10    | F1=58.14±0.00      |


### 4.15 Wisconsin


| 划分类别          | 数据划分/协议                           | 论文/方法   | Venue      | 指标     | 结果       | 评估设置                                            | Runs   | 来源   | 备注               |
|:------------------|:----------------------------------------|:------------|:-----------|:---------|:-----------|:----------------------------------------------------|:-------|:-------|:-------------------|
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GCL-JAM     | AAAI 2025  | Accuracy | 64.71±4.08 | 2-layer GCN + logistic classifier                   | 10     | S11    | heterophilic table |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | EDA-GCL     | AAAI 2026  | Accuracy | 60.98±4.48 | self-supervised node classification                 | 10     | S18    | heterophilic       |
| Geom-GCN 48/32/20 | Geom-GCN 48%/32%/20%                    | GRASS       | IJCAI 2025 | Accuracy | 77.05±5.98 | self-contrastive; logistic classifier               |        | S09    | heterophilic table |
| Geom-GCN 48/32/20 | Pei et al. / Geom-GCN heterophily split | M3P-GCL     | AAAI 2025  | Accuracy | 82.35±0.00 | self-supervised embeddings + L2 logistic regression | 5      | S10    | F1=57.10±0.16      |


## 5. 源文献与代码索引


| 来源   | 论文                                                                                                               | Venue               | 论文链接                                               | 代码                                |   本筛选版结果条数 |   保留数据集数 |   保留方法/变体数 |
|:-------|:-------------------------------------------------------------------------------------------------------------------|:--------------------|:-------------------------------------------------------|:------------------------------------|-------------------:|---------------:|------------------:|
| S05    | Improving Graph Contrastive Learning with Community Structure                                                      | UAI 2025 / PMLR 286 | https://proceedings.mlr.press/v286/chen25c.html        | https://github.com/chenx-hi/IGCL-CS |                  5 |              5 |                 1 |
| S06    | UGCL: Uncertainty-guided Graph Contrastive Learning from a Unified Perspective                                     | IJCAI 2025          | https://www.ijcai.org/proceedings/2025/629             |                                     |                  6 |              6 |                 1 |
| S07    | SAGCL: Stage-Aware Graph Contrastive Learning with Node-oriented Mixture of Experts                                | AAAI 2026           | https://ojs.aaai.org/index.php/AAAI/article/view/38695 | https://github.com/boshizhu/SAGCL   |                  2 |              2 |                 1 |
| S09    | GRASS: Universal Graph Self-Contrastive Learning                                                                   | IJCAI 2025          | https://www.ijcai.org/proceedings/2025/393             |                                     |                 12 |             12 |                 1 |
| S10    | M3P-GCL: Beyond Homophily: Graph Contrastive Learning with Macro-Micro Message Passing                             | AAAI 2025           | https://ojs.aaai.org/index.php/AAAI/article/view/33751 |                                     |                  4 |              4 |                 1 |
| S11    | GCL-JAM: Graph Contrastive Learning with Joint Spectral Augmentation of Attribute and Topology                     | AAAI 2025           | https://ojs.aaai.org/index.php/AAAI/article/view/35506 |                                     |                 12 |             12 |                 1 |
| S15    | NML-GCL: Negative Metric Learning for Graphs                                                                       | IJCAI 2025          | https://www.ijcai.org/proceedings/2025/794             |                                     |                  3 |              3 |                 1 |
| S16    | EPAGCL: Why Does Dropping Edges Usually Outperform Adding Edges in Graph Contrastive Learning?                     | AAAI 2025           | https://ojs.aaai.org/index.php/AAAI/article/view/35488 | https://github.com/hyzhang98/EPAGCL |                 12 |              6 |                 2 |
| S18    | EDA-GCL: Edge Self-Adversarial Augmentation Enhances Graph Contrastive Learning Against Neighborhood Inconsistency | AAAI 2026           | https://ojs.aaai.org/index.php/AAAI/article/view/39085 |                                     |                 12 |             12 |                 1 |


## 6. 使用建议

1. **同配主实验表直接采用 `random 10/10/80`。** 推荐覆盖 Cora、CiteSeer、PubMed、Amazon-Photo、Amazon-Computers、Coauthor-CS、Coauthor-Physics、Wiki-CS、DBLP。

2. **异配扩展实验表采用 `Geom-GCN 48/32/20`。** 推荐覆盖 Actor、Chameleon、Squirrel、Cornell、Texas、Wisconsin。Crocodile 当前缺少该划分下可核验 GCL 结果，不建议放入该主表。

3. **不要把两类划分混成一个 SOTA 表。** `random 10/10/80` 与 `Geom-GCN 48/32/20` 面向的数据集与结构假设不同，应分别制表。

4. **复现实验时强制记录协议细节。** 建议记录 split seed、训练/验证/测试比例、linear classifier 是否独立训练、是否冻结 encoder、是否用 validation 选 epoch、augmentation 参数、负样本策略和是否使用文本/LLM特征。
