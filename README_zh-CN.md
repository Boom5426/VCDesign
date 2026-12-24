<a id="top"></a>

<div align="center">

<h1>VCDesign</h1>
<h3>面向虚拟细胞的有限预算干预设计</h3>

<p>
  <img alt="单细胞" src="https://img.shields.io/badge/scope-single--cell-7B61FF?logo=cell&logoColor=white">
  <img alt="干预设计" src="https://img.shields.io/badge/task-intervention%20design-008C95?logo=target&logoColor=white">
  <a href="pyproject.toml"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white"></a>
  <a href="https://arxiv.org/abs/2612.33392"><img alt="arXiv 预印本" src="https://img.shields.io/badge/arXiv-2612.33392-B31B1B?logo=arxiv&logoColor=white"></a>
  <a href="paper/VCDesign.pdf"><img alt="论文 PDF" src="https://img.shields.io/badge/paper-PDF-B31B1B?logo=adobeacrobatreader&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign"><img alt="Hugging Face 数据集" src="https://img.shields.io/badge/data-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black"></a>
</p>

<p><strong>排序真正值得做的实验，而不只是识别干预身份。</strong></p>

<p>
  <a href="https://boom5426.github.io/VCDesign/">🌐 项目主页</a> ·
  <a href="#快速开始">🚀 快速开始</a> ·
  <a href="#从预测到设计">🧭 工作原理</a> ·
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign">🤗 数据</a> ·
  <a href="#复现实验">🧪 复现实验</a> ·
  <a href="https://arxiv.org/abs/2612.33392">📄 论文（arXiv）</a> ·
  <a href="paper/VCDesign.pdf">仓库 PDF</a>
</p>

</div>

**VCDesign** 用实验真正会观测到的结果来评价细胞干预设计。给定起始状态、目标状态、一个可行干预库和预算 $B$，求解器对干预库排序，排在前 $B$ 位的候选被拿去实验；每个候选按它在 held-out replicate 中实测的转录组响应来计分。在这一目标下，retrieval、identification、forward simulation 和 direct scoring 落在同一把尺子上。对于自身响应从未用于效应学习的候选（response-unseen），仍可以借助相关基因的实测响应来排序：用学习得到的映射（**VCDesign-CED**），或者用 STRING 邻居的简单平均（**STRING-kNN**）。

<p align="center">
  <a href="paper/VCDesign.pdf"><img src="assets/vcdesign_overview_v2.png" alt="VCDesign 概览。a：干预筛选问题（起始与目标状态、N 个 knockdown 组成的干预库、预算 B），以及 prediction、identification、retrieval 和 VCDesign 各自的做法；b：用 held-out replicate 中的实测响应给前 B 个候选计分（BU@B）；c：已在别处测过的候选走 profile retrieval，response-unseen 候选借助相关基因由 VCDesign-CED 或 STRING-kNN 排序。" width="960"></a>
  <br>
  <sub>Figure 1 · VCDesign 用预算内所选候选的实测结果来评价干预设计 · <a href="paper/VCDesign.pdf">阅读论文 ↗</a></sub>
</p>

<a id="从预测到设计"></a>

## ✨ 从预测到设计

| 核心环节 | 含义 |
| :--- | :--- |
| 🎯 对可变干预库排序 | 任何求解器（retrieval、identification、forward simulation 或 direct scoring）都可以对一个随 query 变化的干预库排序，排在前 B 位的候选被拿去实验。 |
| 🧪 用实测结果给前 B 个候选计分 | 每个候选的价值是目标与它在 held-out replicate 中实测响应的余弦；BU@B 在随机排序时为 0，最优排序时为 1。 |
| 🧬 按“测过什么”选择路径 | 已在其他 context 中测过的候选直接 retrieval；response-unseen 候选用相关基因实测响应迁移得到的效应来排序。 |

### 按“测过什么”选择路径

| 决策时可用的候选信息 | 路径 | Pooled BU@20 |
| :--- | :--- | :--- |
| 自身响应已在其他 context 中测过 | Profile retrieval | `0.675`（VCDesign-CED：`0.508`） |
| 自身响应不可用（response-unseen） | 从相关基因迁移效应，再与 direct candidate score 相加：STRING-kNN 或 VCDesign-CED | `0.530` / `0.499`（仅 direct score：`0.440`） |
| 混合干预库 | 测过的候选走 retrieval，其余走效应迁移 | 候选池一半为 response-unseen 时，比全部用迁移高 `+0.0125` |

所有路径共享同一个决策接口：候选池、实验预算，以及基于实测结果的评价。

### 论文目前支持的主要结论

- **历史响应提升 response-unseen 候选的选择。** 在 held-out 的 RPE1、HepG2 和 Jurkat 上 pooled，median BU@20 从 base scorer 的 `0.440` 提升到 VCDesign-CED 的 `0.499` 和 Base + STRING-kNN 的 `0.530`。VCDesign-CED 的 paired gain 为 `+0.0492`；它选出的前 20 个候选中平均有 `6.92` 个属于候选池 top-5%，base scorer 为 `5.81`，随机为 `1.06`。
- **目标不是单个基因的响应时，增益依然存在：** 39 个 Hallmark programme 上 `+0.066`（三个 context 都为正，39 个 programme 中 33 个为正），514 个 disease-versus-normal signature 上 `+0.037`。
- **增益主要来自相关基因的实测响应。** 用一个、两个、三个训练 context 构建 atlas，增益分别为 `+0.025`、`+0.042`、`+0.049`。把每个候选所在的 STRING community 一并屏蔽，两种迁移方法的增益都大约减半；在单基因目标上，不需学习的 STRING-kNN 在邻居数 1 到 200 的每个取值下都领先于学习得到的映射。
- **最佳求解器取决于测过什么。** 当候选自身响应已在其他 context 中测过时，profile retrieval 达到 `0.675`，VCDesign-CED 为 `0.508`。
- **预测更准不等于设计更好。** STRING-kNN 的邻居数从 1 增加到 200 时，它对 held-out 响应的拟合上升（cosine `0.040` 到 `0.232`），而 effect-only BU@20 下降（`0.437` 到 `0.370`）。一个容量匹配的 forward model 对 held-out 响应的拟合不逊于 ridge，排序却差得多。
- **屏蔽只作用于 effect atlas，并不抹去全部先验监督。** 固定的 base scorer 训练时见过 68% 的被屏蔽候选身份；在其余 32% 上，VCDesign-CED 仍有 `+0.033` 的增益。论文还报告了一个两个分支都没见过的 K562 evaluation split。

这些是针对四个细胞系单基因 CRISPRi 筛选中**转录组方向性优先级排序**的回顾性结果，并不构成对真实生物学终点改善的前瞻性证据。在按 batch-disjoint quarters 评分的 realized-outcome 指标（PHR@20）上，增益均值为 `+0.0171`、中位数为 `0.000`；在 K562 压力测试中，干预库扩大到接近全基因组规模时迁移效果减弱。所有 K562 上的选择都在 training 和 development split 上完成；unit-direction 训练目标最初是在 held-context 候选池上选定的，而一个从不读取 held context 的 nested selection 在三个 context 中都做出了相同选择。

<a id="快速开始"></a>

## 🚀 快速开始

**需要 Python 3.11。** 仓库自带的 demo 使用合成数据，不会下载真实生物数据。

~~~bash
git clone https://github.com/Boom5426/VCDesign.git
cd VCDesign
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[model,data,dev]"
python examples/ced_demo.py
python -m pytest -q
~~~

> [!NOTE]
> demo 会检查 response-basis 构建、ridge effect prediction、缺失知识处理和 score fusion。其输出分数只用于软件 smoke test，不代表生物学结果。

## 🧠 Candidate Effect Distillation

CED 学习的是一个刻意保持简单的迁移映射：

~~~text
历史扰动响应 ─────────────────────► response basis
                                      ▲
STRING + MAP-KG 候选特征 ─────────► ridge effect predictor
                                      │
未测候选的生物学知识 ─────────────► predicted effect ──► target alignment
~~~

部署时，候选自身的实测响应**不会**作为输入。对于缺失所有受支持知识模态的候选，系统使用协议中冻结的 all-missing score。

### 外部评审后的两处修正

外部评审发现最初发布的实现中有两处缺陷，这里已修正。

- **ridge penalty selection。** 最初按行号切交叉验证折，并在切折之前用全部行拟合一个 response basis。一个基因若在多个训练环境中都有行，就可能同时落在折的两侧，而被留出的响应也参与了重建其自身预测的那个基空间。`src/gene_open_inverse/revision_v1/grouped_fit.py` 改为按基因身份切折，并在每折内部重新拟合 basis；`four_context_v1.predictors.fit` 默认使用它，传 `selection="frozen"` 可复现最初的选择。在论文用到的候选池上所选 penalty 不变，因此已报告的数字不受影响；`revision_v1/test_grouped_fit.py` 在一个合成池上显示最初的切法会让 173 个基因身份跨折，修正后为 0。
- **fusion normalization。** 两个分支按 query 行、在传入矩阵的全部列上标准化，在论文运行中就是整个打分候选池，而不是其中被评价的子集。代码一直如此，是早期草稿中的公式描述不准确，修订版已按实现写明；`four_context_v1.evaluate.fuse` 的文档字符串现在写明了在哪个池上标准化。

## 🌍 评价环境

| Context | 扰动设置 | 作用 |
| :--- | :--- | :--- |
| **K562** | CRISPRi Perturb-seq | base scorer 的训练与开发；两个分支都没见过的 evaluation split；全基因组规模压力测试 |
| **RPE1** | CRISPRi Perturb-seq | held-out context，1,273 个合格候选 |
| **HepG2** | CRISPRi Perturb-seq | held-out context，764 个合格候选 |
| **Jurkat** | CRISPRi Perturb-seq | held-out context，1,450 个合格候选 |

RPE1、HepG2 和 Jurkat 轮流作为 held-out context，effect atlas 由其余 context 构建。

精确的数据来源版本、variants 和引用见 [DATA_SOURCES.md](DATA_SOURCES.md)。

## 🤗 数据与冻结产物

处理后的 feature matrices、四个 context 的数据包、comparator scores、选定 checkpoint、运行记录以及 SHA-256 manifest 均发布在配套数据集中：

<p align="center">
  <a href="https://huggingface.co/datasets/Boom5426/VCDesign"><img alt="在 Hugging Face 打开 Boom5426/VCDesign" src="https://img.shields.io/badge/Open_dataset-Boom5426%2FVCDesign-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black&labelColor=332D00"></a>
</p>

| 发布内容 | 包含内容 |
| :--- | :--- |
| `inputs/` | 冻结的 response、STRING、MAP-KG、candidate-knowledge 和 comparator arrays |
| `checkpoints/` | 选定的 epoch-8 参考 checkpoint |
| `records/` | 训练、选择、评价、外部 baseline 和验证记录 |
| `DATA_MANIFEST.json` | 用于发布校验的文件大小与 SHA-256 摘要 |

<a id="复现实验"></a>

## 🔁 复现实验

将冻结的 processed inputs、checkpoints 和 run records 下载到仓库根目录，然后验证发布内容：

~~~bash
python -m pip install "huggingface_hub>=2.2"
hf download Boom5426/VCDesign --repo-type dataset --local-dir . \
  --include 'inputs/**' --include 'checkpoints/**' \
  --include 'records/**' --include 'DATA_MANIFEST.json'
python tools/verify_processed_data.py --root .
~~~

训练 primary base scorer：

~~~bash
python -m gene_open_inverse.final_clean_model_v1.train \
  --config configs/paper_run_v1.json \
  --output outputs/final_clean_train \
  --device cuda
~~~

训练命令会拒绝覆盖已有输出目录。冻结的参考 checkpoint 为 `checkpoints/final_clean_epoch_008.pt`；其 SHA-256 同时记录在运行配置和 processed-data manifest 中。

| 目标 | 入口 |
| :--- | :--- |
| 不依赖外部数据体验 CED | [`examples/ced_demo.py`](examples/ced_demo.py) |
| 验证 processed release | [`tools/verify_processed_data.py`](tools/verify_processed_data.py) |
| 查看冻结的运行协议 | [`configs/paper_run_v1.json`](configs/paper_run_v1.json) |
| 运行完整命令序列 | [REPRODUCE.md](REPRODUCE.md) |
| 理解源码目录结构 | [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) |

## 🗂️ 仓库结构

~~~text
src/gene_open_inverse/
├── candidate_effect_distillation_v1/  CED basis、predictor、fusion、evaluation
├── final_clean_model_v1/              base scorer、selection、locked evaluation
├── four_context_v1/                   K562/RPE1/HepG2/Jurkat data contracts
├── external_baselines_v1/             comparator adapters 与 reporting
├── open_vocab_generalization_v1/      masking 与 open-vocabulary analyses
├── revision_v1/                       外部评审后的修正
└── model/                             knowledge features 与模型组件

configs/                               可移植的 paper-run 配置
examples/                              合成端到端 demo
tools/                                 完整性校验与 release utilities
paper/                                 论文 PDF 与 LaTeX 源码
~~~

> [!IMPORTANT]
> GitHub 仓库包含源码、配置、合成 demo 和论文。大型 processed inputs 与冻结产物存放在配套 Hugging Face release 中；原始 H5AD 矩阵仍保留在其原始公共数据仓库中。

## 📖 引用论文

**Li 等（2026）.** *VCDesign: Finite-Budget Intervention Design for Virtual Cells.* arXiv:2612.33392。[arXiv](https://arxiv.org/abs/2612.33392) · [PDF](https://arxiv.org/pdf/2612.33392)

```bibtex
@misc{li2026vcdesign,
  title         = {VCDesign: Finite-Budget Intervention Design for Virtual Cells},
  author        = {Li, Bo and Wang, Lin and Zhang, Bob and Li, Mengran and Tang, Zhenchao and Zhang, Chengyang and Sun, Minghao and Liu, Chengliang and Liu, Zhiyuan and Zhang, Yang},
  year          = {2026},
  eprint        = {2612.33392},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CE},
  url           = {https://arxiv.org/abs/2612.33392}
}
```

GitHub 的 **Cite this repository** 功能使用 [CITATION.cff](CITATION.cff) 中的论文引用信息。

---

<p align="center">
  <b>从预测响应，走向实验优先级设计。</b><br>
  <sub><a href="#top">返回顶部 ↑</a></sub>
</p>


---

## MITNC-1.0 许可范围

本仓库中由 Bo Li（GitHub: `Boom5426`）创作、且由其拥有相应版权并有权授权的原创内容，适用 [MITNC-1.0](LICENSE)。此许可不覆盖上游或第三方代码、论文、数据集、图表、图片、社区贡献及共同作者拥有的内容；这些材料继续遵循各自适用的许可和版权声明。
