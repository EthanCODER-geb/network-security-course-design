# 网络安全课程设计｜基于 URL 分组划分的钓鱼网址识别对照实验与原型

**学生：** 张鑫华　20240104111　24 级网络工程一班  
**指导教师：** 赵文波  
**交付日期：** 2026-12-23（报告实测终稿）；2026-12-26 按四项工程文件结构配置课程设计 GitHub 仓库  
**仓库：** <https://github.com/EthanCODER-geb/network-security-course-design>（private）

> 这是**课程设计**仓库，不是实验2 实验报告仓库。旧版实验2工程附件保存在历史提交 `b7c1e3e` 中，不再位于当前 `main`；实验2报告另存于课程工作区的实验报告交付目录。

## 1. 四项工程文件（当前 `main` 必含）

| 要求 | 仓库中的实际内容 | 说明 |
|---|---|---|
| `ref.bib` | [ref.bib](ref.bib) | BibTeX 文献库；`shi1.tex` 用 `\cite{...}` 引用，`\bibliography{ref}` 调用。含数据集、scikit-learn 论文与版本说明三条，不编造文献。 |
| `shi1.tex` | [shi1.tex](shi1.tex) | 可独立编译的课程设计报告主源；XeTeX/ctex，Tectonic 0.17.0 已从本仓库实编成功。 |
| `figures/` | [figures/](figures/) | 实测结果生成的 6 幅 PNG：测试构成、域重叠、主指标、PR、表面线索、规范化敏感性。 |
| `data/` | [data/](data/) | 12 个实测/校验派生文件：六次主实验指标、配对差、划分与混淆、错误例、两组诊断、独立校验。 |

其他可复现材料：

- [shi1.pdf](shi1.pdf)：在本仓库布局下由 Tectonic 实际编译的 19 页报告（1,094,089 字节）。
- [src/](src/)：数据审计、主实验、聚合、独立校验、表面线索诊断、规范化压力测试、绘图共 7 个 Python 脚本。
- [config/experiment.json](config/experiment.json)：冻结的字段、文本模型、阈值、随机种子与划分协议。
- [requirements.txt](requirements.txt)：核心实测依赖范围。
- [delivery-acceptance.json](delivery-acceptance.json)：原课程工作区的完整交付验收记录；其中旧工作区路径是历史记录，本仓库复现以本文命令为准。

## 2. 题目、数据与主要实测结果

**题目：**《基于 URL 分组划分的钓鱼网址识别对照实验与原型》

- 公开数据：UCI PhiUSIIL Phishing URL (Website)，CC BY 4.0。官方 ZIP 的 SHA-256 为 `0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a`。报告仅使用 `URL` 文本与标签，不访问 URL、不抓取页面。
- 审计范围：原始 235,795 行；按 URL 字面值保留首条后 235,370 条（正常 134,850、钓鱼 100,520）。特征及阈值只按冻结协议在训练集拟合，测试集不调参。
- 主对照：2 种划分 × 3 个固定种子（42、2024、2026），共 6 次真实拟合。随机按行与按原始 `Domain` 分组留出对比：

| 三次均值 | 随机按行 | Domain 分组 |
|---|---:|---:|
| 钓鱼精确率 | 1.000000 | 1.000000 |
| 钓鱼召回率 | 0.992589 | 0.992062 |
| 钓鱼 F1 | 0.996280 | 0.996015 |
| 正常样本误报率 FPR | 0.000000 | 0.000000 |

逐种子差值方向不一致，不能宣称某划分显著更优。分组测试与训练 Domain 交集为 0；随机测试约有 7.93%–8.04% 行来自已见 Domain，这是描述性重叠而非对全部性能差异的因果归因。

**事后探索性诊断，不替换冻结主结果：** 全部正常 URL 恰好为 HTTPS 且主机名以 `www.` 开头，简单表面规则即可得 F1 0.987689；同时对训练/测试去掉协议与开头 `www.` 后，两方案平均召回率降至约 0.8089，FPR 升至约 1.45%–1.51%，说明近满分主要来自数据集表面捷径，不能外推为真实部署能力。详见报告与 [data/surface_normalized_summary.csv](data/surface_normalized_summary.csv)。

## 3. 从四项工程文件重新编译

在本仓库根目录执行（Tectonic 0.17.0；首次使用需缓存 TeX 宏包，参考文献使用 `gbt7714`）：

```powershell
tectonic.exe -X compile shi1.tex --keep-logs
```

已核验：退出码 0；生成 `shi1.pdf` 19 页，标题页与元数据为课程设计报告、作者张鑫华；TeX 日志无 `!` 错误、Overfull/Underfull、Missing character 或未定义引用。Tectonic 的 Fontconfig 默认配置与 `@page.1` 重复定义提示为非致命构建提示。

## 4. 数据索引

| 文件 | 内容 |
|---|---|
| `data/main_metrics.csv` | 六次主实验逐次指标、样本量和划分统计 |
| `data/summary_metrics.csv` | 两方案三次运行的均值/样本标准差 |
| `data/paired_differences.csv` | 同种子随机减分组的配对描述差 |
| `data/split_and_confusion.csv` | 六次 TP/TN/FP/FN 与训练/测试重叠 |
| `data/verified_split_counts.csv` | 独立校验后的样本及重叠计数 |
| `data/report_metric_values.csv` | 报告引用的派生数值 |
| `data/error_examples_seed42.csv` | 种子 42 最低评分漏报/误报例（已去活化） |
| `data/surface_pattern_by_class.csv` | 全量数据的协议/`www.` 表面模式计数 |
| `data/surface_normalized_metrics.csv` | 六次规范化压力测试逐次指标 |
| `data/surface_normalized_summary.csv` | 规范化诊断两方案均值/标准差 |
| `data/surface_cues.json` | 事后规则审计的定义、混淆计数与适用边界 |
| `data/verification.json` | 原工程独立结果校验结果与断言记录 |

只读本地文本；`data/` 是经核验的派生证据，不含原始全量 URL 表，也不含任何真实账号、口令、Cookie 或访问令牌。

## 5. 复现边界

原始数据与 17 MB 审计中间表保留在课程工作区，不重复塞入 Git。仓库的脚本定位沿用原工作区目录结构；只下载本仓库并不能直接重跑原始数据审计，需要按报告来源取得官方 ZIP 后重建原工程布局。源码和配置供审阅、追溯与冻结协议核对；仓库内实际验证的是从 `shi1.tex` + `ref.bib` + `figures/` 编译出 PDF，以及提交内容与远端一致。
