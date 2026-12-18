# 生猪期货与鸡价周度预测

[English](README.md) · [模型与行号索引](Code/README.md) · [指标表](Results/metrics.csv) · [逐周预测](Results/weekly.csv) · [DM 检验](Results/dm.csv)

本仓库提供论文表 3–6 的预测代码、模型输入和数值结果。每个市场包含 1 个主模型和 50 个对照配置。两个 ARIMA 基准各复用一次，因此 **104 个表格行次对应 102 个唯一配置**。每个市场按时间顺序划分为 201 周训练、29 周验证和 58 周测试。[可解释性结果与图 04–07 原图](Results/Explainability/README.md)给出两市场主模型的组级和通道级贡献。

**[下载完整程序包 · v1.1.0 · ZIP，100.9 MiB](https://github.com/rwty-1557/hog-chicken-forecast/releases/download/v1.1.0/hog-chicken-forecast-v1.1.0.zip)** · [版本说明与校验值](https://github.com/rwty-1557/hog-chicken-forecast/releases/tag/v1.1.0)

| 目的 | 入口 |
| --- | --- |
| 阅读主模型 | [主程序](Code/Final_Predict.py) → [残差预测](Code/Components/Residual.py) → [ARIMAX](Code/Components/ARIMAX.py) 与 [Chronos-2](Code/Components/Chronos2.py) |
| 查找对照模型 | [表格行号与算法索引](Code/README.md) · [调用关系](Code/Models.py) · [冻结参数](Code/config/) |
| 核对数值 | [参照结果](Results/) · [指标与检验](Code/Evaluate.py) · [表格导出](Code/export_tables.py) |
| 复算解释 | [运行入口](Code/Explain.py) · [SHAP、LIME 与 Shapley 回归](Code/Explainability/Attribution.py) · [图表索引](Results/Explainability/README.md) |
| 运行程序 | 下载并解压 `hog-chicken-forecast-v1.1.0.zip`，使用其中的 `setup_env.cmd`。源码包需要安装 Python 和依赖。 |

**关于权重**　通过 GitHub 的 **Code → Download ZIP**、自动生成的 **Source code** 或 Git 克隆得到的仓库副本均不含 Chronos-2 Small 权重。若想在 v1.1.0 仓库副本中运行，只需从完整包中复制 `Data/chronos2/model.safetensors` 到副本内的相同位置。仓库版安装程序会在安装依赖前检查权重。两份目录分别保留各自的 `SHA256SUMS`。

## 快速运行

1. 安装 [Python 3.13 64 位](https://www.python.org/downloads/release/python-3133/) 并勾选 Add Python to PATH。参考平台为 Windows x64、Python 3.13.3。建议用短路径，避开同步盘，至少预留 3 GB。macOS 和 Linux 未验证。
2. 双击 `setup_env.cmd`。首次安装需联网，也可按文末说明使用离线依赖。它在本目录创建 `.venv`，安装 CPU 版 PyTorch 和锁定的依赖，检查依赖冲突，从随包逐周记录重算指标及 DM 检验，再运行两个主模型各两周并核对 4 个预测值。看到 `Ready` 表示检查完成。安装后使用本地权重运行。
3. 双击 `run_forecast.cmd` 选择生猪期货、鸡价或两者。双击 `run_models.cmd` 可选市场或输入论文编号。在本目录打开 CMD，使用以下命令可跳过菜单。

```bat
run_forecast.cmd --target all
run_models.cmd --list
run_models.cmd --row T4-25 T5-07
run_models.cmd --table 3 --target hog
run_models.cmd --target all --jobs 2
```

最后一条运行全部 102 个配置。默认单进程，内存充足时可用两个进程。神经网络逐周、逐种子重训，完整批次耗时因电脑和收敛情况而异。可先加 `--smoke` 只算前两周。程序显示当前编号、阶段、断点复用数和输出路径。中断后重复同一命令可复用已保存的周或批次。

本机实测，准备好约 211 MiB 的 wheel 后，空环境安装及检查约 4 分钟，虚拟环境约占 1.06 GB。两个主模型各跑完整 58 周，单进程合计约 37 秒，子进程峰值工作集约 556 MiB。以上时间不含下载和 100 个对照配置的训练。若在线安装遇到下载超时，可使用文末的离线安装方式。

## 图 04–07 可解释性分析

可解释性分析沿用预测程序的依赖，参数集中在 [explainability.json](Code/config/explainability.json)。安装完成后双击 `run_explain.cmd`，用随包保存的输入组合响应重算 SHAP、LIME 和 Shapley 回归。若要从周度输入和本地权重重新生成这些响应，在 CMD 执行 `run_explain.cmd --target all --rebuild`。两种方式都核对定稿参照表。可用 `--target hog` 或 `--target chicken` 只算一个市场。重新推理耗时较长，中断后可重复原命令续跑。

| 定稿图 | 生猪期货 T6-06 | 鸡价 T6-12 |
| --- | --- | --- |
| [04 全局解释](Results/Explainability/Figures/04_Global_explanations.png) | [组级份额及区间](Results/Explainability/hog_global.csv) | [组级份额及区间](Results/Explainability/chicken_global.csv) |
| [05 局部解释](Results/Explainability/Figures/05_Local_explanations.png) | [2026-04-20](Results/Explainability/hog_local.csv) | [2026-02-16](Results/Explainability/chicken_local.csv) |
| [06 全局通道解释](Results/Explainability/Figures/06_Global_channel_explanations.png) | [关注与情感](Results/Explainability/hog_global.csv) | [关注与情感](Results/Explainability/chicken_global.csv) |
| [07 局部通道解释](Results/Explainability/Figures/07_Local_channel_explanations.png) | [关注与情感](Results/Explainability/hog_local.csv) | [关注与情感](Results/Explainability/chicken_local.csv) |

`branch` 列的 ARIMAX、Chronos 对应组级解释，g2、g3 对应公众关注与新闻情感组内的通道解释。图 04 的 95% 区间由 58 个测试周按连续 4 周循环分块、重抽 10,000 次计算。图 05 和 07 以各市场实际价格绝对周变化最大值选周。公众关注枚举 16 种组合，情感全局分析用 42 个互补掩码，局部分析枚举 256 种组合。

生猪期货的 ARIMAX 解释量为缩放前的周变化 Uₜ/0.25，鸡价为上周价格加 Uₜ。局部表的 Chronos-2 和通道贡献已乘有符号的 β（生猪期货 −0.75，鸡价 +0.75）。请勿重复换算或把两个分支直接相加。括号内的百分比为各自面板内的 Shapley 回归解释方差份额。

原图和定稿数值见 [Results/Explainability](Results/Explainability/README.md)。程序复算数值，图件沿用原图。复算结果写入 `outputs/explainability/replay/`，从输入重算写入 `outputs/explainability/rebuilt/`。每个市场通过后显示 `verified`。

## 目录与调用

```text
Code/
  Final_Predict.py    主模型入口
  Compare.py          单行、分表、分市场及批量运行
  Models.py           论文编号与模型的对应关系
  Components/         ARIMAX、Chronos-2、残差融合、特征和训练
  Predict/            各对照算法的独立实现
  config/             8 份模型、运行和解释设置
  Explain.py          图 04–07 数值复算入口
  Explainability/     输入组合推理及归因计算
  setup_env.py        环境安装与试跑
  Evaluate.py         指标核对、DM 检验和表格导出
Data/                 周表、情感指数、验证数据、样例及模型说明
Results/              定稿参照，运行时保持不变
  Explainability/     逐周、全局与局部归因结果和四张定稿原图
outputs/              首次运行后自动创建
```

[主模型](Code/Final_Predict.py) 调用 [Residual.py](Code/Components/Residual.py)。[ARIMAX.py](Code/Components/ARIMAX.py) 计算底座变化，[Chronos2.py](Code/Components/Chronos2.py) 预测下一周残差。上周价格加上底座、惯性和残差三项贡献得到预测价。

| 论文位置 | 生猪期货 | 鸡价 | 实现 |
| --- | --- | --- | --- |
| 表 3 传统模型 | T3-01 至 04、06 至 09，另含 T4-01 | T3-10 至 13、15 至 18，另含 T5-01 | [Predict](Code/Predict/) 下对应算法 |
| 表 4、5 分组 | T4-01 至 36 | T5-01 至 36 | [Models.py](Code/Models.py) 按组调用算法 |
| 表 6 价格并行、分组并行、全输入并行 | T6-01、02、13 | T6-07、08、14 | [Parallel.py](Code/Predict/Parallel.py) |
| 表 6 文献组合 | T6-03 | T6-09 | [WuCombination.py](Code/Predict/WuCombination.py) |
| 表 6 残差混合 | T6-04、05 | T6-10、11 | [Hybrid.py](Code/Predict/Hybrid.py) 和 Residual.py |
| 表 6 主模型 | T6-06 | T6-12 | Final_Predict.py |

`--table 3` 单市场 9 行，双市场共 18 行。表 4、5 均按 g0、g0–g1、g0–g2、g0–g3 分组，每组 9 行。同一算法按市场和输入组共用实现。

## 核对结果

可直接查看 [102 行指标](Results/metrics.csv)、[各随机种子合计 20,300 条逐周预测](Results/weekly.csv) 和 [100 组配对检验](Results/dm.csv)。

| 主模型 | RMSE | MAE | MAPE (%) | DA (%) |
| --- | ---: | ---: | ---: | ---: |
| 生猪期货 T6-06 | 0.318071 | 0.237848 | 2.041757 | 55.172414 |
| 鸡价 T6-12 | 0.671201 | 0.467937 | 2.296325 | 79.310345 |

RMSE 和 MAE 的单位为元/千克。各项指标按种子分别计算后取均值。**结果 CSV 的 mape、ir_pct 和 da 已乘 100**。例如 T6-06 的 MAPE 在 CSV 中为 2.041756585，在 Excel 中存为 0.02041756585，按百分比显示为 2.0418%。IR 为 100 ×（对照 MAPE − 同市场主模型 MAPE）÷ 对照 MAPE。正值表示误差降低，主模型自身留空。

表 3 中，Naive（T3-01、T3-10）始终预测价格不变。两个市场各 58 个测试周的实际价格均有变化，因此方向准确率（DA）均为 0%。若实际价格与上周持平，按方向符号相同的判定规则，该周会记为命中。

```bat
.venv\Scripts\activate
python Code\Evaluate.py --hashes --xlsx
python Code\Evaluate.py --smoke
python Code\Evaluate.py --computed
```

- 第一条 Python 命令校验清单内文件并从随包逐周记录复算，写入 `outputs/reference_checks/`，含 `tables_3_6.xlsx`。清单外文件如 Thumbs.db、desktop.ini 和 .DS_Store 不影响校验。
- `--smoke` 核对两市场主模型试跑结果。可用 `run_forecast.cmd --target all --smoke` 重新生成。试跑的预测值绝对容差为 0.0001 元/千克。试跑单独写入 `outputs/smoke/`。
- `--computed` 需要至少一个完整 58 周预测。尚无结果时会提示并跳过。报告写入 `outputs/computed_checks/`，只有同市场的主模型和对照均已完成时才计算 IR 和配对检验。全部 102 行跑完后可加 `--xlsx` 导出重跑表格。DM 检验先在每周对种子损失取平均，再用对照损失减主模型损失。论文对照使用 APE 的双侧 DM 及 HAC(4) 检验。
- 完整预测位于 `outputs/forecasts/`，每个编号一份 CSV。另有 `metrics/`、主模型 `*_components.csv` 和最近一次批量汇总 `last_batch.csv`。如需保留不同实验，先执行 `set FORECAST_OUTPUT_DIR=outputs/experiment_2`。

## 数据与参数

每个市场共 288 周，按时间分成训练 201 周、验证 29 周、测试 58 周。测试从 2025-06-09 至 2026-07-13，逐周一步预测。CSV 可用 `encoding="utf-8-sig"` 读取。

| [Data](Data/) 下的文件 | 用途和字段 |
| --- | --- |
| `hog/hog_weekly.xlsx` | Sheet1 第 2 行为表头，首列为日期。依次使用价格 weekly average hog futures prices、EPC1_H 和 bPC1_h 至 bPC4_h。忽略末尾 4 个空行。 |
| `chicken/weekly.csv` | week、chicken_price、epc1_c、bpc1_c、bpc2_c、bpc3_c、bpc5_c。 |
| `final_sentiment.csv` | 按 week 对齐。`HFP_FSI_*` 映射为 `hfp_fmsi_*`，`CP_FSI_*` 映射为 `cp_fmsi_*`，主题后缀转为小写。 |
| `sample/*.csv` | 两市场测试期前 4 周的模型输入样例。 |
| `validation/*_rmse_ranking.csv` | 两份主模型验证排名，供 Q_Learning.py 搜索。 |
| `validation/*_family_ranking.csv`、`*_members.csv` | 每市场各两份，供 Wu_Weights.py 选择不同模型族并重算组合权重。 |
| `chronos2/` | Chronos-2 Small 配置、[模型说明](Data/chronos2/README.md)和[许可](Data/chronos2/LICENSE)。完整发布包另含权重。 |

[data_load.py](Code/data_load.py) 使用历史价格 g0、滞后一期的经济变量 g1、截至上周的活动指标周变化 g2 和上周情感值 g3。生猪期货 g3 顺序为 `pc sc dc cp dr pr ie ee`，鸡价为 `pc sc cp dr pr dc ie ee`。按列名映射，并保持模型输入顺序。

| [Code/config](Code/config/) | 关键字段 |
| --- | --- |
| `hog_final.json`、`chicken_final.json` | order 为 ARIMAX 阶数，window 为窗口周数，0 表示全部历史。level_share 和 change_scale 控制水平与周变化分支。base_weight、inertia_weight、chronos_weight 对应三项贡献。chronos_context 为残差历史长度。 |
| `*_comparisons.json` | group 为最高输入组，input_mode 为特征处理方式。scale 作用于模型预测相对上周价格的变化。price_anchor 为 previous_price 时以上周价格为基点，否则以训练均值为基点。output_shrinkage 在网络反标准化时缩放偏移量，默认 1。cap_weeks 为变化幅度上限所用的历史窗口，使用此前绝对周变化的中位数。 |
| `training.json`、`runtime.json`、`q_search.json` | 依次控制种子与训练、测试边界与计算设置、验证区间与搜索参数。 |
| [`explainability.json`](Code/config/explainability.json) | 组级和通道参考周、ARIMAX 参考路径长度、情感掩码抽样、局部回归、分块抽样和推理批次。复现图 04–07 时沿用定稿值。 |

在已激活的环境中按需执行以下命令。选参仅写入输出目录，预测仍读取冻结参数。

```bat
python datacreate.py
python Code\Validation.py
python Code\Q_Learning.py --rebuilt
python Code\Wu_Weights.py
```

输入分段和样例写入 `outputs/data_exports/`。验证使用零基区间 [201, 230)。

两个市场都搜索 `window=0`（全部可见历史）和 `window=52`（最近 52 周）。合并 Chronos 权重为零时的等效设置后，每个窗口有 108 组候选。生猪期货两个窗口均通过拟合检查，共 216 组。鸡价在构建历史残差时，52 周窗口的价格水平 ARIMAX 在零基索引 126 未通过收敛检查，程序排除整个窗口，仅保留 `window=0` 的 108 组。

`valid_candidates` 记录定稿环境下的实际数量。更换数值库或优化器版本后，重建数量可能变化。省略 `--rebuilt` 时读取随包排名。结果见 `outputs/validation/` 和 `outputs/selection/`。

## 离线安装

在相同平台和 Python 版本的联网电脑上，从源码包根目录执行以下命令。将完整 wheel 目录复制到目标机，执行 `setup_env.cmd --wheelhouse D:\wheels`。CPU 版本由 requirements-torch.txt 锁定，requirements.txt 引用它并固定其余依赖。

```bat
py -3.13 -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r requirements-torch.txt -d D:\wheels
py -3.13 -m pip download --only-binary=:all: -r requirements.txt --find-links D:\wheels -d D:\wheels
```

代码、研究数据和权重的使用范围见 [LICENSE](LICENSE)。
