# 鸡价与生猪期货价格周度预测复现指南

[下载完整复现包（含模型权重）](https://github.com/rwty-1557/hog-chicken-forecast/releases/download/v2.1.0/chicken-hog-forecast-v2.1.0.zip) · [English](README.md) · [模型编号与源码](Code/README.md) · [数据字典](Data/README.md) · [结果表](Results/metrics.csv) · [可解释性图件](Results/Explainability/Figures/)

本项目利用每个预测时点已经获得的信息，逐周预测下一周的鸡价和生猪期货价格。完整包提供原始新闻、周度指标、模型输入、预测程序、Chronos-2 Small 权重，以及论文表 3–6 和可解释性分析的参考结果。

[四步总览图](Results/Figures/00_Forecasting_overview.png) · [附录 C 六组定阶结果](Results/order_comparison.csv) · [定阶复算程序](Code/Order_Check.py)

**只看结果，无须安装。** 打开 [metrics.csv](Results/metrics.csv)，按 `row_id` 查找鸡价 `T6-12`、生猪期货 `T6-06`。要查看某一周的实际价格和预测价格，可在 [weekly.csv](Results/weekly.csv) 中按相同编号及日期筛选。

**运行模型请先确认下载内容。** 完整附件名为 `chicken-hog-forecast-v2.1.0.zip`，解压后进入 `chicken_hog_forecast_all_models_source`。GitHub 仓库和自动生成的 Source code 压缩包不含模型权重。若已下载仓库源码，可从同版本完整附件中取出 `Data/chronos2/model.safetensors`，按相同路径放回。完整附件含权重，首次安装 Python 依赖仍需联网或自备离线安装包。

## 1. 第一次运行

1. 使用 Windows 64 位系统和 **64 位 Python 3.13**。参考版本为 [Python 3.13.3](https://www.python.org/downloads/release/python-3133/)。安装时勾选 **Add Python to PATH**。建议预留至少 3 GB 空间，全量训练和断点文件需要额外空间。
2. 把文件完整解压到本地短路径，例如 `C:\forecast\`。避免在压缩包预览窗口或同步盘内运行。进入同时包含 `setup_env.cmd`、`Code`、`Data` 和 `Results` 的目录。
3. 双击 [setup_env.cmd](setup_env.cmd)。安装程序创建独立环境 `.venv`，安装 CPU 版 PyTorch 和 [锁定依赖](requirements.txt)，随后核对六份输入文件、重算随包预测的指标和 DM 检验，并对两个主模型各试算前两周。看到 `Ready` 和 Python 路径表示安装及这些检查已通过。
4. 在该目录的资源管理器地址栏输入 `cmd` 并回车。以下命令均在 Windows 命令提示符中执行。每次新开窗口先执行第一行。

```bat
.venv\Scripts\activate
python Code\Final_Predict.py --target all
python Code\Evaluate.py --computed
```

第二行使用已选定参数，先运行鸡价，再运行生猪期货，各生成 58 周预测。第三行核对本次完成的预测和指标。看到 `All evaluated predictions and metrics match the reference tolerance.` 表示已参与核对的结果在允许误差内。仅运行两个主模型时，配对比较数为 0，运行同市场对照模型后才能做成对比较。

| 要找的内容 | 鸡价 | 生猪期货 |
| --- | --- | --- |
| 主模型的逐周预测 | `outputs/forecasts/T6-12.csv` | `outputs/forecasts/T6-06.csv` |
| 基准价、残差预测、新闻增量与限额 | `outputs/forecasts/chicken_components.csv` | `outputs/forecasts/hog_components.csv` |
| 主模型指标 | `outputs/forecasts/metrics/T6-12.csv` | `outputs/forecasts/metrics/T6-06.csv` |
| 参考 MAPE | 2.213515% | 2.006367% |
| 参考方向准确率 DA | 81.034483% | 55.172414% |

如只运行一个市场，把 `--target all` 换为 `--target chicken` 或 `--target hog`。只检查前两周时，依次执行 `python Code\Final_Predict.py --target all --smoke` 和 `python Code\Evaluate.py --smoke`。短测试保存在 `outputs/smoke/`，完整预测保存在 `outputs/forecasts/`。

## 2. 按研究任务查找文件

| 目录或入口 | 内容与用途 |
| --- | --- |
| [Code/Final_Predict.py](Code/Final_Predict.py) | 两个主模型的入口，调用 ARIMAX 与 Chronos-2，输出逐周分项和最终预测 |
| [Code/Predict](Code/Predict/) | 各对照模型、基础模型及组合模型的实现。文件开头列出支持的模型编号和示例 |
| [Code/Compare.py](Code/Compare.py)、[Models.py](Code/Models.py) | 按市场、表号或编号选取配置，再调用相应模型 |
| [Code/config](Code/config/) | 两市场主模型与对照模型的冻结参数、训练设置、选参范围、实验日历和可解释性配置 |
| [Code/News](Code/News/)、[datacreate.py](datacreate.py) | 从原始新闻复算情感指数，从周度中间表重建并核对模型输入 |
| [Code/Order_Check.py](Code/Order_Check.py) | 复算训练期 AIC、BIC、残差检验与逐阶滚动验证，并核对附录 C |
| [Code/Validation.py](Code/Validation.py)、[Search_Inputs.py](Code/Search_Inputs.py)、[Q_Learning.py](Code/Q_Learning.py) | 生成或读取候选预测，执行三阶段 Q-Learning 和分阶段完整枚举 |
| [Code/Evaluate.py](Code/Evaluate.py)、[export_tables.py](Code/export_tables.py) | 核对参考结果或新生成的预测，计算指标、配对检验及导出表格 |
| [Code/Explain.py](Code/Explain.py)、[Code/Explainability](Code/Explainability/) | 复算 SHAP、LIME 和 Shapley 回归的全局、局部及通道贡献 |
| [Data](Data/) | 依次存放原始资料、中间数据、模型输入和本地权重 |
| [Results](Results/) | 论文参考结果，可以直接查看。新计算结果默认写入运行后生成的 `outputs/` |

## 3. 数据从哪里来，怎样进入预测

### 原始资料

[01_raw/news](Data/01_raw/news/) 中的 [chicken_news.csv](Data/01_raw/news/chicken_news.csv) 有 10,062 条鸡业新闻，[hog_news.csv](Data/01_raw/news/hog_news.csv) 有 23,009 条生猪新闻，其中 22,271 条在研究区间内。[lexicons](Data/01_raw/lexicons/) 提供各市场评分词典。原始新闻采用 GB18030 编码，正文可能跨行。建议使用 CSV 读取器，鸡业新闻按提取程序设置处理异常编码。其余结果 CSV 建议按 `utf-8-sig` 读取。

### 周度中间表

先打开 [00_field_guide.csv](Data/02_intermediate/weekly/00_field_guide.csv)。其中 `file` 和 `column` 定位文件与列，`meaning` 和 `unit_or_scale` 说明含义及单位，`source_field` 与 `final_field` 连接原字段和模型字段。每份表的 `week` 为该周周一。

| 输入 | 鸡价 | 生猪期货 | 进入模型的方式 |
| --- | --- | --- | --- |
| g₀ 价格 | [01 价格](Data/02_intermediate/weekly/01_chicken_g0_price.csv) | [05 价格](Data/02_intermediate/weekly/05_hog_g0_price.csv) | 价格单位为元/千克。预测第 t 周时只能使用此前价格 |
| g₁ 经济产业 | [02 经济产业](Data/02_intermediate/weekly/02_chicken_g1_economic.csv) | [06 经济产业](Data/02_intermediate/weekly/06_hog_g1_economic.csv) | 经济产业第一主成分，取 t−1 周 |
| g₂ 公众关注 | [03 公众关注](Data/02_intermediate/weekly/03_chicken_g2_public_attention.csv) | [07 公众关注](Data/02_intermediate/weekly/07_hog_g2_public_attention.csv) | 鸡价取第 1、2、3、5 主成分，生猪取第 1、2、3、4 主成分。各自计算 t−1 周减 t−2 周 |
| g₃ 新闻情感 | [04 新闻情感](Data/02_intermediate/weekly/04_chicken_g3_news_sentiment.csv) | [08 新闻情感](Data/02_intermediate/weekly/08_hog_g3_news_sentiment.csv) | 取 t−1 周八个主题指数，范围为 0–100 |

八个主题依次为价格行情（PC）、供给产能（SC）、需求消费（DC）、成本利润（CP）、疫病风险（DR）、政策调控（PR）、行业预期（IE）、突发事件（EE）。配置中的 `mask` 用于存储主题组合。具体字段对应关系见[数据字典](Data/README.md)。

[02_intermediate/validation](Data/02_intermediate/validation/) 中六个 `*_responses.npz` 文件按市场和候选阶数保存价格与残差预测，供验证期搜索重放。文件名中的 012、111 等依次表示 ARIMAX 的 p、d、q。每个市场的 `*_family_ranking.csv` 与 `*_members.csv` 用于 Wu 组合对照模型的成员和权重选择。

### 最终输入

[03_final/chicken](Data/03_final/chicken/) 和 [03_final/hog](Data/03_final/hog/) 各有三份 CSV。两市场均为连续 288 周，按时间先后划分。程序读取最终表时已经完成上述滞后处理，无须再移动数据行。

| 文件 | 周数 | 周一日期范围 | 用途 |
| --- | ---: | --- | --- |
| `train.csv` | 201 | 2021-01-11 至 2024-11-11 | 形成初始训练历史 |
| `validation.csv` | 29 | 2024-11-18 至 2025-06-02 | 选择参数、主题和校正规则，确定限幅比例 |
| `test.csv` | 58 | 2025-06-09 至 2026-07-13 | 使用冻结设定逐周做一步预测 |

每行有 15 列，依次为日期、目标价格、1 个经济产业变量、4 个公众关注变量和 8 个新闻变量。历史不足时，首行 g₁、g₃ 和前两行 g₂ 留空。需要核对数据时可分别执行下列命令。

```bat
python Code\News\prepare_news.py --run
python datacreate.py
```

第一条命令从新闻复算鸡价和生猪期货的八维指数，与文件 04、08 分别核对，输出在 `outputs/news/`。第二条命令从随包的八份周度表核对最终六份输入，将复算副本及各市场前四个测试周的样例写入 `outputs/data_exports/`。两条命令均保留原始输入。

## 4. 主模型如何选参和预测

### 先看预测流程

本文使用 Chronos-2 Small，图中简称 Chronos-2。该版本约有 2,800 万个参数，直接使用随包预训练权重。最大历史窗口为鸡价 64 周、生猪期货 96 周，模型可同时处理误差序列、四列公众关注度主成分及入选新闻主题。选择此版本有助于控制多次验证和逐周推理的内存开销，无需逐周重新训练神经网络。

两个市场均使用扩展窗口估计无漂移 ARIMAX(1,1,1)。模型内部先做一阶差分。用上周价格加上 ARIMAX 预测变化的 s 倍形成基准价，再由 Chronos-2 Small 根据已实现的基准误差和协变量预测残差，取条件中位数。分别计算无新闻和有新闻两种校正额，完整保留无新闻校正，只对新闻带来的额外变化设置对称上下限。

| 冻结设置 | 鸡价 | 生猪期货 |
| --- | --- | --- |
| 参数文件 | [chicken_final.json](Code/config/chicken_final.json) | [hog_final.json](Code/config/hog_final.json) |
| 预测变化保留比例 `s` | 1 | 0.25 |
| 最大上下文长度 `context` | 64 周 | 96 周 |
| 校正规则 `rule` | 11，单位系数 | 7，分方向斜率 |
| 入选新闻主题 | 价格行情、成本利润、疫病风险、政策调控、行业预期、突发事件 | 全部八个主题 |
| 相对上周价格的限幅比例 `cap` | 0.443917% | 0.029980% |

分方向斜率规则使用此前 52 周的残差预测与已实现误差估计斜率。若与当周预测同号的历史观测至少有 8 个，则将同号斜率与全窗口斜率取平均，否则只用全窗口斜率。各斜率先限制在 [−1, 1]。因此校正系数由所选规则逐周计算。

### 如何确定 ARIMAX 阶数

在项目根目录激活环境后运行 `python Code\Order_Check.py`，可一次完成下述核对和三阶段选参。结果写入 `outputs/validation/`。也可以直接查看[六组候选对比表](Results/order_comparison.csv)。

1. **训练期统计筛查。** 在前 201 周固定一阶差分，p、q 各取 0 到 3。使用同一列滞后经济主成分、无漂移设定及平稳性与可逆性约束，按 200 个有效观测比较 AIC 和 BIC。鸡价有 15 组、生猪期货有 14 组通过拟合及根模检查。
2. **确定滚动比较对象。** 鸡价 AIC 最低为 (2,1,2)，BIC 最低为 (0,1,2)，另取 (1,1,1) 作低阶对照。生猪期货两项均支持 (0,1,1)，另取 (1,1,0) 和 (1,1,1)，比较单独与同时引入两类动态项的表现。按实际预测设置另行拟合，核对训练期标准化新息的 10 阶和 20 阶 Ljung–Box 检验。
3. **在同一批 29 周上比较。** 每个候选阶数分别运行前两阶段 Q 学习，阶数在每次学习中保持固定。外层程序比较限幅前的混合预测损失 J。鸡价和生猪期货的最低值分别为 2.613381 和 1.781620，均对应 (1,1,1)。该值用于选阶，区别于单独 ARIMAX 的损失、第三阶段限幅后的损失和测试期 MAPE。

### 三阶段 Q 学习分别选择什么

**复算选参**可执行下列第一条命令。第二条还会从训练期和验证期输入重新计算各候选阶数的 ARIMAX 和 Chronos-2 预测，耗时更长。两种方式任选其一。

```bat
python Code\Validation.py
python Code\Validation.py --rebuild
```

[搜索配置](Code/config/q_search.json)规定候选范围、学习率、预算与随机种子。验证损失 J 为 29 周 MAPE 的 80% 加上两个较差窗口平均 MAPE 的 20%。五个窗口各含九周，从验证期第 1、6、11、16 和 21 周开始。每个阶段使用 20 个随机起点，分别学习并从各起点的贪心解中选择损失最低者。

1. **选择 s 和 c。** 在各阶数下，从 0.25、0.5、0.75、1 中选 s，从 64、96 周中选 c，同时试选临时主题和斜率倍数。每个起点在鸡价 128 组中查询 64 组，在生猪 96 组中查询 48 组。只将 s 和 c 传到下一阶段。
2. **选择残差校正规则。** 每个给定阶数下，将八个主题的非空组合与 12 种规则搭配，共 3,060 组。每个起点查询 384 组。规则决定每周如何计算校正系数。外层比较各阶数的混合损失后，保留入选阶数及对应的 s、c 和规则。临时主题不带入下一阶段。
3. **选择最终主题。** 只对入选阶数执行。每一步决定是否保留一个主题，一轮结束后评估完整组合。 用全八维和无新闻校正额之差的绝对值除以上周价格，逐周取截至当时的中位数作为限幅比例。每个起点查询 128 个非空集合。删减后的集合在全期 J、前 14 周和后 15 周 MAPE 上，都要优于全八维以及每次加回一个被删主题的集合。无合格删减时保留全八维。测试前冻结最终集合和验证期比例。

程序按阶段完整枚举各自的候选空间，记录学习解与枚举最低损失的差距。枚举结果仅用于核验。生成文件位于 `outputs/validation/`。

| 文件后缀 | 如何阅读 |
| --- | --- |
| `_stage1.csv`、`_stage2.csv`、`_starts.csv` | 查看各阶数前两阶段候选及各随机起点实际选择 |
| `_orders.csv` | `joint_loss` 是外层选阶依据。`joint_rank` 是该阶数内部主题与规则组合的名次 |
| `order_screen.csv` | 定阶程序输出的 32 组训练期拟合状态及信息准则 |
| `order_comparison.csv` | 定阶程序输出的六组比较。`base_J` 为未校正损失，`hybrid_J` 为选阶损失，`enumeration_J` 为枚举核验损失 |
| `_selection.csv`、`_audit.csv` | 查看限幅后各集合是否合格，以及最终选择与合格枚举最优解的差距 |
| `_budget.csv` | 按 32、64、128 次查询核对附录 B 中的命中数与平均最优损失 |
| `_final.json` | 与 `Code/config/` 同名冻结参数核对。主预测程序读取冻结配置，验证程序不会覆盖它 |

## 5. 对照模型与论文表格

每个市场包含 1 个主模型和 50 个对照配置。表 3 的两行 ARIMA 分别复用后续表格的配置，因此论文有 104 个行次、102 个独立编号。**按论文表号运行请用 `--table`，按具体配置运行请用 `--row`。** 编号为稳定的实验标识，表 4 对应鸡价 T5 编号，表 5 对应生猪期货 T4 编号。

| 论文位置 | 鸡价 | 生猪期货 |
| --- | --- | --- |
| 表 3，单变量模型 | T3-10 至 T3-18，第五行复用 T5-01 | T3-01 至 T3-09，第五行复用 T4-01 |
| 表 4、表 5，四组输入 | 表 4，T5-01 至 T5-36 | 表 5，T4-01 至 T4-36 |
| 表 6，组合与主模型 | T6-07 至 T6-12、T6-14 | T6-01 至 T6-06、T6-13 |

以下命令按需选择。带 `--list` 只显示配置，不训练。表 3 单市场 9 行，双市场 18 行。

```bat
python Code\Compare.py --list
python Code\Compare.py --table 3 --target chicken --list
python Code\Compare.py --row T5-36 T4-36
python Code\Compare.py --table 6 --target all
python Code\Compare.py --target all --jobs 1
```

全量运行包含多随机种子和逐周重训，耗时明显长于主模型预测。建议先用 `--smoke` 试算两个测试周。内存充足时可将并行数改为 `--jobs 2`。完整运行后查看 `outputs/forecasts/last_batch.csv`，它汇总最近一批任务。按编号命名的文件保存各配置结果。中断后用相同参数重启，程序可复用与当前输入、代码和环境匹配的已有断点。

想单独核对 Wu 组合模型的成员和权重，可运行 `python Code\Wu_Weights.py`，检查 `outputs/selection/wu_weights.json` 中两个市场的 `matches_final`。

## 6. 怎样核对结果

| 目的 | 命令 | 输出 |
| --- | --- | --- |
| 根据随包逐周记录重算指标和 DM 检验，并导出表 3–6 | `python Code\Evaluate.py --xlsx` | `outputs/reference_checks/` 中的 `metrics.csv`、`dm.csv`、`tables_3_6.xlsx` |
| 核对本机已完成的 58 周预测 | `python Code\Evaluate.py --computed` | `outputs/computed_checks/` |
| 用本机全部 102 个配置导出表 3–6 | `python Code\Evaluate.py --computed --xlsx` | `outputs/computed_checks/tables_3_6.xlsx` |
| 随包根目录含 SHA256SUMS 时核对文件并复算参考指标 | `python Code\Evaluate.py --hashes SHA256SUMS` | 命令窗口显示文件校验结果，参考指标写入 `outputs/reference_checks/` |

- [weekly.csv](Results/weekly.csv) 含 20,300 行。依次列出模型编号、随机种子、目标周、实际价格、预测价格和上周价格。多种子模型先计算各自指标，再取平均。
- [metrics.csv](Results/metrics.csv) 中 RMSE 和 MAE 单位为元/千克。MAPE、方向准确率 DA 和相对改善率 `ir_pct` 已按百分数表示。例如 2.213515 表示 2.213515%，无须再乘 100。DA 比较预测变化与实际变化的符号。朴素模型始终预测上周价格，本样本中其 DA 为 0。
- [dm.csv](Results/dm.csv) 保存两个市场合计 100 项对照。正的 `mape_gain_pct` 表示主模型相对该对照的 MAPE 降低。`p_dm` 和 `p_hac4` 分别对应常规双侧检验与滞后 4 期的稳健检验。
- [鸡价验证预测](Results/chicken_validation.csv) 和 [生猪期货验证预测](Results/hog_validation.csv) 记录第二阶段确定规则后、限幅前的 256 种输入方案，包括无新闻参照。

## 7. 可解释性分析

直接查看 [图 04–07](Results/Explainability/Figures/) 或 [解释结果](Results/Explainability/)。每个市场的 `*_coalitions.csv` 保存不同特征组合的预测响应，`*_weekly.csv` 为逐周贡献，`*_global.csv` 为全局重要性，`*_local.csv` 为局部案例。局部案例按测试期实际周变化绝对值最大选取，鸡价为 2026-02-16，生猪期货为 2026-04-20。

```bat
python Code\Explain.py --target all
python Code\Explain.py --target all --rebuild
```

第一条从已有响应重算解释结果，写入 `outputs/explainability/replay/`。第二条重新计算特征替换后的模型响应，写入 `outputs/explainability/rebuilt/`。二者均用于复算数值，图件可直接从随包目录读取。

## 8. 离线安装与常见问题

若运行机器无法访问软件源，先在同为 Windows 64 位、Python 3.13 的联网机器上进入包根目录，准备全部安装文件。

```bat
py -3.13 -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.0+cpu -d D:\wheels
py -3.13 -m pip download --only-binary=:all: -r requirements.txt --find-links D:\wheels -d D:\wheels
```

将整个 `wheels` 目录复制到运行机器。若放在 `D:\wheels`，在包根目录运行 `setup_env.cmd --wheelhouse D:\wheels`。

| 现象 | 处理方法 |
| --- | --- |
| 找不到 Python 或提示版本不符 | 检查 Python 3.13 和 64 位要求，安装后重新打开 CMD。若旧环境版本不符，先将原 `.venv` 改名保存再安装 |
| 缺少模型权重 | 检查完整附件是否已解压，确认 `Data/chronos2/model.safetensors` 位于当前包内 |
| `--computed` 提示没有完整结果 | 安装时只试算两周。先运行第 1 节的 58 周主模型命令，再核对 |
| 模型长时间停在同一编号 | 批次进度按整项完成更新。查看当前编号、进程活动及 `outputs/forecasts/cache/` 的更新时间。避免同时启动同一个模型任务 |
| 希望保留上一次结果 | 在同一 CMD 窗口运行 `set FORECAST_OUTPUT_DIR=outputs/run_2`，之后预测与核对都使用该目录。运行 `set FORECAST_OUTPUT_DIR=` 恢复默认目录 |

项目代码、数据和结果的使用条款见 [LICENSE](LICENSE)。Chronos-2 Small 的许可见 [模型许可](Data/chronos2/LICENSE)。
