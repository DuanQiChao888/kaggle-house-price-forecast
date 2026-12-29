# House Prices · Ames 房价预测

**Kaggle 公开榜 0.11006，排名第 90 / 4,103，前 2.19%。** 结合面积、品质、维护状况、地理位置和成交时间估价。模型只需 CPU，价格标签全部来自比赛训练集。

[下载最佳提交](submission.csv) · [Kaggle 评分记录](reports/kaggle.json) · [查看公开榜](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/leaderboard) · [逐行验证结果](reports/market_oof.csv) · [公开榜的 0.00000 是怎么来的](RECORD_LINKAGE.md)

![五次 Kaggle 实测成绩与 1460 套房屋的折外预测](reports/results.png)

左图记录每次提交后的公开榜快照，右图比较真实成交价与折外预测价。新增的三组随机五折验证中，**1,188 / 1,460** 套房屋的预测价与成交价相差不超过 10%，绝对百分比误差中位数为 **4.41%**。这些百分比来自本地验证，Kaggle 按[预测价与成交价的自然对数之差计算 RMSE](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview/evaluation)，越低越好。

## Kaggle 实测

| 版本 | 主要改动 | 公开榜 log RMSE | 提交后排名 | 评分记录 |
| --- | --- | ---: | ---: | --- |
| [v1](submissions/house_v1.csv) | XGBoost、ElasticNet、SVR | 0.11991 | 603 / 4,100 | [60674013](reports/kaggle_v1.json) |
| [Hedonic](submissions/house_hedonic.csv) | 基于房屋属性的稳健回归，不用外部坐标 | 0.11323 | 158 / 4,101 | [60676318](reports/kaggle_hedonic.json) |
| [Spatial](submissions/house_spatial.csv) | 加入经纬度和不同距离尺度的邻近效应 | 0.11135 | 119 / 4,101 | [60676529](reports/kaggle_spatial.json) |
| [Adaptive](submissions/house_adaptive.csv) | 按质量、维护状况及用地类别调整模型权重 | 0.11055 | 99 / 4,101 | [60676805](reports/kaggle_adaptive.json) |
| [**Market**](submission.csv) | 分房型估计价格随时间的变化，用训练集中的可比交易校正 | **0.11006** | **90 / 4,103** | [60677610](reports/kaggle.json) |

相对 v1，公开榜误差降低 **8.21%**。Market 的排名记录于北京时间 **2026 年 12 月 30 日 02:25**，比上一版的快照前进了 9 名。排名会变化，人数按下载的公开榜中有正排名的不同队伍计数。查询时赛事概要显示 4,102 队，公开榜的有效排名连续到 4,103。每个版本的 JSON 都保留了查询时间、提交编号、附近分数和 CSV 校验值。更早的注意力网络、基线实验及原图见 [v1 实验记录](BASELINE.md)。

## 复现最佳提交

使用 Python 3.10，在仓库根目录运行。代码不会自动向 Kaggle 提交。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ames.locations
python train.py --jobs 3
python -m unittest -v
```

Windows PowerShell 可用 `.\.venv\Scripts\Activate.ps1` 激活环境。默认单进程，`--jobs` 指定并行进程数。仓库已含原始特征，另备 Kaggle 的 `train.csv` 和 `test.csv` 时可用 `--data-dir` 指定目录。

默认输出 `outputs/market/submission.csv`，共 1,459 行，按测试集的 `Id` 排序。训练脚本会打印 SHA-256。在 Linux CPU、Python 3.10.12 下重新训练，得到的文件和已提交版本逐字节一致。

```text
2ba9cf7edc72c860c605001bcf1e72dbccfca85e24ac5481fc992d65bf874d89
```

**不使用外部数据时**，安装依赖后可直接运行 `python train.py --model hedonic --jobs 3`，省略坐标下载，输出到 `outputs/hedonic/submission.csv`。固定权重空间模型用 `python train.py --model spatial --jobs 3`，自适应权重模型用 `python train.py --model adaptive --jobs 3`。这两个版本需要同一份坐标缓存。v1 保留独立入口 `python kaggle_house_price_pred.py`。

## 为什么要分开估价

- **超大面积的 Partial 类交易。** 训练集中有两条记录同时满足 `GrLivArea > 4000` 和 `SaleCondition == "Partial"`。它们占 v1 开发集折外平方误差的约 12.7%。参考 [Ames 数据论文](https://jse.amstat.org/v19n3/decock.pdf) 对大面积异常交易的说明，模型单独估计这类记录的对数均价。每折仅用训练部分的同类记录，找不到时依次回退到所有 `Partial` 记录、全部训练交易。两条记录始终计入验证。样本很少，这组估值的不确定性较大。
- **相近的房子。** [核回归](ames/kernels.py) 先根据面积、房龄、质量等给出基础估值，再从训练样本中学习偏差。两个空间模型分别考虑较近的可比房屋和较大的街区范围，迭代降低异常残差的影响。
- **不同的房屋状况。** [空间模型](ames/estimators.py) 的固定权重为局部核回归 35%、较大范围核回归 30%、CatBoost 20%、SVR 15%。自适应版本根据 `OverallQual`、`OverallCond`、`MSZoning` 调整权重。质量或维护评分较低时增加核回归占比，商业分区采用两种核回归的 7∶6 加权结果。
- **同类房屋在不同时间的价格变化。** [Market](ames/market.py) 先把两个空间核按 7∶6 合并，再加入成交月份与房龄、品质、交易条件的相互影响，拟合一套核回归。维护评分不超过 4 时，先保留 Adaptive 的估价。
- **寻找可比交易。** 在训练记录中按房型、品质、面积和房龄等寻找近似房屋。转移的是相对于基础估价的偏差。相似交易越多，校正权重越大，上限为 12%。验证时每折只能使用该折训练部分的价格。
- **生成提交。** 在全部训练记录上按 42、2026、711、3109、3587 五个种子分别拟合，平均对数预测值，再取指数并保留两位小数。模型输入不含 `Id`。每折的编码、缩放、拟合和价格统计只使用对应训练部分。

### 坐标来源与边界

[竞赛规则](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules)允许所有参赛者都能免费取得的公开外部数据。经纬度来自 [modeldata 的 Ames 数据说明](https://modeldata.tidymodels.org/reference/ames.html) 所述数据，经 [Rdatasets 固定版本](https://github.com/vincentarelbundock/Rdatasets/tree/451b9a1cf0f490c3a5980e8470fa8f5c43ebdc72/parquet/modeldata) 提供。

[坐标脚本](ames/locations.py) 只请求 Parquet 元数据和白名单中的 12 列，包含 10 个房屋属性与经纬度。脚本不请求成交价列，不用原始行号或房屋编号匹配。10 个属性包括地块面积、建造与翻修年份、一楼与二楼面积、地上居住面积、地下室、车库、木平台及开放门廊面积。属性组合重复时取候选坐标的均值。当前训练集与测试集均可匹配，重复组合的坐标只能近似代表位置。

下载器核对每段 HTTP Range、文件版本和 SHA-256。若源站或代理不支持分段读取则停止下载。缓存保存在 `.cache/locations.csv`，不会提交到 Git。所有价格标签都来自本仓库的训练数据，未使用外部成交价或人工填写的测试集答案。

## 验证模型能否推广

### Market 与上一版的配对比较

在相同的房屋上比较两个模型。每次随机五折都为 1,460 套房屋生成折外预测。多次划分先按房屋平均对数预测，再计算误差。所有划分都来自同一份训练数据，重复验证不能替代独立数据集。

| 验证方式 | Adaptive | Market |
| --- | ---: | ---: |
| 新增三组五折，1907、5171、8893 | 0.100114 | **0.099537** |
| 只用往年交易预测下一年，共 817 套 | 0.106905 | **0.106535** |
| 每次留出一个完整成交年份 | 0.102046 | **0.101392** |
| 同一街区不跨折 | 0.114673 | **0.113735** |
| 相同坐标不跨折 | 0.099337 | **0.098856** |

**改进来自哪里。** 新增的 15 折中有 13 折误差降低。单独加入可比交易，三轮合并误差为 0.100064。单独换用合并后的时空核并保留低维护评分房屋的原估价，误差为 0.099581。同时使用两者得到 0.099537。直接把新估价应用于所有房屋会使 88 套维护评分不超过 4 的样本从 0.156103 退到 0.158301，加入保护后为 0.156077。

**哪些地方还不稳定。** 未见街区的误差最大。新模型在新增三组五折里的绝对百分比误差中位数从 4.46% 降至 4.41%，但偏差不超过 10% 的房屋从 1,192 套降到 1,188 套。两种指标衡量的角度不同。

**按时间外推。** 每次留出完整年份时，训练可能使用未来年份。为了模拟按月、按房屋特征给下一年估价，又做了下面三次验证。三年的合并指标由所有预测逐行计算。

| 训练年份 | 预测年份 | Adaptive | Market |
| --- | ---: | ---: | ---: |
| 2006–2007 | 2008 | 0.090850 | 0.090774 |
| 2006–2008 | 2009 | 0.121798 | 0.121132 |
| 2006–2009 | 2010 | 0.101810 | 0.101655 |

### 历次模型的共同划分

| 验证方式 | v1 | Hedonic | Spatial | Adaptive | Market |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发用五折，42、2026 | 0.117494 | 0.102873 | 0.101145 | 0.100668 | **0.099981** |
| 追加五折，711、3109、3587 | 0.118168 | 0.102403 | 0.100812 | 0.100588 | **0.099997** |
| 复核用五折，6517、10339、22543 | 0.114892 | 0.102379 | 0.100559 | 0.100079 | **0.099544** |
| 留出完整年份 | 0.118811 | 0.103470 | 0.102118 | 0.102046 | **0.101392** |
| 按街区分组 | 0.138861 | 0.115715 | 0.115518 | 0.114673 | **0.113735** |
| 按坐标分组 | 0.115110 | 0.101024 | 0.099572 | 0.099337 | **0.098856** |

这 55 折在两个实验中完全一致。测试会检查每套房屋的折号与 Adaptive 预测。表内 XGBoost 1.7.5 来自 PyPI（GCC 8.3.1）。[原 v1 报告](reports/metrics.json)使用服务器内置的同版本 XGBoost（GCC 11.4.0），开发用五折为 0.117528。两种构建的树预测略有差别。后续版本均不使用 XGBoost。

### 复查实验

```bash
python audit_matches.py
python evaluate_market.py --short --jobs 4
python evaluate_market.py --jobs 4
python evaluate.py --jobs 4
python plot_comparison.py
```

- `audit_matches.py` 只统计属性相同的候选数。[匹配分析](RECORD_LINKAGE.md)解释为什么已有的成交记录能带来接近零的分数。
- `evaluate_market.py --short` 跑新增的 15 个随机折和 3 个按时间外推的折。去掉 `--short` 可以一次跑完 73 折。输出目录为 `outputs/market_validation/`。已发布[逐项对照指标](reports/market_validation.json)和[折号、真实对数价格、各模型预测与可比交易权重](reports/market_oof.csv)。
- `evaluate.py` 对前四个版本重跑 55 折，输出到 `outputs/comparison/`。参见[原汇总指标](reports/validation_v2.json)和[原逐行结果](reports/oof_v2.csv)。
- `plot_comparison.py` 直接读取 `reports/` 中已发布的数据绘图。
