# House Prices · Ames 房价预测

**Kaggle 公开榜 0.11055，排名第 99 / 4,101，前 2.41%。** 用房屋面积、品质、维护状况和地理位置预测成交价。模型只需 CPU，价格标签全部来自比赛训练集。

[下载最佳提交](submission.csv) · [Kaggle 评分记录](reports/kaggle.json) · [查看公开榜](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/leaderboard) · [逐行验证结果](reports/oof_v2.csv)

![四次 Kaggle 实测成绩与 1460 套房屋的折外预测](reports/results.png)

左图记录每次提交后的公开榜快照，右图比较真实成交价与折外预测价。最后三组随机五折验证中，**1,186 / 1,460** 套房屋的预测价与成交价相差不超过 10%，绝对百分比误差中位数为 **4.58%**。这些百分比来自本地验证，Kaggle 按[预测价与成交价的自然对数之差计算 RMSE](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview/evaluation)，越低越好。

## Kaggle 实测

| 版本 | 主要改动 | 公开榜 log RMSE | 提交后排名 | 评分记录 |
| --- | --- | ---: | ---: | --- |
| [v1](submissions/house_v1.csv) | XGBoost、ElasticNet、SVR | 0.11991 | 603 / 4,100 | [60674013](reports/kaggle_v1.json) |
| [Hedonic](submissions/house_hedonic.csv) | 基于房屋属性的稳健回归，不用外部坐标 | 0.11323 | 158 / 4,101 | [60676318](reports/kaggle_hedonic.json) |
| [Spatial](submissions/house_spatial.csv) | 加入经纬度和不同距离尺度的邻近效应 | 0.11135 | 119 / 4,101 | [60676529](reports/kaggle_spatial.json) |
| [**Adaptive**](submission.csv) | 按质量、维护状况及用地类别调整模型权重 | **0.11055** | **99 / 4,101** | [60676805](reports/kaggle.json) |

相对 v1，最佳版本将公开榜误差降低 **7.81%**。最佳排名记录于北京时间 **2026 年 12 月 30 日 01:56**。榜单会变化，各版本的 JSON 文件包含查询时间、提交编号、附近名次的分数和 CSV 校验值。更早的注意力网络、基线实验及原图见 [v1 实验记录](BASELINE.md)。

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

Windows PowerShell 可用 `\.venv\Scripts\Activate.ps1` 激活环境。默认单进程，`--jobs` 指定并行进程数。仓库已含原始特征，另备 Kaggle 的 `train.csv` 和 `test.csv` 时可用 `--data-dir` 指定目录。

默认输出 `outputs/adaptive/submission.csv`，共 1,459 行，按测试集的 `Id` 排序。训练脚本会打印 SHA-256。在 Linux CPU、Python 3.10.12 下重新训练，得到的文件和已提交版本逐字节一致。

```text
fb535379c9a26494d69d7df70162a8b9eee8ec36e918e73b32cc9ed9ef7a37aa
```

**不使用外部数据时**，安装依赖后可直接运行 `python train.py --model hedonic --jobs 3`，省略坐标下载，输出到 `outputs/hedonic/submission.csv`。固定权重空间模型用 `python train.py --model spatial --jobs 3`，需要同一份坐标缓存。v1 保留独立入口 `python kaggle_house_price_pred.py`。

## 为什么要分开估价

- **超大面积的 Partial 类交易。** 训练集中有两条记录同时满足 `GrLivArea > 4000` 和 `SaleCondition == "Partial"`。它们占 v1 开发集折外平方误差的约 12.7%。参考 [Ames 数据论文](https://jse.amstat.org/v19n3/decock.pdf) 对大面积异常交易的说明，模型单独估计这类记录的对数均价。每折仅用训练部分的同类记录，找不到时依次回退到所有 `Partial` 记录、全部训练交易。两条记录始终计入验证。样本很少，这组估值的不确定性较大。
- **相近的房子。** [核回归](ames/kernels.py) 先根据面积、房龄、质量等给出基础估值，再从训练样本中学习偏差。两个空间模型分别考虑较近的可比房屋和较大的街区范围，迭代降低异常残差的影响。
- **不同的房屋状况。** [空间模型](ames/estimators.py) 的固定权重为局部核回归 35%、较大范围核回归 30%、CatBoost 20%、SVR 15%。自适应版本根据 `OverallQual`、`OverallCond`、`MSZoning` 调整权重。质量或维护评分较低时增加核回归占比，商业分区采用两种核回归的 7∶6 加权结果。
- **生成提交。** 在全部训练记录上按 42、2026、711、3109、3587 五个种子分别拟合，平均对数预测值，再取指数并保留两位小数。模型输入不含 `Id`。每折的编码、缩放、拟合和价格统计只使用对应训练部分。

### 坐标来源与边界

[竞赛规则](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules)允许所有参赛者都能免费取得的公开外部数据。经纬度来自 [modeldata 的 Ames 数据说明](https://modeldata.tidymodels.org/reference/ames.html) 所述数据，经 [Rdatasets 固定版本](https://github.com/vincentarelbundock/Rdatasets/tree/451b9a1cf0f490c3a5980e8470fa8f5c43ebdc72/parquet/modeldata) 提供。

[坐标脚本](ames/locations.py) 只请求 Parquet 元数据和白名单中的 12 列，包含 10 个房屋属性与经纬度。脚本不请求成交价列，不用原始行号或房屋编号匹配。10 个属性包括地块面积、建造与翻修年份、一楼与二楼面积、地上居住面积、地下室、车库、木平台及开放门廊面积。属性组合重复时取候选坐标的均值。当前训练集与测试集均可匹配，重复组合的坐标只能近似代表位置。

下载器核对每段 HTTP Range、文件版本和 SHA-256。若源站或代理不支持分段读取则停止下载。缓存保存在 `.cache/locations.csv`，不会提交到 Git。所有价格标签都来自本仓库的训练数据，未使用外部成交价或人工填写的测试集答案。

## 验证模型能否推广

四个版本在同一划分上比较。每轮都为 1,460 套训练房屋各生成一次折外预测。多次随机划分的结果先按房屋平均对数预测，再计算误差。每行都基于同一批训练房屋，重复划分能检查稳定性，不能替代全新的独立数据集。

| 验证方式 | v1 | Hedonic | Spatial | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| 开发用五折，42、2026 | 0.117494 | 0.102873 | 0.101145 | **0.100668** |
| 追加五折，711、3109、3587 | 0.118168 | 0.102403 | 0.100812 | **0.100588** |
| 固定自适应规则后复核，6517、10339、22543 | 0.114892 | 0.102379 | 0.100559 | **0.100079** |
| 每次留出一个完整成交年份 | 0.118811 | 0.103470 | 0.102118 | **0.102046** |
| 同一街区不跨折 | 0.138861 | 0.115715 | 0.115518 | **0.114673** |
| 相同坐标不跨折 | 0.115110 | 0.101024 | 0.099572 | **0.099337** |

表内四列由同一套 Python 3.10 虚拟环境复跑，XGBoost 1.7.5 来自 PyPI（GCC 8.3.1）。[原 v1 报告](reports/metrics.json) 使用服务器内置的同版本 XGBoost（GCC 11.4.0），开发用五折结果为 0.117528。两种构建的树预测略有差别。三个后续版本均不使用 XGBoost，在两个环境中复跑的折外预测逐行一致。

**未见过的街区最难预测。** 按街区分组时，自适应模型误差升至 0.114673。按年份留出会使用其余所有年份训练，适合检查跨年份稳定性，不能据此推断未来年份的预测效果。自适应权重对部分低质量房屋的帮助较明显，最后三组划分中，质量评分不超过 4 的 141 套房屋的误差从固定权重的 0.159209 降到 0.156581。

```bash
python evaluate.py --jobs 4
python plot_comparison.py
```

评估脚本从头拟合 55 个折，输出 `outputs/comparison/validation_v2.json` 和 `outputs/comparison/oof_v2.csv`。仓库提供[汇总指标](reports/validation_v2.json)和[每套房屋的折号、真实对数价格及各版本预测](reports/oof_v2.csv)。绘图脚本直接读取 `reports/` 中的已发布数据。
