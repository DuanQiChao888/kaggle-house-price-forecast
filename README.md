![Ames Housing 房价估计，Weighted 公开榜对数 RMSE 为 0.10971，训练集 1460 套房屋](docs/cover.svg)

# Ames 房价预测

[预测文件](submission.csv) · [评分记录](reports/kaggle.json) · [模型对比](EXPERIMENTS.md) · [历史匹配](historical_linkage/) · [比赛](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)

同样大小的房屋，在不同街区能卖多少钱？**Weighted** 先根据房屋属性和街区估价，再用相似交易的估价偏差做校正。模型只需 CPU，价格标签来自训练集中的 1,460 套房屋。

| 方法 | log RMSE ↓ | 提交时排名 |
| --- | ---: | ---: |
| [Weighted](reports/kaggle.json) | **0.10971** | 84 / 4,104 |
| [历史匹配](historical_linkage/reports/kaggle_linkage.json) | **0.00000** | 34 / 4,096 |

**0.00000** 来自公开档案中同一笔交易的已知价格，无法用于未来估价。公开榜只显示五位小数，排名取自各自提交后的快照。[查看匹配过程](historical_linkage/README.md)

## 离线核验

克隆仓库后，在根目录运行以下命令。只需 Python 3.10 的标准库，无需下载数据、训练模型或登录 Kaggle。

```bash
python verify_submission.py
```

[校验脚本](verify_submission.py)逐份检查七个版本各 1,459 条预测的 ID 顺序、价格和 SHA-256，再核对历史匹配报告引用的原模型。它能确认文件与评分记录一致，无法推算隐藏标签。

## 预测误差如何变化

![七次公开榜得分及 1460 套房屋的真实价格与折外估价对比](reports/results.png)

从 v1 的 **0.11991** 到 Weighted 的 **0.10971**，公开榜误差降低了 **8.51%**。右图的每个点代表一套训练房屋，虚线表示估价与成交价相同。在三组五折验证中，**1,185 / 1,460** 套房屋的估价误差不超过 10%，绝对百分比误差中位数为 **4.52%**。

| 验证方式 | Market | Weighted |
| --- | ---: | ---: |
| 随机五折，三次折外预测按房屋合并 | 0.099303 | **0.098835** |
| 只用往年交易预测下一年 | 0.106535 | **0.105954** |
| 整个街区留出 | 0.113735 | **0.113630** |

误差最大的是未见过的街区。三次随机五折中，Weighted 在 15 个验证折里赢了 13 个，但估价误差不超过 10% 的房屋比 Market 少了 5 套。[逐行预测](reports/market_oof.csv) · [验证划分与消融实验](EXPERIMENTS.md#验证模型能否推广)

## 复现默认预测模型

在 Linux 和 Python 3.10 环境下，从仓库根目录运行。仓库已包含比赛特征。坐标下载需要联网，训练不会自动提交。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ames.locations
python train.py --jobs 3
```

结果写入 `outputs/weighted/submission.csv`。若只使用比赛数据，可跳过坐标下载，改用 `python train.py --model hedonic --jobs 3`。Windows 环境配置、其他模型命令及复现校验值见[完整实验记录](EXPERIMENTS.md#复现默认预测模型)。

### 从特征到估价

1. [补充位置特征](ames/locations.py)。利用公开档案的十项房屋属性匹配经纬度。脚本只读取指定字段，不下载价格列。
2. [估计基础价格](ames/market.py)。结合房屋品质、空间距离和成交时间，再根据相似训练交易的残差修正估值，校正权重上限为 12%。
3. [按交易条件加权](ames/weighting.py)。降低价格波动较大的交易对其他房屋的影响。五个种子的对数预测取平均后还原为美元。

[更早的基线实验](BASELINE.md) · [街区重采样结果](reports/stability.json) · [为什么公开榜会出现 0.00000](RECORD_LINKAGE.md)

---

其他 Kaggle 项目 · [CIFAR-10 图像分类](https://github.com/DuanQiChao888/kaggle-CIFAR-10-Object-Recognition-in-Images) · [MABe 行为识别](https://github.com/DuanQiChao888/MABe-Pose-Ensemble/blob/main/README.zh-CN.md)
