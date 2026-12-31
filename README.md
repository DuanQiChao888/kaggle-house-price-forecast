<picture><img src="docs/cover.svg" width="100%" alt="House Prices · Ames 房价预测"></picture>

<p align="center">
  <a href="https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques"><picture><img src="docs/compass.svg" alt="" width="24" align="absmiddle"></picture> <strong>比赛</strong></a> &#160; &#160; <a href="EXPERIMENTS.md"><picture><img src="docs/book.svg" alt="" width="24" align="absmiddle"></picture> <strong>实验记录</strong></a> &#160; &#160; <a href="submission.csv"><picture><img src="docs/chest.svg" alt="" width="24" align="absmiddle"></picture> <strong>预测文件</strong></a>
</p>

**Ames 房价预测**　用 1,460 笔交易估计房屋和街区的价格差异，再用相似交易校正估价。

<a href="reports/kaggle.json" title="查看 Kaggle 评分记录"><picture><img src="docs/achievements.svg" width="100%" alt="Weighted 公开榜 log RMSE 0.10971，提交时第 84 / 4,104，前 2.05%"></picture></a>

[Weighted](reports/kaggle.json) 只用 CPU 训练，公开榜误差比第一版低 **8.51%**。以上排名记录于提交当天。

### 有多少套房子估价偏差在 10% 以内？

![房价估计的绝对百分比误差，788 套在 5% 以内，397 套超过 5% 且不超过 10%，275 套超过 10%](docs/errors.svg)

**一格代表一套房，按估价偏差从小到大排列。** 深绿的 788 套偏差不超过 5%，浅绿的 397 套超过 5% 且不超过 10%。两组合计 **1,185 套，占 81.2%**。三组五折验证的绝对百分比误差中位数为 4.52%。

把整个街区留作验证时，Weighted 的对数 RMSE 从随机划分的 **0.098835** 升至 **0.113630**。

<details>
<summary><strong>查看七次提交、三种验证划分和模型细节</strong></summary>

![七次公开榜成绩及真实价格与折外估价的对比](reports/results.png)

从 v1 到 Weighted，公开榜 log RMSE 从 0.11991 降到 **0.10971**。Weighted 提交时排第 **84 / 4,104**。右图每个点代表一套房屋，越靠近虚线，估价越准。

| 验证方式 | Market | Weighted |
| --- | ---: | ---: |
| 随机五折，三次折外预测按房屋合并 | 0.099303 | **0.098835** |
| 只用往年交易预测下一年 | 0.106535 | **0.105954** |
| 整个街区留出 | 0.113735 | **0.113630** |

Weighted 在 15 个随机验证折中有 13 个优于 Market，但估价偏差不超过 10% 的房屋少了 5 套。[逐行预测](reports/market_oof.csv) · [消融实验](EXPERIMENTS.md#验证模型能否推广)

### 从特征到估价

1. [补充位置特征](ames/locations.py)。利用公开档案的十项房屋属性匹配经纬度。脚本只读取指定字段，不下载价格列。
2. [估计基础价格](ames/market.py)。结合房屋品质、空间距离和成交时间，再根据相似训练交易的残差修正估值，校正权重上限为 12%。
3. [按交易条件加权](ames/weighting.py)。降低价格波动较大的交易对其他房屋的影响。五个种子的对数预测取平均后还原为美元。

[更早的基线实验](BASELINE.md) · [街区重采样结果](reports/stability.json) · [为什么公开榜会出现 0.00000](RECORD_LINKAGE.md)

</details>

<details>
<summary><strong>为什么另一份提交显示 0.00000？</strong></summary>

[独立匹配实验](historical_linkage/)用 79 项属性在公开的 Ames 历史交易中定位同一笔成交，再读取已知价格。Kaggle 公开榜显示 **0.00000**，当时排名 **34 / 4,096**。这项实验衡量记录还原效果，无法用于未来估价。公开榜只显示五位小数。

[评分快照](historical_linkage/reports/kaggle_linkage.json) · [匹配分析](RECORD_LINKAGE.md)

</details>

### 核验与复现

在仓库根目录使用 Python 3.10 运行，无需下载数据或登录 Kaggle。

```bash
python verify_submission.py
```

[校验脚本](verify_submission.py)会核对七份预测文件各 1,459 行的编号、价格与 SHA-256，并检查历史匹配报告。隐藏测试集的成绩以 [Kaggle 评分记录](reports/kaggle.json) 为准。

<details>
<summary><strong>训练 Weighted 或只用比赛数据复现 Hedonic</strong></summary>

在 Linux 和 Python 3.10 环境下，从仓库根目录运行。仓库已包含比赛特征。坐标下载需要联网，训练不会自动提交。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ames.locations
python train.py --jobs 3
```

结果写入 `outputs/weighted/submission.csv`。若只使用比赛数据，可跳过坐标下载，改用 `python train.py --model hedonic --jobs 3`。Windows 环境配置、其他模型命令及复现校验值见[完整实验记录](EXPERIMENTS.md#复现默认预测模型)。

</details>

---

其他 Kaggle 项目 · [CIFAR-10 图像分类](https://github.com/DuanQiChao888/kaggle-CIFAR-10-Object-Recognition-in-Images) · [MABe 行为识别](https://github.com/DuanQiChao888/MABe-Pose-Ensemble/blob/main/README.zh-CN.md)
