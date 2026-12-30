# 公开榜的 0.00000 是怎么来的

**有的开源项目能把每套房屋对应到已公开的历史交易，再读取已知的成交价。** 这个过程叫记录链接（record linkage）。它可以解释一些很低的分数，无法据此判断每一支队伍采用了什么办法。若要预测一笔尚未发生的交易，历史记录中还没有本次成交价。

按[比赛的评分定义](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview/evaluation)，对每套计分房屋先计算预测价与真实价的自然对数之差，再计算均方根。严格的零要求每套计分房屋都完全相等。公开榜只显示有限小数位。[2026 年 12 月 29 日的快照](reports/kaggle.json)中有 33 支队伍显示 0.00000，不能据此推出其未经舍入的误差均为零。

## 本项目的历史匹配结果

[独立实验](historical_linkage/)从 2,930 笔历史交易中定位了 1,459 条测试记录。1,440 条的 79 个属性完全一致，16 条相差一项，3 条相差两项。移除训练交易后，每条测试记录都有唯一最近邻，且与一对一全局分配相符。

将已有的历史成交价用于这次实验后，[2026 年 12 月 30 日的公开榜快照](historical_linkage/reports/kaggle_linkage.json)显示 **0.00000**，当时排第 **34 / 4,096**。默认 [Weighted 预测](submission.csv) 仍为 **0.10971**。下文的候选计数和随机数对照可以单独运行，无需读取外部成交价。

## 从开源项目能核实什么

| 来源 | 公开代码或作者记录 | 证据边界 |
| --- | --- | --- |
| [回归与历史记录匹配的对照项目](https://github.com/tsetseglenb0310-spec/house-prices-ml-and-record-linkage/tree/067a38e2cc3dae0b131114da2a275072724ac214) | 作者将 ElasticNet 与梯度提升融合，报告为 0.12105。用公开历史成交记录匹配后报告为 0.00000。 | 能查阅源代码和匹配统计，项目说明中注明分数由作者报告。 |
| [Regression v11](https://github.com/mohan13krishna/House-Prices-Advanced-Regression-Techniques/blob/main/Programs/Regression_v11_record_matching.ipynb) | 匹配条件满足时直接使用历史记录里的成交价，作者报告为 0.00044。 | 没有独立验证该文件在 Kaggle 上的分数。 |
| [Wiktor Maj 的参赛复盘](https://wiktor-maj.com/blog/kaggle-then-and-now/) | 作者记录了三次结果。模型集成为 0.12330，换用已有结果文件为 0.00044，再修正一条记录后为 0.00000。 | 这是作者对自己提交过程的说明。 |

第一项最适合用来理解匹配算法。[匹配代码](https://github.com/tsetseglenb0310-spec/house-prices-ml-and-record-linkage/blob/067a38e2cc3dae0b131114da2a275072724ac214/src/match_public_records.py#L23-L59)将比赛的 2,919 条房屋记录与公开的 2,930 条 Ames 历史记录比较。每对记录用 79 个房屋属性计算不一致的字段数，再解一对一的最小代价分配问题。这样就能避免多套房屋都选中同一条历史记录。对特征完全相同的多条交易，[消歧脚本](https://github.com/tsetseglenb0310-spec/house-prices-ml-and-record-linkage/blob/067a38e2cc3dae0b131114da2a275072724ac214/src/resolve_duplicate_records.py#L30-L60)还利用了训练集中已知的成交价来区分候选。

[该项目的统计报告](https://github.com/tsetseglenb0310-spec/house-prices-ml-and-record-linkage/blob/067a38e2cc3dae0b131114da2a275072724ac214/reports/historical_match_report.json)显示，1,459 条测试记录里，1,440 条的 79 项属性完全吻合，剩下 19 条有 1 至 2 项差异。报告中的 `kaggle_score` 为空。这个统计能解释为什么匹配容易成功，不能单独证明最终得分。

## 在本仓库里验证这种现象

```bash
python -m ames.locations
python audit_matches.py
```

[审计脚本](audit_matches.py)不查外部成交价，也不输出逐行的对应关系。它统计每条查询在给定参照表里能找到几个属性相同的候选。[完整计数](reports/match_counts.json)如下。

| 查询范围 | 参照表 | 匹配属性 | 无候选 | 唯一候选 | 多个候选 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1,459 条测试记录 | 1,460 条比赛训练记录 | 79 | 1,457 | 2 | 0 |
| 1,459 条测试记录 | 2,930 条公开坐标记录 | 10 | 0 | 1,443 | 16 |
| 1,460 条训练记录 | 2,930 条公开坐标记录 | 10 | 0 | 1,433 | 27 |

这两组比较使用了不同的参照表。比赛训练集与测试集分开，公开的 Ames 记录则覆盖两部分。10 个属性为地块面积、建造和翻修年份、两层各自的面积、地上居住面积、地下室、车库、木平台、开放门廊面积。与[坐标脚本](ames/locations.py)一致，缺失的数值以 0 匹配。候选唯一只描述特征组合的区分度，不能证明同一笔交易已经被正确识别。遇到重复组合时，模型使用候选坐标的均值。

### 连随机数也能找回吗

给 1,460 条训练记录各生成一个和房屋特征无关的随机数，模拟对数价格。把这张表复制一份并彻底打乱行序。直接按乱序对比，RMSE 为 0.567297。拿 79 项房屋属性对齐两份表，1,460 个随机数全部恢复，**本地 RMSE 变成了 0**。

这里特意让参照表包含同一批记录，用来说明答案已存在时的效果。没有模型能从这些属性推算出独立生成的随机数。这项随机数对照只使用训练房屋的属性，不生成测试集结果。固定随机种子为 42，结果见 [random_value_control](reports/match_counts.json)。

## 哪些思路有助于预测下一笔交易

1. **先校正房屋差异。** 一套新房与一套旧房即使面积相同，也不应该直接互相套用成交价。先按面积、房龄和品质建立基础估价，再看训练中类似房屋的实际成交价通常比估价高多少或低多少。
2. **可比交易少时减小影响。** 类似房屋多，才允许它们影响最终估价。这个权重最多为 12%。没有足够的近邻时，权重接近零。
3. **按成交时间验证。** 2008、2009、2010 三次各自只用更早的训练交易预测当年。模型仍然知道目标交易的月份和房屋特征。这样能检查在给定这些条件下能否跨年份估价。

[逐项对照实验](reports/market_validation.json)里，新增三组五折的对数 RMSE 从 0.100114 降到 0.099537。只加可比交易为 0.100064，只换用分房型、分时期的空间估价为 0.099581。后一项贡献更大。Market 在 [Kaggle 的实测分数](reports/kaggle_market.json)为 0.11006。再按交易条件调整训练权重和基础估价，[Weighted 降至 0.10971](reports/kaggle.json)。所有用于估价的成交价均来自比赛训练集。

[比赛规则](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules)对外部数据的获取条件有要求。公开可取得、是否符合具体规则、能否反映未来预测能力，是三个需要分别判断的问题。这里的分析只讨论方法与可验证的证据。
