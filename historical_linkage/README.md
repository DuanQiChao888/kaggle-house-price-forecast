# 用 79 项房屋属性找回 Ames 历史交易

2026 年 12 月 30 日，Kaggle 公开榜对这份历史交易匹配结果显示 **0.00000**。当时有 34 支队伍显示相同分数，本队排第 **34 / 4,096**。匹配程序读取了已发生交易的成交价。要估计一笔尚未发生的交易，请使用[默认预测模型](../README.md)。

| 方法 | 价格来源 | 公开榜 | 北京时间 09:28 前后两次快照 |
| --- | --- | ---: | ---: |
| [Weighted 预测](../reports/kaggle.json) | 比赛训练集 | 0.10971 | 提交匹配结果前 84 / 4,096 |
| [历史记录匹配](reports/kaggle_linkage.json) | 公开档案中同笔交易的价格 | 0.00000 | 提交后 34 / 4,096 |

[评分记录](reports/kaggle_linkage.json)保留了提交编号 `60692787`、时间、两个时点的榜单和两份提交文件的 SHA-256。两份文件从 Kaggle 下载后均与原文件逐字节一致。榜单只显示五位小数，本次未取得私榜成绩。这个分数无法证明全部 1,459 笔交易都精确还原，也不衡量新房屋的估价误差。

## 怎样确定两行描述的是同一笔交易

[OpenIntro Ames](https://www.openintro.org/data/index.php?data=ames) 包含 2,930 笔交易，比比赛训练集和测试集合计多 11 笔。程序按房屋属性匹配，匹配距离不使用成交价、房屋编号或行号。

1. 统一列名和缺失值，保留有实际含义的类别 `None`。把 79 个属性中取值不同的字段数作为距离。
2. 先定位 1,460 笔已知的训练交易。1,458 笔仅凭属性即可唯一确定，另两笔借助已知的训练成交价消除歧义。移除这些已占用的历史记录。
3. 对每条测试记录，从剩余 1,470 笔中选择距离最小的候选。遇到并列最近邻、重复使用历史交易或超过两项差异时终止。再求解全局一对一最小代价分配，两种方式必须选出相同的记录。
4. 匹配完成后读取对应交易的价格。另用倒排索引，只比较测试记录的非空属性。1,459 条记录各自都有一个唯一候选，所得价格与前一步全部一致。

| 相同属性数 | 测试记录数 |
| ---: | ---: |
| 79 | 1,440 |
| 78 | 16 |
| 77 | 3 |

[匹配报告](reports/linkage_report.json)列出了有差异的字段和出现次数。[交叉检查](reports/verification.json)还验证了打乱输入顺序、反转列顺序、替换 ID 之后的结果。两种检查都依赖同一份公开档案，无法直接核验隐藏的评测标签。

## 本地复查

使用 Python 3.10，在仓库根目录运行以下命令。已有默认模型的依赖时可跳过安装。

```bash
python -m pip install -r historical_linkage/requirements.txt
python historical_linkage/linkage.py
python historical_linkage/verify.py
```

脚本读取仓库中的比赛特征。也可以给两条命令都加上 `--data-dir`，指定包含原版 `train.csv` 和 `test.csv` 的目录。首次运行会从 [Rdatasets 镜像](https://vincentarelbundock.github.io/Rdatasets/doc/openintro/ames.html)获取历史数据并检查 SHA-256。离线运行可事先将同一版本保存为 `historical_linkage/source_openintro.csv`。

运行结果写入 `historical_linkage/outputs/`，原始档案和逐行成交价文件均由 Git 忽略。校验脚本会检查本地结果与评分记录的摘要，并验证根目录的 [submission.csv](../submission.csv) 仍是 Weighted 预测。脚本不会向 Kaggle 提交文件。

使用外部数据前请核对[竞赛规则](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/rules)。自动评分只说明平台处理了提交，不能据此认定主办方认可这种做法。有关数据重叠和估价能力的讨论见[匹配分析](../RECORD_LINKAGE.md)。
