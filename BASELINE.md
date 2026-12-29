# House Prices · 第一版融合模型

本页保留第一版复现实验与提交时的榜单快照，最新模型与成绩见 [项目首页](README.md)。下表记录服务器预装版 XGBoost 1.7.5 的结果，使用 PyPI 的同版本构建复跑会有小幅差异。

基于 Ames 的房屋面积、建造年份、装修质量和街区等特征，预测 [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) 测试集的成交价。默认流程只用 CPU，仓库已附训练数据和测试数据。

**Kaggle 得分 0.11991，位列前 14.71%。** 北京时间 2026 年 12 月 30 日 00:29，提交后在[公开榜单](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/leaderboard)的 4,100 支队伍中排名第 **603**。榜单会随新提交而变化。

| 评估方式 | 上一版或基线 | 本次结果 |
| --- | ---: | ---: |
| Kaggle 公开榜，log RMSE 越低越好 | 1.14654 | **0.11991** |
| 本地重复五折验证，log RMSE 越低越好 | 0.147814（Ridge） | **0.117528** |

[提交文件](submissions/house_v1.csv) 包含 1,459 套房屋的预测价格，按测试集的 `Id` 排列。[评分记录](reports/kaggle_v1.json) 包含提交编号 `60674013`、榜单快照和文件校验值。

![房价折外预测与各模型的对数误差](reports/validation.png)

左图每个点代表一套房屋，虚线表示预测价等于真实成交价。图表可用 `python plot_results.py` 从报告重绘，绘图需要额外安装 Matplotlib。

## 复现

在仓库根目录使用 Python 3.10。下面的命令会在独立环境中安装依赖并完成训练、验证和预测。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python kaggle_house_price_pred.py
python -m unittest -v
```

Windows PowerShell 用户可将激活命令换成 `.\.venv\Scripts\Activate.ps1`。默认使用 3 个计算线程，可通过 `--threads` 指定。自备数据时，用 `--data-dir` 指向同时包含 `train.csv` 和 `test.csv` 的目录。

| 默认输出 | 用途 | 本次实测 |
| --- | --- | --- |
| `outputs/submission.csv` | 两列 `Id,SalePrice`，导出前校验顺序、有限正值及非常量预测 | [下载 CSV](submissions/house_v1.csv) |
| `outputs/metrics.json` | 每折和每个种子的误差、模型权重、依赖版本 | [指标](reports/metrics.json) |
| `outputs/oof_log.csv` | 每套房屋的折号、真实对数价格和各模型的折外预测 | [逐行记录](reports/oof_log.csv) |

## 同一批房屋上的对照实验

默认融合模型的折外误差比 Ridge 低 20.49%。全部 1,460 条训练记录均参与评估。每次用一个固定种子打乱数据，分为 5 折。每套房屋的折外预测（OOF）来自没有用过该样本训练的模型。表中最后一列先对每套房屋的两次折外对数预测取平均，再与真实对数价格计算均方根误差，数值越低越好。

| 模型 | 种子 42 | 种子 2026 | 两次折外预测融合 |
| --- | ---: | ---: | ---: |
| 训练折房价的几何均值 | 0.399576 | 0.399763 | 0.399650 |
| Ridge，原始特征 | 0.151828 | 0.146152 | 0.147814 |
| ElasticNet | 0.125362 | 0.126232 | 0.124817 |
| RBF-SVR | 0.127779 | 0.128567 | 0.127340 |
| XGBoost | 0.124772 | 0.115770 | 0.118146 |
| 融合，不截断连续特征 | 0.123624 | 0.115176 | 0.117976 |
| **默认融合** | **0.122603** | **0.115201** | **0.117528** |

融合权重和特征处理参考了这两个种子的验证结果。默认融合较 XGBoost 单模型的提升只有 0.000618。连续特征截断主要改善了种子 42 下的结果，在种子 2026 下误差略有上升。固定方案后，另用种子 1234 重新划分相同的训练数据，融合为 **0.115881**，Ridge 为 0.143620，XGBoost 为 0.117475。这个额外种子只用于检查划分变化的影响，未混入提交文件。

- [关闭截断的消融结果](reports/no_clip.json) 可通过 `python kaggle_house_price_pred.py --no-clip --output-dir outputs/no_clip` 复现。
- [额外划分的结果](reports/seed_1234.json) 可通过 `python kaggle_house_price_pred.py --seed 1234 --output-dir outputs/check` 复现。

## 训练流程

1. 移除 `Id`，对成交价取自然对数。逐套房屋计算房龄、距上次翻修年数、总面积、已装修面积、卫浴数及质量等级。保留原有质量类别，面积等长尾变量使用 `log1p`。
2. 只在各折的训练部分估计中位数、标准化统计量、稀有类别和独热编码词表。验证集和测试集仅做转换，未见类别可直接通过。训练过程保留极端房价样本。
3. 对 ElasticNet 和 SVR，将取值超过 20 种的数值特征限制在训练折的 0.5% 至 99.5% 分位区间。XGBoost 保留完整范围。
4. 对数空间中按 75% XGBoost、12.5% ElasticNet 和 12.5% SVR 加权。测试集对两个种子共 10 组模型的融合结果取平均，再取指数并保留两位小数。

## 旧版注意力网络

[旧提交文件](legacy/submission.csv) 的 1,459 个预测值全部为 56,852.29。[原模型](legacy/attention.py) 对所有列共享同一个标量投影，也没有编码列的身份，因此交换房屋特征列不会改变注意力聚合结果。[旧训练脚本](legacy/kaggle_house_price_pred.py) 留作历史参考，原脚本会合并训练集和测试集做预处理。

[对照脚本](legacy/benchmark.py) 保留旧网络、原价 MSE、Adam 学习率 5 和批大小 128，将预处理改为仅在训练折拟合。按种子 42 的相同 5 折，CPU 每折短跑 20 轮后测得 [log RMSE 0.384970](reports/attention.json)，新流程同一种子为 0.122603。原脚本设定为 1,000 轮，短跑结果仅供诊断。旧网络的[逐行预测](reports/attention_oof.csv) 使用原价单位。

安装 CPU 版 PyTorch 后，可选运行这一对照实验。默认训练无需 PyTorch、D2L 或显卡。

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m legacy.benchmark --output outputs/legacy
```

<details>
<summary>原仓库保留的 Kaggle 历史截图</summary>

![旧版提交记录](https://github.com/user-attachments/assets/d2768a91-48b5-437d-8c29-b309d39de8d2)

</details>
