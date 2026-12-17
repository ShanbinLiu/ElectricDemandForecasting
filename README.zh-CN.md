# 电力负荷预测

[English](README.md) | [简体中文](README.zh-CN.md)

## 1. 项目概述

本项目面向小时级电力负荷预测任务，基于历史负荷数据构建完整建模流程。项目采用 XGBoost 回归模型，输入特征涵盖时间特征、近期时间窗口负荷特征以及昨日同时刻负荷特征。整体流程分为模型训练与负荷预测两个阶段，分别由 `src/train.py` 与 `src/predict.py` 实现。

## 2. 目录结构

| 路径 | 说明 |
| --- | --- |
| `src/train.py` | 训练入口，负责数据分析、特征工程、模型训练、评价与保存 |
| `src/predict.py` | 预测入口，负责构造预测特征、加载模型、执行预测并输出评价结果 |
| `utils/common.py` | 数据读取、时间格式化、排序、去重及误差指标工具函数 |
| `utils/log.py` | 日志记录封装 |
| `data/` | 输入数据及图表输出目录 |
| `model/` | 模型文件持久化目录 |
| `log/` | 运行日志输出目录 |
| `util/` | 预留目录，当前主要工具逻辑位于 `utils/` |

## 3. 环境依赖

### 3.1 运行环境

- Python 3.8 及以上版本。
- 当前开发与验证环境为 Python 3.13.9。

### 3.2 第三方依赖

项目依赖以下第三方库：

- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `xgboost`
- `joblib`

可通过以下命令安装：

```bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib
```

当前验证环境中使用的主要版本为：`xgboost 3.4.1`、`scikit-learn 1.7.2`、`matplotlib 3.10.6`。由于模型文件通过 `joblib` 序列化，且与 `xgboost` 版本相关，建议在实际部署时固定依赖版本，例如通过 `pip freeze > requirements.txt` 记录环境，以避免跨版本加载模型时出现兼容性问题。

## 4. 数据准备

训练数据放置于 `data/train.csv`，预测数据放置于 `data/test.csv`。两个文件均需包含以下两列：

| 列名 | 含义 | 要求 |
| --- | --- | --- |
| `time` | 负荷对应的时间点 | 应能被 `pandas` 正常解析为时间类型 |
| `power_load` | 该时刻的电力负荷 | 应为数值型数据 |

程序在读取后会统一将时间格式化为 `YYYY-MM-DD HH:MM:SS`，按时间升序排序，并执行去重操作。输入数据应保证时间连续、负荷字段无缺失，以避免特征构造阶段产生空值样本。

## 5. 使用方法

### 5.1 运行前提

项目脚本内部使用相对于当前工作目录的资源路径，例如 `../data`、`../model` 与 `../log`；同时，工具模块通过项目根目录下的 `utils` 包导入。因此，运行时需同时满足以下两个条件：

1. 当前工作目录为 `src` 目录；
2. 项目根目录已加入 Python 模块搜索路径 `PYTHONPATH`。

### 5.2 Windows PowerShell

在项目根目录下依次执行：

```powershell
Set-Location D:\PythonDevelop\ElectricDemandForecasting
$env:PYTHONPATH = (Get-Location).Path
Set-Location src
python train.py
python predict.py
```

其中，`python train.py` 用于重新训练模型，`python predict.py` 用于基于已有模型执行预测。首次使用时，应先执行训练流程。

### 5.3 macOS / Linux

在项目根目录下依次执行：

```bash
cd /path/to/ElectricDemandForecasting
export PYTHONPATH="$PWD:$PYTHONPATH"
cd src
python train.py
python predict.py
```

### 5.4 集成开发环境

在集成开发环境中运行时，应将工作目录配置为 `src`，并将项目根目录加入解释器的模块搜索路径，然后分别运行 `src/train.py` 与 `src/predict.py`。

## 6. 执行流程说明

### 6.1 训练流程

执行 `src/train.py` 时，程序依次完成以下工作：

1. 读取 `data/train.csv`，完成时间格式化、排序与去重；
2. 对负荷分布、小时维度趋势、月份维度趋势以及工作日与周末差异进行分析，并生成分析图表；
3. 执行特征工程，提取小时与月份的独热编码特征、前若干个时间窗口的负荷特征以及昨日同时刻负荷特征，并剔除含空值的样本；
4. 按时间顺序将样本划分为训练集与测试集，默认使用前一部分样本训练，后一部分样本测试；
5. 实例化并训练 `XGBRegressor` 模型，输出训练集与测试集上的均方误差和平均绝对误差；
6. 将训练完成的模型保存至 `model/xgb.pkl`。该操作会覆盖已有模型文件。

### 6.2 预测流程

执行 `src/predict.py` 时，程序依次完成以下工作：

1. 读取 `data/test.csv`，并进行与训练阶段一致的数据预处理；
2. 加载 `model/xgb.pkl` 中的模型；
3. 对待预测时间点逐个构造特征，构造过程中仅使用预测时刻之前的历史负荷，避免引入未来信息；
4. 调用模型完成预测，计算平均绝对误差，并生成真实负荷与预测负荷的对比折线图。

## 7. 输出产物

| 产物路径 | 生成阶段 | 说明 |
| --- | --- | --- |
| `data/fig/负荷分析图.png` | 训练 | 负荷分布与时间维度分析图表 |
| `model/xgb.pkl` | 训练 | 序列化后的模型文件 |
| `log/train_*.log` | 训练 | 训练过程日志，文件名包含生成时间 |
| `log/predict_*.log` | 预测 | 预测过程日志，文件名包含生成时间 |
| `data/fig/预测效果.png` | 预测 | 真实负荷与预测负荷的对比图 |

日志目录与图表目录会在运行时自动创建。每次运行均会生成带有时间戳的新日志文件，便于区分不同批次的运行结果。

## 8. 注意事项

1. 训练流程会覆盖 `model/` 目录下已有的模型文件，如需保留历史模型，应在重新训练前自行备份。
2. 模型文件与依赖库版本相关，迁移至其他环境后如出现模型加载异常，应在新环境中重新执行训练流程。
3. 预测流程依赖已存在的模型文件，首次使用或模型文件缺失时，应先完成训练流程。
4. 训练阶段采用按时间顺序划分数据集的方式，评价结果反映模型对未来时间段的预测能力，不应与随机划分方式下的指标直接比较。
5. 项目中的 `utils/` 目录为当前实际使用的工具包，`util/` 目录仅作预留，不应将二者混用。
