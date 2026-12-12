# Fashion-MNIST 衣物分类
这就是个普通的课程项目，条件限制有不少，比如不能超过50M

用 PyTorch 对 28×28 像素的灰度服饰图片进行十分类。项目保留了训练和实验代码，以及官方测试准确率 **95.53%** 的最终模型。

## 最终成绩

| 数据划分 | 用途 | 认对张数 | 准确率 |
| --- | --- | ---: | ---: |
| 官方训练集 | 学习模型权重 | 53,435 / 54,000 | 98.95% |
| 官方验证集 | 比较候选模型 | 5,766 / 6,000 | 96.10% |
| 官方测试集 | 评估选定的最终模型 | 9,553 / 10,000 | **95.53%** |

测试集的 Macro-F1 为 **0.9553**。[`best_model.pt`](final_model/best_model.pt) 大小为 **469,175 字节**.正式测试使用 RTX 3050 Laptop GPU，批大小为 8，耗时约 85.25 秒。[正式测试记录](final_model/test_results.json) · [训练与验证复核记录](final_model/verification_val_train.json)

## 项目做了什么

从验证准确率为 80.05% 的小型卷积网络出发，尝试了残差结构、图像增强、知识蒸馏和多模型融合。最终模型综合两路轻量残差卷积网络对原图及变换图像的预测。当得分最高的两个候选类别都属于五类相似上衣时，小分类头会再细分一次。权重使用混合位宽量化，并压缩保存。

![官方测试集混淆矩阵](final_model/confusion_matrix.png)

矩阵的行是真实类别，列是预测类别。左上角的 909 表示有 909 张 T 恤被正确分类，同一行里的 67 表示有 67 张 T 恤被预测成衬衫。[混淆矩阵 CSV](final_model/confusion_matrix.csv) · [20 张预测示例](final_model/prediction_examples.png)

## 文件结构

| 路径 | 用途 |
| --- | --- |
| `final_model/model.py` 和 `final_model/best_model.pt` | 最终模型结构和对应权重 |
| `final_model/test.py` | 用最终模型评估比赛测试集 |
| `final_model/*.json`、`final_model/*.csv`、`final_model/*.png` | 已保存的结果和可视化 |
| 根目录的 `model.py`、`train.py` 和 `test.py` | 初始基线模型及训练、测试入口 |
| `train_augmented.py` 和 `experiments/` | 增强训练、蒸馏和对照实验源码 |
| `visualize.py` | 从逐图预测明细生成混淆矩阵图和预测示例图 |

## 在 Windows 上复测最终模型

从仓库根目录打开 PowerShell，使用 64 位 Python 3.12 创建环境。下面的命令安装 CPU 版 PyTorch。正式测试所用版本为 PyTorch 2.8.0 + CUDA 12.6。需要用 GPU 时，可以在安装 PyTorch 的同一行把索引地址末尾的 `cpu` 换成 `cu126`。[PyTorch 2.8.0 安装说明](https://pytorch.org/get-started/previous-versions/#v280)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

复测需要从赛事渠道取得原始 `test.npz`，放入根目录下的 `data/`。这个文件包含 `images` 和 `labels` 数组。训练另需 `train.npz` 和 `val.npz`。这些数据及历次实验的中间权重由赛事和原实验环境提供，仓库中的部分对照脚本需要相应的中间权重才能运行。

执行下面的命令。测试脚本会把本次成绩写入传给它的权重文件，因此命令先把最终权重复制到这次的结果目录。

```powershell
$outputDir = Join-Path 'runs' ('recheck-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
Copy-Item -LiteralPath 'final_model/best_model.pt' -Destination (Join-Path $outputDir 'best_model.pt')
.\.venv\Scripts\python.exe final_model/test.py --data-dir data --checkpoint (Join-Path $outputDir 'best_model.pt') --batch-size 8 --device auto --output-dir $outputDir
```

运行结束后，从结果目录中的 `test_results.json` 查看 `test_accuracy_percent`。`predictions.csv` 记录每张图的真实类别和预测类别，`confusion_matrix.csv` 汇总各类别的混淆次数。在同一个 PowerShell 窗口运行下面的命令，可以生成两张统计图。

```powershell
.\.venv\Scripts\python.exe visualize.py --data-dir data --result-dir $outputDir --num-images 20
```
