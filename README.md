# 基于用户行为数据的电商平台精准推荐算法优化研究

本项目是本科毕业论文的实验代码，提出了一种融合注意力机制、Transformer 序列建模与 MMoE 多任务学习的电商推荐算法优化方案。

## 环境依赖

- Python 3.9
- PyTorch 2.0.1（CUDA 11.8）
- NumPy / Pandas / Scikit-learn / TensorBoard

安装依赖：pip install torch pandas numpy scikit-learn tensorboard tqdm

## 数据集

使用阿里巴巴天池移动推荐算法竞赛公开数据集。

下载地址：https://tianchi.aliyun.com/dataset/46

下载后放到 data/raw/ 目录下，文件名保持：tianchi_mobile_recommend_train_user.csv

## 运行步骤

第一步：数据预处理

    python preprocess.py

第二步：训练完整模型

    python train.py

第三步：训练消融变体

    python train_variants.py --variant no_attn
    python train_variants.py --variant no_trans
    python train_variants.py --variant no_mmoe

第四步：评估消融实验结果

    python evaluate_ablation.py

## 实验结果

| 模型变体 | CTR AUC | CVR AUC |
|---|---|---|
| 完整模型（Full） | 0.6882 | 0.6513 |
| w/o Attention | 0.6859 | 0.6564 |
| w/o Transformer | 0.6873 | 0.6522 |
| w/o MMoE | 0.6942 | 0.6628 |

## 项目结构

- config.py — 超参数配置
- preprocess.py — 数据预处理
- train.py — 完整模型训练
- train_variants.py — 消融变体训练
- evaluate.py — 模型评估
- evaluate_ablation.py — 消融实验评估
- model/layers.py — 注意力、Transformer、MMoE 模块
- model/model.py — 完整模型
- model/variants.py — 消融变体模型
- utils/dataset.py — 数据加载
- utils/metrics.py — 评估指标
- plot_*.py — 论文图表生成脚本
