# 第四部分：卷积神经网络（CNN）

## 📚 学习大纲

本部分系统介绍卷积神经网络的理论和实践，共4个小节。

---

## 📖 小节内容

### 4.1 CNN基础 ⭐⭐⭐
**学习目标**：理解卷积神经网络的核心概念

**主要内容**：
- ✅ 卷积操作原理与参数
- ✅ 池化层的作用与类型
- ✅ 感受野的概念与计算
- ✅ 参数共享与局部连接
- ✅ CNN的能力分析
- ✅ 计算复杂度分析

**关键公式**：
- 卷积输出尺寸：$H_{out} = \lfloor \frac{H_{in} + 2P - K}{S} \rfloor + 1$
- 感受野：$RF = 1 + \sum (K_i - 1) \times \prod S_j$

**实践项目**：
- 手动实现简单卷积
- 计算不同配置的输出尺寸
- 可视化卷积核和特征图
- 比较最大池化和平均池化

**难度**：⭐ 初级 | **学习时间**：4-5小时

---

### 4.2 经典CNN架构 ⭐⭐⭐⭐
**学习目标**：学习深度学习发展中的里程碑网络模型

**主要内容**：
- ✅ **LeNet-5**（1998）：第一个成功的CNN
- ✅ **AlexNet**（2012）：深度学习复兴的标志
  - ReLU激活函数
  - Dropout正则化
  - 数据增强
  - GPU并行训练
- ✅ **VGG**（2014）：强调网络深度
  - 3×3卷积的优势
  - VGG-16/19架构
  - 参数效率分析
- ✅ **ResNet**（2015）：残差学习突破深度限制
  - 跳跃连接（Skip Connection）
  - 批量归一化（Batch Normalization）
  - BasicBlock vs Bottleneck
  - ResNet-18/50/101/152架构
  - 梯度流动改进

**关键贡献**：
| 网络 | 关键贡献 | 性能突破 |
|------|---------|---------|
| LeNet | 证明CNN有效性 | 98%准确率 |
| AlexNet | ReLU, Dropout, GPU加速 | 85.2%准确率 |
| VGG | 深度的重要性 | 92.4%准确率 |
| ResNet | 残差学习，超深网络 | 96.4%准确率 |

**实践项目**：
- 实现AlexNet/VGG/ResNet
- 参数统计与比较
- Dropout效果演示
- 残差连接的梯度流分析
- 预训练模型的使用与微调

**难度**：⭐⭐ 中级 | **学习时间**：6-8小时

---

### 4.3 高级CNN技术 ⭐⭐⭐⭐⭐
**学习目标**：掌握现代CNN的高级技术和优化手段

**主要内容**：
- ✅ **空洞卷积**（Dilated Convolution）
  - 原理与感受野
  - 应用场景
  - Gridding伪影问题
- ✅ **可分离卷积**（Separable Convolution）
  - 深度卷积（Depthwise）
  - 逐点卷积（Pointwise）
  - 参数与FLOPs对比
  - MobileNet设计思想
- ✅ **转置卷积**（Transposed Convolution）
  - 上采样原理
  - 棋盘伪影及解决方案
  - 图像超分辨率应用
- ✅ **分组卷积**（Group Convolution）
  - 参数压缩原理
  - 与深度卷积的关系
  - AlexNet使用案例
- ✅ **1×1卷积**
  - 维度变换
  - Bottleneck结构
  - 特征融合

**参数效率对比**：

| 技术 | 参数数 | 相对标准卷积 | 应用 |
|------|-------|----------|------|
| 标准卷积 | $K^2 \times C_{in} \times C_{out}$ | 1.0× | 基准 |
| 可分离卷积 | $K^2 \times C_{in} + C_{in} \times C_{out}$ | ~1/8× | 移动设备 |
| 分组卷积 | $\frac{K^2 \times C_{in} \times C_{out}}{g}$ | 1/g× | 灵活压缩 |
| 1×1卷积 | $C_{in} \times C_{out}$ | ~1/9× | 维度变换 |

**实践项目**：
- 实现并对比各种卷积方式
- 感受野可视化
- 参数和FLOPs计算
- 高效卷积模块设计
- 轻量级网络构建

**难度**：⭐⭐⭐ 高级 | **学习时间**：8-10小时

---

### 4.4 计算机视觉任务 ⭐⭐⭐⭐
**学习目标**：掌握CNN在实际视觉任务中的应用

**主要内容**：

#### 1. 图像分类
- 基本框架与流程
- 经典数据集（MNIST, CIFAR-10, ImageNet）
- 评价指标（Top-1, Top-5准确率）
- 数据增强策略
- 迁移学习方法

#### 2. 目标检测
- 边界框表示与转换
- IoU计算与理解
- mAP评价指标
- 主流方法对比
  - Two-stage: R-CNN系列
  - One-stage: YOLO, SSD
  - 主流改进: RetinaNet (Focal Loss)
- YOLO网络设计
- NMS后处理

#### 3. 语义分割
- 像素级分类任务
- FCN架构
- U-Net编码器-解码器设计
- 跳跃连接作用
- DeepLab空洞卷积应用
- 评价指标（mIoU, Dice系数）

#### 4. 图像生成与编辑
- 风格迁移（Gram矩阵）
- 图像超分辨率（SRCNN）
- 图像修复（Inpainting）

**数据集对比**：

| 任务 | 数据集 | 规模 | 类别数 |
|--------|--------|------|--------|
| 分类 | CIFAR-10 | 60K | 10 |
| 分类 | ImageNet | 1.2M | 1000 |
| 检测 | COCO | 330K | 80 |
| 分割 | Cityscapes | 25K | 19 |

**实践项目**：
- 分类模型训练与评估
- IoU和NMS实现
- U-Net分割网络
- Gram矩阵风格迁移
- 完整的视觉任务流程

**难度**：⭐⭐⭐⭐ 困难 | **学习时间**：10-12小时

---

## 🎯 学习路径

### 循序渐进的学习步骤

```
第1周：CNN基础
┣━ 卷积操作原理
┣━ 池化与感受野
┗━ 参数共享理解

第2周：经典架构
┣━ LeNet-5入门
┣━ AlexNet学习
┣━ VGG深度探索
┗━ ResNet突破

第3周：高级技术
┣━ 空洞卷积应用
┣━ 可分离卷积优化
┣━ 转置卷积上采样
┗━ 轻量级模块设计

第4周：实际应用
┣━ 图像分类完整流程
┣━ 目标检测与NMS
┣━ 语义分割任务
┗━ 综合项目实践
```

---

## 💾 文件说明

### 理论文件
- `4.1_CNN基础.md` - CNN核心概念详解
- `4.2_经典CNN架构.md` - 里程碑网络深入讲解
- `4.3_高级CNN技术.md` - 现代CNN优化技术
- `4.4_计算机视觉任务.md` - 四大视觉任务详解

### 实践文件
- `4.1_CNN基础_练习.ipynb` - 卷积操作实现与可视化
- `4.2_经典CNN架构_练习.ipynb` - 网络架构编程实现
- `4.3_高级CNN技术_练习.ipynb` - 高效卷积模块设计
- `4.4_计算机视觉任务_练习.ipynb` - 完整任务实现

---

## 🔧 环境与工具

### 推荐配置
```
Python >= 3.8
PyTorch >= 1.9
torchvision >= 0.10
NumPy >= 1.19
Matplotlib >= 3.3
Jupyter Notebook/Lab
```

### 关键库导入
```python
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
```

---

## 📊 性能参考

### ImageNet Top-1准确率对比
```
LeNet-5:     ~60% (仅MNIST任务)
AlexNet:     63.3%
VGG-16:      71.3%
ResNet-50:   76.1%
ResNet-101:  77.4%
EfficientNet-B0: 77.1%（参数更少）
Vision Transformer: 81.1%（最新方向）
```

### 推理速度对比（单位: ms/image）
```
MobileNet:   ~50ms
ResNet-50:   ~80ms
VGG-16:      ~150ms
ResNet-101:  ~200ms
```

---

## 🎓 学习建议

### 必做项目
1. [ ] 完成CNN基础所有练习
2. [ ] 实现至少3个经典网络（LeNet/VGG/ResNet）
3. [ ] 使用迁移学习在自定义数据上微调
4. [ ] 实现完整目标检测流程（包括NMS）
5. [ ] 训练分割模型并评估性能

### 进阶挑战
1. [ ] 在CIFAR-10上达到95%+准确率
2. [ ] 实现自定义CNN网络超越ResNet
3. [ ] 在COCO上细化目标检测模型
4. [ ] 应用混合精度训练加速模型
5. [ ] 使用量化或剪枝压缩模型

### 扩展学习
- 研究最新论文：Vision Transformer, EfficientNet, YOLOv7等
- 探索3D CNN用于视频分析
- 学习模型可视化技术（Grad-CAM, Attention Map）
- 研究对抗样本和鲁棒性

---

## 📚 参考资源

### 经典论文
- **LeNet（1998）**: Y. LeCun et al. "Gradient-based learning applied to document recognition"
- **AlexNet（2012）**: A. Krizhevsky et al. "ImageNet Classification with Deep Convolutional Neural Networks"
- **VGG（2014）**: K. Simonyan & A. Zisserman "Very Deep Convolutional Networks for Large-Scale Image Recognition"
- **ResNet（2015）**: K. He et al. "Deep Residual Learning for Image Recognition"
- **空洞卷积（2015）**: F. Yu & V. Koltun "Multi-Scale Context Aggregation by Dilated Convolutions"
- **MobileNet（2017）**: A. G. Howard et al. "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications"

### 在线课程
- CS231n: Convolutional Neural Networks for Visual Recognition
- Fast.ai: Practical Deep Learning for Coders
- PyTorch官方教程

### 工具与库
- **PyTorch**: 深度学习框架
- **torchvision**: 计算机视觉工具包
- **timm**: PyTorch Image Models（大模型库）
- **mmdetection**: 目标检测框架
- **mmsegmentation**: 语义分割框架

---

## ⏱️ 学习时间估计

| 小节 | 理论 | 练习 | 项目 | 总计 |
|------|------|------|------|------|
| 4.1 | 2h | 2h | 1h | **5h** |
| 4.2 | 3h | 3h | 2h | **8h** |
| 4.3 | 3h | 4h | 3h | **10h** |
| 4.4 | 4h | 5h | 3h | **12h** |
| **总计** | **12h** | **14h** | **9h** | **35h** |

*注：实际时间取决于个人基础和学习进度*

---

## ✅ 学习检查清单

### 4.1 CNN基础
- [ ] 理解卷积操作的数学原理
- [ ] 能解释参数共享的优势
- [ ] 能计算不同配置的输出尺寸
- [ ] 理解感受野概念和计算方法
- [ ] 完成所有基础练习

### 4.2 经典架构
- [ ] 理解各网络设计的创新点
- [ ] 能描述LeNet→AlexNet→VGG→ResNet的演进
- [ ] 能实现至少2个经典网络
- [ ] 理解残差学习的重要性
- [ ] 掌握迁移学习方法

### 4.3 高级技术
- [ ] 理解空洞卷积的动机和应用
- [ ] 能实现可分离卷积
- [ ] 理解转置卷积和棋盘伪影
- [ ] 能设计高效卷积模块
- [ ] 掌握参数优化的各种技术

### 4.4 视觉任务
- [ ] 能完整实现分类训练流程
- [ ] 理解IoU和mAP的计算
- [ ] 能实现NMS算法
- [ ] 理解U-Net跳跃连接的作用
- [ ] 掌握至少一个完整视觉任务

---

## 🏆 成就指标

### 初级目标
- ✅ 理解CNN的基本原理
- ✅ 能使用预训练模型进行推理
- ✅ 能进行简单的迁移学习

### 中级目标
- ✅ 能从头构建CNN模型
- ✅ 能在自定义数据上训练模型
- ✅ 能实现简单的视觉任务

### 高级目标
- ✅ 能设计高效的CNN架构
- ✅ 能解决实际的视觉问题
- ✅ 能优化模型性能和推理速度

---

**开始学习时间**：2026年2月27日  
**预计完成时间**：3-4周内  
**难度等级**：⭐⭐⭐⭐（困难但重要）

祝学习愉快！🚀
