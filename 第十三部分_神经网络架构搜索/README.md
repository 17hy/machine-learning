# 第十三部分：神经网络架构搜索 (NAS)

> **学习时间**: 1周  
> **难度**: ⭐⭐⭐⭐  
> **重要性**: ⭐⭐⭐ (自动化机器学习)

## 📚 本部分内容

### 13.1 自动化机器学习 (AutoML)
- 超参数优化
- 架构搜索空间
- 评估策略

### 13.2 NAS方法
- **强化学习NAS**
  - NASNet
  - 控制器设计
- **进化算法NAS**
  - AmoebaNet
  - 遗传算法
- **可微分NAS (DARTS)**
  - 连续松弛
  - 梯度下降搜索
- **EfficientNet的复合缩放**

### 13.3 实用技巧
- 权重共享
- 早停策略
- 代理任务
- 搜索成本降低

## 🎯 学习目标

完成本部分学习后，你应该能够：

1. ✅ 理解NAS的基本思想和方法
2. ✅ 了解不同NAS算法的优缺点
3. ✅ 掌握DARTS等实用方法
4. ✅ 了解AutoML工具的使用
5. ✅ 理解架构搜索与手工设计的权衡

## 📝 练习任务

- [ ] 使用AutoML工具
- [ ] 简单的超参数优化
- [ ] 理解DARTS原理
- [ ] EfficientNet架构分析

## 🔗 前置知识

- 深度学习基础
- CNN架构
- 强化学习基础
- 优化算法

## 📖 推荐资源

### 论文
- **NASNet**: Learning Transferable Architectures for Scalable Image Recognition
- **DARTS**: Differentiable Architecture Search
- **EfficientNet**: Rethinking Model Scaling for CNNs

### 工具
- Auto-PyTorch
- AutoKeras
- NNI (Neural Network Intelligence)

## ⏱️ 学习计划

- **Week 1**: AutoML与NAS方法综述 (13.1, 13.2, 13.3)

## 🚀 开始学习

按顺序学习以下内容：
1. [13.1_AutoML基础.md](13.1_AutoML基础.md)
2. [13.2_NAS方法.md](13.2_NAS方法.md)
3. [13.3_实用技巧.md](13.3_实用技巧.md)

配套练习：
- [13.1_AutoML基础_练习.ipynb](13.1_AutoML基础_练习.ipynb)
- [13.2_NAS方法_练习.ipynb](13.2_NAS方法_练习.ipynb)
- [13.3_实用技巧_练习.ipynb](13.3_实用技巧_练习.ipynb)

---

**注意**: NAS可以自动发现高效的神经网络架构，降低模型设计的门槛！
