# 第一部分：基础准备

> **学习时间**: 1-2周  
> **环境**: conda环境 `sdw`  
> **目标**: 掌握深度学习所需的数学、编程和框架基础

---

## 📋 本部分内容概览

### 1.1 数学基础
- **线性代数** - 向量、矩阵、张量运算
- **微积分** - 导数、梯度、链式法则
- **概率论与统计** - 概率分布、期望、信息论

### 1.2 Python编程基础
- Python核心语法复习
- NumPy数组操作
- Pandas数据处理
- Matplotlib可视化

### 1.3 深度学习框架 - PyTorch
- Tensor基础操作
- 自动微分机制
- 神经网络模块
- 数据加载与预处理

---

## 📚 学习文件列表

| 文件 | 内容 | 类型 |
|------|------|------|
| `1.1_数学基础.md` | 线性代数、微积分、概率论理论 | 理论 |
| `1.1_数学基础_练习.ipynb` | 数学概念的Python实现 | 实践 |
| `1.2_Python与NumPy基础.ipynb` | Python和NumPy核心操作 | 实践 |
| `1.3_PyTorch基础教程.ipynb` | PyTorch完整入门教程 | 实践 |
| `1.3_PyTorch练习题.ipynb` | PyTorch实战练习 | 实践 |

---

## 🎯 学习目标

完成本部分后，你将能够：

✅ 理解神经网络背后的数学原理  
✅ 熟练使用NumPy进行数值计算  
✅ 掌握PyTorch的基本操作  
✅ 能够使用PyTorch搭建简单的神经网络  
✅ 理解自动微分和反向传播的机制  

---

## 📖 学习顺序建议

```
第1天-第2天: 数学基础复习
├── 阅读 1.1_数学基础.md
└── 完成 1.1_数学基础_练习.ipynb

第3天-第4天: Python与NumPy
└── 完成 1.2_Python与NumPy基础.ipynb

第5天-第7天: PyTorch基础
├── 学习 1.3_PyTorch基础教程.ipynb
└── 完成 1.3_PyTorch练习题.ipynb

第8天-第14天: 巩固与复习
├── 复习重点概念
└── 准备进入第二部分
```

---

## 🔧 环境准备

### 1. 激活conda环境
```bash
conda activate sdw
```

### 2. 检查必需的库
```bash
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "import pandas; print('Pandas:', pandas.__version__)"
python -c "import matplotlib; print('Matplotlib:', matplotlib.__version__)"
```

### 3. 如果缺少库，安装它们
```bash
conda install pytorch torchvision torchaudio -c pytorch
conda install numpy pandas matplotlib jupyter
```

---

## 💡 学习建议

1. **不要跳过数学部分** - 即使看起来枯燥，数学是理解深度学习的关键
2. **边学边练** - 每个概念都要在Jupyter Notebook中亲自运行代码
3. **做笔记** - 记录重要概念和容易混淆的地方
4. **不要着急** - 扎实的基础会让后续学习事半功倍
5. **遇到问题就查** - 善用Google、Stack Overflow、官方文档

---

## 📌 重要概念速查

### 矩阵运算
- **点积**: `np.dot(a, b)` 或 `a @ b`
- **逐元素乘**: `a * b`
- **转置**: `a.T`

### PyTorch Tensor
- **创建**: `torch.tensor([1, 2, 3])`
- **GPU**: `tensor.to('cuda')`
- **梯度**: `tensor.requires_grad = True`

### 激活梯度跟踪
```python
x = torch.tensor([2.0], requires_grad=True)
y = x ** 2
y.backward()
print(x.grad)  # dy/dx = 2x = 4
```

---

## 🚀 准备好了吗？

从 `1.1_数学基础.md` 开始你的深度学习之旅！

---

**下一部分预告**: 第二部分将介绍传统机器学习算法，为神经网络打下基础。
