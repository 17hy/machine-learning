# 第十二部分：图神经网络 (GNN)

> **学习时间**: 3-4周  
> **难度**: ⭐⭐⭐⭐  
> **重要性**: ⭐⭐⭐⭐⭐ (处理图结构数据的核心工具)

## 📚 本部分内容

### 12.1 图神经网络基础
- 图的基本概念与表示
  - 图的数学定义
  - 邻接矩阵与邻接表
  - 特征矩阵与标签编码
- 图数据的特点
  - 结构依赖性
  - 排列不变性 (Permutation Invariance)
- 图的任务类型
  - **节点级任务**: 节点分类、节点回归
  - **边级任务**: 链接预测、关系预测
  - **图级任务**: 图分类、性质预测

### 12.2 GNN核心架构
- **图卷积网络 (GCN)**
  - 谱方法基础
  - 空间卷积原理
  - 一阶近似
  - 实现与性质
  
- **GraphSAGE** (图采样和聚合)
  - 邻域采样
  - 聚合函数设计
  - 为什么需要采样
  - 归纳学习
  
- **图注意力网络 (GAT)**
  - 注意力机制应用
  - Multi-Head Attention
  - 稀疏注意力
  
- **消息传递神经网络 (MPNN)**
  - 统一框架
  - 消息函数设计
  - 聚合函数
  - 更新函数
  
- **高级架构**
  - GraphTransformer
  - PNA (Principal Neighborhood Aggregation)
  - GIN (Graph Isomorphism Networks)

### 12.3 图神经网络应用
- 社交网络分析
  - 用户节点分类
  - 社区检测
  - 链接预测
  
- 分子性质预测
  - 分子图表示
  - 化学反应预测
  - 药物发现
  
- 推荐系统
  - 用户-物品二部图
  - 协同过滤
  - 图卷积推荐
  
- 知识图谱
  - 实体链接
  - 关系抽取
  - 知识图谱补全
  
- 动态图与时间序列
  - 交通流预测
  - 动态网络演化
  - 时空图神经网络

## 🎯 学习目标

完成本部分学习后，你应该能够：

1. ✅ 理解图结构数据的特点和数学表示
2. ✅ 掌握GCN、GAT、GraphSAGE等核心GNN架构
3. ✅ 从零实现基础的图神经网络
4. ✅ 使用PyTorch Geometric库处理图数据
5. ✅ 完成节点分类、链接预测、图分类等任务
6. ✅ 理解图神经网络的表达能力与局限性
7. ✅ 能够将GNN应用到实际问题中

## 📝 练习任务

- [ ] 图数据处理和可视化 → [12.1_图神经网络基础_练习.ipynb](12.1_图神经网络基础_练习.ipynb)
- [ ] 从零实现GCN和GAT → [12.2_GNN架构_练习.ipynb](12.2_GNN架构_练习.ipynb)
- [ ] 使用PyTorch Geometric完成节点分类 → [12.2_GNN架构_练习.ipynb](12.2_GNN架构_练习.ipynb)
- [ ] 链接预测与图分类任务 → [12.2_GNN架构_练习.ipynb](12.2_GNN架构_练习.ipynb)
- [ ] 社交网络分析与推荐系统 → [12.3_图神经网络应用_练习.ipynb](12.3_图神经网络应用_练习.ipynb)
- [ ] 分子性质预测实战 → [12.3_图神经网络应用_练习.ipynb](12.3_图神经网络应用_练习.ipynb)

## 🔗 前置知识

- 卷积神经网络基础 (第四部分)
- 循环神经网络基础 (第五部分)
- 注意力机制 (第六部分)
- PyTorch基础知识
- 线性代数与矩阵运算
- 图论基础

## 📖 推荐资源

### 必读论文

- ⭐⭐⭐⭐⭐ **GCN** - Semi-Supervised Classification with Graph Convolutional Networks (Kipf & Welling, 2017)
  - https://arxiv.org/abs/1609.02907
  - 图神经网络的里程碑工作
  
- ⭐⭐⭐⭐⭐ **GraphSAGE** - Inductive Representation Learning on Large Graphs (Hamilton et al., 2017)
  - https://arxiv.org/abs/1706.02216
  - 可扩展的归纳式学习
  
- ⭐⭐⭐⭐⭐ **GAT** - Graph Attention Networks (Veličković et al., 2018)
  - https://arxiv.org/abs/1710.10903
  - 注意力机制在图上的应用
  
- ⭐⭐⭐⭐ **GIN** - How Powerful are Graph Neural Networks? (Xu et al., 2019)
  - https://arxiv.org/abs/1810.00826
  - 图神经网络的表达能力分析
  
- ⭐⭐⭐⭐ **Message Passing Neural Networks** - Neural Message Passing for Quantum Chemistry (Gilmer et al., 2017)
  - https://arxiv.org/abs/1704.01212
  - GNN的统一框架
  
- ⭐⭐⭐⭐ **GraphTransformer** - Rethinking Graph Transformers with Spectral Graph Neural Networks (Kreuzer et al., 2021)
  - https://arxiv.org/abs/2106.03893
  - Transformer在图上的扩展

### 学习资源

- **PyTorch Geometric官方文档** - https://pytorch-geometric.readthedocs.io/
  - 最完整的图神经网络库
  - 丰富的示例代码
  
- **Stanford CS224W** - Machine Learning with Graphs
  - https://web.stanford.edu/class/cs224w/
  - Jure Leskovec的经典课程
  
- **图神经网络论文综述** - A Comprehensive Survey on Graph Neural Networks
  - https://arxiv.org/abs/1901.00596
  
- **深度学习图教程** - Deep Learning on Graphs
  - https://yaoma.github.io/cis620/

### 代码资源

- **PyTorch Geometric** - 图神经网络主流框架
- **DGL (Deep Graph Library)** - 另一项主流实现
- **Spektral** - TensorFlow/Keras的图深度学习库

## ⏱️ 学习计划

- **Week 1**: 图基础与数据表示 (12.1) + GCN介绍 (12.2)
- **Week 2**: GNN核心架构 (12.2 - GAT、GraphSAGE、MPNN)
- **Week 3**: 高级架构与实现 (12.2 - GraphTransformer、GIN)
- **Week 4**: 应用实战 (12.3 - 链接预测、图分类、分子预测)

## 🚀 开始学习

### 推荐学习路径

1. **第一步：理论基础**
   - 阅读 [12.1_图神经网络基础.md](12.1_图神经网络基础.md)
   - 完成 [12.1_图神经网络基础_练习.ipynb](12.1_图神经网络基础_练习.ipynb)

2. **第二步：核心架构**
   - 阅读 [12.2_GNN架构.md](12.2_GNN架构.md)
   - 完成 [12.2_GNN架构_练习.ipynb](12.2_GNN架构_练习.ipynb)

3. **第三步：应用实战**
   - 阅读 [12.3_图神经网络应用.md](12.3_图神经网络应用.md)
   - 完成 [12.3_图神经网络应用_练习.ipynb](12.3_图神经网络应用_练习.ipynb)

## 📊 性能基准

在Cora数据集上的典型结果：
- GCN: ~81.5% 准确率
- GraphSAGE: ~82.1% 准确率
- GAT: ~83.3% 准确率

## 💡 常见问题

### 何时使用GNN？
- ✅ 数据具有图结构
- ✅ 节点特征和拓扑结构都重要
- ✅ 需要考虑邻域信息

### 如何选择架构？
- **大规模图**: GraphSAGE
- **追求准确率**: GAT
- **资源受限**: GCN
- **可解释性**: GAT (注意力可视化)

### 如何解决过平滑？
- 限制深度到2-3层
- 添加跳跃连接
- 使用不同的聚合函数
- 应用层正规化

## 🎓 总结

GNN是处理图结构数据的强大工具，具有广泛的应用前景。掌握GNN不仅是机器学习的核心技能，也是进入AI前沿领域的关键。
