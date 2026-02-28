# 第六部分：注意力机制与Transformer

> **学习时间**: 3-4周  
> **难度**: ⭐⭐⭐⭐  
> **重要性**: ⭐⭐⭐⭐⭐ (现代NLP和多模态的核心)

## 📚 本部分内容

### 6.1 注意力机制
- 注意力的动机与基本原理
- Seq2Seq中的注意力应用
- Bahdanau Attention (加性注意力)
- Luong Attention (乘性注意力)
- Self-Attention (自注意力)

### 6.2 Transformer架构
- Multi-Head Attention原理与实现
- Position-wise Feed Forward Network
- Positional Encoding
- Layer Normalization
- Residual Connection
- Encoder-Decoder结构
- 并行化优势与复杂度分析

### 6.3 Transformer变种
- Transformer-XL (长序列处理)
- Reformer (内存优化)
- Linformer (线性复杂度)
- Performer
- FlashAttention (高效实现)

### 6.4 位置编码改进
- 绝对位置编码
- 相对位置编码
- RoPE (旋转位置编码)
- ALiBi

## 🎯 学习目标

完成本部分学习后，你应该能够：

1. ✅ 理解注意力机制的核心思想和数学原理
2. ✅ 从零实现完整的Transformer模型
3. ✅ 掌握Multi-Head Attention的计算过程
4. ✅ 理解并实现各种位置编码方法
5. ✅ 了解Transformer的各种优化变种
6. ✅ 能够应用Transformer解决实际问题

## 📝 练习任务

- [ ] 实现基础的缩放点积注意力
- [ ] 实现Multi-Head Attention
- [ ] 从零构建完整Transformer
- [ ] 机器翻译任务实战
- [ ] Transformer可视化分析

## 🔗 前置知识

- 序列模型基础 (RNN, LSTM)
- PyTorch基础
- 矩阵运算与线性代数
- 反向传播算法

## 📖 推荐资源

### 论文
- **Attention Is All You Need** (Vaswani et al., 2017) - Transformer原论文
- **Neural Machine Translation by Jointly Learning to Align and Translate** (Bahdanau et al., 2015)
- **Effective Approaches to Attention-based Neural Machine Translation** (Luong et al., 2015)

### 教程
- The Illustrated Transformer (Jay Alammar)
- Harvard NLP: The Annotated Transformer
- Hugging Face Transformers Course

### 代码资源
- Hugging Face Transformers库
- PyTorch官方Transformer教程

## ⏱️ 学习计划

- **Week 1**: 注意力机制基础 (6.1)
- **Week 2**: Transformer架构详解 (6.2)
- **Week 3**: 实现与实战项目
- **Week 4**: Transformer变种与优化 (6.3, 6.4)

## 🚀 开始学习

按顺序学习以下内容：
1. [6.1_注意力机制.md](6.1_注意力机制.md)
2. [6.2_Transformer架构.md](6.2_Transformer架构.md)
3. [6.3_Transformer变种.md](6.3_Transformer变种.md)
4. [6.4_位置编码.md](6.4_位置编码.md)

配套练习：
- [6.1_注意力机制_练习.ipynb](6.1_注意力机制_练习.ipynb)
- [6.2_Transformer架构_练习.ipynb](6.2_Transformer架构_练习.ipynb) ✨新增
- [6.3_Transformer变种_练习.ipynb](6.3_Transformer变种_练习.ipynb)
- [6.4_位置编码_练习.ipynb](6.4_位置编码_练习.ipynb) ✨新增

## 📖 补充资源

- [📍 学习路线图](学习路线图.md) - 4周系统学习计划
- [💡 常见问题与代码示例](常见问题与代码示例.md) - 实用代码片段和问题解答

---

**注意**: Transformer是现代深度学习的基石，几乎所有最新的大模型(GPT, BERT, Stable Diffusion等)都基于这一架构。务必深入理解！
