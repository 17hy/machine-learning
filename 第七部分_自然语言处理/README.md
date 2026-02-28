# 第七部分：自然语言处理 (NLP)

> **学习时间**: 4-5周  
> **难度**: ⭐⭐⭐⭐  
> **重要性**: ⭐⭐⭐⭐⭐ (NLP是AI的核心应用领域)

## 📚 本部分内容

### 7.1 词表示
- One-Hot编码
- Word2Vec (CBOW, Skip-gram)
- GloVe
- FastText
- 上下文相关的词向量

### 7.2 预训练语言模型
- **BERT** (双向编码器)
  - Masked Language Model
  - Next Sentence Prediction
  - Fine-tuning策略
  - BERT变种 (RoBERTa, ALBERT, DistilBERT)
- **GPT系列** (自回归语言模型)
  - GPT-1/2/3架构演进
  - Zero-shot, Few-shot学习
  - Prompt Engineering
- **T5** (Text-to-Text)
- **ELECTRA** (判别式预训练)
- **XLNet** (排列语言模型)

### 7.3 NLP核心任务
- 文本分类
- 命名实体识别 (NER)
- 关系抽取
- 问答系统
- 文本摘要
- 机器翻译
- 情感分析

## 🎯 学习目标

完成本部分学习后，你应该能够：

1. ✅ 理解各种词表示方法的原理和优缺点
2. ✅ 掌握BERT和GPT的架构与训练方法
3. ✅ 能够fine-tune预训练模型完成具体任务
4. ✅ 理解不同预训练目标的设计思想
5. ✅ 完成常见NLP任务的实现
6. ✅ 掌握Hugging Face Transformers库的使用

## 📝 练习任务

- [ ] 训练Word2Vec模型 → [7.1_词表示_练习.ipynb](7.1_词表示_练习.ipynb)
- [ ] BERT文本分类实战 → [7.2_预训练语言模型_练习.ipynb](7.2_预训练语言模型_练习.ipynb)
- [ ] GPT文本生成与Few-shot学习 → [7.2_预训练语言模型_练习.ipynb](7.2_预训练语言模型_练习.ipynb)
- [ ] 命名实体识别 (NER) → [7.3_命名实体识别与序列标注_练习.ipynb](7.3_命名实体识别与序列标注_练习.ipynb)
- [ ] BiLSTM-CRF实现 → [7.3_命名实体识别与序列标注_练习.ipynb](7.3_命名实体识别与序列标注_练习.ipynb)
- [ ] 构建问答系统 → [7.2_预训练语言模型_练习.ipynb](7.2_预训练语言模型_练习.ipynb)

## 🔗 前置知识

- Transformer架构 (第六部分)
- PyTorch基础
- 自然语言基础知识

## 📖 推荐资源

### 必读论文
- ⭐⭐⭐ **Word2Vec** - Efficient Estimation of Word Representations in Vector Space (2013)
  - https://arxiv.org/abs/1301.3781
  
- ⭐⭐⭐ **GloVe** - GloVe: Global Vectors for Word Representation (2014)
  - https://aclanthology.org/P14-1002/
  
- ⭐⭐⭐⭐⭐ **BERT** - Pre-training of Deep Bidirectional Transformers for Language Understanding (2018)
  - https://arxiv.org/abs/1810.04805
  
- ⭐⭐⭐⭐ **GPT-2** - Language Models are Unsupervised Multitask Learners (2019)
  - https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf
  
- ⭐⭐⭐⭐ **GPT-3** - Language Models are Few-Shot Learners (2020)
  - https://arxiv.org/abs/2005.14165
  
- ⭐⭐⭐ **T5** - Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (2019)
  - https://arxiv.org/abs/1910.10683
  
- ⭐⭐⭐ **RoBERTa** - Robustly Optimized BERT Pretraining Approach (2019)
  - https://arxiv.org/abs/1907.11692
  
- ⭐⭐⭐ **ELECTRA** - Pre-training Text Encoders as Discriminators Rather Than Generators (2020)
  - https://arxiv.org/abs/2003.10555

### 推荐教程
- **Hugging Face课程** - https://huggingface.co/course (强烈推荐！)
  - 从基础到进阶的完整教程
  - 有丰富的示例代码
  
- **Jay Alammar的博客** - http://jalammar.github.io/
  - 图解BERT、GPT-2等
  - 直观易懂
  
- **CS224N: NLP with Deep Learning** - http://web.stanford.edu/class/cs224n/
  - 斯坦福大学的NLP课程
  - 涵盖Transformer及后续发展
  
- **李宏毅 - 深度学习NLP** - https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
  - 中文讲解，特别适合中文NLP

### 开源资源
- **Hugging Face Transformers** - https://github.com/huggingface/transformers
  - 最流行的转换器库
  - 文档详尽，社区活跃
  
- **spaCy** - https://spacy.io/
  - 工业级NLP处理库
  - NER和序列标注工具
  
- **AllenNLP** - https://github.com/allenai/allennlp
  - 基于PyTorch的NLP库
  - 包含成熟的NER等任务
  
- **seqeval** - https://github.com/chakki-works/seqeval
  - NER评估工具
  - Span-level F1计算

### 数据集
- **CoNLL 2003** - 英文NER标准数据集
  - https://www.clips.uantwerpen.be/conll2003/ner/
  
- **MSRA-NER** - 中文NER数据集
  - 微软亚研NER任务
  
- **People's Daily NER** - 中文NER数据集
  - 人民日报标注数据
  
- **Hugging Face Datasets** - https://huggingface.co/datasets
  - 数百个NLP数据集
  - 便捷的数据加载接口

## ⏱️ 学习计划

### 推荐学习路径（5周）

**第1周：词表示基础**
- 学习: [7.1_词表示.md](7.1_词表示.md)
  - One-Hot编码、Word2Vec (CBOW/Skip-gram)
  - GloVe、FastText概念
  - 词向量性质（相似度、类比）
- 练习: [7.1_词表示_练习.ipynb](7.1_词表示_练习.ipynb)
  - 实现简单Skip-gram模型
  - 训练Word2Vec并可视化
  - 词相似度和词类比任务

**第2-3周：预训练模型 - Encoder系**
- 学习: [7.2_预训练语言模型.md](7.2_预训练语言模型.md) 上半部分
  - BERT架构、MLM和NSP预训练任务
  - BERT变种（RoBERTa、ALBERT、DistilBERT）
  - Fine-tuning策略
- 练习: [7.2_预训练语言模型_练习.ipynb](7.2_预训练语言模型_练习.ipynb) - 第一、二部分
  - 加载和使用预训练BERT
  - 文本分类任务实战
  - 句子表示和相似度计算

**第3-4周：预训练模型 - Decoder系与多任务**
- 学习: [7.2_预训练语言模型.md](7.2_预训练语言模型.md) 下半部分
  - GPT系列（GPT-1/2/3）对比
  - Zero-shot和Few-shot学习
  - T5、ELECTRA、XLNet等模型
- 练习: [7.2_预训练语言模型_练习.ipynb](7.2_预训练语言模型_练习.ipynb) - 第三、四部分
  - 文本生成和参数调优
  - 问答系统实现
  - 不同模型性能对比

**第4-5周：序列标注与NLP应用**
- 学习: [7.3_命名实体识别与序列标注.md](7.3_命名实体识别与序列标注.md)
  - 序列标注问题定义
  - BIO/BIOES标注体系
  - CRF原理与BiLSTM-CRF模型
  - BERT进行token分类
- 练习: [7.3_命名实体识别与序列标注_练习.ipynb](7.3_命名实体识别与序列标注_练习.ipynb)
  - 实现BiLSTM-CRF
  - 使用BERT进行NER
  - 处理嵌套实体和Few-shot NER

## 🚀 快速导航

### 学习内容导航
1. **词表示基础** - [7.1_词表示.md](7.1_词表示.md)
   - Word2Vec、GloVe、FastText等词向量方法
   - 静态 vs 动态词向量对比
   
2. **预训练语言模型** - [7.2_预训练语言模型.md](7.2_预训练语言模型.md)
   - BERT、GPT、T5、ELECTRA、XLNet等重要模型
   - 预训练任务设计原理
   - 微调和迁移学习

3. **序列标注与NER** - [7.3_命名实体识别与序列标注.md](7.3_命名实体识别与序列标注.md)
   - BIO/BIOES标注体系
   - CRF和BiLSTM-CRF
   - 评估指标和实战技巧

### 配套练习文件
| 主题 | 学习文件 | 练习文件 | 内容 |
|------|---------|---------|------|
| 词表示 | [7.1](7.1_词表示.md) | [练习](7.1_词表示_练习.ipynb) | Word2Vec、GloVe、词向量性质 |
| 预训练模型 | [7.2](7.2_预训练语言模型.md) | [练习](7.2_预训练语言模型_练习.ipynb) | BERT、GPT、文本分类、生成 |
| 序列标注 | [7.3](7.3_命名实体识别与序列标注.md) | [练习](7.3_命名实体识别与序列标注_练习.ipynb) | BiLSTM-CRF、BERT-NER、评估 |

**注意**: NLP是当前AI最活跃的领域，预训练语言模型已成为解决NLP任务的标准范式。

---

## 🔑 关键概念速表

### 词表示方法对比

```
One-Hot:   维度高，无语义 ❌
Word2Vec:  高效，处理多义词弱 ✓
GloVe:     全局信息，静态 ✓
FastText:  处理OOV，形态学 ✓
BERT:      上下文相关，预训练 ✓✓✓
```

### 预训练范式对比

```
BERT (Encoder-only):
✓ 双向理解
✓ 适合理解类任务
✗ 不适合直接生成

GPT (Decoder-only):
✓ 自回归生成
✓ Few-shot学习能力强
✗ 编码能力相对弱

T5 (Encoder-Decoder):
✓ 统一Text-to-Text范式
✓ 多任务统一处理
✓ 性能均衡
✗ 参数量大
```

### 序列标注模型对比

```
简单分类:
- 快速但忽略标签依赖
- 可能产生非法标签序列 ❌

BiLSTM-CRF:
- 考虑标签转移约束
- 解码效率较低
- 需要标注数据 ✓

BERT + Linear:
- 预训练特征强
- 微调快速
- 无约束，可能非法 ⚠️

BERT + CRF:
- 结合两者优点
- 性能最佳 ✓✓✓
```

## ❓ 常见问题

### Q: 应该优先学习BERT还是GPT？
**A**: 都应该学！建议：
1. 先学BERT（更容易理解双向注意力）
2. 再学GPT（理解自回归和生成）
3. 对比两者设计思路的差异

### Q: 如何选择预训练模型？
**A**: 取决于任务类型：
- **理解任务**（分类、相似度）→ BERT系列
- **生成任务**（摘要、翻译、问答）→ GPT/T5
- **特定语言** → 选择指定语言的预训练模型
- **实时性要求** → 选择较小模型（DistilBERT）

### Q: NER中ELMo、BERT、RoBERTa哪个最好？
**A**: 通常RoBERTa > BERT > ELMo，但考虑：
- 计算资源和部署时间
- 数据量（少数据：BERT就够；大数据：RoBERTa更好）
- 实际应用需求（精度vs速度）

### Q: 如何处理我没见过的词（OOV）？
**A**: 多种方案：
1. **FastText** - 字符n-gram组合
2. **BPE/WordPiece** - 子词分解（BERT使用）
3. **CRF** - 利用上下文约束
4. **数据增强** - 扩展训练数据

### Q: 标注数据不足怎么办？
**A**: 多种策略：
1. **预训练模型微调**（最有效）
2. **数据增强** - 回译、EDA等
3. **少样本学习** - Prototypical Networks
4. **主动学习** - 优先标注困难样本
5. **伪标签** - 半监督学习

### Q: 如何加速模型训练和推理？
**A**: 多环节优化：
- **模型压缩**: 知识蒸馏 (DistilBERT)
- **量化**: 模型权重低精度存储
- **剪枝**: 删除不重要的权重
- **缓存**: 预计算和缓存
- **服务优化**: 批处理、异步处理

## 📊 性能参考

### 不同模型在典型任务上的性能

**GLUE Benchmark (多任务基准)**
```
Model          Parameters  Speed  Score
DistilBERT     66M        ⚡⚡⚡⚡  83.0
BERT-Base      110M       ⚡⚡⚡   83.6
RoBERTa-Base   125M       ⚡⚡⚡   88.5
BERT-Large     340M       ⚡⚡    84.6
RoBERTa-Large  355M       ⚡⚡    89.2
```

**CoNLL 2003 NER**
```
Model          F1 Score
BiLSTM-CRF     90.94
BERT-Base      92.4
RoBERTa-Base   93.5
BERT-Large     93.7
```

---

**更新日期**: 2026年2月  
**难度**:  ⭐⭐⭐⭐ (Advanced)  
**预计学习时间**: 4-6周  
**前置知识**: Transformer架构（第六部分）、PyTorch基础
