# 项目3：文本分类与情感分析

## 项目简介

使用BERT进行文本分类和情感分析，实现中英文多标签分类和API部署。

**相关章节**: 第七部分 - 自然语言处理

**学习难度**: ⭐⭐⭐

## 学习目标

- ✅ 理解BERT预训练语言模型
- ✅ 掌握Fine-tuning微调策略
- ✅ 实现单标签和多标签分类
- ✅ 进行文本预处理和Token化
- ✅ 学会使用Hugging Face库
- ✅ 构建API和Web应用

## 核心知识点

### 1. 文本表示
- 词向量（Word2Vec, GloVe）
- 上下文表示（ELMo）
- 预训练模型（BERT, RoBERTa）

### 2. BERT架构
- Transformer结构
- Attention机制
- 预训练任务（MLM, NSP）
- 微调方法

### 3. 分类任务
- 单标签分类
- 多标签分类
- 类别不平衡处理
- 损失函数问题

### 4. 中英文处理
- 中文分词
- 英文前处理
- 多语言模型
- 语言特定优化

## 项目流程

### 数据准备
1. 收集文本数据
2. 标注分类标签
3. 数据清洗和预处理
4. 数据集划分

### 模型训练
1. 加载预训练BERT
2. 微调分类层
3. 配置训练参数
4. 训练和验证

### 模型评估
1. 计算准确率、F1等指标
2. 生成混淆矩阵和分类报告
3. 错误分析
4. 性能优化

### 应用部署
1. 保存模型
2. 构建推理接口
3. 部署Web应用
4. 集成到实际系统

## 关键代码框架

```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# 加载预训练模型
tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
model = BertForSequenceClassification.from_pretrained('bert-base-chinese', num_labels=2)

# 文本编码
inputs = tokenizer("今天天气很好", return_tensors='pt')

# 前向传播
outputs = model(**inputs)
logits = outputs.logits
```

## 技能检查清单

- [ ] 理解BERT原理和架构
- [ ] 能够使用Hugging Face库
- [ ] 能够进行文本预处理
- [ ] 能够微调预训练模型
- [ ] 能够处理不平衡数据
- [ ] 能够进行模型评估
- [ ] 能够部署推理服务

## 数据集推荐

- 中文情感分析：ChnSentiCorp, NLPCC
- 英文情感分析：Stanford Sentiment Treebank, IMDb
- 多标签分类：RCV1, Amazon-670K

## 进阶扩展

- [ ] 实现多语言情感分析
- [ ] 使用RoBERTa等更强模型
- [ ] 实现少样本学习（Few-shot）
- [ ] 对抗性鲁棒性改进
- [ ] 知识蒸馏加速推理

## 参考资源

- Hugging Face官方文档: https://huggingface.co/docs
- BERT论文: https://arxiv.org/abs/1810.04805
- 中文NLP教程: https://github.com/graykode/nlp-beginner

---

**预计完成时间**: 1-2周
