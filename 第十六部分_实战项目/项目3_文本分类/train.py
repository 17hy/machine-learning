"""
项目3：文本分类与情感分析
使用BERT进行文本分类
"""
import torch
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import argparse
from pathlib import Path


def load_data(data_path):
    """加载数据"""
    # 这里应该实现实际的数据加载逻辑
    pass


def train_classifier(model_name, data_path, output_dir):
    """训练文本分类器"""
    
    # 加载tokenizer和模型
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    # 准备训练参数
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./logs',
        logging_steps=100,
    )
    
    # 创建trainer
    trainer = Trainer(
        model=model,
        args=training_args,
    )
    
    return model, tokenizer


def predict(model, tokenizer, text):
    """进行分类预测"""
    inputs = tokenizer(text, return_tensors='pt')
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    
    return predictions.item()


def main():
    parser = argparse.ArgumentParser(description='文本分类')
    parser.add_argument('--model', type=str, default='bert-base-chinese')
    parser.add_argument('--data', type=str, help='训练数据路径')
    parser.add_argument('--output', type=str, default='./output')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'predict'])
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        train_classifier(args.model, args.data, args.output)


if __name__ == '__main__':
    main()
