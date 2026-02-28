"""
模型评估脚本
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import argparse
from pathlib import Path
import json
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate(model, data_loader, device, classes):
    """
    评估模型
    
    Args:
        model: 模型
        data_loader: 数据加载器
        device: 设备
        classes: 类别列表
    
    Returns:
        metrics: 评估指标
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 计算准确率
    accuracy = np.mean(all_preds == all_labels)
    
    # 生成分类报告
    report = classification_report(all_labels, all_preds, target_names=classes, output_dict=True)
    
    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': cm,
        'all_preds': all_preds,
        'all_labels': all_labels
    }


def plot_confusion_matrix(cm, classes, save_path='results/confusion_matrix.png'):
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵
        classes: 类别列表
        save_path: 保存路径
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    print(f'混淆矩阵已保存到 {save_path}')


def main():
    parser = argparse.ArgumentParser(description='评估图像分类模型')
    parser.add_argument('--model-path', type=str, required=True, help='模型路径')
    parser.add_argument('--data-root', type=str, default='data/processed', help='数据根目录')
    parser.add_argument('--batch-size', type=int, default=32, help='批次大小')
    parser.add_argument('--num-workers', type=int, default=4, help='数据加载线程数')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--output-dir', type=str, default='results', help='输出目录')
    
    args = parser.parse_args()
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'使用设备：{device}')
    
    # 加载模型和类别
    checkpoint = torch.load(args.model_path, map_location=device)
    classes = checkpoint['classes']
    
    from torchvision.models import resnet18
    num_classes = len(classes)
    model = resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    # 数据预处理
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 加载验证集
    val_dataset = datasets.ImageFolder(
        root=f'{args.data_root}/val',
        transform=val_transform
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    
    # 评估
    print('开始评估...')
    metrics = evaluate(model, val_loader, device, classes)
    
    # 保存结果
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # 保存指标
    with open(Path(args.output_dir) / 'metrics.json', 'w') as f:
        metrics_to_save = {
            'accuracy': float(metrics['accuracy']),
            'report': metrics['report']
        }
        json.dump(metrics_to_save, f, indent=4)
    
    # 绘制混淆矩阵
    plot_confusion_matrix(metrics['confusion_matrix'], classes, 
                         save_path=f'{args.output_dir}/confusion_matrix.png')
    
    # 打印报告
    print(f"\n总体准确率: {metrics['accuracy']:.4f}")
    print("\n分类报告:")
    for class_name in classes:
        class_metrics = metrics['report'][class_name]
        print(f"{class_name}: precision={class_metrics['precision']:.4f}, "
              f"recall={class_metrics['recall']:.4f}, f1={class_metrics['f1-score']:.4f}")


if __name__ == '__main__':
    main()
