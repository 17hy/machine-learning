"""
训练脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import argparse
from pathlib import Path
from tqdm import tqdm

# 导入自定义模块
from src.models.resnet import ResNetClassifier
from src.training.trainer import Trainer
from src.training.utils import setup_logger, save_checkpoint

def parse_args():
    parser = argparse.ArgumentParser(description='训练图像分类模型')
    parser.add_argument('--data-root', type=str, default='data/processed',
                        help='数据根目录')
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['resnet18', 'resnet50', 'efficientnet_b0'],
                        help='模型架构')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--device', type=str, default='cuda',
                        help='训练设备')
    parser.add_argument('--save-dir', type=str, default='models',
                        help='模型保存目录')
    parser.add_argument('--pretrained', action='store_true',
                        help='使用预训练权重')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复训练的checkpoint路径')
    
    return parser.parse_args()

def get_transforms():
    """获取数据增强"""
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def main():
    # 解析参数
    args = parse_args()
    
    # 设置日志
    logger = setup_logger('train', 'logs/train.log')
    logger.info(f'开始训练，参数：{args}')
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f'使用设备：{device}')
    
    # 准备数据
    train_transform, val_transform = get_transforms()
    
    train_dataset = datasets.ImageFolder(
        root=f'{args.data_root}/train',
        transform=train_transform
    )
    
    val_dataset = datasets.ImageFolder(
        root=f'{args.data_root}/val',
        transform=val_transform
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    logger.info(f'训练集大小：{len(train_dataset)}')
    logger.info(f'验证集大小：{len(val_dataset)}')
    logger.info(f'类别数：{len(train_dataset.classes)}')
    
    # 创建模型
    num_classes = len(train_dataset.classes)
    
    if args.model == 'resnet18':
        from torchvision.models import resnet18
        model = resnet18(pretrained=args.pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif args.model == 'resnet50':
        from torchvision.models import resnet50
        model = resnet50(pretrained=args.pretrained)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise NotImplementedError(f'模型 {args.model} 未实现')
    
    model = model.to(device)
    logger.info(f'创建模型：{args.model}')
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, verbose=True
    )
    
    # 恢复训练
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume:
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        logger.info(f'从 epoch {start_epoch} 恢复训练')
    
    # 训练循环
    logger.info('开始训练...')
    
    for epoch in range(start_epoch, args.epochs):
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{train_loss/len(pbar):.4f}',
                'acc': f'{100.*train_correct/train_total:.2f}%'
            })
        
        train_acc = 100. * train_correct / train_total
        
        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        logger.info(f'Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, '
                   f'Train Acc: {train_acc:.2f}%, Val Loss: {val_loss/len(val_loader):.4f}, '
                   f'Val Acc: {val_acc:.2f}%')
        
        # 更新学习率
        scheduler.step(val_acc)
        
        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'classes': train_dataset.classes
            }, Path(args.save_dir) / 'best_model.pth')
            logger.info(f'保存最佳模型，验证准确率：{best_acc:.2f}%')
        
        # 定期保存checkpoint
        if (epoch + 1) % 10 == 0:
            save_checkpoint({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'classes': train_dataset.classes
            }, Path(args.save_dir) / f'checkpoint_epoch_{epoch+1}.pth')
    
    logger.info(f'训练完成！最佳验证准确率：{best_acc:.2f}%')

if __name__ == '__main__':
    main()
