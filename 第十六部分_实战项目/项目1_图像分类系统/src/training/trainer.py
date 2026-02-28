"""
训练器类
"""
import torch
import torch.nn as nn
from tqdm import tqdm
from pathlib import Path


class Trainer:
    """模型训练器"""
    
    def __init__(self, model, train_loader, val_loader, device, criterion, optimizer, scheduler=None, logger=None):
        """
        初始化训练器
        
        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            device: 运行设备
            criterion: 损失函数
            optimizer: 优化器
            scheduler: 学习率调度器
            logger: 日志记录器
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger
        
        self.best_acc = 0.0
        self.best_loss = float('inf')
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(self.train_loader)
        acc = 100. * correct / total
        
        return avg_loss, acc
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
        
        avg_loss = total_loss / len(self.val_loader)
        acc = 100. * correct / total
        
        return avg_loss, acc
    
    def train(self, num_epochs, save_dir='models', save_interval=10):
        """
        训练模型
        
        Args:
            num_epochs: 训练轮数
            save_dir: 模型保存目录
            save_interval: 保存模型的间隔
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        for epoch in range(num_epochs):
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 日志
            msg = f'Epoch {epoch+1}/{num_epochs}: Train Loss: {train_loss:.4f}, ' \
                  f'Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%'
            
            if self.logger:
                self.logger.info(msg)
            else:
                print(msg)
            
            # 更新学习率
            if self.scheduler:
                self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                self.save_checkpoint(Path(save_dir) / 'best_model.pth', epoch)
                if self.logger:
                    self.logger.info(f'保存最佳模型，验证准确率：{val_acc:.2f}%')
            
            # 定期保存
            if (epoch + 1) % save_interval == 0:
                self.save_checkpoint(Path(save_dir) / f'checkpoint_epoch_{epoch+1}.pth', epoch)
        
        return self.best_acc
    
    def save_checkpoint(self, path, epoch):
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_acc': self.best_acc,
        }, path)
