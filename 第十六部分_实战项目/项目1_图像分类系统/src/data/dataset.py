"""
数据集定义
"""
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
from pathlib import Path


class ImageDataset(Dataset):
    """自定义图像数据集"""
    
    def __init__(self, root_dir, transform=None, split='train'):
        """
        初始化数据集
        
        Args:
            root_dir: 数据根目录
            transform: 数据增强转换
            split: 'train' 或 'val'
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.split = split
        
        self.images = []
        self.labels = []
        self.classes = []
        self.class_to_idx = {}
        
        self._load_images()
    
    def _load_images(self):
        """加载图像"""
        # 获取类别
        split_dir = self.root_dir / self.split
        for class_dir in sorted(split_dir.iterdir()):
            if class_dir.is_dir():
                class_name = class_dir.name
                class_idx = len(self.classes)
                
                self.classes.append(class_name)
                self.class_to_idx[class_name] = class_idx
                
                # 加载该类的所有图像
                for img_file in class_dir.glob('*'):
                    if img_file.is_file() and img_file.suffix.lower() in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
                        self.images.append(str(img_file))
                        self.labels.append(class_idx)
    
    def __len__(self):
        """数据集长度"""
        return len(self.images)
    
    def __getitem__(self, idx):
        """获取数据"""
        # 读取图像
        image = Image.open(self.images[idx]).convert('RGB')
        label = self.labels[idx]
        
        # 应用转换
        if self.transform:
            image = self.transform(image)
        
        return image, label
