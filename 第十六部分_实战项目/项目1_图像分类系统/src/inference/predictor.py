"""
图像分类器 - 推理模块
"""
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18, resnet50, efficientnet_b0
from PIL import Image
import json
import numpy as np


class ImageClassifier:
    """图像分类推理类"""
    
    def __init__(self, model_path, device=None, model_arch='resnet18'):
        """
        初始化分类器
        
        Args:
            model_path: 模型权重路径
            device: 运行设备 ('cuda' 或 'cpu')，为None时自动选择
            model_arch: 模型架构 ('resnet18', 'resnet50', 'efficientnet_b0')
        """
        # 设置设备
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # 加载checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        self.classes = checkpoint['classes']
        self.model_arch = model_arch
        
        # 加载模型
        self.model = self._load_model(checkpoint, model_arch)
        self.model.eval()
        
        # 数据预处理
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, checkpoint, model_arch='resnet18'):
        """加载模型架构和权重"""
        num_classes = len(self.classes)
        
        # 选择模型架构
        if model_arch == 'resnet18':
            model = resnet18(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_arch == 'resnet50':
            model = resnet50(pretrained=False)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif model_arch == 'efficientnet_b0':
            model = efficientnet_b0(pretrained=False)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        else:
            raise ValueError(f"不支持的模型架构: {model_arch}")
        
        # 加载权重
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model.to(self.device)
    
    def preprocess(self, image):
        """
        预处理图像
        
        Args:
            image: PIL Image或路径
            
        Returns:
            tensor: 预处理后的张量
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise ValueError("输入必须是PIL Image或图像路径")
        
        return self.transform(image).unsqueeze(0).to(self.device)
    
    def predict(self, image, top_k=5):
        """
        预测图像类别
        
        Args:
            image: PIL Image或图像路径
            top_k: 返回前k个预测
            
        Returns:
            list: [(类别, 概率), ...]
        """
        tensor = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # 获取top-k预测
        top_probs, top_indices = probabilities.topk(top_k)
        
        results = [
            {
                'class': self.classes[idx.item()],
                'probability': prob.item()
            }
            for prob, idx in zip(top_probs, top_indices)
        ]
        
        return results
    
    def predict_batch(self, images):
        """批量预测"""
        tensors = torch.cat([self.preprocess(img) for img in images])
        
        with torch.no_grad():
            outputs = self.model(tensors)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        # 获取每个图像的top-1预测
        _, predicted = probabilities.max(1)
        
        results = [
            {
                'class': self.classes[idx.item()],
                'probability': probabilities[i][idx].item()
            }
            for i, idx in enumerate(predicted)
        ]
        
        return results


if __name__ == '__main__':
    # 测试
    classifier = ImageClassifier('models/best_model.pth')
    
    # 单张图像预测
    image_path = 'test_image.jpg'
    results = classifier.predict(image_path, top_k=3)
    
    print("预测结果：")
    for result in results:
        print(f"  {result['class']}: {result['probability']:.4f}")
