"""
ResNet分类器实现
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet50, resnet101


class ResNetClassifier(nn.Module):
    """ResNet图像分类器"""
    
    def __init__(self, num_classes=10, depth='resnet18', pretrained=False):
        """
        初始化ResNet分类器
        
        Args:
            num_classes: 分类数量
            depth: ResNet深度 (resnet18, resnet50, resnet101)
            pretrained: 是否使用预训练权重
        """
        super(ResNetClassifier, self).__init__()
        
        if depth == 'resnet18':
            self.backbone = resnet18(pretrained=pretrained)
        elif depth == 'resnet50':
            self.backbone = resnet50(pretrained=pretrained)
        elif depth == 'resnet101':
            self.backbone = resnet101(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的depth: {depth}")
        
        # 替换分类层
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        """前向传播"""
        return self.backbone(x)
    
    def extract_features(self, x):
        """提取特征向量"""
        # 移除分类层
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x
