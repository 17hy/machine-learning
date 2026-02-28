"""
EfficientNet分类器实现
"""
import torch.nn as nn
from torchvision.models import efficientnet_b0, efficientnet_b4


class EfficientNetClassifier(nn.Module):
    """EfficientNet图像分类器"""
    
    def __init__(self, num_classes=10, version='b0', pretrained=False):
        """
        初始化EfficientNet分类器
        
        Args:
            num_classes: 分类数量
            version: EfficientNet版本 (b0, b4, ...)
            pretrained: 是否使用预训练权重
        """
        super(EfficientNetClassifier, self).__init__()
        
        if version == 'b0':
            self.backbone = efficientnet_b0(pretrained=pretrained)
        elif version == 'b4':
            self.backbone = efficientnet_b4(pretrained=pretrained)
        else:
            raise ValueError(f"不支持的version: {version}")
        
        # 替换分类层
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)
    
    def forward(self, x):
        """前向传播"""
        return self.backbone(x)
    
    def extract_features(self, x):
        """提取特征向量"""
        # 提取特征
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = self.backbone.classifier[0](x)  # dropout
        
        return x
