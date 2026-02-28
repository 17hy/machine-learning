"""模型定义模块"""
from .resnet import ResNetClassifier
from .efficientnet import EfficientNetClassifier

__all__ = ['ResNetClassifier', 'EfficientNetClassifier']
