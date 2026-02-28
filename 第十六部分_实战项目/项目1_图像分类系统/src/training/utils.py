"""
训练工具函数
"""
import torch
import torch.optim as optim
import logging
import os
from pathlib import Path


def setup_logger(name, log_file):
    """
    设置日志记录器
    
    Args:
        name: 日志记录器名称
        log_file: 日志文件路径
    
    Returns:
        logger: 日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # 创建日志目录
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式化器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def save_checkpoint(state, path):
    """
    保存检查点
    
    Args:
        state: 模型状态字典
        path: 保存路径
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path, model, optimizer=None, device='cpu'):
    """
    加载检查点
    
    Args:
        path: 检查点路径
        model: 模型
        optimizer: 优化器
        device: 设备
    
    Returns:
        checkpoint: 检查点信息
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def get_optimizer(model, name='adam', lr=0.001, **kwargs):
    """
    获取优化器
    
    Args:
        model: 模型
        name: 优化器名称
        lr: 学习率
        **kwargs: 其他参数
    
    Returns:
        optimizer: 优化器
    """
    if name.lower() == 'adam':
        return optim.Adam(model.parameters(), lr=lr, **kwargs)
    elif name.lower() == 'sgd':
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, **kwargs)
    elif name.lower() == 'adamw':
        return optim.AdamW(model.parameters(), lr=lr, **kwargs)
    else:
        raise ValueError(f"不支持的优化器：{name}")


def get_scheduler(optimizer, name='cosine', **kwargs):
    """
    获取学习率调度器
    
    Args:
        optimizer: 优化器
        name: 调度器名称
        **kwargs: 其他参数
    
    Returns:
        scheduler: 调度器
    """
    if name.lower() == 'step':
        return optim.lr_scheduler.StepLR(optimizer, **kwargs)
    elif name.lower() == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, **kwargs)
    elif name.lower() == 'exponential':
        return optim.lr_scheduler.ExponentialLR(optimizer, **kwargs)
    elif name.lower() == 'reduce_on_plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **kwargs)
    else:
        raise ValueError(f"不支持的调度器：{name}")
