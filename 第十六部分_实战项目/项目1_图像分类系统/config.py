"""
项目配置文件
"""

# 数据配置
DATA_CONFIG = {
    'data_root': 'data/processed',
    'train_split': 'train',
    'val_split': 'val',
    'batch_size': 32,
    'num_workers': 4,
    'augmentation': 'advanced',  # basic, advanced, strong
}

# 模型配置
MODEL_CONFIG = {
    'model_name': 'resnet18',  # resnet18, resnet50, efficientnet_b0
    'num_classes': 10,
    'pretrained': True,
}

# 训练配置
TRAIN_CONFIG = {
    'num_epochs': 100,
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'optimizer': 'adam',  # adam, sgd, adamw
    'scheduler': 'cosine',  # cosine, step, exponential
    'scheduler_params': {
        'T_max': 100,  # for cosine scheduler
        'eta_min': 1e-5,
    },
    'device': 'cuda',
    'use_mixed_precision': False,
    'gradient_accumulation_steps': 1,
    'max_grad_norm': 1.0,
}

# 推理配置
INFERENCE_CONFIG = {
    'model_path': 'models/best_model.pth',
    'device': 'cuda',
    'batch_size': 8,
    'num_workers': 2,
}

# 日志配置
LOGGING_CONFIG = {
    'log_dir': 'logs',
    'log_file': 'logs/train.log',
    'tensorboard_dir': 'runs',
}

# 保存配置
SAVE_CONFIG = {
    'save_dir': 'models',
    'save_interval': 10,
    'keep_num': 3,  # 保留最近3个检查点
}

# Flask应用配置
FLASK_CONFIG = {
    'host': '0.0.0.0',
    'port': 5000,
    'debug': False,
    'threaded': True,
    'max_content_length': 16 * 1024 * 1024,  # 16MB
}
