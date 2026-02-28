# 项目1：图像分类系统

## 项目简介

构建一个完整的图像分类Web应用，从数据准备、模型训练、模型评估，到推理部署的全流程实践。

**相关章节**: 第四部分 - 卷积神经网络

**学习难度**: ⭐⭐

**预计耗时**: 1-2周

## 学习目标

通过完成本项目，你将学会：

- ✅ 理解CNN基础架构和迁移学习原理
- ✅ 掌握数据处理、增强和标准化
- ✅ 实现模型训练循环和评估指标
- ✅ 构建Web应用和推理API
- ✅ 学会模型优化和部署

## 项目结构

```
项目1_图像分类系统/
├── README.md                 # 项目说明
├── requirements.txt          # 依赖列表
├── config.py                 # 配置文件
├── train.py                  # 训练脚本
├── evaluate.py               # 评估脚本
├── run.py                    # 应用启动
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── models/               # 模型定义
│   │   ├── __init__.py
│   │   ├── resnet.py         # ResNet分类器
│   │   └── efficientnet.py   # EfficientNet分类器
│   ├── training/             # 训练相关
│   │   ├── __init__.py
│   │   ├── trainer.py        # 训练器类
│   │   └── utils.py          # 工具函数
│   ├── data/                 # 数据处理
│   │   ├── __init__.py
│   │   ├── dataset.py        # 数据集类
│   │   └── transforms.py     # 数据增强
│   └── inference/            # 推理模块
│       ├── __init__.py
│       └── predictor.py      # 推理器
├── app/                      # Flask应用
│   ├── app.py                # 应用主文件
│   └── templates/
│       └── index.html        # Web界面
├── data/                     # 数据目录
│   ├── raw/                  # 原始数据
│   └── processed/            # 处理后数据
├── models/                   # 模型保存
│   └── best_model.pth
├── logs/                     # 日志文件
└── results/                  # 结果输出
```

## 核心知识点

### 1. 卷积神经网络基础
- CNN架构和卷积操作
- 池化、激活函数、批正则化
- ResNet、VGG、EfficientNet等经典架构

### 2. 迁移学习
- 预训练模型的使用
- 微调策略
- 特征提取

### 3. 数据处理
- 数据增强（旋转、翻转、色彩抖动等）
- 数据标准化
- 不平衡数据处理

### 4. 模型训练
- 损失函数设计
- 优化器配置
- 学习率调度
- 早停机制

### 5. 模型评估
- 准确率、精准率、召回率
- 混淆矩阵
- ROC-AUC曲线
- F1分数

### 6. 应用部署
- Flask Web框架
- API设计
- 推理优化

## 快速开始

### 1. 环境准备

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 数据准备

创建以下目录结构：

```
data/processed/
├── train/
│   ├── class1/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── class2/
│   │   └── ...
│   └── ...
└── val/
    ├── class1/
    ├── class2/
    └── ...
```

或者使用CIFAR-10数据集示例：

```python
# 自动下载CIFAR-10
from torchvision import datasets, transforms
datasets.CIFAR10(root='data/raw', download=True)
```

### 3. 训练模型

```bash
# 基础训练
python train.py

# 自定义参数训练
python train.py \
    --model resnet50 \
    --batch-size 64 \
    --epochs 100 \
    --lr 0.001 \
    --pretrained
```

**训练参数说明**：
- `--model`: 选择模型(resnet18/resnet50/efficientnet_b0)
- `--batch-size`: 批次大小，默认32
- `--epochs`: 训练轮数，默认100
- `--lr`: 学习率，默认0.001
- `--pretrained`: 使用预训练权重
- `--data-root`: 数据根目录
- `--save-dir`: 模型保存目录

### 4. 评估模型

```bash
python evaluate.py \
    --model-path models/best_model.pth \
    --data-root data/processed \
    --output-dir results
```

评估结果将包含：
- 总体准确率
- 各类别的P、R、F1
- 混淆矩阵可视化
- 详细的JSON报告

### 5. 启动Web应用

```bash
# 方式1：直接运行
python run.py

# 方式2：使用Flask
export FLASK_APP=app/app.py
export FLASK_ENV=development
flask run

# 应用将在 http://localhost:5000 启动
```

## 使用Web界面

1. **打开浏览器**访问 http://localhost:5000
2. **上传图像**：拖拽或点击选择图像
3. **查看结果**：系统返回Top-5预测结果和置信度
4. **重新选择**：点击"重新选择"进行新的预测

## API接口

### 预测接口

```bash
curl -X POST -F "file=@image.jpg" http://localhost:5000/api/predict

# 返回JSON:
{
    "success": true,
    "predictions": [
        {"class": "cat", "probability": 0.95},
        {"class": "dog", "probability": 0.04},
        ...
    ],
    "image_info": {
        "size": [640, 480],
        "format": "JPEG"
    }
}
```

### 获取类别

```bash
curl http://localhost:5000/api/classes

# 返回:
{
    "classes": ["cat", "dog", "bird", ...],
    "num_classes": 10
}
```

### 健康检查

```bash
curl http://localhost:5000/health
```

## 关键代码示例

### 模型定义

```python
from src.models.resnet import ResNetClassifier

# 创建ResNet分类器
model = ResNetClassifier(
    num_classes=10,
    depth='resnet18',
    pretrained=True
)
```

### 数据加载

```python
from src.data import get_transforms
from torch.utils.data import DataLoader
from torchvision import datasets

train_transform, val_transform = get_transforms(augmentation='advanced')

train_dataset = datasets.ImageFolder('data/processed/train', transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
```

### 训练

```python
from src.training import Trainer

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device='cuda',
    criterion=criterion,
    optimizer=optimizer,
    scheduler=scheduler
)

best_acc = trainer.train(num_epochs=100)
```

### 推理

```python
from src.inference import ImageClassifier

classifier = ImageClassifier(model_path='models/best_model.pth')

results = classifier.predict(image, top_k=5)
for result in results:
    print(f"{result['class']}: {result['probability']:.4f}")
```

## 常见问题

### Q1: 模型训练太慢怎么办？
- 使用更小的模型(resnet18 vs resnet50)
- 减少批次大小
- 使用GPU训练
- 减少数据增强操作

### Q2: 如何使用自己的数据集？
1. 按照指定的目录结构组织数据
2. 更新`config.py`中的数据路径
3. 运行训练脚本

### Q3: 如何提高模型准确率？
- 增加训练数据量
- 使用更强的模型architecture
- 调整数据增强策略
- 微调学习率和优化器参数
- 使用集成学习

### Q4: 如何部署到生产环境？
- 使用ONNX格式导出模型
- 使用TensorRT优化推理
- 部署到云服务(AWS, GCP, Azure)
- 使用容器化(Docker)

## 进阶扩展

完成基础项目后，可以尝试以下改进：

- [ ] **模型优化**
  - 模型蒸馏：使用小模型近似大模型
  - 模型剪枝：减少模型参数
  - 量化：减少精度以加速推理

- [ ] **数据处理**
  - 自动标注
  - 数据清洗
  - 异常检测

- [ ] **应用功能**
  - 实时视频分类
  - 批处理API
  - 模型版本管理

- [ ] **高级特性**
  - 可解释性分析(CAM, LIME)
  - 对抗鲁棒性改进
  - 少样本学习

## 技能检查清单

在完成项目前，确保你能：

- [ ] 理解CNN和ResNet的原理
- [ ] 能够进行数据增强和预处理
- [ ] 能够从预训练模型开始训练
- [ ] 能够使用多个评估指标
- [ ] 能够构建简单的Flask应用
- [ ] 能够进行错误分析和优化
- [ ] 能够将模型部署为API

## 数据集推荐

- **CIFAR-10**: 10个类别，60,000张32×32彩色图像
- **CIFAR-100**: 100个类别，60,000张图像
- **ImageNet**: 1000个类别，超过100万张高清图像
- **STL-10**: 10个类别，13,000张图像
- **Tiny ImageNet**: 200个类别，100,000张64×64图像

## 参考工作流

1. **第1天**: 环境搭建、数据准备
2. **第2-3天**: 理解CNN、实现数据加载器
3. **第4-5天**: 训练基础模型、调试超参数
4. **第6天**: 评估和可视化
5. **第7-8天**: Web应用开发和部署

## 评价标准

| 维度 | 要求 |
|---|---|
| **代码质量** | 清晰易读、有注释、合理模块化 |
| **功能完整** | 能够完成训练、评估、推理全流程 |
| **性能指标** | 在验证集上达到合理的准确率(>85%) |
| **文档完善** | README清晰、代码注释充分 |
| **应用部署** | Web界面能正常访问和使用 |

## 有用资源

- **官方文档**
  - PyTorch: https://pytorch.org
  - torchvision: https://pytorch.org/vision
  - scikit-learn: https://scikit-learn.org

- **教程和论文**
  - ResNet论文: https://arxiv.org/abs/1512.03385
  - EfficientNet: https://arxiv.org/abs/1905.11946
  - Data Augmentation: https://arxiv.org/abs/1810.04805

- **开源项目参考**
  - Torch Vision Models: https://github.com/pytorch/vision
  - Timm Library: https://github.com/rwightman/pytorch-image-models

## 联系和支持

- GitHub Issues: 提交问题和建议
- 讨论区: 交流学习心得
- Wiki: 常见问题汇总

---

**项目难度**: ⭐⭐  
**建议配置**: CPU即可(GPU优化)  
**学习时间**: 1-2周

祝你完成本项目！🎉

python evaluate.py --model models/best_model.pth
```

### 5. 启动Web应用

```bash
python app/app.py
```

访问 http://localhost:5000

## 功能特性

- ✅ **多模型支持**: ResNet, EfficientNet
- ✅ **数据增强**: 自动应用多种增强技术
- ✅ **混合精度训练**: 加速训练
- ✅ **TensorBoard可视化**: 实时监控训练
- ✅ **模型集成**: 多模型投票提升性能
- ✅ **Grad-CAM可视化**: 解释模型预测

## 详细使用

### 训练参数配置

编辑 `config.py`:

```python
class Config:
    # 数据
    data_root = 'data/processed'
    num_classes = 10
    
    # 训练
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.001
    
    # 模型
    model_name = 'resnet18'
    pretrained = True
    
    # 增强
    use_augmentation = True
```

### API使用

```python
import requests

url = 'http://localhost:5000/api/predict'
files = {'file': open('test_image.jpg', 'rb')}
response = requests.post(url, files=files)
print(response.json())
# 输出: {'class': 'cat', 'confidence': 0.95}
```

## 下一步优化

- [ ] 添加更多模型架构
- [ ] 实现分布式训练
- [ ] 优化推理速度（TensorRT/ONNX）
- [ ] 添加在线学习功能
- [ ] 部署到云平台

## 作者

你的名字

## 许可证

MIT
