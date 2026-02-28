"""
项目2：目标检测系统
基于YOLOv8的实时目标检测
"""
import torch
from ultralytics import YOLO
import argparse
from pathlib import Path


def train_yolo(config):
    """训练YOLO模型"""
    # 加载预训练模型
    model = YOLO(config['model_version'])
    
    # 训练
    results = model.train(
        data=config['data_yaml'],
        epochs=config['epochs'],
        imgsz=config['image_size'],
        batch=config['batch_size'],
        device=config['device'],
        patience=20,
        save=True,
        plots=True
    )
    
    return model


def evaluate_yolo(model_path, data_yaml):
    """评估模型"""
    model = YOLO(model_path)
    metrics = model.val()
    return metrics


def predict(model_path, image_path):
    """进行推理"""
    model = YOLO(model_path)
    results = model.predict(image_path, conf=0.5)
    return results


def main():
    parser = argparse.ArgumentParser(description='YOLO目标检测')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'eval', 'predict'])
    parser.add_argument('--model', type=str, default='yolov8n.pt')
    parser.add_argument('--data', type=str, default='data.yaml')
    parser.add_argument('--image', type=str, help='推理图像路径')
    
    args = parser.parse_args()
    
    if args.mode == 'train':
        config = {
            'model_version': 'yolov8n.pt',
            'data_yaml': args.data,
            'epochs': 50,
            'image_size': 640,
            'batch_size': 16,
            'device': 0
        }
        train_yolo(config)
    
    elif args.mode == 'eval':
        evaluate_yolo(args.model, args.data)
    
    elif args.mode == 'predict':
        predict(args.model, args.image)


if __name__ == '__main__':
    main()
