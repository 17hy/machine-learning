import os
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets.utils import download_url
import gzip
import shutil

data_path = './data'
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# 手动下载MNIST数据集（使用镜像源）
def download_mnist_from_mirror():
    """从镜像源下载MNIST数据集"""
    raw_folder = os.path.join(data_path, 'MNIST', 'raw')
    os.makedirs(raw_folder, exist_ok=True)
    
    # 使用国内可访问的镜像源
    mirrors = [
        'https://ossci-datasets.s3.amazonaws.com/mnist',
        'https://storage.googleapis.com/tensorflow/tf-keras-datasets'
    ]
    
    files = [
        ('train-images-idx3-ubyte.gz', 'f68b3c2dcbeaaa9fbdd348bbdeb94873'),
        ('train-labels-idx1-ubyte.gz', 'd53e105ee54ea40749a09fcbcd1e9432'),
        ('t10k-images-idx3-ubyte.gz', '9fb629c4189551a2d022fa330f9573f3'),
        ('t10k-labels-idx1-ubyte.gz', 'ec29112dd5afa0611ce80d1b7f02629c')
    ]
    
    for filename, md5 in files:
        filepath = os.path.join(raw_folder, filename)
        if not os.path.exists(filepath):
            print(f'正在下载 {filename}...')
            for mirror in mirrors:
                try:
                    url = f'{mirror}/{filename}'
                    download_url(url, raw_folder, filename, md5)
                    print(f'{filename} 下载成功')
                    break
                except Exception as e:
                    print(f'从 {mirror} 下载失败，尝试下一个镜像源...')
                    continue
        else:
            print(f'{filename} 已存在')
        
        # 解压文件
        extracted_file = filepath.replace('.gz', '')
        if not os.path.exists(extracted_file):
            print(f'正在解压 {filename}...')
            with gzip.open(filepath, 'rb') as f_in:
                with open(extracted_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            print(f'{filename} 解压成功')
        else:
            print(f'{extracted_file} 已解压')

# 执行下载
try:
    download_mnist_from_mirror()
    print('\n开始加载数据集...')
    train_dataset = torchvision.datasets.MNIST(root=data_path, train=True, download=False, transform=transform)
    test_dataset = torchvision.datasets.MNIST(root=data_path, train=False, download=False, transform=transform)
    
    batch_size = 64
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print('数据集加载成功')
    print(f'训练集大小: {len(train_dataset)}')
    print(f'测试集大小: {len(test_dataset)}')
except Exception as e:
    print(f'错误: {e}')
    print('\n如果下载仍然失败，请尝试以下方案：')
    print('1. 设置代理：在代码开头添加:')
    print('   os.environ["HTTP_PROXY"] = "http://your_proxy:port"')
    print('   os.environ["HTTPS_PROXY"] = "http://your_proxy:port"')
    print('2. 手动下载数据集到 ./data/MNIST/raw/ 目录')
    print('   下载地址: https://github.com/pytorch/tutorials/tree/master/_static')