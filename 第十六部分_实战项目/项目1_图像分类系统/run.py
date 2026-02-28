"""
应用启动文件
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.app import app

if __name__ == '__main__':
    # 创建必要的目录
    Path('models').mkdir(exist_ok=True)
    Path('logs').mkdir(exist_ok=True)
    Path('uploads').mkdir(exist_ok=True)
    
    # 启动应用
    app.run(host='0.0.0.0', port=5000, debug=True)
