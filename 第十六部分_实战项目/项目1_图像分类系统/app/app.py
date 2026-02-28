"""
Flask Web应用 - 图像分类系统
"""
import os
import sys
from flask import Flask, render_template, request, jsonify
import torch
from PIL import Image
import io
from pathlib import Path
import logging
from werkzeug.utils import secure_filename

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.inference.predictor import ImageClassifier

# 配置
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

# 创建Flask应用
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载模型
MODEL_PATH = os.environ.get('MODEL_PATH', 'models/best_model.pth')
classifier = None

def load_model():
    """加载模型"""
    global classifier
    try:
        classifier = ImageClassifier(MODEL_PATH)
        logger.info(f'模型加载成功：{MODEL_PATH}')
        logger.info(f'类别数：{len(classifier.classes)}')
    except Exception as e:
        logger.error(f'模型加载失败：{str(e)}')
        raise


def allowed_file(filename):
    """检查文件是否允许"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.before_request
def before_request():
    """请求前处理"""
    if classifier is None:
        load_model()


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    预测API
    
    请求格式：
    POST /api/predict
    Content-Type: multipart/form-data
    
    参数：
    - file: 图像文件
    - top_k: (可选) 返回前k个预测，默认5
    """
    if classifier is None:
        return jsonify({'error': '模型未加载'}), 500
    
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': '文件名为空'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': '不支持的文件格式，支持：PNG, JPG, JPEG, GIF, BMP'}), 400
        
        # 获取top_k参数
        top_k = request.args.get('top_k', default=5, type=int)
        if top_k < 1 or top_k > len(classifier.classes):
            top_k = min(5, len(classifier.classes))
        
        # 读取和处理图像
        img_bytes = file.read()
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        
        # 获取图像信息
        image_size = image.size
        
        # 预测
        result = classifier.predict(image, top_k=top_k)
        
        return jsonify({
            'success': True,
            'predictions': result,
            'image_info': {
                'size': image_size,
                'format': image.format
            }
        })
    
    except Exception as e:
        logger.error(f'预测错误：{str(e)}')
        return jsonify({'error': f'预测失败：{str(e)}'}), 500


@app.route('/api/classes', methods=['GET'])
def get_classes():
    """获取所有类别"""
    if classifier is None:
        return jsonify({'error': '模型未加载'}), 500
    
    return jsonify({
        'classes': list(classifier.classes),
        'num_classes': len(classifier.classes)
    })


@app.route('/api/info', methods=['GET'])
def get_info():
    """获取应用信息"""
    if classifier is None:
        return jsonify({'error': '模型未加载'}), 500
    
    return jsonify({
        'app': '图像分类系统',
        'version': '1.0.0',
        'model_path': MODEL_PATH,
        'device': str(classifier.device),
        'num_classes': len(classifier.classes),
        'classes': list(classifier.classes)
    })


@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    if classifier is None:
        return jsonify({'status': 'error', 'message': '模型未加载'}), 500
    
    return jsonify({'status': 'ok'})


@app.errorhandler(413)
def too_large(e):
    """文件过大错误处理"""
    return jsonify({'error': '文件过大（最大16MB）'}), 413


@app.errorhandler(404)
def not_found(e):
    """404错误处理"""
    return jsonify({'error': '请求的资源不存在'}), 404


@app.errorhandler(500)
def internal_error(e):
    """500错误处理"""
    logger.error(f'内部错误：{str(e)}')
    return jsonify({'error': '内部服务器错误'}), 500


if __name__ == '__main__':
    # 创建上传文件夹
    Path(UPLOAD_FOLDER).mkdir(exist_ok=True)
    
    # 加载模型
    load_model()
    
    # 运行应用
    app.run(host='0.0.0.0', port=5000, debug=True)
