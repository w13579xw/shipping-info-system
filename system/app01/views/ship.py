from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from pathlib import Path
import os
import json
from django.conf import settings
import shutil

# 船舶类别映射字典
SHIP_CLASS_MAP = {
    'Cargo': '货船',
    'Carrier': '航空母舰',
    'Cruise': '邮轮',
    'Tanker': '油轮',
    'Warship': '军舰'
}

# 船舶类别概述信息
SHIP_CLASS_DESC = {
    'Cargo': '主要用于运输货物的商船，包括散货船、集装箱船等。',
    'Carrier': '主要用于搭载飞机、执行军事任务的军舰。',
    'Cruise': '主要用于旅游的客船，通常外观豪华，适合远洋旅行。',
    'Tanker': '用于运输液体货物（如原油、化学品、液化天然气等）的船舶。',
    'Warship': '主要用于军事用途，包括驱逐舰、护卫舰、潜艇等。'
}

# 获取models目录的绝对路径
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = os.path.join(BASE_DIR, 'static', 'models', 'ship_detection.pt')

def identify(request):
    # 记录模块访问
    from app01.models import ModuleVisit, UserInfo
    user = None
    if request.session.get('user_info'):
        user = UserInfo.objects.get(id=request.session['user_info']['id'])
    ModuleVisit.objects.create(module_name='ship_identify', user=user)
    return render(request, 'ship_identify.html')


@csrf_exempt
def save_image(request):
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': '仅支持POST请求'})
    
    try:
        data = json.loads(request.body)
        image_url = data.get('image_url')
        if not image_url:
            return JsonResponse({'success': False, 'error': '未提供图片URL'})

        # 从data URL中提取图片数据
        if image_url.startswith('data:image/'):
            # 处理Base64编码的图片数据
            import base64
            try:
                # 分离metadata和base64数据
                header, encoded = image_url.split(',', 1)
                # 解码base64数据
                image_data = base64.b64decode(encoded)
            except Exception as e:
                return JsonResponse({'success': False, 'error': f'无效的图片数据：{str(e)}'})

            # 从header中获取文件扩展名
            import re
            mime_match = re.search('data:image/([a-zA-Z]+);base64', header)
            if mime_match:
                file_ext = '.' + mime_match.group(1)
            else:
                file_ext = '.jpg'  # 默认扩展名
        else:
            # 从URL中提取相对路径
            image_path = image_url.split('?')[0]  # 移除URL参数
            if image_path.startswith('/'):
                image_path = image_path[1:]  # 移除开头的斜杠

            # 构建源文件的完整路径
            source_path = os.path.join(settings.BASE_DIR, image_path)
            
            if not os.path.exists(source_path):
                return JsonResponse({'success': False, 'error': '图片文件不存在'})

            # 获取文件扩展名
            file_ext = os.path.splitext(source_path)[1]

        # 生成目标文件名（使用时间戳和UUID确保唯一性）
        import uuid
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_id = str(uuid.uuid4())[:8]
        save_filename = f'saved_image_{timestamp}_{unique_id}{file_ext}'

        # 确保目标目录存在
        save_dir = os.path.join(settings.MEDIA_ROOT, 'ship_detection')
        os.makedirs(save_dir, exist_ok=True)

        # 构建目标文件的完整路径
        save_path = os.path.join(save_dir, save_filename)

        # 保存文件
        if image_url.startswith('data:image/'):
            with open(save_path, 'wb') as f:
                f.write(image_data)
        else:
            import shutil
            shutil.copy2(source_path, save_path)

        return JsonResponse({
            'success': True,
            'message': '图片保存成功',
            'saved_path': os.path.join('media', 'ship_detection', save_filename)
        })

    except json.JSONDecodeError:
        return JsonResponse({'success': False, 'error': '无效的JSON数据'})
    except Exception as e:
        return JsonResponse({'success': False, 'error': f'保存图片时出错：{str(e)}'})

# 模型首次需要时加载；普通页面无需安装推理依赖也能打开。
from functools import lru_cache
from threading import Lock
from PIL import Image, UnidentifiedImageError
from django.views.decorators.http import require_POST
import uuid

_inference_lock = Lock()


@lru_cache(maxsize=1)
def get_ship_model():
    """缓存单个推理实例，避免每张图片重复读取权重。"""
    from ultralytics import YOLO
    return YOLO(MODEL_PATH)


def validate_ship_image(upload):
    """在创建输出文件之前验证大小、实际格式及像素总量。"""
    if upload.size > 10 * 1024 * 1024:
        raise ValueError('图片不得超过10MB')
    try:
        with Image.open(upload) as image:
            if image.format not in ('JPEG', 'PNG', 'WEBP'):
                raise ValueError('仅支持JPEG、PNG和WEBP图片')
            max_megapixels = 8 if settings.PUBLIC_DEMO else 25
            if image.width * image.height > max_megapixels * 1000000:
                raise ValueError(f'图片像素总量不得超过{max_megapixels * 100}万')
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise ValueError('文件不是可读取的有效图片')
    finally:
        upload.seek(0)


@require_POST
def detect_ship(request):
    """校验上传并输出独立结果文件；清理输入时不会误删识别结果。"""
    upload = request.FILES.get('image')
    if not upload:
        return JsonResponse({'success': False, 'error': '未找到上传的图片'}, status=400)
    try:
        validate_ship_image(upload)
    except ValueError as exc:
        return JsonResponse({'success': False, 'error': str(exc)}, status=400)

    if settings.PUBLIC_DEMO:
        try:
            from app01.utils.ship_onnx import detect_and_annotate

            with _inference_lock:
                result_image, boxes = detect_and_annotate(upload)
            return JsonResponse({
                'success': True,
                'result_image': result_image,
                'detections': [describe_detection(name, score) for name, score in boxes],
            })
        except (OSError, ImportError, RuntimeError, ValueError):
            return JsonResponse({'success': False, 'error': '船舶识别暂不可用，请稍后重试'}, status=503)

    folder = Path(settings.MEDIA_ROOT) / 'ship_detection'
    folder.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    source = folder / (token + '_input.jpg')
    result = folder / (token + '_result.jpg')
    try:
        # PIL转换消除上传文件名和扩展名的影响；模型只接收已验证图片。
        with Image.open(upload) as image:
            image.convert('RGB').save(source, format='JPEG')
        with _inference_lock:
            model = get_ship_model()
            predictions = model.predict(source=str(source), save=False)
            if not predictions:
                return JsonResponse({'success': False, 'error': '模型未返回结果'}, status=503)
            prediction = predictions[0]
            prediction.save(filename=str(result))
            detections = []
            for box in prediction.boxes:
                name = prediction.names[int(box.cls[0])]
                detections.append(describe_detection(name, float(box.conf[0])))
        return JsonResponse({
            'success': True,
            'result_image': 'media/ship_detection/' + result.name,
            'detections': detections,
        })
    except (ImportError, FileNotFoundError):
        return JsonResponse({'success': False, 'error': '识别依赖或模型权重未就绪，请联系维护人员'}, status=503)
    except Exception:
        return JsonResponse({'success': False, 'error': '识别暂不可用，请检查模型环境后重试'}, status=503)
    finally:
        # 仅删除本请求的临时输入；结果文件留给浏览器读取。
        source.unlink(missing_ok=True)


def describe_detection(name, confidence):
    return {
        'class': name,
        'class_zh': SHIP_CLASS_MAP.get(name, name),
        'description': SHIP_CLASS_DESC.get(name, ''),
        'confidence': confidence,
    }
