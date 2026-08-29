import os

# 使用 Hugging Face 国内镜像加速下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import gc
import torch
from flask import Flask, render_template, request, jsonify
from PIL import Image, ImageDraw, ImageFont
import io
import base64
import requests
from urllib.parse import urlparse
from locateanything_worker import LocateAnythingWorker

app = Flask(__name__)
app.json.sort_keys = False

# 检测设备
device = "cuda" if torch.cuda.is_available() else "cpu"
device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Using device: {'GPU (' + device_name + ')' if device == 'cuda' else 'CPU'}")

# 初始化Eagle模型
try:
    worker = LocateAnythingWorker("nvidia/LocateAnything-3B", device=device)
    model_loaded = True
except Exception as e:
    model_loaded = False
    print(f"Error loading model: {e}")

@app.route('/model_status')
def model_status():
    return jsonify({'loaded': model_loaded, 'device': device, 'device_name': device_name})

@app.route('/')
def index():
    return render_template('index.html', model_loaded=model_loaded, device=device, device_name=device_name)

@app.route('/process_image', methods=['GET', 'POST'])
def process_image():
    if request.method == 'GET':
        return render_template('index.html', model_loaded=model_loaded, device=device, device_name=device_name)
    if not model_loaded:
        return jsonify({'error': 'Model not loaded properly'}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    image_file = request.files['image']
    if image_file.filename == '':
        return jsonify({'error': 'No selected image'}), 400
    
    try:
        # 读取图片
        image = Image.open(image_file).convert("RGB")
        # 限制最大尺寸,防止 visual tokens 过多
        MAX_PIXELS = 896 * 896  # 约 0.8MP,对应 ~1024 visual tokens
        if image.width * image.height > MAX_PIXELS:
            scale = (MAX_PIXELS / (image.width * image.height)) ** 0.5
            image = image.resize((int(image.width * scale), int(image.height * scale)))
        width, height = image.size
        
        # 固定检测提示词（避免使用逗号，模型 <ref> 输出会在逗号处截断）
        prompt = "铁塔中用树枝搭成的鸟巢"
        result = worker.ground_multi(image, prompt, max_new_tokens=512, verbose=True, generation_mode='fast')

        # 获取框置信度
        box_confidences = result.get("box_confidences", None)

        # 解析框选结果
        boxes = worker.parse_boxes(result["answer"], width, height, confidences=box_confidences)

        # 在图片上绘制框选和置信度
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except Exception:
            font = ImageFont.load_default()

        for box in boxes:
            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

            # 绘制置信度标签（避免超出图像上边界）
            if "confidence" in box:
                label = f"{box['confidence']:.2%}"
                label_y = y1 - 20 if y1 > 20 else y2 + 5
                bbox = draw.textbbox((x1, label_y), label, font=font)
                draw.rectangle(bbox, fill="red")
                draw.text((x1, label_y), label, fill="white", font=font)

        # 将处理后的图片转换为base64
        buffered = io.BytesIO()
        image.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        device_label = f"GPU ({device_name})" if device == "cuda" else "CPU"
        return jsonify({
            'image': img_str,
            'boxes': boxes,
            'description': result["answer"],
            'stats': result.get("stats", ""),
            'device': device_label
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        # 主动触发垃圾回收,释放内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

@app.route('/detect', methods=['GET'])
def detect_get():
    if not model_loaded:
        return jsonify({'error': 'Model not loaded properly'}), 500

    image_url = request.args.get('image_url', '')
    local_path = request.args.get('local_path', '')

    try:
        if local_path:
            image = Image.open(local_path).convert("RGB")
        elif image_url:
            resp = requests.get(image_url, timeout=30)
            resp.raise_for_status()
            image = Image.open(io.BytesIO(resp.content)).convert("RGB")
        else:
            return jsonify({'error': 'Missing image_url or local_path parameter'}), 400

        original_width, original_height = image.size

        # 限制最大尺寸,减少 visual tokens
        MAX_PIXELS = 896 * 896
        if image.width * image.height > MAX_PIXELS:
            scale = (MAX_PIXELS / (image.width * image.height)) ** 0.5
            image = image.resize((int(image.width * scale), int(image.height * scale)))
        width, height = image.size

        # 固定检测提示词（避免使用逗号，模型 <ref> 输出会在逗号处截断）
        prompt = "铁塔中用树枝搭成的鸟巢"
        result = worker.ground_multi(image, prompt, max_new_tokens=512, verbose=True, generation_mode='fast')

        box_confidences = result.get("box_confidences", None)

        boxes = worker.parse_boxes(result["answer"], width, height, confidences=box_confidences)

        detections = []
        for i, box in enumerate(boxes):
            x1 = int(box["x1"] * original_width / width)
            y1 = int(box["y1"] * original_height / height)
            x2 = int(box["x2"] * original_width / width)
            y2 = int(box["y2"] * original_height / height)
            score = box.get("confidence")
            if score is None:
                score = 1.0
            detections.append({
                "x": x1,
                "y": y1,
                "w": x2 - x1,
                "h": y2 - y1,
                "score": score
            })

        return jsonify({'detections': detections})
    except requests.exceptions.RequestException as e:
        return jsonify({'error': f'Failed to download image: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

if __name__ == '__main__':
    #app.run(debug=False, port=52772)
    port = int(os.environ.get("PORT", 52772))
    print(f"服务启动：http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)