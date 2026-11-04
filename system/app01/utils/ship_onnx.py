"""CPU inference for the V2.0 ship detector exported at 640 px with NMS."""

import base64
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


WEIGHTS = Path(__file__).resolve().parents[1] / 'weights' / 'ship_detection.onnx'
SIZE = 640
CLASSES = ('Cargo', 'Carrier', 'Cruise', 'Tanker', 'Warship')


@lru_cache(maxsize=1)
def load_detector():
    import onnxruntime

    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return onnxruntime.InferenceSession(str(WEIGHTS), options, providers=['CPUExecutionProvider'])


def detect_and_annotate(upload):
    with Image.open(upload) as source:
        image = ImageOps.exif_transpose(source)
        image.thumbnail((1280, 1280))
        image = image.convert('RGB')

    width, height = image.size
    scale = SIZE / max(width, height)
    resized = image.resize((max(1, round(width * scale)), max(1, round(height * scale))), Image.Resampling.BILINEAR)
    left = (SIZE - resized.width) // 2
    top = (SIZE - resized.height) // 2
    padded = Image.new('RGB', (SIZE, SIZE), (114, 114, 114))
    padded.paste(resized, (left, top))
    tensor = np.ascontiguousarray(np.asarray(padded).transpose(2, 0, 1)[None], dtype=np.float32) / 255

    detector = load_detector()
    output = detector.run(None, {detector.get_inputs()[0].name: tensor})[0]
    draw = ImageDraw.Draw(image)
    detections = []
    for x1, y1, x2, y2, score, category in output[0]:
        if score < 0.25:
            continue
        box = (
            min(width - 1, max(0, round((x1 - left) * width / resized.width))),
            min(height - 1, max(0, round((y1 - top) * height / resized.height))),
            min(width - 1, max(0, round((x2 - left) * width / resized.width))),
            min(height - 1, max(0, round((y2 - top) * height / resized.height))),
        )
        name = CLASSES[int(category)]
        draw.rectangle(box, outline='#27ce75', width=3)
        draw.text((box[0], max(0, box[1] - 13)), f'{name} {score:.0%}', fill='white', stroke_width=2)
        detections.append((name, float(score)))

    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=80)
    result = base64.b64encode(buffer.getvalue()).decode('ascii')
    return 'data:image/jpeg;base64,' + result, detections
