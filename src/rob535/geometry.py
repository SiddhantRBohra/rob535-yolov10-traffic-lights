from __future__ import annotations
import cv2
import numpy as np


def starts(length: int, tile: int, stride: int):
    if length <= 0 or tile <= 0 or not 0 < stride <= tile:
        raise ValueError("Invalid image/tile/stride size")
    result = [0]
    while result[-1] + tile < length:
        result.append(result[-1] + stride)
    return result


def letterbox(image, size):
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - new_w) // 2, (size - new_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    # Separate realized x/y scales account for integer rounding of dimensions.
    return canvas, (new_w / width, new_h / height, left, top)


def tensor(image):
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0


def restore(boxes, transform, width, height):
    sx, sy, left, top = transform
    out = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    out[:, [0, 2]] = (out[:, [0, 2]] - left) / sx
    out[:, [1, 3]] = (out[:, [1, 3]] - top) / sy
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
    return out


def iou(box, boxes):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    box = np.asarray(box, dtype=np.float64)
    inter = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])).prod(axis=1)
    area_a = np.maximum(0, box[2:] - box[:2]).prod()
    area_b = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    return np.divide(inter, area_a + area_b - inter, out=np.zeros_like(inter), where=(area_a + area_b - inter) > 0)


def nms(predictions, threshold, max_detections, source_ids=None):
    predictions = np.asarray(predictions, dtype=np.float32).reshape(-1, 5)
    order = np.argsort(-predictions[:, 4], kind="stable")
    selected = []
    while len(order) and len(selected) < max_detections:
        k = int(order[0])
        selected.append(k)
        remaining = order[1:]
        suppress = iou(predictions[k, :4], predictions[remaining, :4]) > threshold
        if source_ids is not None:
            suppress &= np.asarray(source_ids)[remaining] != source_ids[k]
        order = remaining[~suppress]
    return predictions[selected]
