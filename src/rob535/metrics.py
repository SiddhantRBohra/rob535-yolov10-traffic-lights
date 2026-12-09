"""Single-class, confidence-ordered matching and 101-point interpolated AP50."""
from __future__ import annotations
import numpy as np
from .geometry import iou


def match_image(predictions, boxes, match_iou=0.5, small_area=1024.0):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    predictions = np.asarray(predictions, dtype=float).reshape(-1, 5)
    order = np.argsort(-predictions[:, 4], kind="stable")
    used = np.zeros(len(boxes), dtype=bool)
    small = ((boxes[:, 2:] - boxes[:, :2]).prod(axis=1) < small_area)
    output = []
    for p in predictions[order]:
        overlaps = iou(p[:4], boxes)
        overlaps[used] = -1
        j = int(np.argmax(overlaps)) if len(boxes) else -1
        matched = j >= 0 and overlaps[j] >= match_iou
        if matched:
            used[j] = True
        output.append((float(p[4]), int(matched), int(matched and small[j])))
    return output, len(boxes), int(small.sum())


def collect(records, predictions, config):
    ids = {r["id"] for r in records}
    if ids != set(predictions):
        raise ValueError("Prediction image IDs do not exactly match the requested manifest (including empty images).")
    rows, n_gt, n_small = [], 0, 0
    for record in records:
        matched, ng, ns = match_image(predictions[record["id"]], record["boxes"], config["match_iou"], config["small_area_px2"])
        rows.extend(matched)
        n_gt += ng
        n_small += ns
    rows = np.asarray(rows, dtype=float).reshape(-1, 3)
    if len(rows):
        rows = rows[np.argsort(-rows[:, 0], kind="stable")]
    return rows, n_gt, n_small


def ap101(rows, n_gt):
    if n_gt == 0:
        return None
    if not len(rows):
        return 0.0
    tp = np.cumsum(rows[:, 1])
    precision = tp / np.arange(1, len(rows) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    recall = tp / n_gt
    indices = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(sum(envelope[j] if j < len(rows) else 0.0 for j in indices) / 101)


def operating_metrics(rows, n_gt, n_small, n_images, threshold):
    selected = rows[rows[:, 0] >= threshold]
    tp = int(selected[:, 1].sum())
    small_tp = int(selected[:, 2].sum())
    fp = len(selected) - tp
    return {"tp": tp, "fp": fp, "small_tp": small_tp,
            "precision": tp / len(selected) if len(selected) else None,
            "recall": tp / n_gt if n_gt else None,
            "small_recall": small_tp / n_small if n_small else None,
            "fp_per_image": fp / n_images}


def select_threshold(rows, n_gt, n_small, n_images, target):
    if not len(rows):
        return {"threshold": 1.0, "feasible": False, "selection": "no_predictions",
                **operating_metrics(rows, n_gt, n_small, n_images, 1.0)}
    # Test the ends of equal-score groups: an actual threshold cannot select half a tie group.
    ends = np.r_[np.flatnonzero(rows[:-1, 0] != rows[1:, 0]), len(rows) - 1]
    tp = np.cumsum(rows[:, 1])[ends]
    stp = np.cumsum(rows[:, 2])[ends]
    counts = ends + 1
    precision = tp / counts
    recall_small = stp / n_small if n_small else np.zeros(len(ends))
    valid = np.flatnonzero(precision >= target)
    if len(valid):
        k = max(valid, key=lambda j: (recall_small[j], precision[j], rows[ends[j], 0]))
        selection = "max_small_recall_at_target_precision"
    else:
        # Predeclared fallback keeps failures visible; it never counts as meeting the target.
        recall = tp / n_gt if n_gt else np.zeros(len(ends))
        f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(len(ends)), where=(precision + recall) > 0)
        k = max(range(len(ends)), key=lambda j: (f1[j], precision[j], rows[ends[j], 0]))
        selection = "F1_fallback_precision_target_unmet"
    threshold = float(rows[ends[k], 0])
    return {"threshold": threshold, "feasible": bool(len(valid)), "selection": selection,
            **operating_metrics(rows, n_gt, n_small, n_images, threshold)}
