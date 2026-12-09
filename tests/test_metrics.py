import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rob535.metrics import ap101, collect, operating_metrics, select_threshold


def test_one_to_one_match_includes_negative_images_and_large_lights():
    records = [{"id": "a", "boxes": [[0, 0, 10, 10], [50, 50, 82, 82]]}, {"id": "b", "boxes": []}]
    predictions = {"a": [[0, 0, 10, 10, .9], [0, 0, 10, 10, .8], [50, 50, 82, 82, .7]],
                   "b": [[0, 0, 10, 10, .95]]}
    rows, n_gt, n_small = collect(records, predictions, {"match_iou": .5, "small_area_px2": 1024})
    assert (n_gt, n_small) == (2, 1)
    assert operating_metrics(rows, n_gt, n_small, 2, .7) == {
        "tp": 2, "fp": 2, "small_tp": 1, "precision": .5, "recall": 1., "small_recall": 1., "fp_per_image": 1.}


def test_threshold_never_splits_confidence_ties_and_reports_infeasible():
    rows = np.array([[.95, 1, 1], [.95, 0, 0], [.75, 1, 1]])
    result = select_threshold(rows, 2, 2, 3, .9)
    assert result["threshold"] == .75
    assert not result["feasible"]
    empty = select_threshold(np.empty((0, 3)), 2, 2, 3, .9)
    assert empty["precision"] is None
    assert empty["small_recall"] == 0
    feasible = select_threshold(np.array([[.9, 1, 0], [.8, 1, 1], [.7, 0, 0]]), 2, 1, 3, .9)
    assert feasible["threshold"] == .8 and feasible["feasible"]


def test_ap50_matches_pycocotools_for_one_class():
    records = [{"id": 1, "boxes": [[0, 0, 10, 10], [50, 50, 90, 90]]},
               {"id": 2, "boxes": [[5, 5, 12, 12]]}, {"id": 3, "boxes": []}]
    predictions = {1: [[0, 0, 10, 10, .8], [0, 0, 10, 10, .7], [50, 50, 90, 90, .6]],
                   2: [[3, 3, 5, 5, .5]], 3: [[0, 0, 10, 10, .9]]}
    rows, n_gt, _ = collect(records, predictions, {"match_iou": .5, "small_area_px2": 1024})
    gt = COCO()
    gt.dataset = {"info": {}, "images": [{"id": r["id"]} for r in records], "categories": [{"id": 1}], "annotations": []}
    for record in records:
        for x, y, right, bottom in record["boxes"]:
            gt.dataset["annotations"].append({"id": len(gt.dataset["annotations"]) + 1,
                                              "image_id": record["id"], "category_id": 1, "iscrowd": 0,
                                              "bbox": [x, y, right-x, bottom-y], "area": (right-x)*(bottom-y)})
    gt.createIndex()
    dets = [{"image_id": i, "category_id": 1, "bbox": [x, y, right-x, bottom-y], "score": score}
            for i, values in predictions.items() for x, y, right, bottom, score in values]
    evaluator = COCOeval(gt, gt.loadRes(dets), "bbox")
    evaluator.params.iouThrs = np.array([.5])
    evaluator.params.maxDets = [1, 10, 300]
    evaluator.evaluate()
    evaluator.accumulate()
    expected = evaluator.eval["precision"][0, :, 0, 0, 2].mean()
    np.testing.assert_allclose(ap101(rows, n_gt), expected)
