import numpy as np

from rob535.geometry import letterbox, nms, restore, starts
from rob535.model import Runner


def test_native_tile_layout_and_complete_coverage():
    for stride, expected in [(640, 4), (512, 6)]:
        columns = starts(1280, 640, stride)
        rows = starts(720, 640, stride)
        assert len(columns) * len(rows) == expected
        covered = np.zeros((720, 1280), dtype=bool)
        for y in rows:
            for x in columns:
                covered[y:y+640, x:x+640] = True
        assert covered.all()
    assert starts(639, 640, 512) == [0]


def test_letterbox_round_trip_odd_image_dimensions():
    im = np.zeros((719, 1281, 3), dtype=np.uint8)
    boxes = np.array([[5, 71, 16, 402], [0, 0, 1281, 719]], dtype=np.float32)
    for size in [640, 960, 1280]:
        canvas, transform = letterbox(im, size)
        assert canvas.shape == (size, size, 3)
        sx, sy, x, y = transform
        transformed = boxes * [sx, sy, sx, sy] + [x, y, x, y]
        np.testing.assert_allclose(restore(transformed, transform, 1281, 719), boxes, atol=1e-4)


def test_merge_only_suppresses_predictions_from_other_tiles():
    predictions = [[5, 5, 20, 20, .93], [5, 5, 20, 20, .87], [5, 5, 20, 20, .7]]
    result = nms(predictions, .5, 300, [0, 0, 1])
    np.testing.assert_allclose(result[:, 4], [.93, .87])


def test_padded_edge_tile_rejects_centers_in_padding_and_adds_offset():
    runner = Runner.__new__(Runner)
    runner.size, runner.class_id = 640, 9
    runner.config = {"merge_iou": .5, "max_detections": 300}
    outputs = iter([
        np.empty((0, 6), dtype=np.float32),
        np.array([[10, 20, 25, 30, .65, 9], [70, 20, 90, 45, .9, 9]], dtype=np.float32),
    ])
    runner.raw = lambda _: next(outputs)
    result, metadata = runner.predict(np.zeros((80, 700, 3), dtype=np.uint8), {"stride": 640}, .1)
    assert metadata["tiles"] == 2
    assert len(result) == 1
    np.testing.assert_allclose(result[0], [650, 20, 665, 30, .65])
