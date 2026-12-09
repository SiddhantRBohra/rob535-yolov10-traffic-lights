from pathlib import Path
import zipfile

import pytest

from rob535.common import write_json
from rob535.data import ImageIndex, load_labels
from rob535.downloads import extract, select_bdd_archives


def test_bdd_legacy_frame_objects_and_bosch_state_mapping(tmp_path):
    label = {"category": "traffic light", "attributes": {"trafficLightColor": "green"},
             "box2d": {"x1": 20, "y1": 30, "x2": 25, "y2": 37}}
    write_json(tmp_path / "bdd/100k/val/example.json", {"frames": [{"objects": [label]}]})
    rows, _ = load_labels("bdd", tmp_path / "bdd", "val", "berkeley")
    assert rows[0]["name"] == "example.jpg"
    assert rows[0]["boxes"] == [[20, 30, 25, 37]]
    root = tmp_path / "bosch"
    (root / "labels").mkdir(parents=True)
    (root / "labels/test.yaml").write_text('''- path: ./rgb/test/000.png
  boxes:
  - {label: RedLeft, x_min: 1, y_min: 2, x_max: 3, y_max: 8}
  - {label: "off", x_min: 4, y_min: 5, x_max: 6, y_max: 9}
''')
    rows, _ = load_labels("bosch", root, "test")
    assert [a["label"] for a in rows[0]["attributes"]] == ["RedLeft", "off"]


def test_split_resolution_refuses_same_filename_in_wrong_partition(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "train/example.jpg").touch()
    index = ImageIndex(tmp_path)
    assert index.resolve("train/example.jpg", minimum_depth=2).is_file()
    with pytest.raises(FileNotFoundError):
        index.resolve("val/example.jpg", minimum_depth=2)


def test_download_catalog_excludes_other_tasks_and_legacy_labels():
    links = ["100k_images_train.zip", "100k_images_val.zip", "bdd100k_det_20_labels_trainval.zip",
             "bdd100k_labels.zip", "10k_images.zip", "bdd100k_box_track_20_labels_trainval.zip"]
    html = "".join(f'<a href="{name}">{name}</a>' for name in links)
    assert [url.split("/")[-1] for url in select_bdd_archives(html)] == links[:3]


def test_extract_rejects_file_outside_destination(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    Path("data/archives/bdd").mkdir(parents=True)
    with zipfile.ZipFile("data/archives/bdd/invalid.zip", "w") as archive:
        archive.writestr("../../../out.txt", "invalid")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        extract("bdd")
