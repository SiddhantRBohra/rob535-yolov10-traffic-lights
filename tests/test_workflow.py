from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from rob535 import experiment
from rob535.cli import main
from rob535.common import read_json, save_records, write_json


def test_full_cli_workflow_with_synthetic_predictions(monkeypatch, tmp_path):
    """Exercise real orchestration and artifacts without claiming a GPU measurement."""
    config = read_json(Path(__file__).resolve().parents[1] / "configs/study.json")
    config.update(development_images=2, timing_repeats=2, warmup_images=1)
    monkeypatch.chdir(tmp_path)
    write_json("configs/study.json", config)
    write_json("models/exports.json", {"fixture": True})
    write_json("models/validation_gpu.json", {"fixture": "never use outside this test"})

    class FakeRunner:
        def __init__(self, *_):
            pass

        def predict(self, image, setting, confidence):
            objects = [[0, 0, 4, 4, .8]] if image[0, 0, 0] == 0 and confidence <= .8 else []
            return np.array(objects).reshape(-1, 5), {"tiles": 1, "cap_reached": False}

    monkeypatch.setattr(experiment, "Runner", FakeRunner)
    monkeypatch.setattr(experiment, "require_gpu_validation", lambda _: None)
    monkeypatch.setattr(experiment, "environment", lambda: {})
    monkeypatch.setattr(experiment, "command_output", lambda _: "")
    Path("data/raw").mkdir(parents=True)
    for dataset in ["bdd", "bosch"]:
        write_json(f"reports/{dataset}_data_audit.json", {"annotation_release": "synthetic"})
        for split in ["dev", "final"]:
            records = []
            for i in range(2):
                name = f"{dataset}_{split}_{i}.png"
                assert cv2.imwrite(f"data/raw/{name}", np.full((10, 10, 3), i, dtype=np.uint8))
                records.append({"id": name, "image": name, "width": 10, "height": 10,
                                "boxes": [[0, 0, 4, 4]] if i == 0 else [], "annotation_release": "synthetic"})
            save_records(f"data/manifests/{dataset}_{split}.jsonl", records)

    def run(*argv):
        monkeypatch.setattr("sys.argv", ["rob535", *argv])
        main()

    run("infer", "--split", "dev", "--limit", "1")
    run("infer", "--split", "dev")
    run("calibrate")
    run("infer", "--split", "final")
    run("evaluate")
    run("benchmark", "--limit", "1")
    run("benchmark")
    run("report", "--dataset", "bosch")
    assert len(pd.read_csv("reports/summary_bosch.csv")) == 5
    run("report")
    run("examples", "bdd", "--index", "0")
    results = pd.read_csv("reports/summary.csv")
    assert len(results) == 10
    assert results["small_recall"].eq(1).all()
    assert results["p95_ms"].gt(0).all()
    assert Path("reports/figures/recall_latency.pdf").stat().st_size > 1000
    assert Path("results/examples/bdd_final_00000.png").is_file()
