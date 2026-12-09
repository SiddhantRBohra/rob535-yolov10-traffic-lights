from __future__ import annotations
import csv
import json
import time
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from .common import (read_json, write_json, read_records, manifest_path, image_path, digest,
                     object_digest, protocol, verify_calibration, calibration_path, code_digest, environment, command_output)
from .model import Runner, require_gpu_validation
from .metrics import collect, ap101, operating_metrics, select_threshold


def signature(dataset, split, config, limit=0):
    return {"dataset": dataset, "split": split, "manifest_sha256": digest(manifest_path(dataset, split)),
            "config_sha256": object_digest(config), "exports_sha256": digest("models/exports.json"),
            "runtime_validation_sha256": digest("models/validation_gpu.json"),
            "code_sha256": code_digest(), "limit": limit}


def completed(meta_path, expected):
    if not meta_path.exists():
        return False
    meta = read_json(meta_path)
    if meta.get("signature") != expected:
        raise RuntimeError(f"Existing run belongs to a different protocol: {meta_path}. Preserve it and use a fresh results directory.")
    return meta.get("status") == "complete"


def read_image(record):
    image = cv2.imread(str(image_path(record)))
    if image is None or image.shape[:2] != (record["height"], record["width"]):
        raise RuntimeError(f"Cannot decode image or dimensions changed: {record['image']}")
    return image


def infer(config, datasets, settings, split, limit=0):
    require_gpu_validation(config)
    for dataset in datasets:
        calibration = verify_calibration(config, dataset) if split == "final" else None
        records = read_records(manifest_path(dataset, split))
        if limit:
            records = records[:limit]
        for name in settings:
            setting = config["settings"][name]
            root = Path("results/pilot" if limit else "results/accuracy") / split / dataset / name
            root.mkdir(parents=True, exist_ok=True)
            sig = {**signature(dataset, split, config, limit), "setting": name}
            if calibration is not None:
                sig["calibration_sha256"] = digest(calibration_path(dataset))
            meta_path = root / "metadata.json"
            if completed(meta_path, sig):
                print(f"Already complete: {root}")
                continue
            runner = Runner(setting["size"], config)
            meta = {"signature": sig, "status": "running", "mode": "accuracy_low_score_floor",
                    "n_images": len(records), "environment": environment()}
            write_json(meta_path, meta)
            partial = root / "predictions.jsonl.part"
            cap_hits = 0
            with partial.open("w") as stream:
                for record in tqdm(records, desc=f"{dataset} {split} {name}"):
                    pred, details = runner.predict(read_image(record), setting, config["score_floor"])
                    cap_hits += int(details["cap_reached"])
                    stream.write(json.dumps({"id": record["id"], "predictions": pred.tolist(), **details}, allow_nan=False) + "\n")
            partial.replace(root / "predictions.jsonl")
            meta.update(status="complete", prediction_sha256=digest(root / "predictions.jsonl"), cap_hit_images=cap_hits)
            write_json(meta_path, meta)
            if cap_hits:
                print(f"WARNING: {cap_hits} images reached max_detections; inspect before freezing the protocol.")


def load_predictions(dataset, split, setting, config):
    root = Path("results/accuracy") / split / dataset / setting
    expected = {**signature(dataset, split, config), "setting": setting}
    if split == "final":
        expected["calibration_sha256"] = digest(calibration_path(dataset))
    if not completed(root / "metadata.json", expected):
        raise RuntimeError(f"Incomplete accuracy run: {root}")
    meta = read_json(root / "metadata.json")
    if digest(root / "predictions.jsonl") != meta["prediction_sha256"]:
        raise RuntimeError(f"Prediction file changed: {root}")
    rows = read_records(root / "predictions.jsonl")
    return {r["id"]: r["predictions"] for r in rows}, meta


def calibrate(config, dataset):
    target = calibration_path(dataset)
    if target.exists():
        verify_calibration(config, dataset)
        print("Calibration already frozen; reuse it. Do not retune on final results.")
        return
    thresholds = {}
    records = read_records(manifest_path(dataset, "dev"))
    if len(records) != config["development_images"]:
        raise RuntimeError("Calibration requires the complete development manifest")
    for name in config["settings"]:
        predictions, meta = load_predictions(dataset, "dev", name, config)
        rows, n_gt, n_small = collect(records, predictions, config)
        if not n_small:
            raise ValueError("No small ground truths in development data")
        result = select_threshold(rows, n_gt, n_small, len(records), config["precision_target"])
        result["ap50"] = ap101(rows, n_gt)
        result["prediction_sha256"] = meta["prediction_sha256"]
        result["cap_hit_images"] = meta["cap_hit_images"]
        thresholds[name] = result
        print(dataset, name, result)
    write_json(target, {"dataset": dataset, "protocol_sha256": object_digest(protocol(config, dataset)), "thresholds": thresholds,
                        "fallback_policy": "F1 operating point reported as dev-infeasible if no threshold achieves target precision"})


def evaluate(config, dataset):
    import pandas as pd
    calibration = verify_calibration(config, dataset)
    output = []
    records = read_records(manifest_path(dataset, "final"))
    for name in config["settings"]:
        predictions, meta = load_predictions(dataset, "final", name, config)
        rows, n_gt, n_small = collect(records, predictions, config)
        selection = calibration["thresholds"][name]
        metrics = operating_metrics(rows, n_gt, n_small, len(records), selection["threshold"])
        output.append({"dataset": dataset, "setting": name, "n_images": len(records),
                       "annotation_release": records[0]["annotation_release"],
                       "n_gt": n_gt, "n_small_gt": n_small, "threshold": selection["threshold"],
                       "dev_feasible": selection["feasible"], "ap50": ap101(rows, n_gt), **metrics,
                       "heldout_precision_pass": metrics["precision"] is not None and metrics["precision"] >= config["precision_target"],
                       "cap_hit_images": meta["cap_hit_images"]})
    Path("reports").mkdir(exist_ok=True)
    accuracy_path = Path(f"reports/accuracy_{dataset}.csv")
    pd.DataFrame(output).to_csv(accuracy_path, index=False)
    write_json(f"reports/accuracy_{dataset}_provenance.json", {"protocol_sha256": calibration["protocol_sha256"],
               "calibration_sha256": digest(calibration_path(dataset)), "accuracy_sha256": digest(accuracy_path)})
    print(f"Wrote {accuracy_path}; metric values are fractions.")


def benchmark(config, datasets, limit=0):
    require_gpu_validation(config)
    calibrations = {dataset: verify_calibration(config, dataset) for dataset in datasets}
    names = list(config["settings"])
    for repeat in range(1, config["timing_repeats"] + 1):
        shift = (repeat - 1) % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            setting = config["settings"][name]
            runner = Runner(setting["size"], config)
            dataset_order = datasets if repeat % 2 else list(reversed(datasets))
            for dataset in dataset_order:
                records = read_records(manifest_path(dataset, "final"))
                if limit:
                    records = records[:limit]
                root = Path("results/timing_pilot" if limit else "results/timing") / dataset / name
                root.mkdir(parents=True, exist_ok=True)
                meta_path = root / f"repeat_{repeat}.json"
                sig = {**signature(dataset, "final", config, limit), "setting": name, "repeat": repeat,
                       "calibration_sha256": digest(calibration_path(dataset))}
                if completed(meta_path, sig):
                    print(f"Already complete: {meta_path}")
                    continue
                threshold = calibrations[dataset]["thresholds"][name]["threshold"]
                warm_images = [read_image(r) for r in records[:min(8, len(records))]]
                for i in range(config["warmup_images"]):
                    runner.predict(warm_images[i % len(warm_images)], setting, threshold)
                del warm_images
                meta = {"signature": sig, "status": "running", "n_images": len(records), "environment": environment(),
                        "threshold": threshold, "timer": "CPU image in memory through synchronous PyTorch CPU outputs and final merge; decode/read/write excluded"}
                write_json(meta_path, meta)
                partial = root / f"repeat_{repeat}.csv.part"
                with partial.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["image_id", "latency_ms", "tiles", "detections"])
                    for record in tqdm(records, desc=f"timing {repeat} {dataset} {name}"):
                        image = read_image(record)  # Excluded from the detector-pipeline timer.
                        start = time.perf_counter_ns()
                        pred, details = runner.predict(image, setting, threshold)
                        elapsed = (time.perf_counter_ns() - start) / 1_000_000
                        writer.writerow([record["id"], elapsed, details["tiles"], len(pred)])
                target = root / f"repeat_{repeat}.csv"
                partial.replace(target)
                meta.update(status="complete", csv_sha256=digest(target),
                            gpu_end=command_output(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,clocks.sm", "--format=csv,noheader"]))
                write_json(meta_path, meta)


def report(config, datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    frames = []
    dataset_records = {}
    for dataset in datasets:
        calibration = verify_calibration(config, dataset)
        path = Path(f"reports/accuracy_{dataset}.csv")
        provenance = read_json(f"reports/accuracy_{dataset}_provenance.json")
        if (provenance["protocol_sha256"] != calibration["protocol_sha256"] or
            provenance["accuracy_sha256"] != digest(path) or
            provenance["calibration_sha256"] != digest(calibration_path(dataset))):
            raise RuntimeError(f"Accuracy report is stale; rerun evaluate --dataset {dataset}")
        frames.append(pd.read_csv(path))
        dataset_records[dataset] = {"protocol_sha256": calibration["protocol_sha256"],
                                    "audit": read_json(f"reports/{dataset}_data_audit.json"),
                                    "thresholds": calibration["thresholds"]}
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) != len(datasets) * len(config["settings"]):
        raise RuntimeError("Expected one evaluation per dataset and setting")
    for i, row in frame.iterrows():
        ids = {r["id"] for r in read_records(manifest_path(row.dataset, "final"))}
        pooled, run_p95 = [], []
        for repeat in range(1, config["timing_repeats"] + 1):
            root = Path("results/timing") / row.dataset / row.setting
            expected = {**signature(row.dataset, "final", config), "setting": row.setting, "repeat": repeat,
                        "calibration_sha256": digest(calibration_path(row.dataset))}
            if not completed(root / f"repeat_{repeat}.json", expected):
                raise RuntimeError("Full timing repeat missing")
            meta = read_json(root / f"repeat_{repeat}.json")
            csv_path = root / f"repeat_{repeat}.csv"
            if digest(csv_path) != meta["csv_sha256"]:
                raise RuntimeError("Timing CSV changed")
            times = pd.read_csv(csv_path)
            if len(times) != len(ids) or set(times.image_id) != ids or not np.isfinite(times.latency_ms).all() or (times.latency_ms <= 0).any():
                raise ValueError("Incomplete or invalid timing data")
            pooled.extend(times.latency_ms)
            run_p95.append(float(np.percentile(times.latency_ms, 95)))
        frame.loc[i, "median_ms"] = np.median(pooled)
        frame.loc[i, "p95_ms"] = np.percentile(pooled, 95)
        frame.loc[i, "run_p95_min_ms"] = min(run_p95)
        frame.loc[i, "run_p95_max_ms"] = max(run_p95)
    frame["latency_pass"] = frame.p95_ms <= config["latency_target_ms"]
    frame["both_targets_pass"] = frame.heldout_precision_pass & frame.latency_pass
    frame["eligible_recommendation"] = frame.dev_feasible & frame.both_targets_pass
    suffix = "" if len(datasets) > 1 else f"_{datasets[0]}"
    frame.to_csv(f"reports/summary{suffix}.csv", index=False)
    write_json(f"reports/run_metadata{suffix}.json", {
        "model": read_json("models/exports.json"),
        "validation": read_json("models/validation_gpu.json"),
        "config": config,
        "datasets": dataset_records,
        "summary_sha256": digest(f"reports/summary{suffix}.csv"),
    })
    for dataset in datasets:
        eligible = frame.loc[(frame.dataset == dataset) & frame.eligible_recommendation]
        if eligible.empty:
            print(f"{dataset}: no setting satisfied all operating criteria")
        else:
            best = eligible.sort_values(["small_recall", "p95_ms"], ascending=[False, True]).iloc[0]
            print(f"{dataset}: {best.setting}, small recall {best.small_recall:.1%}, precision {best.precision:.1%}, p95 {best.p95_ms:.1f} ms")
    out = Path("reports/figures")
    out.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(config["settings"], ["#1f77b4", "#2ca02c", "#9467bd", "#e69500", "#d62728"]))
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), squeeze=False, constrained_layout=True)
    for ax, dataset in zip(axes[0], datasets):
        subset = frame[frame.dataset == dataset]
        for j, row in enumerate(subset.itertuples()):
            marker = "o" if row.heldout_precision_pass else "x"
            ax.scatter(row.p95_ms, row.small_recall * 100, color=colors[row.setting], marker=marker, s=80)
            ax.annotate(row.setting + ("*" if not row.dev_feasible else ""), (row.p95_ms, row.small_recall * 100), xytext=(5, 7 + j % 2 * 8), textcoords="offset points", fontsize=9)
        ax.axvline(config["latency_target_ms"], color="black", linestyle="--", linewidth=1)
        ax.set(xlabel="95th-percentile pipeline latency (ms/image)", ylabel="Small-light recall (%)", title=dataset.upper(), ylim=(0, 105))
        ax.grid(alpha=.2)
    fig.suptitle("Frozen YOLOv10-S: resolution and tiling\nCircle: precision ≥90%; cross: below target; *: development fallback", fontsize=12)
    fig.savefig(out / f"recall_latency{suffix}.png", dpi=220)
    fig.savefig(out / f"recall_latency{suffix}.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.5), squeeze=False, constrained_layout=True)
    for ax, dataset in zip(axes[0], datasets):
        subset = frame[frame.dataset == dataset]
        ax.bar(subset.setting, subset.small_recall * 100, color=[colors[s] for s in subset.setting])
        for j, row in enumerate(subset.itertuples()):
            label = f"P={row.precision:.1%}" if np.isfinite(row.precision) else "P=undefined"
            ax.text(j, row.small_recall * 100 + 2, label, ha="center", fontsize=9)
        ax.set(title=dataset.upper(), ylabel="Small-light recall (%)", ylim=(0, 110))
    fig.savefig(out / f"recall_by_setting{suffix}.png", dpi=220)
    fig.savefig(out / f"recall_by_setting{suffix}.pdf")
    plt.close(fig)
    print(f"Wrote reports/summary{suffix}.csv and four figure files.")


def examples(config, dataset, index=0, split="final"):
    calibration = verify_calibration(config, dataset)
    record = read_records(manifest_path(dataset, split))[index]
    source = read_image(record)
    panels = []
    for name in ["Ground truth"] + list(config["settings"]):
        im = source.copy()
        if name == "Ground truth":
            boxes = record["boxes"]
            color = (0, 255, 255)
        else:
            predictions, _ = load_predictions(dataset, split, name, config)
            threshold = calibration["thresholds"][name]["threshold"]
            boxes = [p[:4] for p in predictions[record["id"]] if p[4] >= threshold]
            color = (0, 255, 0)
        for box in boxes:
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(im, (0, 0), (im.shape[1], 45), (15, 15, 15), -1)
        cv2.putText(im, name, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        panels.append(im)
    montage = np.concatenate([np.concatenate(panels[k:k+2], axis=1) for k in [0,2,4]], axis=0)
    out = Path("results/examples")
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{dataset}_{split}_{index:05d}.png"), montage)
    write_json(out / f"{dataset}_{split}_{index:05d}.json", {"id": record["id"], "index": index,
               "selection": "user-selected manifest index, not aggregate performance evidence"})
