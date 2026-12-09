from __future__ import annotations
import os
from pathlib import Path
import cv2
import numpy as np
from .common import digest, environment, write_json, read_json, read_records, manifest_path, image_path, object_digest
from .downloads import fetch, WEIGHTS_URL
from .geometry import letterbox, tensor, restore, starts, nms

CHECKPOINT_SHA256 = "65fa8332c38a7189597a268897bce6c1026f9499711b9761fb0c2c639b91d4d6"


def set_torch_options(torch, config):
    torch.set_num_threads(config["torch_cpu_threads"])
    torch.backends.cuda.matmul.allow_tf32 = config["use_tf32"]
    torch.backends.cudnn.allow_tf32 = config["use_tf32"]
    torch.backends.cudnn.benchmark = False


def export_models(config, cpu_test=False):
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    from ultralytics import YOLO
    set_torch_options(torch, config)
    if not cpu_test and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run rob535 doctor before exporting.")
    weights = fetch(WEIGHTS_URL, "models/yolov10s.pt")
    if digest(weights) != CHECKPOINT_SHA256:
        raise RuntimeError("Checkpoint does not match the verified YOLOv10-S artifact")
    target_device = "cpu" if cpu_test else "cuda:0"
    if Path("models/exports.json").exists():
        previous = read_json("models/exports.json")
        if (previous.get("runtime") != "torchscript" or previous.get("device") != target_device
            or previous.get("config_sha256") != object_digest(config)
            or previous["checkpoint_sha256"] != CHECKPOINT_SHA256):
            raise RuntimeError("Export runtime, device, or configuration changed. Preserve models/ and export in a fresh directory.")
        for entry in previous["exports"].values():
            if digest(entry["path"]) != entry["sha256"]:
                raise RuntimeError("An existing export changed. Preserve the old models and investigate.")
        print("All exports already exist and match recorded hashes.")
        return
    meta = {"checkpoint_url": WEIGHTS_URL, "checkpoint_sha256": CHECKPOINT_SHA256, "exports": {},
            "runtime": "torchscript", "device": target_device, "torch_version": str(torch.__version__),
            "config_sha256": object_digest(config), "precision": "FP32", "tf32": config["use_tf32"],
            "ultralytics_version": "8.3.161"}
    for size in [640, 960, 1280]:
        model = YOLO(str(weights))
        head = model.model.model[-1]
        if head.__class__.__name__ != "v10Detect" or not getattr(head, "end2end", False):
            raise RuntimeError("Expected YOLOv10 one-to-one deployment head")
        names = dict(model.names)
        classes = [int(k) for k, v in names.items() if v == "traffic light"]
        if len(classes) != 1:
            raise RuntimeError("Checkpoint lacks one unambiguous traffic-light class")
        meta["traffic_class"] = classes[0]
        meta["head_class"] = head.__class__.__name__
        target = Path("models") / f"yolov10s_{size}.torchscript"
        if target.exists():
            raise FileExistsError(f"{target} exists from a partial export. Move models/ aside and retry.")
        # Trace on the target device, because a traced operation can store a literal device.
        exported = model.export(format="torchscript", imgsz=size, batch=1, half=False,
                                optimize=False, nms=False, device="cpu" if cpu_test else 0)
        traced = torch.jit.load(str(exported), map_location=target_device).eval()
        frozen = torch.jit.freeze(traced, optimize_numerics=False)
        graph = str(frozen.inlined_graph)
        head_scope = f"model.{len(model.model.model) - 1}."
        if head_scope + "one2one_cv2" not in graph or head_scope + "one2one_cv3" not in graph:
            raise RuntimeError("The frozen graph does not contain the expected one-to-one weights")
        if any(head_scope + branch in graph for branch in ["cv2.", "cv3."]) or "torchvision::nms" in graph:
            raise RuntimeError("Export retained the one-to-many head or NMS; do not benchmark this graph")
        with torch.inference_mode():
            output = frozen(torch.zeros(1, 3, size, size, dtype=torch.float32, device=target_device))
        if output.shape != (1, 300, 6) or output.device != torch.device(target_device):
            raise RuntimeError("Export output has the wrong shape or device")
        torch.jit.save(frozen, str(target))
        Path(exported).unlink()
        meta["exports"][str(size)] = {"path": str(target), "sha256": digest(target), "input_size": size}
        print(f"Exported {target}")
    write_json("models/exports.json", meta)


class Runner:
    def __init__(self, size, config, cpu_test=False):
        import torch
        self.torch = torch
        self.config = config
        self.size = size
        self.meta = read_json("models/exports.json")
        self.device = torch.device("cpu" if cpu_test else "cuda:0")
        if self.meta.get("runtime") != "torchscript" or self.meta.get("device") != str(self.device):
            raise RuntimeError("Wrong export runtime or device. Export on the device used for this run.")
        if not cpu_test and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Run rob535 doctor.")
        if self.meta["config_sha256"] != object_digest(config):
            raise RuntimeError("Export configuration changed; restore the original configuration or re-export.")
        entry = self.meta["exports"][str(size)]
        if digest(entry["path"]) != entry["sha256"]:
            raise RuntimeError("Exported model bytes changed")
        self.class_id = self.meta["traffic_class"]
        set_torch_options(torch, config)
        self.script = torch.jit.load(entry["path"], map_location=self.device).eval()
        cv2.setNumThreads(config["opencv_threads"])

    def forward(self, batch):
        if batch.shape != (1, 3, self.size, self.size) or batch.dtype != np.float32:
            raise ValueError(f"Expected FP32 batch with shape (1,3,{self.size},{self.size})")
        with self.torch.inference_mode():
            output = self.script(self.torch.from_numpy(batch).to(self.device))
            if output.device != self.device or output.shape != (1, 300, 6):
                raise RuntimeError("Export returned the wrong output shape or device")
            return output

    def raw(self, batch):
        result = self.forward(batch).cpu().numpy()
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite model output")
        return result[0]

    def check_cuda_execution(self, batch):
        self.forward(batch)
        start = self.torch.cuda.Event(enable_timing=True)
        finish = self.torch.cuda.Event(enable_timing=True)
        start.record()
        output = self.forward(batch)
        finish.record()
        finish.synchronize()
        elapsed = float(start.elapsed_time(finish))
        if elapsed <= 0 or not output.is_cuda:
            raise RuntimeError("CUDA execution check failed")
        return {"output_device": str(output.device), "cuda_event_probe_ms": elapsed}

    def filter(self, output, confidence):
        keep = (np.rint(output[:, 5]).astype(int) == self.class_id) & (output[:, 4] >= confidence)
        return output[keep, :5].copy()

    def predict(self, image, setting, confidence):
        height, width = image.shape[:2]
        stride = setting["stride"]
        if stride is None:
            canvas, transform = letterbox(image, self.size)
            pred = self.filter(self.raw(tensor(canvas)), confidence)
            pred[:, :4] = restore(pred[:, :4], transform, width, height)
            pred = pred[(pred[:, 2] > pred[:, 0]) & (pred[:, 3] > pred[:, 1])]
            pred = pred[np.argsort(-pred[:, 4], kind="stable")]
            count = len(pred)
            return pred[:self.config["max_detections"]], {"tiles": 1, "cap_reached": count >= self.config["max_detections"]}
        gathered, sources = [], []
        tiles = 0
        for top in starts(height, self.size, stride):
            for left in starts(width, self.size, stride):
                crop = image[top:top + self.size, left:left + self.size]
                ch, cw = crop.shape[:2]
                canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
                canvas[:ch, :cw] = crop
                pred = self.filter(self.raw(tensor(canvas)), confidence)
                cx = (pred[:, 0] + pred[:, 2]) / 2
                cy = (pred[:, 1] + pred[:, 3]) / 2
                pred = pred[(cx >= 0) & (cx < cw) & (cy >= 0) & (cy < ch)]
                pred[:, [0, 2]] = np.clip(pred[:, [0, 2]], 0, cw) + left
                pred[:, [1, 3]] = np.clip(pred[:, [1, 3]], 0, ch) + top
                pred = pred[(pred[:, 2] > pred[:, 0]) & (pred[:, 3] > pred[:, 1])]
                gathered.append(pred)
                sources.extend([tiles] * len(pred))
                tiles += 1
        all_pred = np.concatenate(gathered).reshape(-1, 5)
        pred = nms(all_pred, self.config["merge_iou"], self.config["max_detections"], sources)
        return pred, {"tiles": tiles, "cap_reached": len(pred) >= self.config["max_detections"]}


def compare_outputs(reference, actual, confidence=0.05):
    reference = reference[reference[:, 4] >= confidence]
    actual = actual[actual[:, 4] >= confidence]
    if len(reference) != len(actual):
        raise AssertionError(f"Export parity count differs above {confidence}: {len(reference)} vs {len(actual)}")
    used = np.zeros(len(actual), dtype=bool)
    for row in reference:
        candidates = np.where((np.rint(actual[:, 5]) == round(float(row[5]))) & ~used)[0]
        if not len(candidates):
            raise AssertionError("Export parity class/box mismatch")
        distances = np.max(np.abs(actual[candidates, :4] - row[:4]), axis=1)
        j = candidates[int(np.argmin(distances))]
        if np.max(np.abs(actual[j, :4] - row[:4])) > 1.0 or abs(actual[j, 4] - row[4]) > 0.005:
            raise AssertionError("Export parity exceeds 1 input pixel / 0.005 confidence tolerance")
        used[j] = True
    return len(reference)


def validate_models(config, dataset="bosch", count=5, cpu_test=False):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    reference = YOLO("models/yolov10s.pt").model.float().eval()
    records = read_records(manifest_path(dataset, "dev"))[:count]
    checks = {}
    for size in [640, 960, 1280]:
        runner = Runner(size, config, cpu_test=cpu_test)
        n_boxes = 0
        for record in records:
            image = cv2.imread(str(image_path(record)))
            if image is None:
                raise ValueError(f"Cannot read {record['image']}")
            batch = tensor(letterbox(image, size)[0])
            with torch.inference_mode():
                ref = reference(torch.from_numpy(batch))[0][0].cpu().numpy()
            actual = runner.raw(batch)
            n_boxes += compare_outputs(ref, actual)
        if n_boxes == 0:
            raise RuntimeError("No reference boxes above 0.05 in parity images; increase --count for a meaningful check")
        check = {"images": len(records), "matched_boxes": n_boxes, "parity_passed": True}
        if not cpu_test:
            check.update(runner.check_cuda_execution(batch))
        checks[str(size)] = check
    target = "models/validation_cpu.json" if cpu_test else "models/validation_gpu.json"
    write_json(target, {"checks": checks, "exports_sha256": digest("models/exports.json"),
                        "config_sha256": object_digest(config), "environment": environment(), "cpu_test_only": cpu_test})
    print(f"Validation passed: {target}")


def require_gpu_validation(config):
    record = read_json("models/validation_gpu.json")
    if record["cpu_test_only"] or record["exports_sha256"] != digest("models/exports.json") or record["config_sha256"] != object_digest(config):
        raise RuntimeError("GPU validation is absent or stale. Run rob535 validate.")
    env = environment()
    if any(record["environment"][key] != env[key] for key in ["packages", "gpu", "power_profile"]):
        raise RuntimeError("GPU, power profile, or package versions changed since validation. Revalidate before running.")
