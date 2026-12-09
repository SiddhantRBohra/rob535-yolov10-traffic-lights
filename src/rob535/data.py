from __future__ import annotations
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import yaml
from .common import read_json, write_json, save_records, read_records, manifest_path, image_path, digest
from .downloads import data_key


class ImageIndex:
    def __init__(self, root):
        self.root = Path(root)
        self.by_suffix = defaultdict(list)
        for p in self.root.rglob("*"):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file():
                parts = p.relative_to(self.root).parts
                for depth in range(1, min(5, len(parts)) + 1):
                    self.by_suffix["/".join(parts[-depth:])].append(p)

    def resolve(self, name, minimum_depth=1):
        parts = Path(str(name).replace("\\", "/")).parts
        for depth in range(min(5, len(parts)), minimum_depth - 1, -1):
            matches = self.by_suffix.get("/".join(parts[-depth:]), [])
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous image path: {name}")
        raise FileNotFoundError(f"Image missing: {name}. Extraction may be incomplete.")


def unique_file(root, name):
    matches = list(Path(root).rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {name} under {root}; found {len(matches)}. See README.")
    return matches[0]


def bdd_rows(root, split, release):
    if release == "berkeley":
        labels = list(Path(root).rglob(f"100k/{split}/*.json"))
        if not labels:
            raise FileNotFoundError(f"No per-image Berkeley labels for {split} under {root}")
        def read_frames():
            for path in labels:
                item = read_json(path)
                if isinstance(item, dict) and "frames" in item:
                    frames = item["frames"]
                    if len(frames) != 1:
                        raise ValueError(f"Expected a single annotated frame in {path}")
                    yield {"labels": frames[0].get("objects", []),
                           "name": path.with_suffix(".jpg").name}
                else:
                    yield {**item, "name": path.with_suffix(".jpg").name}
        archive = Path("data/archives/bdd_berkeley/bdd100k_labels.zip")
        # Record the original annotation artifact in the run provenance.
        return read_frames(), archive
    path = unique_file(root, f"det_{split}.json")
    records = read_json(path)
    return (records["frames"] if isinstance(records, dict) else records), path


def load_labels(dataset, root, split, bdd_release="det20"):
    if dataset == "bdd":
        records, path = bdd_rows(root, split, bdd_release)
        parsed = []
        for row in records:
            boxes, attributes = [], []
            for label in row.get("labels") or []:
                if label.get("category", "").replace("_", " ").lower() != "traffic light":
                    continue
                box = label.get("box2d")
                if not box:
                    raise ValueError("A traffic-light annotation lacks box2d")
                attrs = label.get("attributes", {})
                if attrs.get("ignore") or label.get("ignore") or label.get("iscrowd"):
                    raise ValueError("Explicit ignore/crowd traffic-light annotation requires an evaluation policy; inspect before proceeding.")
                boxes.append([box[k] for k in ["x1", "y1", "x2", "y2"]])
                attributes.append(attrs)
            parsed.append({"name": row["name"], "boxes": boxes, "attributes": attributes})
    else:
        path = Path(root) / "labels" / f"{split}.yaml"
        records = yaml.safe_load(path.read_text())
        parsed = []
        for row in records:
            boxes, attributes = [], []
            for box in row.get("boxes", []):
                label = str(box["label"])
                if not (label.lower() == "off" or label.startswith(("Red", "Green", "Yellow"))):
                    raise ValueError(f"Unrecognized Bosch label: {label}")
                boxes.append([box[k] for k in ["x_min", "y_min", "x_max", "y_max"]])
                attributes.append({"label": label, "occluded": bool(box.get("occluded", False))})
            parsed.append({"name": row["path"], "boxes": boxes, "attributes": attributes})
    if len({r["name"] for r in parsed}) != len(parsed):
        raise ValueError(f"Repeated image names in {path}")
    return parsed, path


def prepare(dataset, config, bdd_release="det20"):
    key = data_key(dataset, bdd_release)
    root = Path("data/raw") / key
    index = ImageIndex(root)
    train, train_path = load_labels(dataset, root, "train", bdd_release)
    final, final_path = load_labels(dataset, root, "val" if dataset == "bdd" else "test", bdd_release)
    expected = 10000 if dataset == "bdd" else 8334
    if len(final) != expected:
        raise ValueError(f"Expected {expected} final records for {dataset}; got {len(final)}. Verify label release and complete extraction.")
    if len(train) < config["development_images"]:
        raise ValueError("Not enough training images for the proposed development split")
    def seeded_order(row):
        return hashlib.sha256(f'{config["seed"]}:{row["name"]}'.encode()).hexdigest()
    dev = sorted(train, key=seeded_order)[:config["development_images"]]
    counts = Counter()
    all_paths = {}
    summaries = {}
    for split, source in [("dev", dev), ("final", sorted(final, key=lambda r: r["name"]))]:
        converted = []
        for row in source:
            if dataset == "bdd":
                partition = "train" if split == "dev" else "val"
                path = index.resolve(f"{partition}/{row['name']}", minimum_depth=2)
            else:
                path = index.resolve(row["name"], minimum_depth=3)
            resolved = str(path.resolve())
            if resolved in all_paths:
                raise ValueError(f"Image repeated across manifests: {path}")
            all_paths[resolved] = split
            with Image.open(path) as im:
                width, height = im.size
            boxes, attributes = [], []
            for b, attrs in zip(row["boxes"], row["attributes"]):
                box = np.asarray(b, dtype=float)
                if not np.isfinite(box).all():
                    raise ValueError(f"Non-finite box in {path}")
                if box[0] > box[2] or box[1] > box[3]:
                    counts["swapped_box_coordinates"] += 1
                    box = np.r_[np.minimum(box[:2], box[2:]), np.maximum(box[:2], box[2:])]
                old = box.copy()
                # Bosch creators' reader clips to W-1/H-1. BDD uses continuous xyxy image edges.
                xmax, ymax = (width - 1, height - 1) if dataset == "bosch" else (width, height)
                box[[0, 2]] = np.clip(box[[0, 2]], 0, xmax)
                box[[1, 3]] = np.clip(box[[1, 3]], 0, ymax)
                counts["clipped_boxes"] += int(not np.array_equal(old, box))
                if box[2] <= box[0] or box[3] <= box[1]:
                    counts["zero_area_boxes_removed"] += 1
                    continue
                boxes.append(box.tolist())
                attributes.append(attrs)
            relative = path.relative_to(Path("data/raw")).as_posix()
            converted.append({"id": f"{dataset}:{row['name']}", "image": relative,
                              "width": width, "height": height, "boxes": boxes, "attributes": attributes,
                              "annotation_release": bdd_release if dataset == "bdd" else "bosch_bstld"})
        target = manifest_path(dataset, split)
        save_records(target, converted)
        summaries[split] = {"images": len(converted), "empty_images": sum(not r["boxes"] for r in converted),
                           "boxes": sum(len(r["boxes"]) for r in converted),
                           "small_boxes": sum((b[2]-b[0])*(b[3]-b[1]) < config["small_area_px2"] for r in converted for b in r["boxes"]),
                           "manifest_sha256": digest(target)}
    write_json(Path("reports") / f"{dataset}_data_audit.json", {"counts": dict(counts), "splits": summaries,
               "annotation_release": bdd_release if dataset == "bdd" else "bosch_bstld",
               "train_label_sha256": digest(train_path), "final_label_sha256": digest(final_path),
               "coordinate_policy": "continuous xyxy; no +1 area; include valid occluded/off lights; repaired/removed boxes counted"})
    print(dataset, summaries, dict(counts))


def audit(dataset, count, config):
    records = read_records(manifest_path(dataset, "dev"))
    out = Path("results/audit") / dataset
    out.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(records[:count]):
        im = cv2.imread(str(image_path(record)))
        if im is None:
            raise RuntimeError(f"Cannot decode {record['image']}")
        for box in record["boxes"]:
            small = (box[2]-box[0])*(box[3]-box[1]) < config["small_area_px2"]
            color = (0, 255, 255) if small else (0, 200, 0)
            x1, y1, x2, y2 = np.rint(box).astype(int)
            cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
        cv2.putText(im, f"{dataset} ground truth: yellow=small, green=other | {len(record['boxes'])} lights", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
        cv2.imwrite(str(out / f"{i:03d}.jpg"), im)
    print(f"Inspect {out} at full resolution before inference.")
