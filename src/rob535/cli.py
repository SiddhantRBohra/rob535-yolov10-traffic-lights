from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path
from .common import read_json, write_json, environment


def doctor():
    import torch
    info = environment()
    info["disk_free_gib"] = round(shutil.disk_usage(".").free / 2**30, 1)
    info["torch_cuda_build"] = torch.version.cuda
    info["torch_cuda_available"] = torch.cuda.is_available()
    print(json.dumps(info, indent=2))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check nvidia-smi and the cu128 PyTorch install; do not continue on CPU.")
    info["gpu_capability"] = list(torch.cuda.get_device_capability(0))
    info["torch_arch_list"] = torch.cuda.get_arch_list()
    # Exercise a real CUDA kernel, not just device discovery.
    with torch.inference_mode():
        x = torch.randn(1, 3, 64, 64, device="cuda")
        layer = torch.nn.Conv2d(3, 8, 3).cuda()
        result = layer(x)
        torch.cuda.synchronize()
        if not torch.isfinite(result).all().item():
            raise RuntimeError("Non-finite CUDA convolution smoke test")
    info["cuda_convolution_passed"] = True
    write_json("reports/environment.json", info)
    print("CUDA smoke test passed. Validate the exported detector after data preparation.")


def main():
    parser = argparse.ArgumentParser(description="ROB535 frozen YOLOv10-S study. Run from the repository root.")
    parser.add_argument("--config", default="configs/study.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    p = sub.add_parser("export")
    p.add_argument("--cpu-test", action="store_true", help="Export CPU graphs for verification only")
    for name in ["calibrate", "evaluate", "report", "benchmark"]:
        p = sub.add_parser(name)
        p.add_argument("--dataset", choices=["bdd", "bosch", "all"], default="all")
        if name == "benchmark":
            p.add_argument("--limit", type=int, default=0)
    for name in ["download", "extract", "prepare"]:
        p = sub.add_parser(name)
        p.add_argument("dataset", choices=["bdd", "bosch", "all"])
        p.add_argument("--bdd-release", choices=["det20", "berkeley"], default="det20")
    p = sub.add_parser("audit")
    p.add_argument("dataset", choices=["bdd", "bosch"])
    p.add_argument("--count", type=int, default=20)
    p = sub.add_parser("validate")
    p.add_argument("--dataset", choices=["bdd", "bosch"], default="bosch")
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--cpu-test", action="store_true", help="Export correctness only; cannot authorize study GPU runs")
    p = sub.add_parser("infer")
    p.add_argument("--dataset", choices=["bdd", "bosch", "all"], default="all")
    p.add_argument("--split", choices=["dev", "final"], required=True)
    p.add_argument("--settings", nargs="+")
    p.add_argument("--limit", type=int, default=0, help="Nonzero creates pilot-only outputs; never used for final metrics")
    p = sub.add_parser("examples")
    p.add_argument("dataset", choices=["bdd", "bosch"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--split", choices=["dev", "final"], default="final")
    args = parser.parse_args()
    if not Path(args.config).is_file():
        parser.error("Study config not found. cd into the repository root first.")
    config = read_json(args.config)
    for field in ["limit", "index", "count"]:
        if hasattr(args, field) and getattr(args, field) < (1 if field == "count" else 0):
            parser.error(f"--{field} must be nonnegative" if field != "count" else "--count must be positive")
    if args.command == "doctor":
        doctor()
    elif args.command in ["download", "extract", "prepare"]:
        from . import downloads, data
        datasets = ["bosch", "bdd"] if args.dataset == "all" else [args.dataset]
        for dataset in datasets:
            if args.command == "prepare":
                data.prepare(dataset, config, args.bdd_release)
            else:
                getattr(downloads, args.command)(dataset, args.bdd_release)
    elif args.command == "audit":
        from .data import audit
        audit(args.dataset, args.count, config)
    elif args.command == "export":
        from .model import export_models
        export_models(config, cpu_test=args.cpu_test)
    elif args.command == "validate":
        from .model import validate_models
        validate_models(config, args.dataset, args.count, args.cpu_test)
    else:
        from . import experiment
        datasets = ["bdd", "bosch"] if args.dataset == "all" else [args.dataset]
        if args.command == "infer":
            settings = args.settings or list(config["settings"])
            if len(settings) != len(set(settings)) or any(s not in config["settings"] for s in settings):
                parser.error("Use unique settings from F640 F960 F1280 T0 T20")
            experiment.infer(config, datasets, settings, args.split, args.limit)
        elif args.command == "benchmark":
            experiment.benchmark(config, datasets, args.limit)
        elif args.command == "report":
            experiment.report(config, datasets)
        elif args.command == "examples":
            experiment.examples(config, args.dataset, args.index, args.split)
        else:
            for dataset in datasets:
                getattr(experiment, args.command)(config, dataset)


if __name__ == "__main__":
    main()
