"""Measure batch-one accelerator latency under controlled inter-call gaps."""

import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import cycle, islice
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmark" / "results_new"
MODELS = ("mobilenet_v2", "resnet18", "repvit_m0_9", "convnext_tiny")
DATASETS = ("EuroSAT", "AID")
SEED = 42
WARMUP_CALLS = 20
CELL_FIELDS = ("block", "model_dataset", "image_dataset", "gap_type", "gap_target_ms")
GROUP_FIELDS = ("backend", "model", *CELL_FIELDS)
ROW_FIELDS = (
    "backend", "round", "cell_order", "block", "model", "model_dataset",
    "image_dataset", "gap_type", "gap_target_ms", "gap_actual_ms", "call_index",
    "latency_ms", "timestamp",
)
SUMMARY_FIELDS = (
    *GROUP_FIELDS, "median_of_round_medians_ms", "min_round_median_ms",
    "max_round_median_ms", "p95_latency_ms", "median_gap_actual_ms",
)


@dataclass(frozen=True)
class Cell:
    block: str
    model_dataset: str
    image_dataset: str
    gap_type: str
    gap_target_ms: int | None = None


CELLS = (
    *(Cell("A", model, images, "live") for model in DATASETS for images in DATASETS),
    *(Cell("B", "EuroSAT", "EuroSAT", "busy", ms) for ms in (0, 1, 2, 5, 10, 20)),
    *(Cell("C", "EuroSAT", "EuroSAT", "sleep", ms) for ms in (5, 10, 20)),
)


def setup_openvino_dlls_windows() -> None:
    if sys.platform != "win32":
        return

    try:
        from openvino.utils import add_openvino_libs_to_path
        add_openvino_libs_to_path()
        print("[INFO] openvino.utils.add_openvino_libs_to_path() succeeded.")
    except Exception as exc:
        print(f"[WARN] add_openvino_libs_to_path() not available or failed: {exc}")

    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "libs",
        Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "runtime" / "libs",
        Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "runtime" / "bin",
        Path(sys.prefix) / "Lib" / "site-packages" / "openvino" / "bin",
    ]

    for p in candidates:
        if p.exists():
            try:
                os.add_dll_directory(str(p))
                print(f"[INFO] Added OpenVINO DLL directory: {p}")
            except Exception as exc:
                print(f"[WARN] Could not add DLL directory {p}: {exc}")


def make_npu_runner(path):
    import onnxruntime as ort

    provider = "OpenVINOExecutionProvider"
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} is not available. Available providers: {available}")
    options = ort.SessionOptions()
    options.enable_profiling = False
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=[provider],
        provider_options=[{"device_type": "NPU"}],
    )
    session.disable_fallback()
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(f"{provider} is not the first active provider: {active}")
    input_name = session.get_inputs()[0].name

    def run(images, timed):
        feed = {input_name: images.numpy().astype("float32", copy=False)}
        if timed:
            start = time.perf_counter()
            session.run(None, feed)
            return start, time.perf_counter()
        session.run(None, feed)
        return None, time.perf_counter()

    return run


def make_gpu_runner(training, model_name, class_count, path):
    import torch

    # The strict checkpoint load supplies all weights, so skip pretrained downloads.
    if model_name == "repvit_m0_9" and training.HAS_TIMM:
        create_timm_model = training.timm.create_model

        def create_without_pretrained(*args, **kwargs):
            kwargs["pretrained"] = False
            return create_timm_model(*args, **kwargs)

        with patch.object(training.timm, "create_model", create_without_pretrained):
            model = training.create_model(model_name, class_count)
    else:
        with patch.object(training, "weights_or_none", return_value=None):
            model = training.create_model(model_name, class_count)

    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.cuda().eval()

    def run(images, timed):
        images = images.to("cuda", non_blocking=True)
        torch.cuda.synchronize()
        if timed:
            start = time.perf_counter()
            _ = model(images)
            torch.cuda.synchronize()
            return start, time.perf_counter()
        _ = model(images)
        torch.cuda.synchronize()
        return None, time.perf_counter()

    return run


def make_test_loader(dataset_name):
    import torch
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    data_root = ROOT / "data"
    if dataset_name == "EuroSAT":
        base = datasets.EuroSAT(root=str(data_root), transform=transform, download=False)
    else:
        base = datasets.ImageFolder(root=str(data_root / "AID"), transform=transform)
    total = len(base)
    train_size = int(0.8 * total)
    val_size = int(0.1 * total)
    _, _, test_set = random_split(
        base, [train_size, val_size, total - train_size - val_size],
        generator=torch.Generator().manual_seed(SEED),
    )
    return DataLoader(test_set, batch_size=1, shuffle=False, num_workers=0, pin_memory=False), len(base.classes)


def wait_for_gap(cell, previous_end):
    if cell.gap_type == "busy":
        deadline = previous_end + cell.gap_target_ms / 1000
        while time.perf_counter() < deadline:
            pass
    elif cell.gap_type == "sleep":
        time.sleep(cell.gap_target_ms / 1000)


def measure_cell(cell, run, loader, preloaded, calls):
    if cell.gap_type == "live":
        warmup = (images for images, _ in islice(loader, WARMUP_CALLS))
        batches = (images for images, _ in islice(loader, calls))
    else:
        warmup = islice(cycle(preloaded), WARMUP_CALLS)
        batches = iter(preloaded)

    _, previous_end = run(next(warmup), timed=False)
    for images in warmup:
        wait_for_gap(cell, previous_end)
        _, previous_end = run(images, timed=False)

    rows = []
    for index, images in enumerate(batches, start=1):
        wait_for_gap(cell, previous_end)
        start, end = run(images, timed=True)
        rows.append({
            "call_index": index,
            "gap_actual_ms": (start - previous_end) * 1000,
            "latency_ms": (end - start) * 1000,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        previous_end = end
    return rows


def summarize(groups):
    import numpy as np

    for key, rounds in groups.items():
        round_medians = [np.median([row["latency_ms"] for row in rows]) for rows in rounds]
        yield {
            **dict(zip(GROUP_FIELDS, key)),
            "median_of_round_medians_ms": np.median(round_medians),
            "min_round_median_ms": min(round_medians),
            "max_round_median_ms": max(round_medians),
            "p95_latency_ms": np.percentile(
                [row["latency_ms"] for rows in rounds for row in rows], 95
            ),
            "median_gap_actual_ms": np.median(
                [row["gap_actual_ms"] for rows in rounds for row in rows]
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("npu", "gpu"), required=True)
    parser.add_argument("--calls", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    calls, rounds = (20, 1) if args.quick else (args.calls, args.rounds)
    models = MODELS[:1] if args.quick else MODELS
    if calls < 1 or rounds < 1:
        parser.error("--calls and --rounds must be positive")
    output = args.output_csv.resolve()
    summary = output.with_name(f"{output.stem}_summary.csv")
    for path in (output, summary):
        if not path.is_relative_to(RESULTS.resolve()):
            parser.error(f"Output must be inside {RESULTS}: {path}")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    # Import submitted code without writing bytecode outside benchmark.
    sys.dont_write_bytecode = True
    if args.backend == "npu":
        import openvino
        setup_openvino_dlls_windows()
        import onnxruntime

    import torch

    if args.backend == "gpu":
        sys.path.insert(0, str(ROOT / "main_scripts"))
        import benchmark_train_gpu_v4_convergence_resisc45 as training

        training.set_seed(SEED)
        training.configure_torch()

    data = {dataset: make_test_loader(dataset) for dataset in DATASETS}
    for dataset, (loader, _) in data.items():
        if max(calls, WARMUP_CALLS) > len(loader):
            parser.error(f"{dataset} has only {len(loader)} test images")
    preloaded = [images for images, _ in islice(data["EuroSAT"][0], calls)]

    output.parent.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    rng = random.Random(SEED)
    with output.open("x", newline="", encoding="utf-8") as raw, torch.no_grad():
        writer = csv.DictWriter(raw, fieldnames=ROW_FIELDS)
        writer.writeheader()
        raw.flush()
        for model in models:
            runners = {}
            for dataset, (_, class_count) in data.items():
                filename = f"{model}_{dataset.lower()}_converged"
                if args.backend == "npu":
                    path = ROOT / "onnx_models_converged_3datasets" / f"{filename}.onnx"
                    runners[dataset] = make_npu_runner(path)
                else:
                    path = ROOT / "models_converged" / f"{filename}.pth"
                    runners[dataset] = make_gpu_runner(training, model, class_count, path)

            for round_index in range(1, rounds + 1):
                cells = list(CELLS)
                rng.shuffle(cells)
                for order, cell in enumerate(cells, start=1):
                    rows = measure_cell(
                        cell, runners[cell.model_dataset], data[cell.image_dataset][0],
                        preloaded, calls,
                    )
                    labels = {"backend": args.backend, "model": model, **vars(cell)}
                    writer.writerows(
                        {**labels, "round": round_index, "cell_order": order, **row}
                        for row in rows
                    )
                    raw.flush()
                    groups[tuple(labels[field] for field in GROUP_FIELDS)].append(rows)

    with summary.open("x", newline="", encoding="utf-8") as result:
        writer = csv.DictWriter(result, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summarize(groups))


if __name__ == "__main__":
    main()
