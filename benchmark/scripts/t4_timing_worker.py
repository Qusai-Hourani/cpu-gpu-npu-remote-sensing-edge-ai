"""Time one Gate 4 latency path or file-to-class model in a fresh process."""

import argparse
import ctypes as ct
import hashlib
import os
import random
import sys
import time
import traceback
from ctypes import wintypes
from itertools import product
from math import prod
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t1_prepare import INPUTS as T1_INPUTS, INPUT_SHAPE as T1_INPUT_SHAPE
from t1_worker import GPU_MODES, WARMUP_CALLS, cell_telemetry, set_affinity, timestamp, windows
from t2_worker import measure, write_csv
from t3_common import PIPELINE_PATHS, atomic_output, read_csv, save_csv
from t3_timing_worker import PIPELINE_WARMUP, SETTLE_CALLS
from t4_common import (CLASSES, DATASET, FOLD_SIZES, HEADER_BYTES, HEADER_MD5, KEY_FIELDS, MODELS,
                       RAW_SHAPE, TIFF_BYTES, FoldImages, data_path, model_folder, normalize_cube,
                       read_json, resize_cube, split_rows, stats_path)
from t4_pilot import validate_predictions
from t4_predict_worker import make_runner


FOLD = 1
FOLD_INPUTS = "all48"
BAND_INPUTS = ("bands48", "bands3")
PAUSES = (0, 5)
LATENCY_IMAGES = 50
RAW_VALUES = prod(RAW_SHAPE)
MAIN_CPUS = (1, 10, 12, 13, 22, 23)  # Performance cores that never had the GPU interrupts (t4_interrupt_probe).
PHASE_FIELDS = ("to_device_ms", "inference_ms", "output_ms")
LATENCY_FIELDS = ("inputs", "path", "session", "affinity", "gpu_mode", "model", "pair_order",
                  "cell_order", "pause_target_ms", "pause_actual_ms", "call_index", "latency_ms",
                  *PHASE_FIELDS, "timestamp", "cell_telemetry", "accuracy_failure")
PIPELINE_KEYS = (*KEY_FIELDS, "session", "gpu_mode", "test_position", "relative_path", "group", "true_class")
PIPELINE_FIELDS = (*PIPELINE_KEYS, "predicted_class", "decode_ms", "prepare_ms", *PHASE_FIELDS,
                   "total_ms", "cpu_start", "cpu_end", "interrupt_cpu", "interrupt_percent",
                   "main_cpus_interrupt_percent", "accuracy_failure")
MISMATCH_FIELDS = (*PIPELINE_KEYS, "reference_path", "expected_class", "predicted_class", "severity")


def set_high_priority():
    """High priority class and no Windows power throttling, for every path. See t4_gpu_probe."""
    class Throttling(ct.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    kernel = windows()
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetPriorityClass.argtypes = (wintypes.HANDLE,)
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, ct.c_int, ct.c_void_p, wintypes.DWORD)
    process = kernel.GetCurrentProcess()
    state = Throttling(1, 1, 0)
    if (not kernel.SetPriorityClass(process, 0x80)
            or not kernel.SetProcessInformation(process, 4, ct.byref(state), ct.sizeof(state))):
        raise ct.WinError(ct.get_last_error())
    if kernel.GetPriorityClass(process) != 0x80:
        raise RuntimeError("Windows did not keep the high priority class")


def limit_main_thread():
    """Keep the main thread on MAIN_CPUS, for every stage C path. All other threads stay free.

    The CPU that handles the GPU's interrupts (0 or 11, it changes) launches GPU work 2.4 times slower.
    """
    kernel = windows()
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetThreadAffinityMask.argtypes = (wintypes.HANDLE, ct.c_size_t)
    kernel.SetThreadAffinityMask.restype = ct.c_size_t
    kernel.GetCurrentProcessorNumber.restype = wintypes.DWORD
    if not kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), sum(1 << cpu for cpu in MAIN_CPUS)):
        raise ct.WinError(ct.get_last_error())
    return kernel.GetCurrentProcessorNumber


def interrupt_shares(before, after, wall_ms):
    """Percent of the time that each CPU spent on interrupts and DPCs."""
    from t4_interrupt_probe import TIMES, change

    delta = change(before, after)
    return 100 * (delta[:, TIMES.index("dpc_ms")] + delta[:, TIMES.index("interrupt_ms")]) / wall_ms


def accuracy_failure(path, model):
    if (path, model) == ("ort_ov_npu_int8", "shufflenet_v2_x1_0"):
        return "Single-class predictions in stage A. Exclude from NPU INT8 averages."
    return ""


def timing_runner(path, inputs, model):
    if inputs == "bands3":
        return t3_inference.make_runner(path, "EuroSAT", model)
    if path != "torch_cpu":
        return make_runner(FOLD, FOLD_INPUTS, model, path)

    from t4_model import load_checkpoint
    from benchmark_train_gpu_v4_convergence_resisc45 import configure_torch, set_seed
    from t0_idle_gap import SEED

    set_seed(SEED)
    configure_torch()
    checkpoint = load_checkpoint(model, model_folder(FOLD, FOLD_INPUTS, model) / "checkpoint.pth")
    with patch.object(t3_inference, "make_torch_model", return_value=checkpoint):
        return t3_inference.make_runner(path, DATASET, model)


def latency_model(args, inputs, model, batches, pair_order, pauses):
    runner = timing_runner(args.path, inputs, model)
    now = time.perf_counter
    phases = (None, None, None)

    def run(index):
        nonlocal phases
        batch = batches[index % len(batches)]
        start = now()
        if runner.to_device is None:
            host = runner.logits(batch)
            end = now()
        else:
            device = runner.to_device(batch)
            ready = now()
            output = runner.infer(device)
            inferred = now()
            host = runner.to_host(output)
            end = now()
            phases = ((ready - start) * 1000, (inferred - ready) * 1000, (end - inferred) * 1000)
        del host
        return (end - start) * 1000, None, None, end

    labels = dict(inputs=inputs, path=args.path, model=model, session=args.session, affinity="default",
                  gpu_mode=args.gpu_mode, pair_order=pair_order, accuracy_failure=accuracy_failure(args.path, model))
    results = []
    with runner.context:
        for index in range(WARMUP_CALLS):
            run(index)
        for cell_order, pause in enumerate(pauses, start=1):
            samples = []
            rows = measure(run, pause, args.calls, warmup=SETTLE_CALLS[pause],
                           collect=lambda _: samples.append((*phases, timestamp())))
            rows[0]["cell_telemetry"] = cell_telemetry()
            for row, (to_device, inference, output, stamp) in zip(rows, samples):
                results.append(dict(**labels, **row, cell_order=cell_order, pause_target_ms=pause,
                                    to_device_ms=to_device, inference_ms=inference, output_ms=output,
                                    timestamp=stamp))
    return results


def latency(args):
    set_affinity("default")
    rgb = np.load(T1_INPUTS, mmap_mode="r", allow_pickle=False)
    if rgb.shape != T1_INPUT_SHAPE or rgb.dtype != np.float32:
        raise ValueError(f"Unexpected T1 inputs: {rgb.shape}, {rgb.dtype}")
    hyperspectral = FoldImages(FOLD, FOLD_INPUTS, "test")
    batches = {
        "bands48": [np.ascontiguousarray(hyperspectral.image(i)[None], dtype=np.float32)
                    for i in range(LATENCY_IMAGES)],
        "bands3": [np.array(image[None], dtype=np.float32, order="C", copy=True)
                   for image in rgb[:LATENCY_IMAGES]],
    }
    del rgb, hyperspectral
    t3_inference.setup_backend(args.path)
    rng = random.Random(args.session)
    pairs = list(product(BAND_INPUTS, args.models))
    rng.shuffle(pairs)
    failed = False
    for pair_order, (inputs, model) in enumerate(pairs, start=1):
        pauses = list(PAUSES)
        rng.shuffle(pauses)
        output = args.output / inputs / f"{model}.csv"
        if output.is_file():
            continue
        try:
            rows = latency_model(args, inputs, model, batches[inputs], pair_order, pauses)
            save_csv(output, LATENCY_FIELDS, rows)
        except Exception:
            print(f"Latency failed for {inputs}/{model}/{args.path}", file=sys.stderr, flush=True)
            traceback.print_exc()
            failed = True
    return int(failed)


def checked_tiff(row):
    path = data_path(row["relative_path"])
    encoded = path.read_bytes()
    if len(encoded) != TIFF_BYTES:
        raise ValueError(f"{path}: expected {TIFF_BYTES} bytes, found {len(encoded)}")
    header = memoryview(encoded)[:HEADER_BYTES]
    digest = hashlib.md5(header, usedforsecurity=False).hexdigest()
    if digest != HEADER_MD5:
        raise ValueError(f"{path}: expected TIFF header MD5 {HEADER_MD5}, got {digest}")
    return encoded


def pipeline_call(runner, encoded, mean, std):
    now = time.perf_counter
    start = now()
    cube = np.frombuffer(encoded, dtype="<i2", count=RAW_VALUES, offset=HEADER_BYTES).reshape(RAW_SHAPE)
    decoded = now()
    batch = normalize_cube(resize_cube(cube), mean, std)[None]
    prepared = now()
    if runner.to_device is not None:
        batch = runner.to_device(batch)
        ready = now()
    else:
        ready = prepared
    output = runner.infer(batch)  # Ordinary ORT calls return host arrays.
    inferred = now()
    logits = runner.to_host(output)
    predicted = int(logits[0].argmax())
    end = now()

    if logits.shape != (1, len(CLASSES)):
        raise ValueError(f"Unexpected pipeline logits shape: {logits.shape}")
    if not np.isfinite(logits).all():
        predicted = -1  # The same class sentinel as stage A.
    return dict(predicted_class=predicted, decode_ms=(decoded - start) * 1000,
                prepare_ms=(prepared - decoded) * 1000,
                to_device_ms=(ready - prepared) * 1000 if runner.to_device is not None else None,
                inference_ms=(inferred - ready) * 1000, output_ms=(end - inferred) * 1000,
                total_ms=(end - start) * 1000)


def pipeline(args):
    test = split_rows(FOLD, "test")
    reference_path = "torch_cuda" if args.path == "torch_cpu" else args.path
    reference = read_csv(args.reference)
    validate_predictions(reference, test, (str(FOLD), FOLD_INPUTS, args.model, reference_path))
    encoded = [checked_tiff(row) for row in test[:max(PIPELINE_WARMUP, args.calls)]]
    stats = read_json(stats_path(FOLD))
    mean, std = (np.asarray(stats[field], dtype=np.float32) for field in ("mean", "std"))
    if (stats["fold"] != FOLD or stats["training_images"] != FOLD_SIZES[FOLD - 1][0]
            or mean.shape != (RAW_SHAPE[0],) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError(f"Invalid band statistics in {stats_path(FOLD)}")
    t3_inference.setup_backend(args.path)
    runner = timing_runner(args.path, "bands48", args.model)
    labels = dict(fold=FOLD, inputs=FOLD_INPUTS, model=args.model, path=args.path,
                  session=args.session, gpu_mode=args.gpu_mode)
    failure = accuracy_failure(args.path, args.model)
    severity = "warning" if args.path == "torch_cpu" else "failure"
    timings, mismatches = [], []
    from t4_interrupt_probe import counter_reader  # It imports this file, so not at the top.

    read_counters = counter_reader(os.cpu_count())
    current_cpu = limit_main_thread()  # After loading, so that the thread pools are created as before.
    with runner.context:
        for image in encoded[:PIPELINE_WARMUP]:
            pipeline_call(runner, image, mean, std)
        before, begin = read_counters(), time.perf_counter()
        for position, image in enumerate(encoded[:args.calls]):
            cpu_start = current_cpu()
            sample = pipeline_call(runner, image, mean, std)
            sample.update(cpu_start=cpu_start, cpu_end=current_cpu())
            row = test[position]
            key = dict(**labels, test_position=position, relative_path=row["relative_path"],
                       group=row["group"], true_class=row["class_index"])
            timings.append(dict(**key, **sample, accuracy_failure=failure))
            expected = int(reference[position]["predicted_class"])
            if sample["predicted_class"] != expected:
                mismatches.append(dict(**key, reference_path=reference_path, expected_class=expected,
                                       predicted_class=sample["predicted_class"], severity=severity))

        shares = interrupt_shares(before, read_counters(), (time.perf_counter() - begin) * 1000)
    for row in timings:
        row.update(interrupt_cpu=int(shares.argmax()), interrupt_percent=float(shares.max()),
                   main_cpus_interrupt_percent=float(shares[list(MAIN_CPUS)].max()))

    with atomic_output(args.output) as temporary:
        temporary.mkdir()
        write_csv(temporary / "timings.csv", PIPELINE_FIELDS, timings)
        write_csv(temporary / "mismatches.csv", MISMATCH_FIELDS, mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("B", "C"), required=True)
    parser.add_argument("--path", choices=PIPELINE_PATHS, required=True)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--calls", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not 1 <= args.calls <= 200 or args.session < 1:
        parser.error("Calls must be in [1, 200] and the session must be positive")
    if args.stage == "B":
        if not args.models:
            parser.error("Stage B requires --models")
        set_high_priority()
        return latency(args)
    if not (args.model and args.reference):
        parser.error("Stage C requires --model and --reference")
    set_high_priority()
    pipeline(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
