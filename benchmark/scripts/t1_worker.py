"""Run one T1 path in one fresh process."""

import argparse
import csv
import ctypes as ct
import json
import random
import subprocess
import sys
import time
from contextlib import nullcontext
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True

from t0_idle_gap import Cell, RESULTS, ROOT, SEED, WARMUP_CALLS, setup_openvino_dlls_windows, wait_for_gap
from t1_prepare import INPUTS, INPUT_SHAPE


MODELS = (
    "convnext_tiny", "efficientnet_b0", "efficientnet_v2_s", "mambaout_kobe",
    "mobilenet_v2", "mobilenet_v3_large", "mobilenet_v3_small", "repvit_m0_9",
    "resnet18", "shufflenet_v2_x1_0", "shvit_s4", "starnet_s4",
)
PATHS = (
    "torch_cpu", "torch_cuda", "torch_cuda_fp16", "ort_ov_npu",
    "ort_ov_cpu", "ort_cuda", "ort_cuda_iobind",
)
AFFINITIES = ("default", "pcore", "ecore")
GPU_MODES = ("optimus", "dgpu")
PAUSES = (0, 5, 20)
FIELDS = (
    "path", "session", "affinity", "gpu_mode", "model", "cell_order",
    "pause_target_ms", "pause_actual_ms", "call_index", "latency_ms",
    "h2d_ms", "d2h_ms", "timestamp", "cell_telemetry",
)


def windows():
    return ct.WinDLL("kernel32", use_last_error=True)


def set_affinity(affinity):
    kernel = windows()
    query = kernel.GetLogicalProcessorInformationEx
    query.argtypes = (ct.c_int, ct.c_void_p, ct.POINTER(wintypes.DWORD))
    query.restype = wintypes.BOOL

    class GroupAffinity(ct.Structure):
        _fields_ = [
            ("mask", ct.c_size_t), ("group", wintypes.WORD),
            ("reserved", wintypes.WORD * 3),
        ]

    class Core(ct.Structure):
        _fields_ = [
            ("relationship", ct.c_int), ("size", wintypes.DWORD),
            ("flags", wintypes.BYTE), ("efficiency", wintypes.BYTE),
            ("reserved", wintypes.BYTE * 20), ("group_count", wintypes.WORD),
            ("group", GroupAffinity),
        ]

    size = wintypes.DWORD()
    if query(0, None, ct.byref(size)) or ct.get_last_error() != 122:
        raise ct.WinError(ct.get_last_error())
    buffer = ct.create_string_buffer(size.value)
    if not query(0, buffer, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())

    cores = {}
    offset = 0
    while offset < size.value:
        core = Core.from_buffer_copy(buffer, offset)
        if core.group_count != 1 or core.size < ct.sizeof(Core):
            raise RuntimeError("Unexpected Windows processor-core record")
        logical = [bit for bit in range(ct.sizeof(ct.c_size_t) * 8) if core.group.mask & (1 << bit)]
        cores.setdefault(core.efficiency, []).append((core.group.group, logical))
        offset += core.size

    print(f"Windows CPU cores by EfficiencyClass (group, logical CPUs): {cores}", flush=True)
    if affinity == "default":
        return
    if len(cores) < 2:
        raise RuntimeError(f"{affinity} requires distinct Windows EfficiencyClass values")
    if {group for entries in cores.values() for group, _ in entries} != {0}:
        raise RuntimeError("T1 affinity requires a single Windows processor group")
    selected = max(cores) if affinity == "pcore" else min(cores)
    mask = sum(1 << cpu for _, logical in cores[selected] for cpu in logical)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ct.c_size_t)
    kernel.SetProcessAffinityMask.restype = wintypes.BOOL
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask):
        raise ct.WinError(ct.get_last_error())
    print(f"Applied {affinity} to logical CPUs {sorted(cpu for _, cpus in cores[selected] for cpu in cpus)}",
          flush=True)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def run_command(command, timeout=30):
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def optional_command(command):
    try:
        result = run_command(command)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}
    if result.returncode:
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    return result.stdout.strip()


def nvidia_smi(fields, csv_format="csv"):
    return optional_command(["nvidia-smi", f"--query-gpu={fields}", f"--format={csv_format}"])


def cpu_clocks():
    # ProcessorInformation returns one PROCESSOR_POWER_INFORMATION entry per CPU.
    class ProcessorPower(ct.Structure):
        _fields_ = [(name, wintypes.ULONG) for name in (
            "number", "max_mhz", "current_mhz", "mhz_limit", "max_idle_state", "current_idle_state",
        )]

    kernel = windows()
    kernel.GetActiveProcessorCount.argtypes = (wintypes.WORD,)
    kernel.GetActiveProcessorCount.restype = wintypes.DWORD
    count = kernel.GetActiveProcessorCount(0xffff)
    records = (ProcessorPower * count)()
    query = ct.WinDLL("powrprof").CallNtPowerInformation
    query.argtypes = (ct.c_int, ct.c_void_p, wintypes.ULONG, ct.c_void_p, wintypes.ULONG)
    query.restype = wintypes.LONG
    status = query(11, None, 0, records, ct.sizeof(records))
    if status:
        return {"ntstatus": f"0x{status & 0xffffffff:08x}"}
    return {entry.number: entry.current_mhz for entry in records}


def cell_telemetry():
    return json.dumps({
        "timestamp": timestamp(),
        "cpu_clock_mhz": cpu_clocks(),
        "nvidia_smi": nvidia_smi("clocks.current.graphics,power.draw,temperature.gpu,pstate"),
    })


def make_torch_runner(path, model_name, images):
    import torch

    sys.path.insert(0, str(ROOT / "main_scripts"))
    import benchmark_train_gpu_v4_convergence_resisc45 as training

    training.set_seed(SEED)
    training.configure_torch()
    # As in T0, instantiate without pretrained downloads before loading the checkpoint.
    with patch.object(training, "weights_or_none", return_value=None):
        if training.HAS_TIMM:
            create_model = training.timm.create_model

            def create_without_pretrained(*args, **kwargs):
                kwargs["pretrained"] = False
                return create_model(*args, **kwargs)

            with patch.object(training.timm, "create_model", create_without_pretrained):
                model = training.create_model(model_name, 10)
        else:
            model = training.create_model(model_name, 10)
    checkpoint = ROOT / "models_converged" / f"{model_name}_eurosat_converged.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    batches = torch.from_numpy(images).split(1)
    if path == "torch_cpu":
        def run(index):
            batch = batches[index]
            start = time.perf_counter()
            output = model(batch)
            end = time.perf_counter()
            return (end - start) * 1000, None, None, end

        return run, torch.no_grad()

    model.cuda()
    if path == "torch_cuda_fp16":
        model.half()
        batches = tuple(batch.half() for batch in batches)
    sync = torch.cuda.synchronize

    def run(index):
        batch = batches[index]
        copy_start = time.perf_counter()
        batch = batch.to("cuda", non_blocking=True)
        sync()
        start = time.perf_counter()
        output = model(batch)
        sync()
        inference_end = time.perf_counter()
        host_output = output.to("cpu", non_blocking=True)
        sync()
        end = time.perf_counter()
        return (inference_end - start) * 1000, (start - copy_start) * 1000, (end - inference_end) * 1000, end

    return run, torch.no_grad()


def make_ort_runner(path, model_name, images):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_profiling = False
    if path.startswith("ort_ov_"):
        provider = "OpenVINOExecutionProvider"
        device = "NPU" if path == "ort_ov_npu" else "CPU"
        providers = [(provider, {"device_type": device})]
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    else:
        provider = "CUDAExecutionProvider"
        ort.preload_dlls(directory="")
        providers = [provider]
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} is not available. Available providers: {available}")
    checkpoint = ROOT / "onnx_models_converged_3datasets" / f"{model_name}_eurosat_converged.onnx"
    session = ort.InferenceSession(str(checkpoint), sess_options=options, providers=providers)
    session.disable_fallback()
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(f"{provider} is not the first active provider: {active}")

    input_name = session.get_inputs()[0].name
    if path == "ort_cuda_iobind":
        binding = session.io_binding()
        for output in session.get_outputs():
            binding.bind_output(output.name, "cuda", 0)
        device_inputs = [ort.OrtValue.ortvalue_from_numpy(batch[None], "cuda", 0) for batch in images]

        def run(index):
            binding.bind_ortvalue_input(input_name, device_inputs[index])
            start = time.perf_counter()
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            end = time.perf_counter()
            return (end - start) * 1000, None, None, end
    else:
        feeds = [{input_name: batch[None]} for batch in images]

        def run(index):
            feed = feeds[index]
            start = time.perf_counter()
            output = session.run(None, feed)
            end = time.perf_counter()
            return (end - start) * 1000, None, None, end

    return run, nullcontext()


def measure_cell(run, pause, calls):
    gap = Cell("T1", "EuroSAT", "EuroSAT", "busy", pause)
    previous_end = time.perf_counter()
    rows = []
    for index in range(-WARMUP_CALLS, calls):
        wait_for_gap(gap, previous_end)
        # The idle interval ends before any per-call setup or transfer.
        begin = time.perf_counter()
        latency, h2d, d2h, end = run(index % calls)
        if index >= 0:
            rows.append({
                "call_index": index + 1, "pause_actual_ms": (begin - previous_end) * 1000,
                "latency_ms": latency, "h2d_ms": h2d, "d2h_ms": d2h, "timestamp": timestamp(),
            })
        previous_end = end
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=PATHS, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--affinity", choices=AFFINITIES, required=True)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--pauses", nargs="+", type=int, choices=PAUSES, default=PAUSES)
    parser.add_argument("--calls", type=int, default=200)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    if args.session < 1 or not 1 <= args.calls <= INPUT_SHAPE[0]:
        parser.error("Session must be positive and calls must be in [1, 200]")
    output = args.output_csv.resolve()
    if not output.is_relative_to(RESULTS.resolve()):
        parser.error(f"Output must be inside {RESULTS}: {output}")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    set_affinity(args.affinity)

    import numpy as np

    images = np.load(INPUTS, allow_pickle=False)
    if images.shape != INPUT_SHAPE or images.dtype != np.float32:
        raise ValueError(f"Unexpected input shape or dtype: {images.shape}, {images.dtype}")
    images = images[:max(args.calls, WARMUP_CALLS)]
    if args.path.startswith("ort_ov_"):
        import openvino

        setup_openvino_dlls_windows()
    make_runner = make_torch_runner if args.path.startswith("torch_") else make_ort_runner
    rng = random.Random(args.session)
    models = list(args.models)
    rng.shuffle(models)
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as raw:
        writer = csv.DictWriter(raw, fieldnames=FIELDS)
        writer.writeheader()
        for model_index, model in enumerate(models, start=1):
            run, context = make_runner(args.path, model, images)
            pauses = list(args.pauses)
            rng.shuffle(pauses)
            with context:
                for index in range(WARMUP_CALLS):
                    run(index)
                for order, pause in enumerate(pauses, start=1):
                    rows = measure_cell(run, pause, args.calls)
                    rows[0]["cell_telemetry"] = cell_telemetry()
                    labels = {
                        "path": args.path, "session": args.session, "affinity": args.affinity,
                        "gpu_mode": args.gpu_mode, "model": model, "cell_order": order, "pause_target_ms": pause,
                    }
                    writer.writerows({**labels, **row} for row in rows)
                    raw.flush()
            del run
            print(f"[{args.path} s{args.session:02}] {model_index}/{len(models)} {model} done", flush=True)
    temporary.rename(output)


if __name__ == "__main__":
    main()
