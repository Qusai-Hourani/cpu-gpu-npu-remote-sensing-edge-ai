"""Find a way to read fresh NPU operator records, and time inferences on the NPU itself.

Run with npu_env. Writes three CSV files to results_new/t2_npu_probe and refuses to overwrite.
"""

import csv
import sys
import time
import traceback
from statistics import median

sys.dont_write_bytecode = True

from t0_idle_gap import RESULTS, ROOT, setup_openvino_dlls_windows
from t1_prepare import INPUTS
from t1_run_all import stay_awake

OUTPUT = RESULTS / "t2_npu_probe"
MODELS = ("mobilenet_v2", "shvit_s4", "convnext_tiny")
DEVICE = "NPU"
SETTLE, REPEATS, PAUSE_CALLS, SAMPLES = 300, 30, 60, 5


def call(request, batch, pause=0, previous_end=None):
    if pause:
        while time.perf_counter() < previous_end + pause / 1000:
            pass
    start = time.perf_counter()
    request.infer(batch)
    end = time.perf_counter()
    return (end - start) * 1000, end


def series(request, batch, calls, pause=0):
    end = time.perf_counter()
    latencies = []
    for _ in range(calls):
        latency, end = call(request, batch, pause, end)
        latencies.append(latency)
    return latencies, end


def save(name, rows):
    with (OUTPUT / name).open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probe(core, name, batch, calls, records, device):
    path = ROOT / "onnx_models_converged_3datasets" / f"{name}_eurosat_converged.onnx"
    model = core.read_model(path)
    model.reshape([1, 3, 224, 224])
    plain = core.compile_model(model, DEVICE)
    warm = plain.create_infer_request()

    # 1. Plain latency: settle without pauses, then with 20 ms pauses.
    for pause, count in ((0, SETTLE), (20, PAUSE_CALLS)):
        values, _ = series(warm, batch, count, pause)
        calls.extend({"model": name, "pause_ms": pause, "call_index": i, "latency_ms": v}
                     for i, v in enumerate(values, start=1))
        print(f"{name} pause {pause}: first 10 calls {median(values[:10]):.2f} ms, "
              f"last 30 calls {median(values[-30:]):.2f} ms", flush=True)

    # 2. Duration of each inference measured on the NPU clock, if this build supports it.
    try:
        timed = core.compile_model(model, DEVICE, {
            "PERF_COUNT": True, "NPU_PROFILING_TYPE": "INFER", "LOG_LEVEL": "LOG_WARNING"})
        for pause, count in ((0, SETTLE), (20, PAUSE_CALLS)):
            request = timed.create_infer_request()
            values, _ = series(request, batch, count, pause)
            info = request.get_profiling_info()
            device.extend({"model": name, "pause_ms": pause, "record": item.node_name,
                           "npu_time_us": item.real_time.total_seconds() * 1e6,
                           "latency_ms": values[int(item.node_name)] if item.node_name.isdigit()
                           and int(item.node_name) < len(values) else ""} for item in info)
            print(f"{name} pause {pause}: {len(info)} NPU-clock records", flush=True)
    except Exception as error:
        print(f"{name}: NPU-clock timing not available: {error}", flush=True)
        device.append({"model": name, "pause_ms": "", "record": f"ERROR {error}",
                       "npu_time_us": "", "latency_ms": ""})

    # 3. Operator records, read in four ways.
    layers = core.compile_model(model, DEVICE, {"PERF_COUNT": True})

    def keep(method, sample, request, latency):
        info = request.get_profiling_info()
        records.extend({"model": name, "method": method, "sample": sample, "latency_ms": latency,
                        "node_name": item.node_name, "node_type": item.node_type,
                        "exec_type": item.exec_type,
                        "real_time_us": item.real_time.total_seconds() * 1e6,
                        "cpu_time_us": item.cpu_time.total_seconds() * 1e6} for item in info)
        print(f"{name} {method} {sample}: latency {latency:.2f} ms, operators "
              f"{sum(i.real_time.total_seconds() for i in info) * 1000:.2f} ms elapsed, "
              f"{sum(i.cpu_time.total_seconds() for i in info) * 1000:.2f} ms active", flush=True)

    request = layers.create_infer_request()
    for sample in range(1, SAMPLES + 1):
        values, _ = series(request, batch, REPEATS)
        keep("same_request", sample, request, values[-1])

    series(warm, batch, SETTLE)
    for sample in range(1, SAMPLES + 1):
        request = layers.create_infer_request()
        series(warm, batch, REPEATS)
        latency, _ = call(request, batch)
        keep("fresh_single", sample, request, latency)

    series(warm, batch, SETTLE)
    for sample in range(1, SAMPLES + 1):
        request = layers.create_infer_request()
        values, _ = series(request, batch, 5 * REPEATS)
        keep("fresh_settled", sample, request, values[-1])

    for sample in range(1, SAMPLES + 1):
        request = layers.create_infer_request()
        values, _ = series(request, batch, 10, 20)
        keep("fresh_pause20", sample, request, values[-1])


def main():
    OUTPUT.mkdir()
    setup_openvino_dlls_windows()
    import numpy as np
    import openvino as ov

    core = ov.Core()
    batch = [np.load(INPUTS, mmap_mode="r")[:1].copy()]
    calls, records, device, failed = [], [], [], False
    with stay_awake(True):
        for name in MODELS:
            try:
                probe(core, name, batch, calls, records, device)
            except Exception:
                failed = True
                traceback.print_exc()
    for name, rows in (("latency.csv", calls), ("npu_clock.csv", device), ("operators.csv", records)):
        if rows:
            save(name, rows)
    print(f"Probe finished{' WITH ERRORS' if failed else ''}. Results: {OUTPUT}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
