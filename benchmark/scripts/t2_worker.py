"""Profile one T2 path and one EuroSAT model in a fresh process."""

import argparse
import csv
import gzip
import json
import shutil
import sys
import time
from bisect import bisect_right
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from t1_worker import (
    Cell, INPUTS, INPUT_SHAPE, MODELS, RESULTS, ROOT, WARMUP_CALLS,
    make_ort_runner, make_torch_runner, setup_openvino_dlls_windows, wait_for_gap,
)


PATHS = ("ov_npu", "torch_cuda", "ort_cuda")
KEY_FIELDS = ("path", "model", "pause_ms")
LATENCY_FIELDS = (
    *KEY_FIELDS, "profiling", "call_index", "pause_actual_ms", "latency_ms",
    "gpu_kernels", "gpu_busy_us",
)
OPERATOR_FIELDS = (
    *KEY_FIELDS, "operator_name", "operator_type", "exec_type", "execution_provider",
    "status", "executed", "zero_time", "calls", "median_time_per_inference_us", "time_basis",
)
MODEL_FIELDS = (
    *KEY_FIELDS, "median_latency_off_ms", "median_latency_on_ms", "sum_operator_times_us",
    "executed_operators", "median_gpu_kernels_per_inference", "median_gpu_busy_us",
    "cpu_node_count", "cpu_nodes",
    "median_npu_clock_ms", "median_latency_npu_clock_run_ms", "median_outside_npu_ms",
)
NPU_FIELDS = ("pause_ms", "sample", "node_name", "node_type", "exec_type", "status",
              "elapsed_us", "active_us")
NPU_CLOCK_FIELDS = ("pause_ms", "call_index", "npu_clock_ms", "latency_ms")
TORCH_FIELDS = ("name", "count", "self_cpu_time_us", "self_device_time_us")
TIME_BASIS = {"ov_npu": "active_dma_dpu_shave_summed_over_tiles", "torch_cuda": "self_cpu", "ort_cuda": "node_event_duration"}
MARKER = "T2 inference "
SETTLE_CALLS = 200  # unrecorded calls before timing, so every device reaches a steady speed
NPU_SETTLE = {0: 300, 20: 100}
NPU_SAMPLE_CALLS = {0: 10, 20: 5}


def write_csv(output, fields, rows):
    with output.open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def measure(run, pause, calls, *, warmup=0, collect=None, marker=None):
    gap = Cell("T2", "EuroSAT", "EuroSAT", "busy", pause)
    previous_end = time.perf_counter()
    rows = []
    for index in range(-warmup, calls):
        wait_for_gap(gap, previous_end)
        begin = time.perf_counter()
        scope = marker(f"{MARKER}{index + 1}") if marker else nullcontext()
        with scope:
            latency, _, _, end = run(index + warmup if index < 0 else index)
        if index >= 0:
            rows.append({"call_index": index + 1, "pause_actual_ms": (begin - previous_end) * 1000,
                         "latency_ms": latency})
            if collect:
                collect(index + 1)
        previous_end = end
    return rows


def npu_compile(model_name, config=None):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(ROOT / "onnx_models_converged_3datasets" / f"{model_name}_eurosat_converged.onnx")
    model.reshape([1, 3, 224, 224])
    return core.compile_model(model, "NPU", config or {})


def npu_runner(request, images):
    batches = [[batch[None]] for batch in images]

    def run(index):
        batch = batches[index]
        start = time.perf_counter()
        request.infer(batch)
        end = time.perf_counter()
        return (end - start) * 1000, None, None, end

    return run


def npu_settle(run, pause, calls):
    """Reach the steady speed for this pause without keeping the timings."""
    while calls > 0:
        block = min(calls, INPUT_SHAPE[0])
        measure(run, pause, block)
        calls -= block


def profile_npu(model, images, pause, timed, samples, raw, clock):
    plain = npu_compile(model)
    warm = npu_runner(plain.create_infer_request(), images)
    npu_settle(warm, pause, NPU_SETTLE[pause])
    off = measure(warm, pause, timed)

    # Duration of each inference on the NPU's own clock. LOG_WARNING makes the plugin keep every call.
    compiled = npu_compile(model, {"PERF_COUNT": True, "NPU_PROFILING_TYPE": "INFER",
                                   "LOG_LEVEL": "LOG_WARNING"})
    request = compiled.create_infer_request()
    run = npu_runner(request, images)
    npu_settle(run, pause, NPU_SETTLE[pause])
    rows = measure(run, pause, timed)
    durations = [item.real_time.total_seconds() * 1000 for item in request.get_profiling_info()
                 if item.node_name.isdigit()]
    if len(durations) != NPU_SETTLE[pause] + timed:
        raise RuntimeError(f"Expected {NPU_SETTLE[pause] + timed} NPU-clock records, found {len(durations)}")
    for row, duration in zip(rows, durations[-timed:]):
        row["npu_clock_ms"] = duration
        clock.append({"pause_ms": pause, "call_index": row["call_index"], "npu_clock_ms": duration,
                      "latency_ms": row["latency_ms"]})
    if any(row["npu_clock_ms"] > row["latency_ms"] for row in rows):
        raise RuntimeError("An NPU-clock duration is longer than its latency, so the records do not line up")
    del run, request, compiled

    # Operator records. One request returns the same records at every read, so use each request once.
    layers = npu_compile(model, {"PERF_COUNT": True})
    on, operators, seen = [], [], set()
    npu_settle(warm, pause, NPU_SETTLE[pause])
    for sample in range(1, samples + 1):
        request = layers.create_infer_request()
        npu_settle(warm, pause, NPU_SAMPLE_CALLS[pause])
        last = measure(npu_runner(request, images), pause, NPU_SAMPLE_CALLS[pause])[-1]
        on.append({**last, "call_index": sample})
        records = request.get_profiling_info()
        if not records:
            raise RuntimeError(f"NPU returned no operator records for {model}, pause {pause} ms")
        seen.add(tuple(item.cpu_time for item in records))
        for item in records:
            active = item.cpu_time.total_seconds() * 1_000_000
            raw.append({"pause_ms": pause, "sample": sample, "node_name": item.node_name,
                        "node_type": item.node_type, "exec_type": item.exec_type,
                        "status": item.status.name, "active_us": active,
                        "elapsed_us": item.real_time.total_seconds() * 1_000_000})
            operators.append((sample, (item.node_name, item.node_type, item.exec_type, "",
                                       item.status.name), active))
    if len(seen) == 1:
        raise RuntimeError("Every sample returned identical NPU operator records, so they are not fresh")
    return off, on, operators, rows


def end_time(event):
    return event["ts"] + event["dur"]


def events_by_call(events, windows):
    """Assign complete trace events to their enclosing inference interval."""
    starts = [event["ts"] for event in windows]
    groups = [[] for _ in windows]
    for event in events:
        index = bisect_right(starts, event["ts"]) - 1
        if index >= 0 and end_time(event) <= end_time(windows[index]):
            groups[index].append(event)
    return groups


def merged_duration(events):
    total = 0
    end = float("-inf")
    for event in sorted(events, key=lambda item: item["ts"]):
        start = event["ts"]
        stop = end_time(event)
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def torch_cpu_operators(events):
    """Yield each CPU op's duration minus nested CPU ops on the same thread."""
    threads = defaultdict(list)
    for event in events:
        threads[event["pid"], event["tid"]].append(event)
    for thread in threads.values():
        stack = []
        for event in sorted(thread, key=lambda item: (item["ts"], -item["dur"])):
            while stack and event["ts"] >= end_time(stack[-1][0]):
                yield stack.pop()
            if stack and end_time(event) <= end_time(stack[-1][0]):
                stack[-1][1] -= event["dur"]
            stack.append([event, event["dur"]])
        yield from reversed(stack)


def profile_torch(model, images, timed, profiled, output):
    from torch.profiler import ProfilerActivity, profile, record_function

    run, context = make_torch_runner("torch_cuda", model, images)
    with context:
        off = measure(run, 0, timed, warmup=SETTLE_CALLS)
        measure(run, 0, 0, warmup=WARMUP_CALLS)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
            on = measure(run, 0, profiled, marker=record_function)
    del run

    with TemporaryDirectory(dir=output) as temporary:
        source = Path(temporary) / "torch_trace.json"
        profiler.export_chrome_trace(str(source))
        with source.open("rb") as trace, gzip.open(output / "torch_trace.json.gz", "xb") as dest:
            shutil.copyfileobj(trace, dest)
        events = json.loads(source.read_text(encoding="utf-8"))["traceEvents"]

    write_csv(output / "torch_key_averages.csv", TORCH_FIELDS, ({
        "name": event.key, "count": event.count, "self_cpu_time_us": event.self_cpu_time_total,
        "self_device_time_us": event.self_device_time_total,
    } for event in profiler.key_averages()))

    complete = [event for event in events if event.get("ph") == "X"]
    kernels = [event for event in complete if event.get("cat") == "kernel"]
    if not kernels:
        raise RuntimeError("PyTorch Chrome trace contains no 'kernel' events")
    # The profiler can repeat each marker on the GPU track as "gpu_user_annotation".
    windows = sorted((event for event in complete if event.get("cat") == "user_annotation"
                      and event["name"].startswith(MARKER)),
                     key=lambda event: event["ts"])
    if [event["name"] for event in windows] != [f"{MARKER}{i}" for i in range(1, profiled + 1)]:
        raise RuntimeError(f"Expected {profiled} numbered inference markers in the PyTorch trace")
    operators = []
    cpu_events = [event for event in complete if event.get("cat") == "cpu_op"]
    for row, group, cpu_group in zip(on, events_by_call(kernels, windows), events_by_call(cpu_events, windows)):
        call = row["call_index"]
        if not group:
            raise RuntimeError(f"PyTorch trace has no kernel events inside inference {call}")
        row.update(gpu_kernels=len(group), gpu_busy_us=merged_duration(group))
        for event, duration in torch_cpu_operators(cpu_group):
            key = (event["name"], "cpu_op", "", "", "EXECUTED")
            operators.append((call, key, max(0, duration)))
    return off, on, operators


def profile_ort(model, images, timed, profiled, output):
    run, _ = make_ort_runner("ort_cuda", model, images)
    off = measure(run, 0, timed, warmup=SETTLE_CALLS)
    del run

    with TemporaryDirectory(dir=output) as temporary:
        events, on = ort_profile_trace(model, images, profiled, Path(temporary))
    windows = sorted((event for event in events if event.get("cat") == "Session"
                      and event["name"] == "model_run"), key=lambda event: event["ts"])
    if len(windows) != WARMUP_CALLS + profiled:
        raise RuntimeError(f"Expected {WARMUP_CALLS + profiled} ONNX Runtime model_run events, "
                           f"found {len(windows)}")
    groups = events_by_call((event for event in events if event.get("ph") == "X"), windows)
    # ORT starts recording at session creation. Strip warmup calls and their events.
    warmup_events = {id(event) for group in groups[:WARMUP_CALLS] for event in group}
    with (output / "ort_profile.json").open("x", encoding="utf-8") as destination:
        json.dump([event for event in events if id(event) not in warmup_events], destination)

    operators = []
    for call, group in enumerate(groups[WARMUP_CALLS:], start=1):
        nodes = [event for event in group if event.get("cat") == "Node"
                 and event["name"].endswith("_kernel_time")]
        if not nodes:
            raise RuntimeError(f"ONNX Runtime trace has no node kernel_time events for inference {call}")
        for node in nodes:
            args = node["args"]
            key = (node["name"].removesuffix("_kernel_time"), args["op_name"], "",
                   args["provider"], "EXECUTED")
            operators.append((call, key, node["dur"]))
    return off, on, operators


def ort_profile_trace(model, images, calls, temporary):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(temporary / "ort_profile")
    ort.preload_dlls(directory="")
    provider = "CUDAExecutionProvider"
    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} is not available. Available providers: {available}")
    checkpoint = ROOT / "onnx_models_converged_3datasets" / f"{model}_eurosat_converged.onnx"
    session = ort.InferenceSession(str(checkpoint), sess_options=options, providers=[provider])
    session.disable_fallback()
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(f"{provider} is not the first active provider: {active}")
    input_name = session.get_inputs()[0].name
    feeds = [{input_name: batch[None]} for batch in images]

    def run(index):
        feed = feeds[index]
        start = time.perf_counter()
        session.run(None, feed)
        end = time.perf_counter()
        return (end - start) * 1000, None, None, end

    on = measure(run, 0, calls, warmup=WARMUP_CALLS)
    trace = Path(session.end_profiling())
    return json.loads(trace.read_text(encoding="utf-8")), on


def summarize(labels, off, on, operators):
    # Aggregate repeated invocations of an op within each inference before taking medians.
    groups = defaultdict(lambda: defaultdict(float))
    for call, key, duration in operators:
        groups[key][call] += duration
    rows = []
    for (name, kind, exec_type, provider, status), calls in sorted(groups.items()):
        typical = median(calls.get(call, 0) for call in range(1, len(on) + 1))
        rows.append({
            **labels, "operator_name": name, "operator_type": kind, "exec_type": exec_type,
            "execution_provider": provider, "status": status, "executed": status == "EXECUTED",
            "zero_time": all(duration == 0 for duration in calls.values()), "calls": len(calls),
            "median_time_per_inference_us": typical, "time_basis": TIME_BASIS[labels["path"]],
        })
    executed = [row for row in rows if row["executed"]]
    model = {
        **labels, "median_latency_off_ms": median(row["latency_ms"] for row in off),
        "median_latency_on_ms": median(row["latency_ms"] for row in on),
        "sum_operator_times_us": sum(row["median_time_per_inference_us"] for row in executed),
        "executed_operators": len(executed),
    }
    if labels["path"] == "torch_cuda":
        model.update(median_gpu_kernels_per_inference=median(row["gpu_kernels"] for row in on),
                     median_gpu_busy_us=median(row["gpu_busy_us"] for row in on))
    if labels["path"] == "ort_cuda":
        nodes = [{"name": row["operator_name"], "type": row["operator_type"]} for row in executed
                 if row["execution_provider"] == "CPUExecutionProvider"]
        model.update(cpu_node_count=len(nodes), cpu_nodes=json.dumps(nodes))
    return rows, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=PATHS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(RESULTS.resolve()) or output == RESULTS.resolve():
        parser.error(f"Output must be inside {RESULTS}: {output}")
    output.mkdir()  # An attempt always starts in a new directory.

    import numpy as np

    images = np.load(INPUTS, allow_pickle=False)
    if images.shape != INPUT_SHAPE or images.dtype != np.float32:
        raise ValueError(f"Unexpected input shape or dtype: {images.shape}, {images.dtype}")
    timed = 10 if args.quick else 100
    profiled = 5 if args.quick else 50 if args.path == "ort_cuda" else 10
    raw, clock, latencies, operator_rows, models = [], [], [], [], []
    if args.path == "ov_npu":
        setup_openvino_dlls_windows()
    for pause in (0, 20) if args.path == "ov_npu" else (0,):
        if args.path == "ov_npu":
            off, on, operators, timed_rows = profile_npu(
                args.model, images, pause, timed, profiled, raw, clock)
        else:
            profiler = profile_torch if args.path == "torch_cuda" else profile_ort
            off, on, operators = profiler(args.model, images, timed, profiled, output)
        labels = dict(path=args.path, model=args.model, pause_ms=pause)
        operators, model = summarize(labels, off, on, operators)
        if args.path == "ov_npu":
            model.update(
                median_npu_clock_ms=median(row["npu_clock_ms"] for row in timed_rows),
                median_latency_npu_clock_run_ms=median(row["latency_ms"] for row in timed_rows),
                median_outside_npu_ms=median(row["latency_ms"] - row["npu_clock_ms"] for row in timed_rows))
        operator_rows.extend(operators)
        models.append(model)
        for enabled, rows in ((False, off), (True, on)):
            latencies.extend({**labels, "profiling": enabled, **row} for row in rows)

    if args.path == "ov_npu":
        write_csv(output / "npu_records.csv", NPU_FIELDS, raw)
        write_csv(output / "npu_clock.csv", NPU_CLOCK_FIELDS, clock)
    write_csv(output / "latencies.csv", LATENCY_FIELDS, latencies)
    write_csv(output / "operators.csv", OPERATOR_FIELDS, operator_rows)
    write_csv(output / "models.csv", MODEL_FIELDS, models)


if __name__ == "__main__":
    main()
