"""Run and summarize the quick or full T2 operator profiling experiment."""

import argparse
import csv
import json
import sys
import traceback
from io import StringIO
from pathlib import Path
from uuid import uuid4

sys.dont_write_bytecode = True

from t1_run_all import (
    AI_PYTHON, NPU_PYTHON, ORT_PYTHON, ac_status, monitor_display, record_system,
    run_worker, save_text, stay_awake, warn_display_events,
)
from t1_worker import GPU_MODES
from t2_worker import INPUTS, MODELS, MODEL_FIELDS, OPERATOR_FIELDS, PATHS, RESULTS


WORKER = Path(__file__).with_name("t2_worker.py")
PYTHONS = {"ov_npu": NPU_PYTHON, "torch_cuda": AI_PYTHON, "ort_cuda": ORT_PYTHON}
IMPORTS = {"ov_npu": "numpy, openvino", "torch_cuda": "numpy, torch, torchvision, timm",
           "ort_cuda": "numpy, onnxruntime"}
QUICK_MODELS = ("mobilenet_v2", "shvit_s4")
RAW_FILES = {"ov_npu": ("npu_records.csv", "npu_clock.csv"), "torch_cuda": ("torch_trace.json.gz", "torch_key_averages.csv"),
             "ort_cuda": ("ort_profile.json",)}


def check_environment(path):
    python = PYTHONS[path]
    code, log = run_worker([str(python), "-B", "-X", "utf8", "-c", f"import {IMPORTS[path]}"])
    if code:
        raise RuntimeError(f"{path} environment check failed (exit {code})\n{log}")


def read_csv(file):
    with file.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def combine(folder, completed, suffix):
    for name, fields in (("operators", OPERATOR_FIELDS), ("models", MODEL_FIELDS)):
        merged = StringIO(newline="")
        writer = csv.DictWriter(merged, fieldnames=fields)
        writer.writeheader()
        for worker in completed:
            writer.writerows(read_csv(worker / f"{name}.csv"))
        output = folder / f"t2_{name}{suffix}.csv"
        content = merged.getvalue()
        if output.exists():
            if output.read_bytes() != content.encode("utf-8"):
                raise FileExistsError(f"Refusing to overwrite existing output: {output}")
        else:
            save_text(output, content)


def run_job(folder, path, model, quick):
    finished = folder / f"{path}__{model}"
    required = ("latencies.csv", "operators.csv", "models.csv", *RAW_FILES[path])
    if finished.exists():
        if not all((finished / name).is_file() for name in required):
            raise FileExistsError(f"Existing worker output is incomplete: {finished}")
        print(f"Skipping finished worker {path}/{model}", flush=True)
        return finished, None

    attempt = folder / f"attempt_{finished.name}_{uuid4().hex}"
    command = [str(PYTHONS[path]), "-B", "-u", "-X", "utf8", str(WORKER),
               "--path", path, "--model", model, "--output", str(attempt)]
    if quick:
        command.append("--quick")
    try:
        code, log = run_worker(command)
    except OSError:
        code, log = 1, traceback.format_exc()
        print(log, end="", file=sys.stderr, flush=True)
    if not code:
        missing = [name for name in required if not (attempt / name).is_file()]
        if not missing:
            attempt.rename(finished)
            return finished, None
        code, log = 1, log + f"Worker exited without creating: {', '.join(missing)}\n"
    failure = attempt.with_suffix(".log")
    save_text(failure, f"Worker exit code {code}\n{log}")
    return None, failure


def show_results(completed):
    zero_time_cases = []
    for worker in completed:
        if worker.name.startswith("ov_npu__"):
            nonzero_pauses = {row["pause_ms"] for row in read_csv(worker / "operators.csv")
                              if row["executed"] == "True" and row["zero_time"] == "False"}
        for row in read_csv(worker / "models.csv"):
            label = f"{row['path']}/{row['model']} ({row['pause_ms']} ms pause)"
            if row["path"] == "ov_npu":
                if row["pause_ms"] in nonzero_pauses:
                    print(f"{label}: fresh NPU operator records; {float(row['median_npu_clock_ms']):.2f} ms on the "
                          f"NPU clock, {float(row['median_outside_npu_ms']):.2f} ms outside")
                else:
                    zero_time_cases.append(label)
                    print(f"WARNING: {label}: no non-zero executed NPU operator times", file=sys.stderr)
            elif row["path"] == "torch_cuda":
                print(f"{label}: median {row['median_gpu_kernels_per_inference']} CUDA kernels, "
                      f"{row['median_gpu_busy_us']} us GPU busy time per inference")
            else:
                print(f"{label}: {row['cpu_node_count']} CPUExecutionProvider nodes")
                for node in json.loads(row["cpu_nodes"]):
                    print(f"  {node['name']} ({node['type']})")
    return zero_time_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", action="store_true", help="check six workers")
    modes.add_argument("--full", action="store_true", help="run 36 workers with the charger connected")
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    args = parser.parse_args()
    if args.full and ac_status() != "online":
        parser.error("The charger must be connected for --full")
    if not INPUTS.is_file():
        raise FileNotFoundError(f"Run t1_prepare.py first to create {INPUTS}")

    mode = "quick" if args.quick else "full"
    folder = RESULTS / f"t2_{mode}_{args.gpu_mode}_screenon_r2"
    models = QUICK_MODELS if args.quick else MODELS
    jobs = [(path, model) for path in PATHS for model in models]
    for path in PATHS:
        if any(not (folder / f"{path}__{model}").is_dir() for model in models):
            check_environment(path)

    folder.mkdir(exist_ok=True)
    completed, failures = [], []
    reported_events = 0
    with stay_awake(True), monitor_display(folder) as display_events:
        record_system(folder / "t2_system.json", args.gpu_mode, screen_on=True)
        for index, (path, model) in enumerate(jobs, start=1):
            print(f"[{index}/{len(jobs)}] {path}/{model}", flush=True)
            try:
                finished, failure = run_job(folder, path, model, args.quick)
            except OSError:
                failure = folder / f"{path}__{model}_{uuid4().hex}.log"
                save_text(failure, traceback.format_exc())
            if failure is None:
                completed.append(finished)
            else:
                failures.append(failure)
            warn_display_events(display_events[reported_events:], "after worker")
            reported_events = len(display_events)

        suffix = f"_partial_{uuid4().hex}" if failures else ""
        combine(folder, completed, suffix)

    zero_time_cases = show_results(completed)
    if any(path.name.startswith("ort_cuda__") for path in completed):
        print("ONNX Runtime GPU node times may cover only launch. Use the trace for node placement and counts.")
    print(f"Completed {len(completed)}/{len(jobs)} workers. Results: {folder}", flush=True)
    for failure in failures:
        print(f"Failed worker log: {failure}", file=sys.stderr)
    return int(bool(failures or (args.quick and zero_time_cases)))


if __name__ == "__main__":
    sys.exit(main())
