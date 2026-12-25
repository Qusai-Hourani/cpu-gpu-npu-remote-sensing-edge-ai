"""Run screen-on Gate 4 latency (B) or file-to-class timing (C)."""

import argparse
import os
import random
import sys
import traceback
from collections import defaultdict
from itertools import product
from math import isfinite
from statistics import median
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np

from t1_prepare import INPUTS as T1_INPUTS
from t1_run_all import (AI_PYTHON, NPU_PYTHON, ORT_PYTHON, ac_status, check_existing_environments,
                        monitor_display, record_system, stay_awake)
from t1_worker import GPU_MODES, MODELS
from t3_common import PIPELINE_PATHS, QUICK_MODELS, RESULTS, atomic_output, read_csv, save_csv
from t3_run_all import Run, check_command, python_for
from t4_common import output_lock
from t4_pilot import prediction_folder
from t4_timing_worker import BAND_INPUTS, FOLD_INPUTS, PAUSES, accuracy_failure


WORKER = "t4_timing_worker.py"
SUMMARY_FIELDS = ("inputs", "path", "model", "pause_target_ms", "median_of_session_medians_ms",
                  "min_session_median_ms", "max_session_median_ms", "p95_latency_ms", "accuracy_failure")


def check_environments():
    check_existing_environments(full=True)
    check_command(AI_PYTHON, "-c", "import PIL, torch; "
                  "assert torch.cuda.is_available(), 'PyTorch CUDA is unavailable'")
    check_command(NPU_PYTHON, "-c", "import openvino, PIL, onnxruntime")
    check_command(ORT_PYTHON, "-c", "import numpy, PIL, onnxruntime; "
                  "assert 'CUDAExecutionProvider' in onnxruntime.get_available_providers(), "
                  "'ONNX Runtime CUDAExecutionProvider is unavailable'")


def latency_folder(folder, path, session):
    return folder / "workers" / f"{path}_s{session:02}"


def latency_file(folder, path, session, inputs, model):
    return latency_folder(folder, path, session) / inputs / f"{model}.csv"


def run_latency(run, args, models, sessions, calls):
    for session in sessions:
        paths = list(PIPELINE_PATHS)
        random.Random(session).shuffle(paths)
        for path in paths:
            output = latency_folder(run.folder, path, session)
            files = [latency_file(run.folder, path, session, inputs, model)
                     for inputs, model in product(BAND_INPUTS, models)]
            arguments = ("--stage", "B", "--path", path, "--session", session, "--gpu-mode", args.gpu_mode,
                         "--calls", calls, "--output", output, "--models", *models)
            run.worker(output.name, python_for(path), WORKER, arguments, files)


def latency_cells(file, path, session, inputs, model, gpu_mode, calls):
    samples = {pause: [] for pause in PAUSES}
    for row in read_csv(file):
        pause = int(row["pause_target_ms"])
        latency = float(row["latency_ms"])
        if ((row["inputs"], row["path"], row["model"], row["session"], row["gpu_mode"])
                != (inputs, path, model, str(session), gpu_mode)
                or pause not in samples or int(row["call_index"]) != len(samples[pause]) + 1
                or not isfinite(latency) or latency < 0):
            raise ValueError(f"Unexpected timing sample in {file}: {row}")
        samples[pause].append(latency)
    if any(len(values) != calls for values in samples.values()):
        raise ValueError(f"Expected {calls} calls per pause in {file}")
    return samples


def summarize_latency(run, args, models, all_sessions, calls):
    jobs = [(latency_file(run.folder, path, session, inputs, model), path, session, inputs, model)
            for path, session, inputs, model in product(PIPELINE_PATHS, all_sessions, BAND_INPUTS, models)]
    output = run.folder / "summary.csv"
    if args.full and (run.failures or output.is_file() or not all(file.is_file() for file, *_ in jobs)):
        return

    groups = defaultdict(list)
    for file, path, session, inputs, model in jobs:
        if file.is_file():
            for pause, values in latency_cells(file, path, session, inputs, model, args.gpu_mode, calls).items():
                groups[inputs, path, model, pause].append(values)
    rows = []
    for (inputs, path, model, pause), sessions in sorted(groups.items()):
        medians = [median(values) for values in sessions]
        middle = median(medians)
        if args.quick:
            print(f"{inputs} | {path} | {model} | {pause} ms pause | median {middle:.3f} ms", flush=True)
        else:
            rows.append(dict(inputs=inputs, path=path, model=model, pause_target_ms=pause,
                             median_of_session_medians_ms=middle, min_session_median_ms=min(medians),
                             max_session_median_ms=max(medians),
                             p95_latency_ms=float(np.percentile([value for values in sessions for value in values], 95)),
                             accuracy_failure=accuracy_failure(path, model)))
    if args.full:
        save_csv(output, SUMMARY_FIELDS, rows)


def run_pipeline(run, args, models, sessions, calls):
    stage_a = RESULTS / f"t4_A_full_{args.gpu_mode}"
    quick_medians = {}
    for session in sessions:
        order = list(product(models, PIPELINE_PATHS))
        random.Random(session).shuffle(order)
        for model, path in order:
            name = f"{model}_{path}_s{session:02}"
            output = run.folder / "workers" / name
            reference_path = "torch_cuda" if path == "torch_cpu" else path
            reference = prediction_folder(stage_a, model, FOLD_INPUTS, reference_path) / "predictions.csv"
            blocked = None if reference.is_file() else f"Missing stage A reference: {reference}"
            arguments = ("--stage", "C", "--model", model, "--path", path, "--session", session,
                         "--gpu-mode", args.gpu_mode, "--calls", calls, "--reference", reference, "--output", output)
            timings = output / "timings.csv"
            mismatch_file = output / "mismatches.csv"
            if not run.worker(name, python_for(path), WORKER, arguments, (timings, mismatch_file), blocked):
                continue
            try:
                mismatches = read_csv(mismatch_file)
                if mismatches:
                    message = (f"{name}: {len(mismatches)} of {calls} pipeline classes differ from stage A "
                               f"{reference_path}. See {mismatch_file}")
                    if path == "torch_cpu":
                        print(f"WARNING: {message}", file=sys.stderr, flush=True)
                    else:
                        run.fail(name, message)
                if args.quick:
                    rows = read_csv(timings)
                    cpus = sorted({int(row[field]) for row in rows for field in ("cpu_start", "cpu_end")})
                    quick_medians[path, model] = (median(float(row["total_ms"]) for row in rows),
                                                  median(float(row["inference_ms"]) for row in rows), cpus, rows[0])
            except (OSError, ValueError, KeyError):
                run.fail(f"{name}_validation", traceback.format_exc())
    for (path, model), (total, inference, cpus, row) in sorted(quick_medians.items()):
        print(f"bands48 | {path} | {model} | median file-to-class {total:.3f} ms | inference {inference:.3f} ms | "
              f"CPU {cpus} | interrupts: CPU {row['interrupt_cpu']} {float(row['interrupt_percent']):.0f}%, "
              f"main CPUs {float(row['main_cpus_interrupt_percent']):.0f}%", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("B", "C"))
    parser.add_argument("--gpu-mode", required=True, choices=GPU_MODES)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--full", action="store_true")
    parser.add_argument("--sessions", nargs="+", type=int, help="sessions to run (default: all)")
    args = parser.parse_args()
    if args.full:
        name = "BC_quick_{}_highprio" if args.stage == "B" else "C_quick_{}_highprio_noirq"
        approval = RESULTS / f"t4_{name.format(args.gpu_mode)}_approved.txt"
        if not approval.is_file():
            parser.error(f"Review both quick checks before --full, then create {approval}")
        if ac_status() != "online":
            parser.error("The charger must be connected for --full")
    if args.stage == "B" and not T1_INPUTS.is_file():
        parser.error(f"Missing T1 inputs: {T1_INPUTS}")

    models = QUICK_MODELS if args.quick else MODELS
    session_count = 1 if args.quick else 5
    all_sessions = tuple(range(1, session_count + 1))
    sessions = tuple(sorted(set(args.sessions))) if args.sessions is not None else all_sessions
    if any(session not in all_sessions for session in sessions):
        parser.error(f"--sessions must be in [1, {session_count}]")
    calls = 200 if args.full else (20 if args.stage == "B" else 10)
    mode = "quick" if args.quick else "full"
    suffix = "" if args.stage == "B" else "_noirq"  # Stage C keeps the main thread off the interrupt CPUs.
    folder = RESULTS / f"t4_{args.stage}_{mode}_{args.gpu_mode}_screenon_highprio{suffix}"
    with output_lock(RESULTS / f".{folder.name}.lock"):
        folder.mkdir(parents=True, exist_ok=True)
        total = len(sessions) * len(PIPELINE_PATHS) * (1 if args.stage == "B" else len(models))
        run = Run(folder, total, [])
        try:
            with stay_awake(True), monitor_display(folder) as events:
                run.display_events = events
                check_environments()
                system = folder / "system.json"
                if not system.is_file():
                    with atomic_output(system) as temporary:
                        record_system(temporary, args.gpu_mode, screen_on=True)
                if args.stage == "B":
                    run_latency(run, args, models, sessions, calls)
                else:
                    run_pipeline(run, args, models, sessions, calls)
            if any(state != 1 for _, state in events):
                run.fail("display", "The display was off or dimmed. See the display_events_*.csv for this attempt.")
            if args.stage == "B":
                summarize_latency(run, args, models, all_sessions, calls)
        except Exception:
            run.fail(f"stage_{args.stage}", traceback.format_exc())

        for path, model in product(PIPELINE_PATHS, models):
            failure = accuracy_failure(path, model)
            if failure:
                print(f"Accuracy failure | {path} | {model} | {failure}", file=sys.stderr, flush=True)
        print(f"T4 stage {args.stage}: {len(run.failures)} run failures. Outputs: {folder}", flush=True)
        return int(bool(run.failures))


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
