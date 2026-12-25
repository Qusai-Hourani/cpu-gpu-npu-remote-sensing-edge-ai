"""Run T3 preparation and accuracy (A), latency (B), or image pipeline (C)."""

import argparse
import os
import random
import sys
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.dont_write_bytecode = True

from t1_prepare import INPUTS
from t1_run_all import (AI_PYTHON, NPU_PYTHON, ORT_PYTHON, ac_status, check_existing_environments,
                        duration, monitor_display, record_system, run_command, run_worker, save_text,
                        stay_awake, summary as latency_summary, warn_display_events)
from t1_worker import GPU_MODES, MODELS
from t3_common import (ACCURACY_PATHS, CLASS_COUNTS, DATASETS, INT8_PATHS, LATENCY_PATHS, MISMATCH_FIELDS,
                       PIPELINE_PATHS, PROOF_FIELDS, QUANT_FIELDS, QUICK_MODELS, RESULTS, ROOT,
                       SUMMARY_FIELDS, onnx_path, prepared_paths, quant_metrics_path, read_csv, save_csv)


SCRIPTS = Path(__file__).resolve().parent
QUANT_PYTHON = RESULTS.parent / "quant_env" / "Scripts" / "python.exe"
QUANT_VERSIONS = {"nncf": "2.19.0", "openvino": "2025.4.1", "onnx": "1.20.1",
                  "onnxruntime": "1.24.1", "numpy": "1.26.4", "pillow": "12.1.1"}
JUNE_CHECKS = {
    "torch_cuda": ("gpu_benchmark_results_batch1_3datasets.csv", "test_accuracy_percent"),
    "ort_ov_npu": ("npu_benchmark_results_batch1_3datasets.csv", "npu_accuracy_percent"),
}
JUNE_TOLERANCE_PP = 0.1


def python_for(path):
    if path.startswith("torch_"):
        return AI_PYTHON
    if path == "ort_cuda":
        return ORT_PYTHON
    return NPU_PYTHON


def check_command(python, *args):
    result = run_command([str(python), "-B", *args], timeout=120)
    if result.returncode:
        raise RuntimeError(f"{python} exited with code {result.returncode}\n{result.stdout}{result.stderr}")
    return result.stdout


def check_and_freeze(name, python, versions):
    code = (
        "from importlib.metadata import version\n"
        f"for package, expected in {versions!r}.items():\n"
        "    actual = version(package)\n"
        "    if actual != expected:\n"
        "        raise RuntimeError(f'{package}=={expected} required, found {actual}')\n"
    )
    check_command(python, "-c", code)
    target = RESULTS / "t3_env" / f"{name}.txt"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        save_text(target, check_command(python, "-m", "pip", "freeze"))


class Run:
    def __init__(self, folder, total, display_events):
        self.folder = folder
        self.total = total
        self.display_events = display_events
        self.seen_events = 0
        self.count = 0
        self.attempted = 0
        self.worker_time = 0.0
        self.failures = []

    def fail(self, name, message):
        log = self.folder / "failures" / f"{name}.{uuid4().hex}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        save_text(log, message.rstrip() + "\n")
        self.failures.append(log)
        print(f"{name} failed ({log})", file=sys.stderr, flush=True)

    def worker(self, name, python, script, arguments, outputs, blocked=None):
        if all(output.is_file() for output in outputs):
            status = "reused"
        elif blocked:
            self.fail(name, blocked)
            status = "blocked"
        else:
            command = [str(python), "-B", "-u", "-X", "utf8", str(SCRIPTS / script), *map(str, arguments)]
            started = time.monotonic()
            self.attempted += 1
            try:
                code, log = run_worker(command)
            except OSError as error:
                code, log = 1, repr(error)
            self.worker_time += time.monotonic() - started
            missing = [str(output) for output in outputs if not output.is_file()]
            if code or missing:
                detail = f"\nMissing worker outputs: {', '.join(missing)}" if missing else ""
                self.fail(name, f"Worker exit code {code}\n{log}{detail}")
                status = "failed"
            else:
                status = "done"
        event_count = len(self.display_events)
        warn_display_events(self.display_events[self.seen_events:event_count], "after worker")
        self.seen_events = event_count
        self.count += 1
        remaining = self.worker_time / max(self.attempted, 1) * (self.total - self.count)
        print(f"{self.count}/{self.total} workers | {name} {status} | about {duration(remaining)} left", flush=True)
        return status in ("done", "reused")

    def table(self, name, fields, rows):
        suffix = f"_partial_{uuid4().hex}" if self.failures else ""
        output = self.folder / f"{name}{suffix}.csv"
        if not output.is_file():
            save_csv(output, fields, rows)


def quant_ready(dataset, model):
    return onnx_path(dataset, model, int8=True).is_file() and quant_metrics_path(dataset, model).is_file()


def run_preparation(run, datasets, pairs):
    for dataset in datasets:
        if not run.worker(f"prepare_{dataset}", AI_PYTHON, "t3_prepare.py", ("--datasets", dataset),
                          prepared_paths(dataset)):
            raise RuntimeError(f"Preparation stopped for {dataset}. See {run.failures[-1]}")

    for dataset, model in pairs:
        run.worker(f"quantize_{dataset}_{model}", QUANT_PYTHON, "t3_quantize.py",
                   ("--datasets", dataset, "--models", model),
                   (onnx_path(dataset, model, int8=True), quant_metrics_path(dataset, model)))
    run.table("quantization", QUANT_FIELDS,
              (row for dataset, model in pairs if quant_ready(dataset, model)
               for row in read_csv(quant_metrics_path(dataset, model))))


def accuracy_name(dataset, model, path):
    return f"{dataset}_{model}_{path}"


def accuracy_metrics(dataset, model, path, rows, torch_rows):
    import numpy as np

    truth = np.array([int(row["true_class"]) for row in rows])
    predictions = np.array([int(row["predicted_class"]) for row in rows])
    correct = int(np.count_nonzero(truth == predictions))
    classes = CLASS_COUNTS[dataset]
    true_positive = np.bincount(truth[truth == predictions], minlength=classes)
    denom = np.bincount(truth, minlength=classes) + np.bincount(
        predictions[predictions >= 0], minlength=classes)  # -1 marks a non-finite output.
    f1 = np.divide(2 * true_positive, denom, out=np.zeros(classes), where=denom != 0)
    agreement = None
    if torch_rows is not None:
        if [(row["test_position"], row["true_class"]) for row in rows] != [
                (row["test_position"], row["true_class"]) for row in torch_rows]:
            raise ValueError(f"Prediction positions or labels differ from torch_cuda for {dataset}/{model}/{path}")
        agreement = float(np.mean(predictions == [int(row["predicted_class"]) for row in torch_rows]))
    return dict(dataset=dataset, model=model, path=path, correct=correct, total=len(rows),
                accuracy_percent=100 * correct / len(rows), macro_f1=float(np.mean(f1)),
                agreement_with_torch_cuda=agreement)


def june_baseline():
    baseline = {}
    for path, (filename, field) in JUNE_CHECKS.items():
        for row in read_csv(ROOT / "results" / filename):
            baseline[(row["dataset"], row["model"], path)] = float(row[field])
    return baseline


def accuracy_arguments(dataset, model, path, output):
    return ("--dataset", dataset, "--model", model, "--path", path, "--output", output)


def run_accuracy(run, pairs, args):
    baseline = {} if args.quick else june_baseline()
    metrics, proofs, june = [], [], []
    june_fields = ("dataset", "model", "path", "accuracy_percent", "june_accuracy_percent", "difference_pp")
    for dataset, model in pairs:
        torch_rows = None
        for path in ACCURACY_PATHS:
            name = accuracy_name(dataset, model, path)
            output = run.folder / "workers" / name
            command = accuracy_arguments(dataset, model, path, output)
            if args.quick:
                command += ("--limit", 100)
            predictions = output / "predictions.csv"
            proof = output / "int8_proof.csv"
            outputs = (predictions, proof) if path in INT8_PATHS else (predictions,)
            blocked = None
            if path in INT8_PATHS and not quant_ready(dataset, model):
                blocked = f"Quantized model unavailable: {onnx_path(dataset, model, int8=True)}"
            if not run.worker(name, python_for(path), "t3_accuracy_worker.py", command, outputs, blocked):
                failed_proofs = list(output.parent.glob(f"{name}.proof_failed.*.csv"))
                if failed_proofs:
                    latest = max(failed_proofs, key=lambda file: file.stat().st_mtime_ns)
                    proofs.extend(read_csv(latest))
                continue
            rows = read_csv(predictions)
            if path == "torch_cuda":
                torch_rows = rows
            row = accuracy_metrics(dataset, model, path, rows, torch_rows)
            metrics.append(row)
            if proof.is_file():
                proofs.extend(read_csv(proof))

            if not args.quick and path in JUNE_CHECKS:
                expected = baseline[(dataset, model, path)]
                difference = abs(row["accuracy_percent"] - expected)
                june.append({field: row[field] for field in june_fields[:4]} |
                            dict(june_accuracy_percent=expected, difference_pp=difference))
                if difference > JUNE_TOLERANCE_PP + 1e-6:  # The June CSV is rounded to six decimals.
                    error = (f"{dataset}/{model}/{path}: observed {row['accuracy_percent']:.6f}%, "
                             f"June {expected:.6f}%, difference {difference:.6f} percentage points "
                             f"exceeds {JUNE_TOLERANCE_PP} percentage points. Check the split and preprocessing.")
                    run.fail(name, error)
                    run.table("june_accuracy_check", june_fields, june)
                    raise RuntimeError(error)
    run.table("accuracy_summary", SUMMARY_FIELDS, metrics)
    run.table("int8_proof", PROOF_FIELDS, proofs)
    if not args.quick:
        run.table("june_accuracy_check", june_fields, june)


def run_latency(run, models, args):
    completed = []
    calls, sessions = (20, 1) if args.quick else (200, 10)
    for session in range(1, sessions + 1):
        order = list(LATENCY_PATHS)
        random.Random(session).shuffle(order)
        for path in order:
            name = f"{path}_s{session:02}"
            output = run.folder / "workers" / name
            usable = [model for model in models if path not in INT8_PATHS or quant_ready("EuroSAT", model)]
            unavailable = set(models) - set(usable)
            blocked = None if usable else "No requested EuroSAT INT8 models are available"
            if unavailable:
                run.fail(name, f"Quantized EuroSAT models unavailable: {', '.join(sorted(unavailable))}")
            files = [output / f"{model}.csv" for model in usable or models]
            command = ("--stage", "B", "--path", path, "--session", session, "--gpu-mode", args.gpu_mode,
                       "--calls", calls, "--output", output, "--models", *usable)
            run.worker(name, NPU_PYTHON, "t3_timing_worker.py", command, files, blocked)
            completed.extend(file for file in files if file.is_file())
    latency_summary(run.folder, completed, run.failures)


def run_pipeline(run, pairs, args):
    calls, sessions = (10, 1) if args.quick else (200, 3)
    references = {}
    a_modes = ("quick", "full") if args.quick else ("full",)
    for (dataset, model), path in product(pairs, PIPELINE_PATHS):
        name = accuracy_name(dataset, model, path)
        output = run.folder / "references" / name
        reference = output / "predictions.csv"
        for mode in a_modes:
            candidate = RESULTS / f"t3_A_{mode}_{args.gpu_mode}_screenon_r3" / "workers" / name / reference.name
            if candidate.is_file():
                reference = candidate
                break
        blocked = None
        if path in INT8_PATHS and not quant_ready(dataset, model):
            blocked = f"Quantized model unavailable: {onnx_path(dataset, model, int8=True)}"
        args_ref = accuracy_arguments(dataset, model, path, output) + ("--limit", calls, "--reference-only")
        if run.worker(f"reference_{name}", python_for(path), "t3_accuracy_worker.py", args_ref, (reference,), blocked):
            references[(dataset, model, path)] = reference

    mismatches = []
    for session in range(1, sessions + 1):
        cells = [(dataset, model, path) for (dataset, model), path in product(pairs, PIPELINE_PATHS)]
        random.Random(session).shuffle(cells)
        for dataset, model, path in cells:
            name = f"{accuracy_name(dataset, model, path)}_s{session:02}"
            output = run.folder / "workers" / name
            reference = references.get((dataset, model, path))
            blocked = None if reference else f"Cached-image predictions unavailable for {dataset}/{model}/{path}"
            command = ("--stage", "C", "--dataset", dataset, "--model", model, "--path", path, "--session",
                       session, "--gpu-mode", args.gpu_mode, "--calls", calls, "--reference", reference,
                       "--output", output)
            mismatch_file = output / "mismatches.csv"
            if run.worker(name, python_for(path), "t3_timing_worker.py", command,
                          (output / "timings.csv", mismatch_file), blocked):
                rows = read_csv(mismatch_file)
                if rows:
                    run.fail(name, f"{len(rows)} pipeline predictions differ from the cached-image predictions. "
                             f"See {mismatch_file}")
                    mismatches.extend(rows)
    run.table("prediction_mismatches", MISMATCH_FIELDS, mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("A", "B", "C"), required=True)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.full and ac_status() != "online":
        parser.error("The charger must be connected for --full")
    if args.stage == "B" and not INPUTS.is_file():
        parser.error(f"Missing T1 inputs: {INPUTS}")

    datasets = DATASETS[:2] if args.quick else DATASETS
    if args.stage == "B":
        datasets = ("EuroSAT",)
    models = QUICK_MODELS if args.quick else MODELS
    pairs = list(product(datasets, models))
    mode = "quick" if args.quick else "full"
    folder = RESULTS / f"t3_{args.stage}_{mode}_{args.gpu_mode}_screenon_r3"
    folder.mkdir(parents=True, exist_ok=True)
    timed_workers = {"A": len(pairs) * len(ACCURACY_PATHS),
                     "B": len(LATENCY_PATHS) * (1 if args.quick else 10),
                     "C": len(pairs) * len(PIPELINE_PATHS) * (2 if args.quick else 4)}
    with stay_awake(True), monitor_display(folder) as events:
        check_existing_environments(full=True)
        check_command(AI_PYTHON, "-c", "import PIL")
        if args.stage != "B":
            check_command(NPU_PYTHON, "-c", "import PIL")
        if args.stage == "A" or any(not quant_ready(*pair) for pair in pairs):
            check_and_freeze("quant_env", QUANT_PYTHON, QUANT_VERSIONS)
        if args.stage == "C":
            check_and_freeze("ort_cuda_env", ORT_PYTHON, {"pillow": "12.1.1"})
        record_system(folder / "t3_system.json", args.gpu_mode, screen_on=True)
        run = Run(folder, len(datasets) + len(pairs) + timed_workers[args.stage], events)
        run_preparation(run, datasets, pairs)
        if args.stage == "A":
            run_accuracy(run, pairs, args)
        elif args.stage == "B":
            run_latency(run, models, args)
        else:
            run_pipeline(run, pairs, args)

    if any(state != 1 for _, state in events):
        run.fail("display", "The display was off or dimmed. See the display_events_*.csv for this attempt.")
    print(f"T3 stage {args.stage}: {len(run.failures)} failures. Outputs: {folder}", flush=True)
    return int(bool(run.failures))


if __name__ == "__main__":
    # The OpenVINO telemetry in npu_env honors CI; newer versions also have an opt-out.
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
