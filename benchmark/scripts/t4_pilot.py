"""Run the two-model HSRS-SC pilot, with a fresh process for each worker."""

import argparse
import os
import sys
import traceback
from collections import Counter
from itertools import product
from unittest.mock import patch
from uuid import uuid4

sys.dont_write_bytecode = True

import numpy as np

import t3_run_all
from t1_run_all import (AI_PYTHON, NPU_PYTHON, ORT_PYTHON, ac_status, check_existing_environments,
                        duration, record_system, stay_awake)
from t1_worker import GPU_MODES
from t3_accuracy_worker import PROOF_IMAGES
from t3_common import atomic_output, read_csv, save_csv, save_json
from t3_run_all import QUANT_PYTHON, QUANT_VERSIONS, Run, check_command, python_for
from t4_common import (CLASSES, DATASET, EXPORT_FILES, FOLDS, FOLD_SIZES, INPUTS, INT8_PATHS,
                       KEY_FIELDS, MAX_LOGIT_DIFFERENCE, PATHS, QUANT_FILES, QUICK_CALLS,
                       QUICK_CHECK_LABEL, RESIZED, RESULTS, TRAIN_FILES, model_folder,
                       output_lock, read_json, split_rows, stats_path)


PILOT_MODELS = ("resnet18", "starnet_s4")
PAIRS = tuple(product(PILOT_MODELS, INPUTS))
PREDICTION_JOBS = tuple((model, inputs, path) for model, inputs in PAIRS
                        for path in (PATHS if inputs == "all48" else ("torch_cuda",)))
SUMMARY_FIELDS = (*KEY_FIELDS, "correct", "total", "accuracy_percent", "macro_f1",
                  "agreement_with_torch_cuda", "matching_torch_cuda", "non_finite_outputs")
TEST_COUNT = FOLD_SIZES[0][2]


def check_environments():
    check_existing_environments(full=True)
    check_command(AI_PYTHON, "-c", "import PIL, onnx, onnxruntime; import torch; "
                  "assert torch.cuda.is_available(), 'PyTorch CUDA is unavailable'")
    check_command(NPU_PYTHON, "-c", "import openvino, PIL, onnxruntime")
    check_command(ORT_PYTHON, "-c", "import numpy, PIL, onnxruntime")
    check_command(QUANT_PYTHON, "-c", "import nncf, onnx, PIL; from importlib.metadata import version\n"
                  f"for package, expected in {QUANT_VERSIONS!r}.items():\n"
                  "    actual = version(package)\n"
                  "    if actual != expected:\n"
                  "        raise RuntimeError(f'{package}=={expected} required, found {actual}')\n")


def prediction_folder(folder, model, inputs, path):
    return folder / "predictions" / inputs / model / path


def export_passed(check):
    return (check["status"] == "PASS" and check["test_images"] == TEST_COUNT
            and check["different_classes"] == 0 and 0 <= check["max_abs_logit_difference"] <= MAX_LOGIT_DIFFERENCE)


def run_workers(run):
    prepared = run.worker("prepare", AI_PYTHON, "t4_prepare.py", (),
                          (RESIZED, *(stats_path(fold) for fold in FOLDS)))
    trained = {}
    for model, inputs in PAIRS:
        folder = model_folder(1, inputs, model)
        trained[model, inputs] = run.worker(
            f"train_{model}_{inputs}", AI_PYTHON, "t4_train.py",
            ("--fold", 1, "--inputs", inputs, "--models", model), [folder / name for name in TRAIN_FILES],
            blocked=None if prepared else "Requires the prepared cache and fold statistics")

    exported = {}
    for model in PILOT_MODELS:
        folder = model_folder(1, "all48", model)
        ready = run.worker(f"export_{model}", AI_PYTHON, "t4_export.py", ("--models", model),
                           [folder / name for name in EXPORT_FILES],
                           blocked=None if trained[model, "all48"] and prepared else "Requires all48 training and the cache")
        check = folder / EXPORT_FILES[1]
        exported[model] = ready and export_passed(read_json(check))
        if ready and not exported[model]:
            run.fail(f"export_check_{model}", f"CPU export parity failed: {read_json(check)}")

    quantized = {}
    for model in PILOT_MODELS:
        folder = model_folder(1, "all48", model)
        quantized[model] = run.worker(
            f"quantize_{model}", QUANT_PYTHON, "t4_quantize.py", ("--models", model),
            [folder / name for name in QUANT_FILES],
            blocked=None if exported[model] and prepared else "Requires a verified export and the cache")

    for model, inputs, path in PREDICTION_JOBS:
        folder = prediction_folder(run.folder, model, inputs, path)
        arguments = ["--fold", 1, "--inputs", inputs, "--model", model, "--path", path, "--output", folder]
        outputs = [folder / "predictions.csv"]
        if inputs == "all48":
            arguments.append("--pilot-timing")
            outputs.append(folder / "quick_check.csv")
        if path in INT8_PATHS:
            outputs.append(folder / "int8_proof.csv")
            dependency = quantized[model] and exported[model]
        elif path == "torch_cuda":
            dependency = trained[model, inputs]
        else:
            dependency = exported[model]
        run.worker(f"predict_{model}_{inputs}_{path}", python_for(path), "t4_predict_worker.py", arguments, outputs,
                   blocked=None if prepared and dependency else "Requires the cache and a ready model for this path")


def validate_predictions(rows, test, key):
    if len(rows) != len(test):
        raise ValueError(f"{key}: expected {len(test)} predictions, found {len(rows)}")
    for row, wanted in zip(rows, test):
        if (tuple(row[field] for field in KEY_FIELDS) != key
                or tuple(row[field] for field in ("test_position", "relative_path", "group", "true_class"))
                != tuple(wanted[field] for field in ("position", "relative_path", "group", "class_index"))):
            raise ValueError(f"{key}: unexpected prediction identity: {row}")
        if not -1 <= int(row["predicted_class"]) < len(CLASSES):
            raise ValueError(f"{key}: unexpected predicted class: {row}")


def prediction_metrics(model, inputs, path, rows, reference):
    with patch.dict(t3_run_all.CLASS_COUNTS, {DATASET: len(CLASSES)}):
        metrics = t3_run_all.accuracy_metrics(DATASET, model, path, rows, None)
    metrics.pop("dataset")
    predicted = [int(row["predicted_class"]) for row in rows]
    matches = None
    if reference is not None:
        matches = sum(p >= 0 and p == int(row["predicted_class"]) for p, row in zip(predicted, reference))
    metrics.update(fold=1, inputs=inputs, matching_torch_cuda=matches,
                   agreement_with_torch_cuda=None if matches is None else matches / len(rows),
                   non_finite_outputs=predicted.count(-1))
    return metrics


def timing_summary(file):
    rows = read_csv(file)
    samples = np.array([float(row["latency_ms"]) for row in rows])
    if ([int(row["call_index"]) for row in rows] != list(range(1, QUICK_CALLS + 1))
            or any(row["label"] != QUICK_CHECK_LABEL or row["test_position"] != "0" for row in rows)
            or not np.isfinite(samples).all() or np.any(samples < 0)):
        raise ValueError(f"Unexpected quick-check samples in {file}")
    return dict(label=QUICK_CHECK_LABEL, pause_ms=0, warmup_calls=QUICK_CALLS, timed_calls=QUICK_CALLS,
                test_position=0, median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def collect_predictions(run, checks, test):
    results = {}
    for model, inputs, path in PREDICTION_JOBS:
        folder = prediction_folder(run.folder, model, inputs, path)
        file = folder / "predictions.csv"
        if file.is_file():
            rows = read_csv(file)
            validate_predictions(rows, test, ("1", inputs, model, path))
            results[model, inputs, path] = rows
        if inputs == "all48" and (folder / "quick_check.csv").is_file():
            checks["quick_checks"][f"{model}/{path}"] = timing_summary(folder / "quick_check.csv")
        if path in INT8_PATHS and (folder / "int8_proof.csv").is_file():
            proof, = read_csv(folder / "int8_proof.csv")
            largest = float(proof["max_abs_output_difference"])
            proof["passed"] = bool(proof["status"] == "PASS" and int(proof["images"]) == PROOF_IMAGES
                                   and np.isfinite(largest) and largest > 0)
            checks["int8_proofs"][f"{model}/{path}"] = proof

    return [prediction_metrics(model, inputs, path, rows, results.get((model, inputs, "torch_cuda")))
            for (model, inputs, path), rows in results.items()]


def summarize(run):
    test = split_rows(1, "test")
    checks = dict(fold=1, test_images=len(test), test_class_counts=dict(Counter(row["class_name"] for row in test)),
                  exports={}, int8_proofs={}, npu_agreement={}, quick_checks={}, trainings={})
    rows = collect_predictions(run, checks, test)
    for model, inputs in PAIRS:
        file = model_folder(1, inputs, model) / "training.json"
        if file.is_file():
            checks["trainings"][f"{model}/{inputs}"] = read_json(file)
    for model in PILOT_MODELS:
        check = model_folder(1, "all48", model) / EXPORT_FILES[1]
        if check.is_file():
            checks["exports"][model] = read_json(check)

    for row in rows:
        if row["path"] == "ort_ov_npu":
            matches = row["matching_torch_cuda"]
            checks["npu_agreement"][row["model"]] = dict(matches=matches, total=row["total"],
                                                       non_finite_outputs=row["non_finite_outputs"],
                                                       passed=matches is not None and matches >= 269)
    accuracy = checks["trainings"].get("resnet18/all48", {}).get("best_val_accuracy_percent")
    checks["conditions"] = dict(
        workers_complete=(len(rows) == len(PREDICTION_JOBS) and len(checks["trainings"]) == len(PAIRS)
                          and len(checks["quick_checks"]) == len(PILOT_MODELS) * len(PATHS) and not run.failures),
        export_parity=len(checks["exports"]) == len(PILOT_MODELS) and all(map(export_passed, checks["exports"].values())),
        npu_agreement=len(checks["npu_agreement"]) == len(PILOT_MODELS)
        and all(check["passed"] for check in checks["npu_agreement"].values()),
        int8_proofs=len(checks["int8_proofs"]) == len(PILOT_MODELS) * len(INT8_PATHS)
        and all(proof["passed"] for proof in checks["int8_proofs"].values()),
        resnet18_best_validation_percent=accuracy is not None and accuracy >= 80.0,
    )
    trainings = checks["trainings"].values()
    if len(trainings) == len(PAIRS):
        mean_seconds = sum(t["mean_seconds_per_epoch"] * t["epochs_run"] for t in trainings) / len(trainings)
        checks["projected_training_seconds"] = {"24_trainings": 24 * mean_seconds, "120_trainings": 120 * mean_seconds}
    checks["passed"] = all(checks["conditions"].values())
    checks["failure_logs"] = [str(file.relative_to(run.folder)) for file in run.failures]
    return rows, checks


def print_result(checks):
    projection = checks.get("projected_training_seconds")
    if projection:
        print(f"Projected training time for 24 trainings: {duration(projection['24_trainings'])}", flush=True)
        print(f"Projected training time for 120 trainings: {duration(projection['120_trainings'])}", flush=True)
    failed = [name for name, passed in checks["conditions"].items() if not passed]
    print("T4 pilot PASS" if not failed else f"T4 pilot FAIL ({', '.join(failed)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    args = parser.parse_args()
    folder = RESULTS / f"t4_pilot_{args.gpu_mode}"
    with output_lock(RESULTS / ".t4_pilot.lock"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "failures").mkdir(exist_ok=True)
        if (folder / "checks.json").is_file() and (folder / "summary.csv").is_file():
            checks = read_json(folder / "checks.json")
            print_result(checks)
            return int(not checks["passed"])
        run = Run(folder, 1 + len(PAIRS) + 2 * len(PILOT_MODELS) + len(PREDICTION_JOBS), [])
        try:
            if ac_status() != "online":
                raise RuntimeError("The charger must be connected for the T4 pilot")
            with stay_awake():
                check_environments()
                system = folder / "system.json"
                if not system.is_file():
                    with atomic_output(system) as temporary:
                        record_system(temporary, args.gpu_mode)
                run_workers(run)
            rows, checks = summarize(run)
        except Exception:
            run.fail("pilot", traceback.format_exc())
            return 1

        if checks["passed"]:
            # The summary is saved first, so it can already exist after Ctrl+C during publication.
            summary = folder / "summary.csv"
            if not summary.is_file():
                save_csv(summary, SUMMARY_FIELDS, rows)
            save_json(folder / "checks.json", checks)
        else:
            report = folder / "failures" / f"attempt_{uuid4().hex}"
            with atomic_output(report) as temporary:
                temporary.mkdir()
                save_csv(temporary / "summary.csv", SUMMARY_FIELDS, rows)
                save_json(temporary / "checks.json", checks)
            print(f"Failed attempt report in {report}", flush=True)
        print_result(checks)
        return int(not checks["passed"])


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
