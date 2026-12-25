"""Run the untimed PyTorch CUDA prediction jobs for HSRS-SC folds 2 to 5."""

import argparse
import os
import sys
import traceback
from collections import Counter
from itertools import product
from unittest.mock import patch
from uuid import uuid4

sys.dont_write_bytecode = True

from t1_run_all import AI_PYTHON, ac_status, record_system, stay_awake
from t1_worker import GPU_MODES
from t3_common import atomic_output, read_csv
from t3_run_all import Run, check_command
from t4_common import (FOLDS, INPUTS, MODELS, RESIZED, RESULTS, model_folder, output_lock,
                       publish_model_files, read_json, split_rows, stats_path)
from t4_pilot import prediction_folder, prediction_metrics, validate_predictions
from t4_run_accuracy import REPORT_FILES, WORKER, job_name, write_report


TEST_FOLDS = FOLDS[1:]
PATH = "torch_cuda"


def run_jobs(run, tests):
    summary = []
    for fold, inputs, model in product(tests, (*INPUTS, "learn48"), MODELS):
        name = f"fold{fold}_{job_name(model, inputs, PATH)}"
        output = prediction_folder(run.folder / f"fold{fold}", model, inputs, PATH)
        predictions = output / "predictions.csv"
        required = (RESIZED, stats_path(fold), model_folder(fold, inputs, model) / "checkpoint.pth")
        missing = [f"Missing {file}" for file in required if not file.is_file()]
        blocked = "Blocked: " + "\n".join(missing) if missing else None
        arguments = ("predict", "--fold", fold, "--inputs", inputs, "--model", model,
                     "--path", PATH, "--output", output)
        run.worker(name, AI_PYTHON, WORKER.name, arguments, (predictions,), blocked)
        if predictions.is_file():
            try:
                rows = read_csv(predictions)
                validate_predictions(rows, tests[fold], (str(fold), inputs, model, PATH))
                row = prediction_metrics(model, inputs, PATH, rows, rows)
                row["fold"] = fold
                summary.append(row)
            except (OSError, ValueError, KeyError):
                run.fail(f"{name}_validation", traceback.format_exc())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    parser.add_argument("--folds", nargs="+", type=int, choices=TEST_FOLDS, default=TEST_FOLDS,
                        help="folds to run (default: 2 3 4 5)")
    args = parser.parse_args()
    folds = tuple(sorted(set(args.folds)))
    folder = RESULTS / f"t4_A_folds_{args.gpu_mode}"
    with output_lock(RESULTS / f".{folder.name}.lock"):
        if all((folder / name).is_file() for name in REPORT_FILES):
            print(f"Reusing completed folds accuracy report in {folder}", flush=True)
            return int(not read_json(folder / "checks.json")["passed"])

        run = Run(folder, len(folds) * (len(INPUTS) + 1) * len(MODELS), [])
        try:
            if ac_status() != "online":
                raise RuntimeError("The charger must be connected for T4 folds accuracy")
            with stay_awake():
                check_command(AI_PYTHON, "-c", "import numpy, PIL, torch, torchvision, timm; "
                              "assert torch.cuda.is_available(), 'PyTorch CUDA is unavailable'")
                system = folder / "system.json"
                if not system.is_file():
                    folder.mkdir(parents=True, exist_ok=True)
                    with atomic_output(system) as temporary:
                        record_system(temporary, args.gpu_mode)
                tests = {fold: split_rows(fold, "test") for fold in folds}
                rows = run_jobs(run, tests)

            passed = len(rows) == run.total and not run.failures
            checks = dict(folds=folds, test_images={fold: len(test) for fold, test in tests.items()},
                          test_class_counts={fold: dict(Counter(row["class_name"] for row in test))
                                             for fold, test in tests.items()},
                          expected_jobs=run.total, completed_jobs=len(rows), passed=passed,
                          failure_logs=[str(file.relative_to(folder)) for file in run.failures])
            if passed and folds == TEST_FOLDS:
                publish_model_files(folder, REPORT_FILES, lambda temporary: write_report(temporary, rows, checks))
                print(f"T4 folds accuracy complete: {len(rows)}/{run.total} jobs in {folder}", flush=True)
            else:
                parent = "reports" if passed else "failures"
                report = folder / parent / f"attempt_{uuid4().hex}"
                with atomic_output(report) as temporary:
                    temporary.mkdir()
                    write_report(temporary, rows, checks)
                print(f"T4 folds accuracy: {len(rows)}/{run.total} prediction sets. Attempt report in {report}",
                      flush=True)
            return int(not passed)
        except Exception:
            run.fail("folds_accuracy", traceback.format_exc())
            return 1


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
