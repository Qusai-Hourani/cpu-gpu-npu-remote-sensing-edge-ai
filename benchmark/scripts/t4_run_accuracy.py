"""Run the 96 fold 1 HSRS-SC accuracy jobs with one process per job."""

import argparse
import json
import math
import os
import sys
import traceback
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

sys.dont_write_bytecode = True

from t1_run_all import (AI_PYTHON, NPU_PYTHON, ORT_PYTHON, ac_status, check_existing_environments,
                        record_system, stay_awake)
from t1_worker import GPU_MODES, run_command
from t3_common import atomic_output, read_csv, save_csv, save_json
from t3_run_all import Run, check_command, python_for
from t3_accuracy_worker import PROOF_IMAGES
from t4_common import (EXPORT_FILES, INPUTS, INT8_PATHS, KEY_FIELDS, MODELS, PATHS, QUANT_FILES,
                       RESIZED, RESULTS, model_folder, output_lock, publish_model_files, read_json,
                       split_rows, stats_path)
from t4_pilot import (PILOT_MODELS, SUMMARY_FIELDS, export_passed, prediction_folder,
                      prediction_metrics, validate_predictions)


FOLD = 1
WORKER = Path(__file__).with_name("t4_accuracy_worker.py")
JOBS = tuple((model, inputs, path) for model in MODELS for inputs in (*INPUTS, "learn48")
             for path in (PATHS if inputs == "all48" else ("torch_cuda",)))
MIN_NPU_MATCHES = 269
REPORT_FILES = ("summary.csv", "checks.json")


def check_environments():
    check_existing_environments(full=True)
    check_command(AI_PYTHON, "-c", "import PIL, torch; "
                  "assert torch.cuda.is_available(), 'PyTorch CUDA is unavailable'")
    check_command(NPU_PYTHON, "-c", "import openvino, PIL, onnxruntime")
    check_command(ORT_PYTHON, "-c", "import numpy, PIL, onnxruntime")


def job_name(model, inputs, path):
    return f"predict_{model}_{inputs}_{path}"


def export_checks(run):
    checks, passed = {}, {}
    for model in MODELS:
        file = model_folder(FOLD, "all48", model) / EXPORT_FILES[1]
        checks[model] = None
        passed[model] = False
        if file.is_file():
            try:
                checks[model] = read_json(file)
                passed[model] = export_passed(checks[model])
            except (OSError, ValueError, KeyError, TypeError):
                run.fail(f"export_check_{model}", traceback.format_exc())
    return checks, passed


def blocked_reason(model, inputs, path, export_ready, export_check):
    folder = model_folder(FOLD, inputs, model)
    required = [RESIZED, stats_path(FOLD)]
    if path == "torch_cuda":
        required.append(folder / "checkpoint.pth")
    else:
        required.extend(folder / name for name in EXPORT_FILES)
        if path in INT8_PATHS:
            required.extend(folder / name for name in QUANT_FILES)

    reasons = [f"Missing {file}" for file in required if not file.is_file()]
    if path != "torch_cuda" and not export_ready and (folder / EXPORT_FILES[1]).is_file():
        reasons.append(f"Export check did not pass: {export_check!r}")
    return "Blocked: " + "\n".join(reasons) if reasons else None


def run_jobs(run, exports, passed_exports):
    for model, inputs, path in JOBS:
        name = job_name(model, inputs, path)
        blocked = blocked_reason(model, inputs, path, passed_exports[model], exports[model])
        if blocked:
            run.fail(name, blocked)
            run.count += 1
            print(f"{run.count}/{run.total} workers | {name} blocked", flush=True)
            continue

        output = prediction_folder(run.folder, model, inputs, path)
        arguments = ("predict", "--fold", FOLD, "--inputs", inputs, "--model", model,
                     "--path", path, "--output", output)
        outputs = [output / "predictions.csv"]
        if path in INT8_PATHS:
            outputs.append(output / "int8_proof.csv")
        run.worker(name, python_for(path), WORKER.name, arguments, outputs)


def collect_band_shares(run):
    command = [str(AI_PYTHON), "-B", "-X", "utf8", str(WORKER), "band-shares"]
    try:
        result = run_command(command, timeout=600)
        if result.returncode:
            raise RuntimeError(f"Band-share worker exit code {result.returncode}\n{result.stdout}{result.stderr}")
        report = json.loads(result.stdout)
        for key, error in report["errors"].items():
            run.fail(f"band_share_{key.replace('/', '_')}", error)
        return report["shares"]
    except Exception:
        run.fail("band_shares", traceback.format_exc())
        return {}


def check_int8_proof(file, key):
    proof, = read_csv(file)
    if tuple(proof[field] for field in KEY_FIELDS) != key:
        raise ValueError(f"Unexpected INT8 proof identity in {file}: {proof}")
    largest = float(proof["max_abs_output_difference"])
    proof["passed"] = (proof["status"] == "PASS" and int(proof["images"]) == PROOF_IMAGES
                       and math.isfinite(largest) and largest > 0)
    return proof


def compare_pilot(model, inputs, path, rows, test, key):
    file = prediction_folder(RESULTS / "t4_pilot_dgpu", model, inputs, path) / "predictions.csv"
    if not file.is_file():
        return None
    pilot = read_csv(file)
    validate_predictions(pilot, test, key)
    different = sum(int(current["predicted_class"]) != int(previous["predicted_class"])
                    for current, previous in zip(rows, pilot))
    if different:
        print(f"WARNING: {model}/{inputs}/{path} differs from t4_pilot_dgpu on "
              f"{different} of {len(rows)} predicted classes", flush=True)
    return different


def summarize(run, exports, band_shares):
    test = split_rows(FOLD, "test")
    checks = dict(fold=FOLD, test_images=len(test), test_class_counts=dict(Counter(row["class_name"] for row in test)),
                  exports=exports, int8_proofs={}, npu_agreement={}, band_shares=band_shares,
                  pilot_differences={})
    results = {}
    for model, inputs, path in JOBS:
        folder = prediction_folder(run.folder, model, inputs, path)
        name = job_name(model, inputs, path)
        key = (str(FOLD), inputs, model, path)
        file = folder / "predictions.csv"
        if file.is_file():
            try:
                rows = read_csv(file)
                validate_predictions(rows, test, key)
                results[model, inputs, path] = rows
                if model in PILOT_MODELS and inputs in INPUTS:
                    different = compare_pilot(model, inputs, path, rows, test, key)
                    if different is not None:
                        checks["pilot_differences"][f"{model}/{inputs}/{path}"] = different
            except (OSError, ValueError, KeyError):
                run.fail(f"{name}_validation", traceback.format_exc())
        proof_file = folder / "int8_proof.csv"
        if path in INT8_PATHS and proof_file.is_file():
            try:
                proof = check_int8_proof(proof_file, key)
                checks["int8_proofs"][f"{model}/{path}"] = proof
                if not proof["passed"]:
                    run.fail(f"{name}_proof", f"INT8 proof did not pass in {proof_file}: {proof}")
            except (OSError, ValueError, KeyError):
                run.fail(f"{name}_proof", traceback.format_exc())

    summary = [prediction_metrics(model, inputs, path, rows, results.get((model, inputs, "torch_cuda")))
               for (model, inputs, path), rows in results.items()]
    for row in summary:
        if row["path"] == "ort_ov_npu":
            matches = row["matching_torch_cuda"]
            below_threshold = matches is not None and matches < MIN_NPU_MATCHES
            checks["npu_agreement"][row["model"]] = dict(matches=matches, total=row["total"],
                                                         non_finite_outputs=row["non_finite_outputs"],
                                                         warning=below_threshold)
            if below_threshold:
                print(f"WARNING: {row['model']} ort_ov_npu matches torch_cuda on {matches} of "
                      f"{row['total']} images (threshold: {MIN_NPU_MATCHES})", flush=True)

    checks["completed_jobs"] = len(summary)
    checks["expected_jobs"] = len(JOBS)
    checks["passed"] = (len(summary) == len(JOBS) and not run.failures
                        and len(band_shares) == 2 * len(MODELS) and all(band_shares.values()))
    checks["failure_logs"] = [str(file.relative_to(run.folder)) for file in run.failures]
    return summary, checks


def write_report(folder, rows, checks):
    save_csv(folder / "summary.csv", SUMMARY_FIELDS, rows)
    save_json(folder / "checks.json", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    args = parser.parse_args()
    folder = RESULTS / f"t4_A_full_{args.gpu_mode}"
    with output_lock(RESULTS / f".t4_A_full_{args.gpu_mode}.lock"):
        (folder / "failures").mkdir(parents=True, exist_ok=True)
        (folder / "predictions").mkdir(exist_ok=True)
        if all((folder / name).is_file() for name in REPORT_FILES):
            print(f"Reusing completed accuracy report in {folder}", flush=True)
            return int(not read_json(folder / "checks.json")["passed"])

        run = Run(folder, len(JOBS), [])
        try:
            if ac_status() != "online":
                raise RuntimeError("The charger must be connected for T4 stage A")
            with stay_awake():
                check_environments()
                system = folder / "system.json"
                if not system.is_file():
                    with atomic_output(system) as temporary:
                        record_system(temporary, args.gpu_mode)
                exports, passed_exports = export_checks(run)
                run_jobs(run, exports, passed_exports)
                shares = collect_band_shares(run)
                rows, checks = summarize(run, exports, shares)

            if checks["passed"]:
                publish_model_files(folder, REPORT_FILES, lambda temporary: write_report(temporary, rows, checks))
                print(f"T4 stage A complete: {len(rows)}/{len(JOBS)} jobs in {folder}", flush=True)
                return 0

            report = folder / "failures" / f"attempt_{uuid4().hex}"
            with atomic_output(report) as temporary:
                temporary.mkdir()
                write_report(temporary, rows, checks)
            print(f"T4 stage A incomplete: {len(rows)}/{len(JOBS)} prediction sets. Attempt report in {report}",
                  flush=True)
            return 1
        except Exception:
            run.fail("stage_A", traceback.format_exc())
            return 1


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
