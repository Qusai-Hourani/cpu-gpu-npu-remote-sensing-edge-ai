"""Run one HSRS-SC model and path at batch one on the fixed test part."""

import argparse
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t3_accuracy_worker import PROOF_IMAGES
from t3_common import atomic_output, save_csv
from t4_common import (CLASSES, DATASET, EXPORT_FILES, FOLDS, INPUTS, INT8_PATHS, MODELS, PATHS,
                       PREDICTION_FIELDS, PROOF_FIELDS, QUANT_FILES, QUICK_CALLS, QUICK_CHECK_LABEL,
                       FoldImages, model_folder)


QUICK_FIELDS = ("test_position", "call_index", "latency_ms", "label")


def make_runner(fold, inputs, model, path):
    folder = model_folder(fold, inputs, model)
    if path == "torch_cuda":
        from t4_model import load_checkpoint

        from benchmark_train_gpu_v4_convergence_resisc45 import configure_torch, set_seed
        from t0_idle_gap import SEED

        set_seed(SEED)
        configure_torch()
        checkpoint = load_checkpoint(model, folder / "checkpoint.pth")
        with patch.object(t3_inference, "make_torch_model", return_value=checkpoint):
            return t3_inference.make_runner(path, DATASET, model)

    filename = folder / (QUANT_FILES[0] if path in INT8_PATHS else EXPORT_FILES[0])
    with patch.object(t3_inference, "onnx_path", return_value=filename):
        return t3_inference.make_runner(path, DATASET, model)


def read_logits(runner, batch, key, position):
    logits = runner.logits(batch)
    if logits.shape != (1, len(CLASSES)):
        raise ValueError(f"Unexpected logits shape for {key}, test position {position}: {logits.shape}")
    return logits


def quick_check(runner, batch):
    # As in T3, the PyTorch call uses a resident input and synchronises the device.
    # ORT uses the provider's ordinary host-array session.run call.
    if runner.to_device is not None:
        batch = runner.to_device(batch)
    for _ in range(QUICK_CALLS):
        runner.infer(batch)
    rows = []
    for call in range(1, QUICK_CALLS + 1):
        started = time.perf_counter()
        runner.infer(batch)
        elapsed_ms = (time.perf_counter() - started) * 1000
        rows.append(dict(test_position=0, call_index=call, latency_ms=elapsed_ms, label=QUICK_CHECK_LABEL))
    return rows


def predict(args):
    images = FoldImages(args.fold, args.inputs, "test")
    key = dict(fold=args.fold, inputs=args.inputs, model=args.model, path=args.path)
    t3_inference.setup_backend(args.path)
    fp32 = []
    invalid_reference = []
    if args.path in INT8_PATHS:
        fp32_runner = make_runner(args.fold, args.inputs, args.model, args.path.removesuffix("_int8"))
        with fp32_runner.context:
            for position in range(PROOF_IMAGES):
                logits = read_logits(fp32_runner, images.image(position)[None], key, position)
                if not np.isfinite(logits).all():
                    invalid_reference.append(position)
                    print(f"WARNING: non-finite FP32 proof reference for {key}, test position {position}: {logits}",
                          flush=True)
                fp32.append(logits.astype(np.float64))
        del fp32_runner

    runner = make_runner(args.fold, args.inputs, args.model, args.path)
    predictions = []
    largest = 0.0
    timings = []
    with runner.context:
        if args.pilot_timing:
            timings = quick_check(runner, images.image(0)[None])
        for position, row in enumerate(images.rows):
            logits = read_logits(runner, images.image(position)[None], key, position)
            finite = bool(np.isfinite(logits).all())
            if not finite:
                print(f"WARNING: non-finite output for {key}, test position {position}. "
                      "Saved as class -1 (wrong).", flush=True)
            if position < len(fp32) and finite and position not in invalid_reference:
                largest = max(largest, float(np.abs(logits - fp32[position]).max()))
            predicted = int(logits[0].argmax()) if finite else -1
            predictions.append(dict(**key, test_position=position, relative_path=row["relative_path"],
                                    group=row["group"], true_class=int(row["class_index"]),
                                    predicted_class=predicted, top_score=float(logits[0, predicted]) if finite else float("nan")))

    with atomic_output(args.output) as temporary:
        temporary.mkdir()
        save_csv(temporary / "predictions.csv", PREDICTION_FIELDS, predictions)
        if fp32:
            proof = dict(**key, images=PROOF_IMAGES, max_abs_output_difference=largest,
                         status="PASS" if largest > 0 and not invalid_reference else "FAIL")
            save_csv(temporary / "int8_proof.csv", PROOF_FIELDS, [proof])
        if timings:
            save_csv(temporary / "quick_check.csv", QUICK_FIELDS, timings)

    if invalid_reference:
        raise RuntimeError(f"{key}: non-finite FP32 proof reference at test positions {invalid_reference}")
    if fp32 and largest == 0:
        raise RuntimeError(f"{key}: no finite FP32/INT8 logit difference on {PROOF_IMAGES} proof images")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=FOLDS, required=True)
    parser.add_argument("--inputs", choices=INPUTS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--path", choices=PATHS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-timing", action="store_true")
    args = parser.parse_args()
    deployment = args.fold == 1 and args.inputs == "all48"
    if not deployment and args.path != "torch_cuda":
        parser.error("ONNX paths require fold 1 and all48")
    if not deployment and args.pilot_timing:
        parser.error("Pilot timing requires fold 1 and all48")
    predict(args)


if __name__ == "__main__":
    main()
