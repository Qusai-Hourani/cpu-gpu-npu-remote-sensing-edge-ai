"""Save the cached-image predictions of one T3 path, dataset and model."""

import argparse
import sys
from pathlib import Path
from uuid import uuid4

sys.dont_write_bytecode = True

from t1_worker import MODELS
from t2_worker import write_csv
from t3_common import (CLASS_COUNTS, DATASETS, INT8_PATHS, PIPELINE_PATHS, PREDICTION_FIELDS,
                       PROOF_FIELDS, atomic_output, prepared_paths, save_csv, test_rows)
from t3_inference import make_runner, setup_backend


PROOF_IMAGES = 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--path", choices=PIPELINE_PATHS, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    proof_needed = args.path in INT8_PATHS and not args.reference_only
    if args.limit is not None and args.limit < (PROOF_IMAGES if proof_needed else 1):
        parser.error("--limit is too small for this worker")

    import numpy as np

    from t3_preprocess import RGB_SHAPE, normalize_rgb

    images = np.load(prepared_paths(args.dataset)[1], mmap_mode="r", allow_pickle=False)
    split = test_rows(args.dataset)
    if images.shape != (len(split), *RGB_SHAPE) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected test cache for {args.dataset}: {images.shape}, {images.dtype}")
    if args.limit is not None and args.limit > len(split):
        raise ValueError(f"Requested {args.limit} test images but {args.dataset} has {len(split)}")

    key = dict(dataset=args.dataset, model=args.model, path=args.path)
    setup_backend(args.path)
    fp32 = []
    if proof_needed:
        reference = make_runner(args.path.removesuffix("_int8"), args.dataset, args.model)
        with reference.context:
            for image in images[:PROOF_IMAGES]:
                fp32.append(reference.logits(normalize_rgb(image)).astype(np.float64))
        del reference

    runner = make_runner(args.path, args.dataset, args.model)
    predictions = []
    largest = 0.0
    with runner.context:
        for position, row in enumerate(split[:args.limit]):
            logits = runner.logits(normalize_rgb(images[position]))
            if logits.shape != (1, CLASS_COUNTS[args.dataset]):
                raise ValueError(f"Invalid logits for {key}, test position {position}: {logits}")
            finite = bool(np.isfinite(logits).all())
            if not finite:
                print(f"WARNING: non-finite output for {key}, test position {position}. "
                      "Saved as class -1 (wrong).", flush=True)
            if position < len(fp32):
                if fp32[position].shape != logits.shape or not np.isfinite(fp32[position]).all():
                    raise ValueError(f"Invalid FP32 reference logits for {key}, test position {position}")
                largest = max(largest, float(np.max(np.abs(logits - fp32[position]))))
                if position + 1 == PROOF_IMAGES and largest == 0.0:
                    proof = dict(**key, images=PROOF_IMAGES, max_abs_output_difference=largest, status="FAIL")
                    failure = args.output.with_name(f"{args.output.name}.proof_failed.{uuid4().hex}.csv")
                    save_csv(failure, PROOF_FIELDS, [proof])
                    raise RuntimeError(f"{key}: INT8 and FP32 raw outputs are identical on {PROOF_IMAGES} images")
            predicted = int(logits[0].argmax()) if finite else -1
            predictions.append(dict(**key, test_position=position, true_class=int(row["class_index"]),
                                    predicted_class=predicted, top_score=float(logits[0, predicted]) if finite else float("nan")))

    with atomic_output(args.output) as temporary:
        temporary.mkdir()
        write_csv(temporary / "predictions.csv", PREDICTION_FIELDS, predictions)
        if proof_needed:
            proof = dict(**key, images=PROOF_IMAGES, max_abs_output_difference=largest, status="PASS")
            write_csv(temporary / "int8_proof.csv", PROOF_FIELDS, [proof])


if __name__ == "__main__":
    main()
