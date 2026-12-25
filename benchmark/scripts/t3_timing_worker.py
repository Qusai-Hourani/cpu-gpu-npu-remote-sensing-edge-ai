"""Run one fresh-process T3 latency or pipeline worker."""

import argparse
import random
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

from t1_prepare import INPUTS, INPUT_SHAPE
from t1_worker import (FIELDS, GPU_MODES, MODELS, PAUSES, WARMUP_CALLS, cell_telemetry,
                       make_ort_runner, set_affinity, timestamp)
from t2_worker import measure, write_csv
from t3_common import (DATA, DATASETS, INT8_PATHS, KEY_FIELDS, LATENCY_PATHS, MISMATCH_FIELDS,
                       PIPELINE_PATHS, atomic_output, read_csv, save_csv, test_rows)
from t3_inference import make_runner, open_ort_session, setup_backend


SETTLE_CALLS = {0: 200, 5: 100, 20: 100}
PIPELINE_WARMUP = 50
PIPELINE_FIELDS = (*KEY_FIELDS, "session", "gpu_mode", "test_position", "true_class",
                   "predicted_class", "decode_ms", "prepare_ms", "to_device_ms",
                   "inference_ms", "output_ms", "total_ms")


def make_int8_latency_runner(path, model, images):
    session = open_ort_session(path, "EuroSAT", model)
    input_name = session.get_inputs()[0].name
    feeds = [{input_name: image[None]} for image in images]

    def run(index):
        feed = feeds[index]
        start = time.perf_counter()
        session.run(None, feed)
        end = time.perf_counter()
        return (end - start) * 1000, None, None, end

    return run


def latency(args):
    import numpy as np

    set_affinity("default")
    images = np.load(INPUTS, allow_pickle=False)
    if images.shape != INPUT_SHAPE or images.dtype != np.float32:
        raise ValueError(f"Unexpected T1 inputs: {images.shape}, {images.dtype}")
    setup_backend(args.path)
    rng = random.Random(args.session)
    models = list(args.models)
    rng.shuffle(models)
    failed = False
    for model in models:
        pauses = list(PAUSES)
        rng.shuffle(pauses)
        output = args.output / f"{model}.csv"
        if output.is_file():
            continue
        try:
            results = latency_model(args, model, images, pauses)
            save_csv(output, ("dataset", *FIELDS), results)
        except Exception:
            print(f"Latency failed for EuroSAT/{model}/{args.path}", file=sys.stderr, flush=True)
            traceback.print_exc()
            failed = True
    return int(failed)


def latency_model(args, model, images, pauses):
    if args.path in INT8_PATHS:
        run = make_int8_latency_runner(args.path, model, images)
    else:
        run, _ = make_ort_runner(args.path, model, images)
    results = []
    for index in range(WARMUP_CALLS):
        run(index)
    for order, pause in enumerate(pauses, start=1):
        stamps = []
        rows = measure(run, pause, args.calls, warmup=SETTLE_CALLS[pause],
                       collect=lambda _: stamps.append(timestamp()))
        rows[0]["cell_telemetry"] = cell_telemetry()
        labels = dict(dataset="EuroSAT", model=model, path=args.path, session=args.session,
                      affinity="default", gpu_mode=args.gpu_mode, cell_order=order, pause_target_ms=pause)
        results.extend({**labels, **row, "timestamp": stamp} for row, stamp in zip(rows, stamps))
    return results


def pipeline(args):
    from t3_preprocess import decode_rgb, prepare_rgb

    split = test_rows(args.dataset, max(PIPELINE_WARMUP, args.calls))
    encoded = [(DATA / row["relative_path"]).read_bytes() for row in split]
    reference_rows = read_csv(args.reference)[:args.calls]
    if len(reference_rows) != args.calls:
        raise ValueError(f"Expected {args.calls} reference predictions in {args.reference}")
    for position, row in enumerate(reference_rows):
        if ((row["dataset"], row["model"], row["path"]) != (args.dataset, args.model, args.path)
                or int(row["test_position"]) != position
                or row["true_class"] != split[position]["class_index"]):
            raise ValueError(f"Reference prediction does not match test position {position} in {args.reference}")
    expected = [int(row["predicted_class"]) for row in reference_rows]

    setup_backend(args.path)
    runner = make_runner(args.path, args.dataset, args.model)
    now = time.perf_counter
    labels = dict(dataset=args.dataset, model=args.model, path=args.path, session=args.session)
    rows, mismatches = [], []
    with runner.context:
        for image_bytes in encoded[:PIPELINE_WARMUP]:
            runner.logits(prepare_rgb(decode_rgb(image_bytes)))[0].argmax()
        for position, image_bytes in enumerate(encoded[:args.calls]):
            start = now()
            image = decode_rgb(image_bytes)
            decoded = now()
            batch = prepare_rgb(image)
            prepared = now()
            if runner.to_device is not None:
                batch = runner.to_device(batch)
            inference_start = now()
            output = runner.infer(batch)
            inferred = now()
            predicted = int(runner.to_host(output)[0].argmax())
            end = now()

            to_device_ms = (inference_start - prepared) * 1000 if runner.to_device is not None else None
            rows.append(dict(**labels, gpu_mode=args.gpu_mode, test_position=position,
                             true_class=int(split[position]["class_index"]), predicted_class=predicted,
                             decode_ms=(decoded - start) * 1000, prepare_ms=(prepared - decoded) * 1000,
                             to_device_ms=to_device_ms, inference_ms=(inferred - inference_start) * 1000,
                             output_ms=(end - inferred) * 1000, total_ms=(end - start) * 1000))
            if predicted != expected[position]:
                mismatches.append(dict(**labels, test_position=position, expected_class=expected[position],
                                       predicted_class=predicted))

    with atomic_output(args.output) as temporary:
        temporary.mkdir()
        write_csv(temporary / "timings.csv", PIPELINE_FIELDS, rows)
        write_csv(temporary / "mismatches.csv", MISMATCH_FIELDS, mismatches)
    for row in mismatches:
        print(f"Pipeline prediction mismatch: {row}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("B", "C"), required=True)
    parser.add_argument("--path", choices=PIPELINE_PATHS, required=True)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--calls", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if not 1 <= args.calls <= INPUT_SHAPE[0] or args.session < 1:
        parser.error("Calls must be in [1, 200] and the session must be positive")
    if args.stage == "B":
        if not args.models or args.path not in LATENCY_PATHS:
            parser.error("Stage B requires --models and an OpenVINO path")
        return latency(args)
    else:
        if not all((args.dataset, args.model, args.reference)):
            parser.error("Stage C requires --dataset, --model and --reference")
        pipeline(args)
        return 0


if __name__ == "__main__":
    sys.exit(main())
