"""Compare the default and the selective INT8 recipe on the NPU and CPU, for all 12 models.

Run with npu_env. It calls quant_env once to make the selective INT8 files.
Calibration: the first 300 training images, as before. Comparison: the next 300 training images.
Never uses validation or test images. Writes to results_new/t3_int8_probe2, refuses to overwrite.
"""

import argparse
import csv
import gc
import subprocess
import sys
import time
import traceback
from math import exp, log
from pathlib import Path
from statistics import mean, median

sys.dont_write_bytecode = True

from t1_run_all import ac_status, stay_awake
from t1_worker import MODELS
from t3_common import CALIB_COUNT, DATA, RESULTS, model_stem, onnx_path, prepared_paths, read_csv

OUTPUT = RESULTS / "t3_int8_probe2"
QUANT_PYTHON = RESULTS.parent / "quant_env" / "Scripts" / "python.exe"
AID_MODELS = ("mobilenet_v3_small", "repvit_m0_9", "starnet_s4", "shufflenet_v2_x1_0", "mambaout_kobe")
CASES = (*(("EuroSAT", model) for model in MODELS), *(("AID", model) for model in AID_MODELS))
DEVICES = ("NPU", "CPU")
VARIANTS = ("fp32", "int8_default", "int8_selective")
IMAGES = 300
SETTLE = 200
TIMED = 100
MIN_AGREEMENT = 0.95  # Fixed before the first run.


def variant_path(dataset, model, variant):
    if variant == "int8_selective":
        return OUTPUT / "models" / f"{model_stem(dataset, model)}_int8_selective.onnx"
    if variant == "int8_default":
        stem = model_stem(dataset, model)
        return RESULTS / "t3_int8_models_performance" / stem / f"{stem}_int8.onnx"
    return onnx_path(dataset, model)


def make_models():
    """quant_env: the settings of t3_quantize.py plus the floating-point nodes."""
    import nncf
    import numpy as np
    import onnx

    from t3_preprocess import normalize_rgb
    from t3_quantize import float_nodes

    for dataset, name in CASES:
        images = np.load(prepared_paths(dataset)[2], mmap_mode="r", allow_pickle=False)
        source = onnx.load(onnx_path(dataset, name))
        input_name = source.graph.input[0].name
        calibration = nncf.Dataset(range(CALIB_COUNT), lambda index: {input_name: normalize_rgb(images[index])})
        kept = float_nodes(source)
        quantized = nncf.quantize(source, calibration, subset_size=CALIB_COUNT,
                                  preset=nncf.QuantizationPreset.PERFORMANCE,
                                  ignored_scope=nncf.IgnoredScope(names=kept))
        target = variant_path(dataset, name, "int8_selective")
        onnx.save(quantized, target)
        print(f"Made {target.name}, {len(kept)} nodes kept in floating point", flush=True)


def load_images(dataset):
    from t3_preprocess import decode_rgb, prepare_rgb

    rows = [row for row in read_csv(prepared_paths(dataset)[0]) if row["split"] == "train"]
    rows.sort(key=lambda row: int(row["position"]))
    rows = rows[CALIB_COUNT:CALIB_COUNT + IMAGES]
    if len(rows) != IMAGES:
        raise ValueError(f"Expected {IMAGES} training images for {dataset}, found {len(rows)}")
    return [prepare_rgb(decode_rgb((DATA / row["relative_path"]).read_bytes())) for row in rows]


def open_variant(path, device):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=[("OpenVINOExecutionProvider", {"device_type": device})])
    session.disable_fallback()
    if session.get_providers()[0] != "OpenVINOExecutionProvider":
        raise RuntimeError(f"OpenVINO is not the first provider: {session.get_providers()}")
    name = session.get_inputs()[0].name
    return lambda batch: session.run(None, {name: batch})[0]


def classes(run, images):
    """Predicted classes, with -1 for a non-finite output."""
    import numpy as np

    outputs = [run(image)[0] for image in images]
    return [int(output.argmax()) if np.isfinite(output).all() else -1 for output in outputs]


def test(dataset, model, images, results):
    expected = classes(open_variant(variant_path(dataset, model, "fp32"), "CPU"), images)
    for device in DEVICES:
        for variant in VARIANTS:
            row = dict(dataset=dataset, model=model, device=device, variant=variant, latency_ms="",
                       same_class_as_fp32_cpu="", non_finite="", images=len(images), error="")
            try:
                run = open_variant(variant_path(dataset, model, variant), device)
                for index in range(SETTLE):
                    run(images[index % len(images)])
                times = []
                for index in range(TIMED):
                    start = time.perf_counter()
                    run(images[index])
                    times.append((time.perf_counter() - start) * 1000)
                predicted = classes(run, images)
                row.update(latency_ms=median(times), non_finite=predicted.count(-1),
                           same_class_as_fp32_cpu=sum(a == b for a, b in zip(predicted, expected)))
                del run
                gc.collect()
                print(f"{dataset} {model} {device} {variant}: {row['latency_ms']:.2f} ms, "
                      f"same class {row['same_class_as_fp32_cpu']}/{len(images)}", flush=True)
            except Exception as error:
                row["error"] = str(error)[:500]
                traceback.print_exc()
            results.append(row)


def report(results):
    good = {(row["dataset"], row["model"], row["device"], row["variant"]): row
            for row in results if not row["error"]}
    for device in DEVICES:
        for variant in VARIANTS[1:]:
            rows = [good.get((*case, device, variant)) for case in CASES]
            passed = sum(row is not None and row["same_class_as_fp32_cpu"] >= MIN_AGREEMENT * row["images"]
                         for row in rows)
            ratios = [log(row["latency_ms"] / good[(*case, device, "fp32")]["latency_ms"])
                      for case, row in zip(CASES, rows)
                      if case[0] == "EuroSAT" and row and (*case, device, "fp32") in good]
            speed = f"{exp(mean(ratios)):.2f}" if ratios else "none"
            print(f"{device} {variant}: {passed}/{len(CASES)} cases keep at least {MIN_AGREEMENT:.0%} of "
                  f"predictions; EuroSAT latency relative to FP32 {speed} (geometric mean)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().make:
        make_models()
        return 0
    if ac_status() != "online":
        parser.error("The charger must be connected")
    missing = [str(variant_path(*case, variant)) for case in CASES for variant in VARIANTS[:2]
               if not variant_path(*case, variant).is_file()]
    if missing:
        parser.error(f"Missing models: {', '.join(missing)}")

    (OUTPUT / "models").mkdir(parents=True)
    results = []
    with stay_awake(True):
        subprocess.run([str(QUANT_PYTHON), "-B", "-X", "utf8", str(Path(__file__).resolve()), "--make"], check=True)
        from t3_inference import setup_backend

        setup_backend("ort_ov_npu")
        images = {dataset: load_images(dataset) for dataset in dict(CASES)}
        for dataset, model in CASES:
            test(dataset, model, images[dataset], results)
    with (OUTPUT / "results.csv").open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    report(results)
    errors = sum(bool(row["error"]) for row in results)
    print(f"INT8 probe 2 finished with {errors} errors. Results: {OUTPUT}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
