"""Find out why the INT8 ONNX models are slow on the NPU, and which INT8 format runs well.

Run with npu_env. It calls quant_env once to make the extra INT8 files.
Uses calibration (training) images only, never validation or test images.
Writes to results_new/t3_int8_probe and refuses to overwrite.
"""

import argparse
import csv
import gc
import subprocess
import sys
import time
import traceback
from pathlib import Path
from statistics import median

sys.dont_write_bytecode = True

from t1_run_all import stay_awake
from t3_common import RESULTS, model_stem, onnx_path, prepared_paths

OUTPUT = RESULTS / "t3_int8_probe"
QUANT_PYTHON = RESULTS.parent / "quant_env" / "Scripts" / "python.exe"
CASES = (("EuroSAT", "mobilenet_v2"), ("EuroSAT", "shvit_s4"), ("AID", "mambaout_kobe"))
DEVICES = ("NPU", "CPU")
SETTLE = {"NPU": 300, "CPU": 100}
TIMED = 100
VARIANTS = (  # name, file, runtime
    ("fp32_onnx_openvino", "fp32", "ov"),
    ("int8_onnx_mixed_ort", "onnx_mixed", "ort"),
    ("int8_onnx_mixed_ort_noopt", "onnx_mixed", "ort_noopt"),
    ("int8_onnx_mixed_openvino", "onnx_mixed", "ov"),
    ("int8_onnx_performance_openvino", "onnx_performance", "ov"),
    ("int8_ir_mixed_openvino", "ir_mixed", "ov"),
    ("int8_ir_performance_openvino", "ir_performance", "ov"),
)


def variant_path(dataset, model, kind):
    if kind == "fp32":
        return onnx_path(dataset, model)
    if kind == "onnx_mixed":
        stem = model_stem(dataset, model)
        return RESULTS / "t3_int8_models" / stem / f"{stem}_int8.onnx"
    suffix = ".onnx" if kind.startswith("onnx") else ".xml"
    return OUTPUT / "models" / f"{model_stem(dataset, model)}_{kind}{suffix}"


def load_images(dataset):
    import numpy as np

    from t3_preprocess import normalize_rgb

    images = np.load(prepared_paths(dataset)[2], allow_pickle=False)
    return [normalize_rgb(image) for image in images]


def make_models():
    """quant_env: same calibration images and settings as t3_quantize.py, other formats."""
    import nncf
    import onnx
    import openvino as ov

    core = ov.Core()
    for dataset, name in CASES:
        images = load_images(dataset)
        for preset in ("MIXED", "PERFORMANCE"):
            setting = getattr(nncf.QuantizationPreset, preset)
            target = variant_path(dataset, name, f"ir_{preset.lower()}")
            model = core.read_model(onnx_path(dataset, name))
            model.reshape([1, 3, 224, 224])
            quantized = nncf.quantize(model, nncf.Dataset(images), subset_size=len(images), preset=setting)
            ov.save_model(quantized, target, compress_to_fp16=False)
            print(f"Made {target.name}", flush=True)
        source = onnx.load(onnx_path(dataset, name))
        input_name = source.graph.input[0].name
        quantized = nncf.quantize(source, nncf.Dataset([{input_name: image} for image in images]),
                                  subset_size=len(images), preset=nncf.QuantizationPreset.PERFORMANCE)
        target = variant_path(dataset, name, "onnx_performance")
        onnx.save(quantized, target)
        print(f"Made {target.name}", flush=True)


def open_variant(core, path, runtime, device):
    if runtime == "ov":
        model = core.read_model(path)
        model.reshape([1, 3, 224, 224])
        request = core.compile_model(model, device).create_infer_request()
        return lambda batch: request.infer([batch])[0].copy()

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    if runtime == "ort_noopt":
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=options,
                                   providers=[("OpenVINOExecutionProvider", {"device_type": device})])
    session.disable_fallback()
    if session.get_providers()[0] != "OpenVINOExecutionProvider":
        raise RuntimeError(f"OpenVINO is not the first provider: {session.get_providers()}")
    name = session.get_inputs()[0].name
    return lambda batch: session.run(None, {name: batch})[0]


def npu_operators(core, path, image):
    model = core.read_model(path)
    model.reshape([1, 3, 224, 224])
    request = core.compile_model(model, "NPU", {"PERF_COUNT": True}).create_infer_request()
    for _ in range(30):
        request.infer([image])
    return request.get_profiling_info()


def save(name, rows):
    with (OUTPUT / name).open("x", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test(core, dataset, model, images, results, operators):
    reference = open_variant(core, onnx_path(dataset, model), "ov", "CPU")
    expected = [int(reference(image)[0].argmax()) for image in images]
    for device in DEVICES:
        for variant, kind, runtime in VARIANTS:
            row = dict(dataset=dataset, model=model, device=device, variant=variant,
                       latency_ms="", same_class_as_fp32="", images=len(images), error="")
            path = variant_path(dataset, model, kind)
            try:
                run = open_variant(core, path, runtime, device)
                for index in range(SETTLE[device]):
                    run(images[index % len(images)])
                times = []
                for index in range(TIMED):
                    start = time.perf_counter()
                    run(images[index])
                    times.append((time.perf_counter() - start) * 1000)
                row["latency_ms"] = median(times)
                row["same_class_as_fp32"] = sum(
                    int(run(image)[0].argmax()) == label for image, label in zip(images, expected))
                del run
                gc.collect()
                if device == "NPU" and runtime == "ov":
                    for item in npu_operators(core, path, images[0]):
                        operators.append(dict(
                            dataset=dataset, model=model, variant=variant, node_name=item.node_name,
                            node_type=item.node_type, exec_type=item.exec_type,
                            active_us=item.cpu_time.total_seconds() * 1e6))
                print(f"{dataset} {model} {device} {variant}: {row['latency_ms']:.2f} ms, "
                      f"same class {row['same_class_as_fp32']}/{len(images)}", flush=True)
            except Exception as error:
                row["error"] = str(error)[:500]
                traceback.print_exc()
            results.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--make", action="store_true", help=argparse.SUPPRESS)
    if parser.parse_args().make:
        make_models()
        return 0

    (OUTPUT / "models").mkdir(parents=True)
    with stay_awake(True):
        subprocess.run([str(QUANT_PYTHON), "-B", "-X", "utf8", str(Path(__file__).resolve()), "--make"], check=True)
        import openvino as ov

        from t0_idle_gap import setup_openvino_dlls_windows

        setup_openvino_dlls_windows()
        core = ov.Core()
        results, operators = [], []
        for dataset, model in CASES:
            test(core, dataset, model, load_images(dataset), results, operators)
    save("results.csv", results)
    if operators:
        save("npu_operators.csv", operators)
    errors = sum(bool(row["error"]) for row in results)
    print(f"INT8 probe finished with {errors} errors. Results: {OUTPUT}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
