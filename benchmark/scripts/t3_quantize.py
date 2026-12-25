"""Quantize ONNX models with the fixed T3 training-only calibration in quant_env."""

import argparse
import os
import sys
import time
import traceback
from unittest.mock import patch

sys.dont_write_bytecode = True

from t1_worker import MODELS
from t2_worker import write_csv
from t3_common import (CALIB_COUNT, DATASETS, QUANT_FIELDS, atomic_output, onnx_path,
                       prepared_paths, quant_metrics_path)


def float_nodes(model):
    """Nodes the selective INT8 recipe keeps in floating point. Same rule for every model.

    The first convolution, all grouped (depthwise) convolutions, and batch normalisations that
    were not fused on export, with the additions feeding them.
    """
    nodes = list(model.graph.node)
    producer = {output: node for node in nodes for output in node.output}
    convolutions = [node for node in nodes if node.op_type == "Conv"]
    groups = {node.name: next((item.i for item in node.attribute if item.name == "group"), 1)
              for node in convolutions}
    selected = {convolutions[0].name, *(name for name, count in groups.items() if count > 1)}
    for node in nodes:
        if node.op_type != "BatchNormalization":
            continue
        selected.add(node.name)
        pending = [node.input[0]]
        while pending:
            source = producer.get(pending.pop())
            if source is not None and source.op_type == "Add":
                selected.add(source.name)
                pending.extend(source.input)
    if "" in selected:
        raise ValueError("The model has unnamed nodes, so the recipe cannot be applied")
    return sorted(selected)


def quantize(dataset, model):
    target = onnx_path(dataset, model, int8=True)
    metrics = quant_metrics_path(dataset, model)
    if target.is_file() and metrics.is_file():
        return

    import nncf
    import numpy as np
    import onnx

    from t3_preprocess import RGB_SHAPE, normalize_rgb

    images = np.load(prepared_paths(dataset)[2], mmap_mode="r", allow_pickle=False)
    if images.shape != (CALIB_COUNT, *RGB_SHAPE) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected calibration cache for {dataset}: {images.shape}, {images.dtype}")

    source = onnx_path(dataset, model)
    fp32 = onnx.load(source)
    input_name = fp32.graph.input[0].name
    calibration = nncf.Dataset(range(CALIB_COUNT), lambda index: {input_name: normalize_rgb(images[index])})
    kept = float_nodes(fp32)
    start = time.perf_counter()
    int8 = nncf.quantize(fp32, calibration, subset_size=CALIB_COUNT,
                         preset=nncf.QuantizationPreset.PERFORMANCE,
                         ignored_scope=nncf.IgnoredScope(names=kept))
    elapsed = time.perf_counter() - start
    kinds = [node.op_type for node in int8.graph.node]
    with atomic_output(target.parent) as temporary:
        temporary.mkdir()
        output = temporary / target.name
        onnx.save(int8, output)
        write_csv(temporary / metrics.name, QUANT_FIELDS, [dict(
            dataset=dataset, model=model, fp32_bytes=source.stat().st_size,
            int8_bytes=output.stat().st_size, quantize_linear_nodes=kinds.count("QuantizeLinear"),
            dequantize_linear_nodes=kinds.count("DequantizeLinear"), float_nodes=len(kept), quantize_seconds=elapsed,
        )])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    failed = False
    for dataset in args.datasets:
        for model in args.models:
            try:
                quantize(dataset, model)
            except Exception:
                print(f"Quantization failed for {dataset}/{model}", file=sys.stderr, flush=True)
                traceback.print_exc()
                failed = True
    return int(failed)


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        sys.exit(main())
