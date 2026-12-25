"""Apply the T3 selective INT8 recipe to fold 1 all48 ONNX graphs."""

import argparse
import os
import sys
import time
from unittest.mock import patch

sys.dont_write_bytecode = True

from t3_common import CALIB_COUNT, QUANT_FIELDS, save_csv
from t3_quantize import float_nodes
from t4_common import (DATASET, EXPORT_FILES, MODELS, QUANT_FILES, FoldImages, model_folder,
                       publish_model_files, spectral_convolutions)


def write_quantized(folder, model_name, source, training):
    import nncf
    import onnx

    fp32 = onnx.load(source)
    _, stem = spectral_convolutions(fp32)
    kept = sorted(set(float_nodes(fp32)) | {stem.name})
    input_name = fp32.graph.input[0].name
    calibration = nncf.Dataset(range(CALIB_COUNT), lambda index: {input_name: training.image(index)[None]})
    started = time.perf_counter()
    int8 = nncf.quantize(fp32, calibration, subset_size=CALIB_COUNT,
                         preset=nncf.QuantizationPreset.PERFORMANCE,
                         ignored_scope=nncf.IgnoredScope(names=kept))
    elapsed = time.perf_counter() - started
    output = folder / QUANT_FILES[0]
    onnx.save(int8, output)
    kinds = [node.op_type for node in int8.graph.node]
    save_csv(folder / QUANT_FILES[1], QUANT_FIELDS, [dict(
        dataset=DATASET, model=model_name, fp32_bytes=source.stat().st_size,
        int8_bytes=output.stat().st_size, quantize_linear_nodes=kinds.count("QuantizeLinear"),
        dequantize_linear_nodes=kinds.count("DequantizeLinear"), float_nodes=len(kept), quantize_seconds=elapsed,
    )])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    training = FoldImages(1, "all48", "train")
    if len(training) < CALIB_COUNT:
        raise ValueError(f"Need {CALIB_COUNT} ordered training images for calibration")
    for model in args.models:
        folder = model_folder(1, "all48", model)
        source = folder / EXPORT_FILES[0]
        if not source.is_file():
            raise FileNotFoundError(source)
        publish_model_files(folder, QUANT_FILES, lambda temporary: write_quantized(temporary, model, source, training))


if __name__ == "__main__":
    with patch.dict(os.environ, {"CI": "true", "OPENVINO_TELEMETRY_OPTOUT": "1"}):
        main()
