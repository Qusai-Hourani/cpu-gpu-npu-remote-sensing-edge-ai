"""Export fold 1 all48 models and compare every test output on the CPU."""

import argparse
import sys

sys.dont_write_bytecode = True

import numpy as np
import onnx
import onnxruntime as ort
import torch

from t3_common import save_json
from t4_common import (CLASSES, EXPORT_FILES, IMAGE_SHAPE, MAX_LOGIT_DIFFERENCE, MODELS, FoldImages,
                       model_folder, publish_model_files, read_json, spectral_convolutions)
from t4_model import load_checkpoint

from export_converged_3datasets_to_onnx import OPSET_VERSION


@torch.no_grad()
def write_export(folder, model_name, checkpoint):
    filename = folder / EXPORT_FILES[0]
    model = load_checkpoint(model_name, checkpoint)
    torch.onnx.export(model, torch.zeros((1, *IMAGE_SHAPE), dtype=torch.float32), str(filename),
                      export_params=True, opset_version=OPSET_VERSION, dynamo=False,
                      do_constant_folding=True, input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}})
    onnx.checker.check_model(str(filename))
    spectral_convolutions(onnx.load(filename))

    session = ort.InferenceSession(str(filename), providers=["CPUExecutionProvider"])
    session.disable_fallback()
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Expected CPU-only validation, found {session.get_providers()}")
    images = FoldImages(1, "all48", "test")
    largest = 0.0
    different = 0
    for position in range(len(images)):
        batch = images.image(position)[None]
        torch_logits = model(torch.from_numpy(batch)).numpy()
        ort_logits = session.run(["logits"], {"input": batch})[0]
        for name, logits in (("PyTorch", torch_logits), ("ONNX Runtime", ort_logits)):
            if logits.shape != (1, len(CLASSES)) or not np.isfinite(logits).all():
                raise ValueError(f"{model_name}: invalid {name} logits at test position {position}: {logits}")
        largest = max(largest, float(np.abs(ort_logits.astype(np.float64) - torch_logits).max()))
        different += int(ort_logits.argmax() != torch_logits.argmax())

    passed = different == 0 and largest <= MAX_LOGIT_DIFFERENCE
    save_json(folder / EXPORT_FILES[1], dict(fold=1, inputs="all48", model=model_name,
                                             test_images=len(images), max_abs_logit_difference=largest,
                                             different_classes=different, max_allowed_difference=MAX_LOGIT_DIFFERENCE,
                                             status="PASS" if passed else "FAIL"))
    print(f"{model_name}: CPU export check on {len(images)} images, {different} differing classes, "
          f"max absolute logit difference {largest:.6g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    failed = False
    for model in args.models:
        folder = model_folder(1, "all48", model)
        checkpoint = folder / "checkpoint.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        publish_model_files(folder, EXPORT_FILES, lambda temporary: write_export(temporary, model, checkpoint))
        failed |= read_json(folder / EXPORT_FILES[1])["status"] != "PASS"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
