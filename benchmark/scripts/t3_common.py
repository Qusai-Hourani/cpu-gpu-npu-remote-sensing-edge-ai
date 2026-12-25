"""Paths, schemas and output handling shared by the T3 workers."""

import csv
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from t0_idle_gap import RESULTS, ROOT
from t1_worker import MODELS
from t2_worker import write_csv


DATASETS = ("EuroSAT", "AID", "RESISC45")
CLASS_COUNTS = dict(zip(DATASETS, (10, 30, 45)))
QUICK_MODELS = ("mobilenet_v2", "shvit_s4", "mambaout_kobe")
DATA = ROOT / "data"
SPLITS = RESULTS / "t3_splits"
CACHE = RESULTS / "t3_cache"
INT8_MODELS = RESULTS / "t3_int8_models_selective"  # Older recipes: t3_int8_models, t3_int8_models_performance.
CALIB_COUNT = 300
INT8_PATHS = ("ort_ov_npu_int8", "ort_ov_cpu_int8")
LATENCY_PATHS = ("ort_ov_npu", "ort_ov_cpu", *INT8_PATHS)
ACCURACY_PATHS = ("torch_cuda", *LATENCY_PATHS)
PIPELINE_PATHS = ("torch_cpu", "ort_cuda", *ACCURACY_PATHS)
KEY_FIELDS = ("dataset", "model", "path")
PREDICTION_FIELDS = (*KEY_FIELDS, "test_position", "true_class", "predicted_class", "top_score")
SUMMARY_FIELDS = (*KEY_FIELDS, "correct", "total", "accuracy_percent", "macro_f1",
                  "agreement_with_torch_cuda")
PROOF_FIELDS = (*KEY_FIELDS, "images", "max_abs_output_difference", "status")
QUANT_FIELDS = ("dataset", "model", "fp32_bytes", "int8_bytes", "quantize_linear_nodes",
                "dequantize_linear_nodes", "float_nodes", "quantize_seconds")
MISMATCH_FIELDS = (*KEY_FIELDS, "session", "test_position", "expected_class", "predicted_class")


def model_stem(dataset, model):
    return f"{model}_{dataset.lower()}_converged"


def onnx_path(dataset, model, int8=False):
    stem = model_stem(dataset, model)
    if int8:
        return INT8_MODELS / stem / f"{stem}_int8.onnx"
    return ROOT / "onnx_models_converged_3datasets" / f"{stem}.onnx"


def quant_metrics_path(dataset, model):
    return onnx_path(dataset, model, int8=True).with_name("quantization.csv")


def prepared_paths(dataset):
    return (SPLITS / f"{dataset}_split.csv", CACHE / f"{dataset}_test.npy",
            CACHE / f"{dataset}_calib.npy", CACHE / f"{dataset}_preprocess_check.json")


def prepared(dataset):
    return all(file.is_file() for file in prepared_paths(dataset))


def test_rows(dataset, limit=None):
    rows = [row for row in read_csv(prepared_paths(dataset)[0]) if row["split"] == "test"]
    if [int(row["position"]) for row in rows] != list(range(len(rows))):
        raise ValueError(f"Test split positions are out of sequence for {dataset}")
    if limit is not None and len(rows) < limit:
        raise ValueError(f"{dataset} has {len(rows)} test images, expected at least {limit}")
    return rows[:limit]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


@contextmanager
def atomic_output(path):
    path = path.resolve()
    if not path.is_relative_to(RESULTS.resolve()) or path == RESULTS.resolve():
        raise ValueError(f"Output must be inside {RESULTS}: {path}")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        yield temporary
        # On Windows rename fails if the destination already exists.
        temporary.rename(path)


def save_csv(path, fields, rows):
    with atomic_output(path) as temporary:
        write_csv(temporary, fields, rows)


def save_json(path, value):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
