"""File layout and NumPy/Pillow preprocessing for HSRS-SC."""

import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from PIL import Image

from t3_common import INT8_PATHS, MODELS, RESULTS, ROOT, atomic_output, read_csv


DATASET = "HSRS-SC"
DATA = ROOT / "data"
SPLITS = RESULTS / "t4_splits"
GROUPS = SPLITS / "HSRS-SC_groups.csv"
CACHE = RESULTS / "t4_cache"
RESIZED = CACHE / "HSRS-SC_resized.npy"
FOLDS = (1, 2, 3, 4, 5)
PARTS = ("train", "val", "test")
FOLD_SIZES = ((905, 208, 272), (905, 208, 272), (904, 208, 273),
              (904, 208, 273), (882, 208, 295))
INPUTS = ("all48", "rgb3")
PATHS = ("torch_cuda", "ort_cuda", "ort_ov_npu", "ort_ov_npu_int8",
         "ort_ov_cpu", "ort_ov_cpu_int8")
CLASSES = ("agriculture", "building", "city building", "idle region", "water")
RGB_BANDS = (18, 12, 6)
OTHER_BANDS = tuple(band for band in range(48) if band not in RGB_BANDS)
RAW_SHAPE = (48, 256, 256)
IMAGE_SHAPE = (48, 224, 224)
CACHE_SHAPE = (1385, *IMAGE_SHAPE)
TIFF_BYTES = 6_390_162
HEADER_BYTES = 49_256
HEADER_MD5 = "d585f4204fed8f9b1d1a507149ba7a27"
TRAIN_FILES = ("checkpoint.pth", "history.csv", "training.json")
EXPORT_FILES = ("model.onnx", "export_check.json")
QUANT_FILES = ("model_int8.onnx", "quantization.csv")
KEY_FIELDS = ("fold", "inputs", "model", "path")
PREDICTION_FIELDS = (*KEY_FIELDS, "test_position", "relative_path", "group", "true_class",
                     "predicted_class", "top_score")
PROOF_FIELDS = (*KEY_FIELDS, "images", "max_abs_output_difference", "status")
QUICK_CHECK_LABEL = "quick check, not for the paper"
QUICK_CALLS = 50
MAX_LOGIT_DIFFERENCE = 0.01


def stats_path(fold):
    return CACHE / f"HSRS-SC_fold{fold}_band_stats.json"


def model_folder(fold, inputs, model):
    return RESULTS / "t4_models" / f"fold{fold}" / inputs / model


def split_rows(fold, part):
    path = SPLITS / f"HSRS-SC_fold{fold}_split.csv"
    rows = [row for row in read_csv(path) if row["split"] == part]
    expected = FOLD_SIZES[fold - 1][PARTS.index(part)]
    if [int(row["position"]) for row in rows] != list(range(expected)):
        raise ValueError(f"Expected {expected} ordered {part} positions in {path}")
    return rows


def data_path(relative_path):
    # The supplied CSVs start at HSRS-SC/HSI, relative to data/.
    relative = Path(relative_path)
    if (relative.anchor or len(relative.parts) != 4 or relative.parts[:2] != (DATASET, "HSI")
            or relative.parts[2] not in CLASSES or relative.suffix != ".tif"):
        raise ValueError(f"Unexpected HSRS-SC relative path: {relative_path}")
    return DATA / relative


def read_tiff(path):
    size = path.stat().st_size
    if size != TIFF_BYTES:
        raise ValueError(f"{path}: expected {TIFF_BYTES} bytes, found {size}")
    with path.open("rb") as source:
        header_md5 = hashlib.md5(source.read(HEADER_BYTES), usedforsecurity=False).hexdigest()
    if header_md5 != HEADER_MD5:
        raise ValueError(f"{path}: expected TIFF header MD5 {HEADER_MD5}, got {header_md5}")
    return np.fromfile(path, dtype="<i2", count=48 * 256 * 256, offset=HEADER_BYTES).reshape(RAW_SHAPE)


def resize_cube(cube):
    resized = np.empty(IMAGE_SHAPE, dtype=np.int16)
    for band, pixels in enumerate(cube):
        image = Image.fromarray(pixels.astype(np.float32))  # Pillow mode F
        interpolated = image.resize((224, 224), Image.Resampling.BILINEAR)
        resized[band] = np.rint(np.asarray(interpolated)).astype(np.int16)
    return resized


def normalize_cube(cube, mean, std, inputs="all48"):
    normalized = cube.astype(np.float32)
    normalized -= np.asarray(mean, dtype=np.float32).reshape(48, 1, 1)
    normalized /= np.asarray(std, dtype=np.float32).reshape(48, 1, 1)
    if inputs == "rgb3":
        normalized[list(OTHER_BANDS)] = 0
    return normalized


def open_cache():
    cache = np.load(RESIZED, mmap_mode="r", allow_pickle=False)
    if cache.shape != CACHE_SHAPE or cache.dtype != np.int16:
        raise ValueError(f"Unexpected resized cache: {cache.shape}, {cache.dtype}")
    return cache


class FoldImages:
    def __init__(self, fold, inputs, part):
        self.rows = split_rows(fold, part)
        positions = {row["relative_path"]: index for index, row in enumerate(read_csv(GROUPS))}
        self.indices = [positions[row["relative_path"]] for row in self.rows]
        self.cache = open_cache()
        stats = read_json(stats_path(fold))
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        if (stats["fold"] != fold or stats["training_images"] != FOLD_SIZES[fold - 1][0]
                or self.mean.shape != (48,) or self.std.shape != (48,)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all()
                or np.any(self.std <= 0)):
            raise ValueError(f"Invalid band statistics for fold {fold}")
        self.inputs = inputs

    def __len__(self):
        return len(self.rows)

    def image(self, position):
        return normalize_cube(self.cache[self.indices[position]], self.mean, self.std, self.inputs)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def spectral_convolutions(model):
    graph = model.graph
    convolutions = [node for node in graph.node if node.op_type == "Conv"]
    if len(convolutions) < 2:
        raise ValueError("Expected the spectral convolution and the original stem in the ONNX graph")
    first, second = convolutions[:2]
    weights = {tensor.name: tuple(tensor.dims) for tensor in graph.initializer}
    first_shape = weights.get(first.input[1], ())
    second_shape = weights.get(second.input[1], ())
    second_groups = next((attr.i for attr in second.attribute if attr.name == "group"), 1)
    if (first.input[0] != graph.input[0].name or first_shape != (3, 48, 1, 1)
            or len(first.input) != 2):
        raise ValueError(f"Expected a bias-free spectral convolution on the graph input, found {first_shape}")
    if len(second_shape) != 4 or second_shape[1] * second_groups != 3 or not second.name:
        raise ValueError(f"Expected a named original stem with three input channels, "
                         f"found {second.name!r}, weights {second_shape}, groups {second_groups}")
    return first, second


@contextmanager
def output_lock(path):
    """Serialize a Windows output operation. The OS releases the lock on interruption."""
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def publish_model_files(folder, names, write_files):
    """Stage a pair of adjacent outputs so publication can resume between renames."""
    staged = folder / f".{names[0]}.ready"
    with output_lock(folder / f".{names[0]}.lock"):
        targets = [folder / name for name in names]
        if all(target.is_file() for target in targets):
            return
        if not staged.is_dir():
            if any(target.exists() for target in targets):
                raise FileExistsError(f"Incomplete existing outputs in {folder}: {names}")
            with atomic_output(staged) as temporary:
                temporary.mkdir()
                write_files(temporary)
                if not all((temporary / name).is_file() for name in names):
                    raise RuntimeError(f"Missing staged output in {temporary}: {names}")
        for target in targets:
            source = staged / target.name
            if source.is_file():
                source.rename(target)  # Windows refuses to replace an existing target.
            elif not target.is_file():
                raise FileNotFoundError(source)
        staged.rmdir()
