"""Build the fixed HSRS-SC resized cache and training-only fold statistics."""

import shutil
import sys
from collections import Counter

sys.dont_write_bytecode = True

import numpy as np

from t3_common import read_csv, save_json
from t4_common import (CACHE, CACHE_SHAPE, CLASSES, FOLDS, GROUPS, PARTS, RESIZED,
                       data_path, open_cache, output_lock, read_tiff, resize_cube,
                       split_rows, stats_path)


MIN_FREE_BYTES = 15_000_000_000


def validate_splits(groups):
    indices = {row["relative_path"]: index for index, row in enumerate(groups)}
    if len(groups) != CACHE_SHAPE[0] or len(indices) != len(groups):
        raise ValueError(f"Expected {CACHE_SHAPE[0]} unique images in {GROUPS}")
    if len({row["group"] for row in groups}) != 735:
        raise ValueError(f"Expected 735 groups in {GROUPS}")
    for row in groups:
        path = data_path(row["relative_path"])
        if (row["class_name"] != path.parent.name
                or int(row["class_index"]) != CLASSES.index(path.parent.name)):
            raise ValueError(f"Inconsistent group label: {row}")

    tested = Counter()
    training = {}
    for fold in FOLDS:
        seen = set()
        group_part = {}
        for part in PARTS:
            rows = split_rows(fold, part)
            if part == "train":
                training[fold] = [indices[row["relative_path"]] for row in rows]
            for row in rows:
                path = row["relative_path"]
                if path in seen or path not in indices:
                    raise ValueError(f"Fold {fold}: duplicate or unknown image {path}")
                seen.add(path)
                expected = groups[indices[path]]
                for field in ("class_index", "class_name", "group"):
                    if row[field] != expected[field]:
                        raise ValueError(f"Fold {fold}: {field} differs from the group list for {path}")
                if group_part.setdefault(row["group"], part) != part:
                    raise ValueError(f"Fold {fold}: group {row['group']} crosses parts")
                if part == "test":
                    if int(expected["test_fold"]) != fold:
                        raise ValueError(f"Fold {fold}: test_fold differs for {path}")
                    tested[path] += 1
        if seen != indices.keys():
            raise ValueError(f"Fold {fold}: does not contain every group-list image")
    if tested != Counter(dict.fromkeys(indices, 1)):
        raise ValueError("Every image must appear in exactly one test fold")
    return training


def make_cache(groups):
    if RESIZED.exists():
        return
    # A terminated process can leave this one private building file. A restart reclaims it.
    temporary = CACHE / ".HSRS-SC_resized.building.npy"
    temporary.unlink(missing_ok=True)
    free = shutil.disk_usage(CACHE).free
    if free < MIN_FREE_BYTES:
        raise OSError(f"Need {MIN_FREE_BYTES:,} free bytes at {CACHE}; found {free:,}")
    try:
        resized = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.int16, shape=CACHE_SHAPE)
        try:
            for index, row in enumerate(groups):
                cube = read_tiff(data_path(row["relative_path"]))
                resized[index] = resize_cube(cube)
                if (index + 1) % 100 == 0 or index + 1 == len(groups):
                    print(f"Validated and resized {index + 1}/{len(groups)} images", flush=True)
            resized.flush()
        finally:
            del resized  # Close the mapping before renaming on Windows.
        temporary.rename(RESIZED)
    finally:
        temporary.unlink(missing_ok=True)


def write_stats(cache, fold, indices):
    output = stats_path(fold)
    if output.is_file():
        return
    sums = np.zeros(48, dtype=np.float64)
    squares = np.zeros_like(sums)
    for index in indices:
        pixels = cache[index].astype(np.float64)
        sums += pixels.sum(axis=(1, 2))
        squares += np.square(pixels).sum(axis=(1, 2))
    count = len(indices) * CACHE_SHAPE[2] * CACHE_SHAPE[3]
    mean = sums / count
    std = np.sqrt(squares / count - mean ** 2)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError(f"Fold {fold}: invalid training band statistics")
    save_json(output, dict(fold=fold, training_images=len(indices), pixels_per_band=count,
                           mean=mean.tolist(), std=std.tolist()))
    print(f"Wrote fold {fold} statistics from {len(indices)} training images", flush=True)


def main():
    groups = read_csv(GROUPS)
    training = validate_splits(groups)
    with output_lock(CACHE / ".prepare.lock"):
        make_cache(groups)
        cache = open_cache()
        for fold, indices in training.items():
            write_stats(cache, fold, indices)


if __name__ == "__main__":
    main()
