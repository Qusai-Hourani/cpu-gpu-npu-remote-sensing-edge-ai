"""Recreate the June split and cache resize-only images using ai_env."""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from t0_idle_gap import SEED, make_test_loader
from t3_common import (CALIB_COUNT, CLASS_COUNTS, DATA, DATASETS, ROOT, atomic_output,
                       prepared, prepared_paths, save_csv, save_json)


SPLIT_FIELDS = ("split", "position", "relative_path", "class_index", "class_name")
CHECK_IMAGES = 20
MAX_DIFFERENCE = 1e-5


def cache_images(path, base, indices):
    import numpy as np

    from t3_preprocess import RGB_SHAPE, decode_rgb, resize_rgb

    if path.is_file():
        return
    with atomic_output(path) as temporary:
        images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                          shape=(len(indices), *RGB_SHAPE))
        try:
            for position, index in enumerate(indices):
                images[position] = resize_rgb(decode_rgb(base.samples[index][0]))
            images.flush()
        finally:
            # Close the mapping before renaming the file on Windows.
            del images


def prepare(dataset):
    if prepared(dataset):
        return

    import numpy as np
    import torch
    from torch.utils.data import random_split

    from t3_preprocess import preprocess

    sys.path.insert(0, str(ROOT / "main_scripts"))
    from benchmark_train_gpu_v4_convergence_resisc45 import load_base_dataset

    base = load_base_dataset(dataset, DATA)
    if len(base.classes) != CLASS_COUNTS[dataset]:
        raise ValueError(f"Expected {CLASS_COUNTS[dataset]} classes for {dataset}, got {len(base.classes)}")
    total = len(base)
    train_size, val_size = int(0.8 * total), int(0.1 * total)
    train, val, test = random_split(base, (train_size, val_size, total - train_size - val_size),
                                   generator=torch.Generator().manual_seed(SEED))
    if len(train) < CALIB_COUNT or len(test) < CHECK_IMAGES:
        raise ValueError(f"{dataset} has only {len(train)} training and {len(test)} test images")

    split_path, test_path, calib_path, check_path = prepared_paths(dataset)
    if not check_path.is_file():
        # The T0 transform is identical for both of its datasets; apply it to RESISC45 too.
        t0_loader, _ = make_test_loader(dataset if dataset != "RESISC45" else "EuroSAT")
        reference = t0_loader.dataset.dataset.transform
        largest = 0.0
        for index in test.indices[:CHECK_IMAGES]:
            file, _ = base.samples[index]
            image, _ = base[index]
            expected = reference(image).numpy()[None]
            largest = max(largest, float(np.max(np.abs(preprocess(file) - expected))))
        if largest > MAX_DIFFERENCE:
            raise ValueError(f"{dataset} preprocessing max absolute difference {largest:.9g} "
                             f"exceeds {MAX_DIFFERENCE:.9g} on {CHECK_IMAGES} test images")
        save_json(check_path, {"dataset": dataset, "images": CHECK_IMAGES,
                               "max_abs_difference": largest, "limit": MAX_DIFFERENCE})

    if not split_path.is_file():
        rows = []
        for name, subset in (("train", train), ("val", val), ("test", test)):
            for position, index in enumerate(subset.indices):
                file, label = base.samples[index]
                rows.append(dict(split=name, position=position,
                                 relative_path=Path(file).relative_to(DATA).as_posix(),
                                 class_index=label, class_name=base.classes[label]))
        save_csv(split_path, SPLIT_FIELDS, rows)

    cache_images(test_path, base, test.indices)
    cache_images(calib_path, base, train.indices[:CALIB_COUNT])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    for dataset in parser.parse_args().datasets:
        prepare(dataset)


if __name__ == "__main__":
    main()
