"""Save the first 200 EuroSAT test images from the T0 split."""

import sys
from itertools import islice

sys.dont_write_bytecode = True

from t0_idle_gap import RESULTS, make_test_loader


INPUTS = RESULTS / "t1_inputs.npy"
INPUT_SHAPE = (200, 3, 224, 224)


def main():
    import numpy as np

    if INPUTS.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {INPUTS}")
    loader, _ = make_test_loader("EuroSAT")
    images = np.concatenate([batch.numpy() for batch, _ in islice(loader, 200)])
    if images.shape != INPUT_SHAPE or images.dtype != np.float32:
        raise ValueError(f"Unexpected input shape or dtype: {images.shape}, {images.dtype}")
    INPUTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = INPUTS.with_suffix(".npy.tmp")
    with temporary.open("wb") as output:
        np.save(output, images, allow_pickle=False)
    temporary.rename(INPUTS)
    print(f"Saved {INPUTS}")


if __name__ == "__main__":
    main()
