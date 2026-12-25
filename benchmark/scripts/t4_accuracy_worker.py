"""Run one untimed HSRS-SC prediction job or measure fold 1 validation band shares."""

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.dont_write_bytecode = True

from t4_common import FOLDS, INPUTS, MODELS, PATHS, FoldImages, model_folder
from t4_predict_worker import predict


def report_band_shares():
    # This subcommand runs in ai_env so it can read PyTorch checkpoints.
    from t4_train_learn48 import band_share, load_spectral_weight, validation_pixels

    pixels = validation_pixels(FoldImages(1, "all48", "val"))
    shares, errors = {}, {}
    for model in MODELS:
        for inputs in ("all48", "learn48"):
            key = f"{model}/{inputs}"
            checkpoint = model_folder(1, inputs, model) / "checkpoint.pth"
            shares[key] = None
            if checkpoint.is_file():
                try:
                    shares[key] = band_share(load_spectral_weight(checkpoint), pixels)
                except Exception:
                    errors[key] = traceback.format_exc()
    print(json.dumps(dict(shares=shares, errors=errors), allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prediction = commands.add_parser("predict")
    prediction.add_argument("--fold", type=int, choices=FOLDS, required=True)
    prediction.add_argument("--inputs", choices=(*INPUTS, "learn48"), required=True)
    prediction.add_argument("--model", choices=MODELS, required=True)
    prediction.add_argument("--path", choices=PATHS, required=True)
    prediction.add_argument("--output", type=Path, required=True)
    commands.add_parser("band-shares")
    args = parser.parse_args()
    if args.command == "band-shares":
        report_band_shares()
        return

    if args.path != "torch_cuda" and (args.fold != 1 or args.inputs != "all48"):
        prediction.error("ONNX paths require fold 1 and all48")
    args.pilot_timing = False
    predict(args)


if __name__ == "__main__":
    main()
