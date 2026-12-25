"""Train HSRS-SC models on the selected fold's training and validation parts."""

import argparse
import os
import sys
import time
from importlib.metadata import version
from unittest.mock import patch

sys.dont_write_bytecode = True
# Use the June ImageNet weights already cached on this machine.
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from torch import nn
from torch.utils.data import DataLoader

from t3_common import atomic_output, save_csv, save_json
from t4_common import CLASSES, FOLDS, INPUTS, MODELS, TRAIN_FILES, FoldImages, model_folder
from t4_model import SpectralFront

from benchmark_train_gpu_v4_convergence_resisc45 import (
    DEFAULT_BATCH_SIZE, DEFAULT_MIN_DELTA, DEFAULT_PATIENCE, LEARNING_RATE, SEED,
    configure_torch, create_model, evaluate_model, set_seed, train_one_epoch,
)


MAX_EPOCHS = 50
SEED_NOTE = "Seed 42 reset before every training; the shuffled training loader has its own generator seeded 42."


class TrainingImages(FoldImages):
    def __init__(self, fold, inputs, part):
        super().__init__(fold, inputs, part)
        self.horizontal_flip = part == "train"

    def __getitem__(self, position):
        image = torch.from_numpy(self.image(position))
        if self.horizontal_flip and torch.rand(1).item() < 0.5:
            image = image.flip(-1)
        return image, int(self.rows[position]["class_index"])


def need_cached_weights(url, *args, **kwargs):
    raise FileNotFoundError(f"Missing cached June ImageNet weights for {url} in {torch.hub.get_dir()}")


def train(fold, inputs, model_name):
    folder = model_folder(fold, inputs, model_name)
    if all((folder / name).is_file() for name in TRAIN_FILES):
        print(f"Reusing {folder}", flush=True)
        return
    if folder.exists():
        raise FileExistsError(f"Incomplete existing training folder: {folder}")

    started = time.perf_counter()
    device = torch.device("cuda")
    set_seed(SEED)
    print(SEED_NOTE, flush=True)
    with patch.object(torch.hub, "download_url_to_file", side_effect=need_cached_weights):
        model = SpectralFront(create_model(model_name, len(CLASSES)))

    training = TrainingImages(fold, inputs, "train")
    validation = TrainingImages(fold, inputs, "val")
    initialization_error = model.check_initialization(torch.from_numpy(training.image(0))[None])
    print(f"Initial spectral projection max absolute logit difference: {initialization_error:.6g}", flush=True)
    train_loader = DataLoader(training, batch_size=DEFAULT_BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED), num_workers=0, pin_memory=True)
    val_loader = DataLoader(validation, batch_size=DEFAULT_BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)

    model = model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_acc = -1.0
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                epoch, MAX_EPOCHS)
        val = evaluate_model(model, val_loader, device, len(CLASSES))
        # June's comparison uses percentage points and a strict greater-than.
        improved = val.accuracy_percent > (best_acc + DEFAULT_MIN_DELTA)
        if improved:
            best_acc, best_f1, best_epoch = val.accuracy_percent, val.f1_macro, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy_percent=train_acc,
                            val_accuracy_percent=val.accuracy_percent, val_precision_macro=val.precision_macro,
                            val_recall_macro=val.recall_macro, val_f1_macro=val.f1_macro,
                            is_best="yes" if improved else "no", seconds=time.perf_counter() - epoch_start))
        print(f"{model_name} {inputs} fold {fold} epoch {epoch}: validation {val.accuracy_percent:.2f}% "
              f"(best {best_acc:.2f}% at epoch {best_epoch})", flush=True)
        if epoch >= 2 and epochs_without_improvement >= DEFAULT_PATIENCE:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    seconds = [row["seconds"] for row in history]
    report = dict(fold=fold, inputs=inputs, model=model_name, seed=SEED, seed_note=SEED_NOTE,
                  best_epoch=best_epoch, epochs_run=len(history), best_val_accuracy_percent=best_acc,
                  best_val_macro_f1_percent=best_f1, seconds_per_epoch=seconds,
                  mean_seconds_per_epoch=sum(seconds) / len(seconds), total_seconds=time.perf_counter() - started,
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device),
                  spectral_initialization_max_abs_difference=initialization_error,
                  versions={name: version(name) for name in ("torch", "torchvision", "timm", "numpy", "pillow")})
    with atomic_output(folder) as temporary:
        temporary.mkdir()
        torch.save(best_state, temporary / "checkpoint.pth")
        save_csv(temporary / "history.csv", history[0].keys(), history)
        save_json(temporary / "training.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=FOLDS)
    parser.add_argument("--inputs", required=True, choices=INPUTS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for HSRS-SC training")
    configure_torch()
    for name in args.models:
        train(args.fold, args.inputs, name)


if __name__ == "__main__":
    main()
