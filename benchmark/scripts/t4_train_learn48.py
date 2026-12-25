"""Train the accuracy-only HSRS-SC variant with a higher rate on 45 bands."""

import argparse
import sys
import time
from copy import deepcopy
from importlib.metadata import version
from shutil import copyfile
from unittest.mock import patch

sys.dont_write_bytecode = True

import t4_train as baseline

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from t1_run_all import stay_awake
from t3_common import atomic_output, save_csv, save_json
from t4_common import (CLASSES, FOLDS, MODELS, OTHER_BANDS, RESULTS, RGB_BANDS, TRAIN_FILES,
                       FoldImages, model_folder, output_lock, read_json)
from t4_model import SpectralFront


INPUT = "learn48"
GATE = RESULTS / "t4_learn48_gate"
RATES = {1e-3: "lr1e-3", 1e-2: "lr1e-2"}
MIN_BAND_SHARE = 0.10
PILOT_RATIOS = {"resnet18": (0.015, 0.027, 0.027), "starnet_s4": (0.015, 0.045, 0.024)}


class SplitSpectral(nn.Module):
    def __init__(self, weight):
        super().__init__()
        weight = weight.detach()
        self.rgb = nn.Parameter(weight[:, list(RGB_BANDS)].contiguous())
        self.other = nn.Parameter(weight[:, list(OTHER_BANDS)].contiguous())
        bands = (*RGB_BANDS, *OTHER_BANDS)
        order = sorted(range(len(bands)), key=bands.__getitem__)
        self.register_buffer("band_order", torch.tensor(order), persistent=False)

    def merged_weight(self):
        return torch.cat((self.rgb, self.other), dim=1).index_select(1, self.band_order)

    def forward(self, inputs):
        return F.conv2d(inputs, self.merged_weight())


def initial_model(model_name):
    with patch.object(torch.hub, "download_url_to_file", side_effect=baseline.need_cached_weights):
        return SpectralFront(baseline.create_model(model_name, len(CLASSES)))


def split_optimizer(model, front_lr):
    return torch.optim.Adam([
        {"params": [model.spectral.rgb, *model.backbone.parameters()]},
        {"params": [model.spectral.other], "lr": front_lr},
    ], lr=baseline.LEARNING_RATE)


@torch.no_grad()
def checkpoint_state(model):
    state = {"spectral.weight": model.spectral.merged_weight().cpu().clone()}
    state.update({f"backbone.{name}": value.detach().cpu().clone()
                  for name, value in model.backbone.state_dict().items()})
    return state


def load_spectral_weight(checkpoint):
    return torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)["spectral.weight"]


def validation_pixels(validation):
    sampled = np.concatenate([validation.image(i)[:, ::8, ::8].reshape(48, -1)
                              for i in range(len(validation))], axis=1).astype(np.float64)
    return sampled[list(RGB_BANDS)], sampled[list(OTHER_BANDS)]


def band_share(weight, pixels):
    if tuple(weight.shape) != (3, 48, 1, 1):
        raise ValueError(f"Unexpected spectral weight shape: {tuple(weight.shape)}")
    rgb_pixels, other_pixels = pixels
    weights = weight.detach().cpu().numpy()[:, :, 0, 0]
    rgb_std = (weights[:, list(RGB_BANDS)] @ rgb_pixels).std(axis=1)
    other_std = (weights[:, list(OTHER_BANDS)] @ other_pixels).std(axis=1)
    if not np.isfinite(rgb_std).all() or not np.isfinite(other_std).all() or np.any(rgb_std <= 0):
        raise ValueError(f"Invalid projected standard deviations: RGB={rgb_std}, other={other_std}")
    ratios = other_std / rgb_std
    return dict(band_share=float(ratios.mean()), band_share_ratios=ratios.tolist())


def check_split_model():
    baseline.set_seed(baseline.SEED)
    normal = initial_model("resnet18").eval()
    split = deepcopy(normal)
    split.spectral = SplitSpectral(split.spectral.weight)
    split.eval()

    training = FoldImages(1, INPUT, "train")
    images = torch.stack([torch.from_numpy(training.image(i)) for i in range(4)])
    targets = torch.tensor([int(training.rows[i]["class_index"]) for i in range(4)])
    with torch.no_grad():
        difference = (normal(images[:1]) - split(images[:1])).abs().max().item()
    if not 0 <= difference <= 1e-6:
        raise ValueError(f"Initial split-model logits differ by {difference}; limit is 1e-6")
    print(f"Initial split-model max absolute logit difference: {difference:.6g}", flush=True)

    for model, optimizer in ((normal, torch.optim.Adam(normal.parameters(), lr=baseline.LEARNING_RATE)),
                             (split, split_optimizer(split, baseline.LEARNING_RATE))):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(images), targets).backward()
        optimizer.step()
    with torch.no_grad():
        difference = (normal.spectral.weight - split.spectral.merged_weight()).abs().max().item()
    if not 0 <= difference <= 1e-6:
        raise ValueError(f"Equal-rate Adam spectral weights differ by {difference}; limit is 1e-6")
    print(f"Equal-rate Adam max absolute spectral weight difference: {difference:.6g}", flush=True)


def check_pilot_shares(pixels):
    for name, expected in PILOT_RATIOS.items():
        checkpoint = model_folder(1, "all48", name) / "checkpoint.pth"
        ratios = band_share(load_spectral_weight(checkpoint), pixels)["band_share_ratios"]
        if any(abs(actual - target) > 0.002 for actual, target in zip(ratios, expected)):
            raise ValueError(f"{checkpoint}: band ratios {ratios} differ from {expected} by more than 0.002")
        print(f"{name} all48 validation band ratios: {ratios}", flush=True)


def finished_training(folder, fold, model_name, front_lr):
    if all((folder / name).is_file() for name in TRAIN_FILES):
        report = read_json(folder / "training.json")
        identity = (report["fold"], report["inputs"], report["model"], report["front_lr"])
        if identity != (fold, INPUT, model_name, front_lr):
            raise ValueError(f"Unexpected training identity in {folder}: {identity}")
        print(f"Reusing {folder}", flush=True)
        return report
    if folder.exists():
        raise FileExistsError(f"Incomplete existing training folder: {folder}")
    return None


def train(fold, model_name, front_lr, folder, pixels):
    report = finished_training(folder, fold, model_name, front_lr)
    if report is not None:
        return report

    started = time.perf_counter()
    device = torch.device("cuda")
    baseline.set_seed(baseline.SEED)
    print(baseline.SEED_NOTE, flush=True)
    model = initial_model(model_name)
    training = baseline.TrainingImages(fold, INPUT, "train")
    validation = baseline.TrainingImages(fold, INPUT, "val")
    initialization_error = model.check_initialization(torch.from_numpy(training.image(0))[None])
    print(f"Initial spectral projection max absolute logit difference: {initialization_error:.6g}", flush=True)
    model.spectral = SplitSpectral(model.spectral.weight)

    train_loader = DataLoader(training, batch_size=baseline.DEFAULT_BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(baseline.SEED),
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(validation, batch_size=baseline.DEFAULT_BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)
    model = model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = split_optimizer(model, front_lr)
    best_acc = -1.0
    best_f1 = -1.0
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, baseline.MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = baseline.train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                         epoch, baseline.MAX_EPOCHS)
        val = baseline.evaluate_model(model, val_loader, device, len(CLASSES))
        improved = val.accuracy_percent > (best_acc + baseline.DEFAULT_MIN_DELTA)
        if improved:
            best_acc, best_f1, best_epoch = val.accuracy_percent, val.f1_macro, epoch
            best_state = checkpoint_state(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy_percent=train_acc,
                            val_accuracy_percent=val.accuracy_percent, val_precision_macro=val.precision_macro,
                            val_recall_macro=val.recall_macro, val_f1_macro=val.f1_macro,
                            is_best="yes" if improved else "no", seconds=time.perf_counter() - epoch_start))
        print(f"{model_name} {INPUT} fold {fold} epoch {epoch}: validation {val.accuracy_percent:.2f}% "
              f"(best {best_acc:.2f}% at epoch {best_epoch})", flush=True)
        if epoch >= 2 and epochs_without_improvement >= baseline.DEFAULT_PATIENCE:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break

    if best_state is None:
        raise RuntimeError(f"No best validation checkpoint for {model_name}, fold {fold}")
    share = band_share(best_state["spectral.weight"], pixels)
    print(f"{model_name} {INPUT} fold {fold}, front_lr={front_lr:g}: "
          f"validation band share {share['band_share']:.6f}", flush=True)
    seconds = [row["seconds"] for row in history]
    report = dict(fold=fold, inputs=INPUT, model=model_name, seed=baseline.SEED, seed_note=baseline.SEED_NOTE,
                  best_epoch=best_epoch, epochs_run=len(history), best_val_accuracy_percent=best_acc,
                  best_val_macro_f1_percent=best_f1, seconds_per_epoch=seconds,
                  mean_seconds_per_epoch=sum(seconds) / len(seconds), total_seconds=time.perf_counter() - started,
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(device),
                  spectral_initialization_max_abs_difference=initialization_error,
                  versions={name: version(name) for name in ("torch", "torchvision", "timm", "numpy", "pillow")},
                  front_lr=front_lr, **share)
    with atomic_output(folder) as temporary:
        temporary.mkdir()
        torch.save(best_state, temporary / "checkpoint.pth")
        save_csv(temporary / "history.csv", history[0].keys(), history)
        save_json(temporary / "training.json", report)
    return report


def choose_front_lr(pixels):
    choice_path = GATE / "choice.json"
    if choice_path.exists():
        front_lr = read_json(choice_path)["front_lr"]
        if front_lr not in RATES:
            raise ValueError(f"Unexpected front_lr in {choice_path}: {front_lr}")
    else:
        trials = {}
        for front_lr, label in RATES.items():
            shares = {}
            for name in PILOT_RATIOS:
                report = train(1, name, front_lr, GATE / label / name, pixels)
                shares[name] = {field: report[field] for field in ("band_share", "band_share_ratios")}
            trials[label] = shares
            if front_lr == 1e-2 or all(share["band_share"] >= MIN_BAND_SHARE for share in shares.values()):
                break
        save_json(choice_path, dict(fold=1, front_lr=front_lr, band_share_threshold=MIN_BAND_SHARE, trials=trials))

    print(f"Selected front_lr={front_lr:g} ({choice_path})", flush=True)
    for name in PILOT_RATIOS:
        source = GATE / RATES[front_lr] / name
        destination = model_folder(1, INPUT, name)
        if finished_training(destination, 1, name, front_lr) is None:
            with atomic_output(destination) as temporary:
                temporary.mkdir()
                for file in TRAIN_FILES:
                    copyfile(source / file, temporary / file)
    return front_lr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=FOLDS, default=1)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for HSRS-SC training")
    baseline.configure_torch()

    with output_lock(GATE / ".learn48.lock"), stay_awake():
        check_split_model()
        fold1_pixels = validation_pixels(FoldImages(1, INPUT, "val"))
        check_pilot_shares(fold1_pixels)
        baseline.set_seed(baseline.SEED)
        front_lr = choose_front_lr(fold1_pixels)
        pixels = fold1_pixels if args.fold == 1 else validation_pixels(FoldImages(args.fold, INPUT, "val"))
        for name in args.models:
            train(args.fold, name, front_lr, model_folder(args.fold, INPUT, name), pixels)


if __name__ == "__main__":
    main()
