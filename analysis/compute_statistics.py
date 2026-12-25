"""Recompute the main ratios, intervals and tests of the paper from the result tables.

Usage: python analysis/compute_statistics.py [PAPER_TABLES_FOLDER]
Prints the results and writes statistics_latency.csv, statistics_energy.csv and statistics_encoded_image.csv
to the current folder.
Needs numpy, pandas and scipy.

Definitions (Section 3.7 of the paper): the 12 networks are the sample. A ratio is the value of the NPU path
divided by the value of the other path. Averages are geometric means. Intervals are 95% bootstrap intervals
(100,000 resamples of the networks). Tests are exact two-sided Wilcoxon signed-rank tests on the logarithms of
the ratios, corrected with the Holm method within the 12 latency tests (separately for the run with the display on
and off) and within the 5 energy tests. The tests of the time from encoded image to class are not corrected.
The accuracy difference between 48 and 3 bands is resampled over the groups of overlapping HSRS-SC tiles.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "paper_tables"
NPU = "ort_ov_npu"


def geomean(ratios):
    return float(np.exp(np.mean(np.log(ratios))))


def interval(ratios, resamples=100_000, seed=42):
    logs = np.log(np.asarray(ratios, float))
    draws = np.random.default_rng(seed).integers(0, len(logs), (resamples, len(logs)))
    return np.exp(np.percentile(logs[draws].mean(axis=1), [2.5, 97.5]))


def holm(p_values):
    p_values = np.asarray(p_values, float)
    order, corrected, highest = np.argsort(p_values), np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[index]))
        corrected[index] = highest
    return corrected


def compare(ratios):
    low, high = interval(ratios)
    return dict(ratio=geomean(ratios), ci95_low=low, ci95_high=high, npu_lower_in=int((ratios < 1).sum()),
                n=len(ratios), p=wilcoxon(np.log(ratios), method="exact").pvalue)


def latency():
    table, rows = pd.read_csv(FOLDER / "E5_t1_screen_on_vs_off.csv"), []
    for display, column in (("on", "median_ms"), ("off", "screen_off_median_ms_s02_s10")):
        block = []
        for pause in (0, 5, 20):
            wide = table[table.pause_target_ms == pause].pivot(index="model", columns="path", values=column)
            for other in ("torch_cpu", "ort_ov_cpu", "torch_cuda", "ort_cuda"):
                block.append(dict(display=display, pause_ms=pause, npu_divided_by=other,
                                  **compare(wide[NPU] / wide[other])))
            if display == "on" and pause == 0:
                total, runtime, device = (wide.torch_cpu / wide[NPU], wide.torch_cpu / wide.ort_ov_cpu,
                                          wide.ort_ov_cpu / wide[NPU])
                for name, values in (("PyTorch CPU to NPU path", total), ("of which runtime (same CPU)", runtime),
                                     ("of which device (same ONNX file)", device)):
                    low, high = interval(values)
                    print(f"{name:35s} {geomean(values):.2f} times faster [{low:.2f}, {high:.2f}]")
        for row, corrected in zip(block, holm([row["p"] for row in block])):
            rows.append(dict(row, p_holm=corrected))
    return pd.DataFrame(rows)


def energy():
    table = pd.read_csv(FOLDER / "E20_t5_energy_by_model.csv")
    wide = table.pivot(index="model", columns="path", values="mj_per_image")
    others = ("ort_cuda", "ort_ov_cpu", "ort_ov_cpu_int8", "torch_cuda", "torch_cpu")
    rows = [dict(npu_divided_by=other, **compare(wide[NPU] / wide[other])) for other in others]
    return pd.DataFrame(rows).assign(p_holm=holm([row["p"] for row in rows]))


def encoded_image():
    """Table S5b: total time from the encoded image to the class, NPU path divided by each CPU and GPU path."""
    table = pd.concat([pd.read_csv(FOLDER / "E10_t3_pipeline.csv"),
                       pd.read_csv(FOLDER / "E17_t4_pipeline.csv").assign(dataset="HSRS-SC")])
    rows = []
    for sessions, column in (("median", "total_ms"), ("fastest", "total_min_session_ms")):
        for dataset in ("EuroSAT", "AID", "RESISC45", "HSRS-SC"):
            wide = table[table.dataset == dataset].pivot(index="model", columns="path", values=column)
            for other in ("torch_cpu", "torch_cuda", "ort_cuda", "ort_ov_cpu", "ort_ov_cpu_int8"):
                rows.append(dict(sessions=sessions, dataset=dataset, npu_divided_by=other,
                                 **compare(wide[NPU] / wide[other])))
    return pd.DataFrame(rows)


def effect_of_pauses():
    """Section 4.3: change of the ratio NPU / ONNX Runtime GPU from 0 to 20 ms, and P without any one network."""
    table = pd.read_csv(FOLDER / "E5_t1_screen_on_vs_off.csv")

    def wide(pause, column):
        return table[table.pause_target_ms == pause].pivot(index="model", columns="path", values=column)

    print("\nEffect of a 20 ms pause on the ratio NPU / ONNX Runtime GPU")
    for display, column in (("on", "median_ms"), ("off", "screen_off_median_ms_s02_s10")):
        before, after = wide(0, column), wide(20, column)
        change = (after[NPU] / after.ort_cuda) / (before[NPU] / before.ort_cuda)
        low, high = interval(change)
        print(f"  display {display:3s} {geomean(change):.2f} [{low:.2f}, {high:.2f}], higher for {(change > 1).sum()} of 12")
    corrected = []
    for left_out in table.model.unique():
        p = [wilcoxon(np.log((w := wide(pause, "median_ms").drop(left_out))[NPU] / w[other]), method="exact").pvalue
             for pause in (0, 5, 20) for other in ("torch_cpu", "ort_ov_cpu", "torch_cuda", "ort_cuda")]
        corrected.append(holm(p)[-1])
    print(f"  Holm P at 20 ms without any one network: {min(corrected):.3f} to {max(corrected):.3f}")


def bands_accuracy(resamples=100_000, seed=42):
    """Section 4.6 and Note S2: accuracy with 48 trained bands minus 3 bands, resampled over the groups of tiles."""
    table = pd.read_csv(FOLDER / "E22_t4_correct_by_group.csv")
    table["gain"] = table.correct_learn48 - table.correct_rgb3
    print("\nHSRS-SC accuracy, 48 trained bands minus 3 bands (percentage points)")
    for name, part in (("all five folds", table), ("fold 1", table[table.fold == 1]), ("folds 2 to 5", table[table.fold > 1])):
        gain = part.pivot(index="group", columns="model", values="gain").mean(axis=1).to_numpy()
        tiles = part.groupby("group").tiles.first().to_numpy()
        generator, means = np.random.default_rng(seed), []
        for _ in range(resamples // 2_000):
            draw = generator.integers(0, len(gain), (2_000, len(gain)))
            means.append(100 * gain[draw].sum(axis=1) / tiles[draw].sum(axis=1))
        low, high = np.percentile(np.concatenate(means), [2.5, 97.5])
        print(f"  {name:15s} {100 * gain.sum() / tiles.sum():+.2f} [{low:+.2f}, {high:+.2f}], {len(gain)} groups")


if __name__ == "__main__":
    for name, result in (("latency", latency()), ("energy", energy()), ("encoded_image", encoded_image())):
        print(f"\n{name}\n{result.round(4).to_string(index=False)}")
        result.to_csv(f"statistics_{name}.csv", index=False)
    effect_of_pauses()
    bands_accuracy()
