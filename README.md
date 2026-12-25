# Latency and energy efficiency of an integrated neural processing unit for remote sensing image classification

Code, data splits and result tables for the paper

> **Latency and energy efficiency of an integrated neural processing unit for remote sensing image classification**
> Qusai Hourani, Zeeshan Abbas, Mobeen Ur Rehman. Manuscript under revision.

The study compares seven *deployment paths* (a device with its runtime and its model file) on one laptop, with 12
networks, three RGB datasets and one 48-band dataset, one image at a time.

| Path | Runtime | Model file |
|---|---|---|
| CPU, PyTorch | PyTorch | checkpoint, FP32 |
| GPU, PyTorch | PyTorch, CUDA | checkpoint, FP32 |
| GPU, ONNX Runtime | ONNX Runtime, CUDA execution provider | ONNX, FP32 |
| CPU, OpenVINO | ONNX Runtime, OpenVINO execution provider | same ONNX, FP32 |
| NPU, OpenVINO | ONNX Runtime, OpenVINO execution provider | same ONNX, FP32 (the NPU computes in FP16) |
| CPU, OpenVINO, INT8 | ONNX Runtime, OpenVINO execution provider | ONNX, INT8 |
| NPU, OpenVINO, INT8 | ONNX Runtime, OpenVINO execution provider | same ONNX, INT8 |

## Main results

- With FP32 files, the NPU accuracy stays within 0.10 percentage points of the GPU on the three RGB datasets.
- With back-to-back calls, the NPU path is 4.94 times faster than PyTorch on the CPU. A factor of 3.76 comes with the
  change of runtime on the same CPU, and 1.32 with the change of device.
- The lead of the NPU over the same ONNX file on the CPU or GPU is not statistically significant after correction, and
  it is lost when calls are 20 ms apart.
- From the encoded RGB image to the class, INT8 on the CPU is most often the fastest path (22 of 36 cases), but quantisation
  costs more than 1 percentage point of accuracy on the CPU in 10 of 36 cases.
- With back-to-back calls, the NPU path (FP32 file) uses less processor and GPU energy than every CPU and GPU path for
  all 12 networks: on average 0.28 times that of ONNX Runtime on the GPU.

These results hold for the tested laptop, drivers and runtimes.

## Contents

| Folder | Content |
|---|---|
| `main_scripts/` | Training, ONNX export and the first measurement series (June 2026) |
| `benchmark/scripts/` | All later experiments, T0 to T5 (see below) |
| `benchmark/results_new/t3_splits/` | Training, validation and test images of EuroSAT, AID and RESISC45 |
| `benchmark/results_new/t4_splits/` | HSRS-SC: five folds, groups of tiles, and the links between overlapping tiles |
| `paper_tables/` | Result tables behind the figures and tables of the paper |
| `run_summaries/` | Summary and system state of every run |
| `analysis/` | Scripts that draw the figures and recompute the main ratios, intervals and tests |
| `figures/` | Figures 2 to 7 and S1 to S5 |
| `results/` | First measurement series (June 2026). Read its note before you use it |
| `requirements/` | Package lists of the four Python environments |

The state of the repository when the paper was first submitted is kept under the tag `submitted-june-2026`.

## Trained models

The PyTorch checkpoints and the ONNX files of the 12 networks for the three RGB datasets are in the release
[v1.0-models](https://github.com/Qusai-Hourani/cpu-gpu-npu-remote-sensing-edge-ai/releases/tag/v1.0-models)
(about 1.1 GB each). Models trained on HSRS-SC are not shared, because its licence (CC BY-NC-ND 4.0) does not allow
adapted versions. For the same reason we share only file names and groups of that dataset, no images.

## Datasets

| Dataset | Images | Classes | Folder expected by the scripts |
|---|---|---|---|
| EuroSAT (RGB) | 27,000 | 10 | `data/eurosat/2750/<class>/` |
| AID | 10,000 | 30 | `data/AID/<class>/` |
| NWPU-RESISC45 | 31,500 | 45 | `data/NWPU-RESISC45/<class>/` |
| HSRS-SC (48 bands) | 1,385 | 5 | `data/HSRS-SC/HSI/<class>/` |

Please get the images from their publishers. HSRS-SC: https://doi.org/10.57760/sciencedb.j00240.00035

The RGB datasets are split at random (80/10/10, seed 42). In HSRS-SC, 788 of the 1,385 tiles share ground with another
tile, so linked tiles stay together in one of 735 groups, and no group is divided between training and test images.

## Recompute the figures and statistics

This needs only Python with numpy, pandas, scipy and matplotlib. Run from the top folder of the repository:

```text
python analysis/compute_statistics.py
python analysis/make_figures.py paper_tables run_summaries/t0_npu_summary.csv run_summaries/t5_energy_probe_battery/blocks.csv
```

Both write into the current folder. Figure 1 is a hand-drawn diagram and is not made by the script.

## Repeat the measurements

The measurement scripts need Windows 11, an Intel NPU and an NVIDIA GPU, and were run only on the laptop of the paper
(Acer Predator Helios Neo 16S AI, Intel Core Ultra 9 275HX, GeForce RTX 5070 Ti Laptop GPU). They expect these folders next to `benchmark/`:

```text
data/                               the datasets, as above
models_converged/                   PyTorch checkpoints from the release
onnx_models_converged_3datasets/    ONNX files from the release
ai_env/   npu_env/                  Python environments (requirements/ai_env.txt, npu_env.txt)
benchmark/ort_cuda_env/             environment for ONNX Runtime with CUDA (requirements/ort_cuda_env.txt)
benchmark/quant_env/                environment for NNCF (requirements/quant_env.txt)
```

| Test | Question | Start with |
|---|---|---|
| T0 | Does a pause between calls change the latency? | `t0_idle_gap.py --backend npu --output-csv benchmark/results_new/t0_npu.csv` |
| T1 | Latency of the five FP32 paths and two GPU controls (FP16, I/O binding) at pauses of 0, 5 and 20 ms | `t1_prepare.py`, then `t1_run_all.py --full --affinity default --gpu-mode dgpu --screen on` |
| T2 | Operator profiles | `t2_run_all.py --full --gpu-mode dgpu` |
| T3 | INT8: accuracy (A), latency (B), encoded image to class (C) | `t3_run_all.py --stage A --gpu-mode dgpu --full`, then the same with `--stage B` and `--stage C` |
| T4 | 48 bands: training, accuracy, latency (B), encoded image to class (C) | see the order below |
| T5 | Energy per image | `t5_run_energy.py --all` |

The scripts are in `benchmark/scripts/`. Start each one from the top folder of the repository, for example
`python benchmark/scripts/t5_run_energy.py --all`. Each script explains its options with `--help` or in its first lines.
`dgpu` means that only the NVIDIA GPU is active.

Order of T4:

1. `t4_prepare.py`, then `t4_train.py --fold 1 --inputs all48` and `t4_train.py --fold 1 --inputs rgb3`. Training runs
   offline and needs the ImageNet weights in the local cache of torchvision and timm. The June training script in
   `main_scripts/` downloads them.
2. `t4_export.py` and `t4_quantize.py` (files for the timing tests, fold 1).
3. `t4_train_learn48.py` (fold 1, higher learning rate for the 45 extra bands), then `t4_train_folds.py` (folds 2 to 5).
4. `t4_run_accuracy.py --gpu-mode dgpu` and `t4_run_folds_accuracy.py --gpu-mode dgpu`.
5. `t4_run_timing.py --gpu-mode dgpu` with `--stage B` or `--stage C`, first with `--quick`, then with `--full`. The full
   run starts only once the approval file named in its message exists.

`t4_pilot.py` was a first check of the whole chain with two networks.

The scripts in `benchmark/scripts/` stop rather than overwrite an earlier result. The older scripts in `main_scripts/`
can overwrite checkpoints and training histories and add rows to existing tables, so give them an empty folder.

Some checks (`t4_core_probe.py`, `t4_gpu_probe.py`, `t4_load_core_probe.py`, `t2_npu_probe.py`) were used to find
problems and are included for completeness.

## Citation

Please cite the paper once it is published. Until then, please cite this repository.
