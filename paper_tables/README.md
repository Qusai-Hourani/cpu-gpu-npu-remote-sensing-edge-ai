# Result tables behind the figures and tables of the paper

Each file holds one row per network (or per network, path and setting). Path names: `torch_cpu`, `torch_cuda` (PyTorch),
`ort_cuda` (ONNX Runtime, CUDA), `ort_ov_cpu`, `ort_ov_npu` (ONNX Runtime with OpenVINO), `_int8` for the INT8 files.
Latency is in milliseconds, energy in millijoules per image.

| File | Content | Used in |
|---|---|---|
| E1 | First measurement series (June 2026): accuracy and latency of three paths | Fig. S5, Table S1 |
| E3 | Combined score of the first series for all accuracy weights, two kinds of scaling | Table S9a |
| E5 | Latency of all FP32 paths at pauses of 0, 5 and 20 ms, display on and off | Fig. 2, S3, Tables S2a to S2c, S9b |
| E6 | NPU and GPU profiles per network | Fig. 3, Table S10a |
| E7 | Share of the NPU's active time per operator type | Fig. 3, Table S10b |
| E8 | Accuracy of the FP32 and INT8 files on the full RGB test sets | Fig. 4, S3, Tables S3, S9b |
| E9 | Latency of the FP32 and INT8 files | Fig. 4, Table S4 |
| E10 | Time from encoded image to class, RGB datasets, by step | Fig. 5, Table S5a |
| E11 | Comparisons of paths for E9 and E10 | Table S5b |
| E12 | HSRS-SC, fold 1: accuracy with 48 and with 3 bands | Section 4.6 |
| E13 | Latency with 48 and with 3 bands | Fig. 6, Tables S7a, S7b |
| E14 | HSRS-SC, five folds: accuracy with 48 and with 3 bands | Fig. 6, Table S6 |
| E15 | Sessions with the slow state of PyTorch on the GPU | Sections 3.6 and 4.6, Fig. 6, Table S7b |
| E16 | Latency by CPU core of the main thread, and the core with the most interrupt activity | Fig. S2 |
| E17 | Time from encoded image to class, 48 bands, by step | Fig. 5, Table S5a |
| E18 | Comparisons of paths for E17 | Section 4.6, Table S5b |
| E19 | First check of the power sensors, four paths and two networks. The quick check of `t5_run_energy.py` compares with it | not in the paper |
| E20 | Energy per image, power and speed for every network and path | Fig. 7, Table S8a |
| E21 | Energy comparisons under all four readings, and the rule for a robust difference (column `firm`; the paper says "robust"). Fig. S4 explains the factor 1.26 | Table S8b |
| E22 | HSRS-SC: correctly classified images per group of tiles, network and version of the input, five folds | Section 4.6, Fig. 6, Table S6, Note S2 |

The intervals in E11, E18 and the paper use the bootstrap of `analysis/compute_statistics.py` (100,000 resamples, seed 42).

E2 and E4 are missing because they were internal checks that the paper does not use.
