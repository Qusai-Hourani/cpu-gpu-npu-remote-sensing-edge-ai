# First measurement series (June 2026)

These files belong to the version of the paper that was first submitted. They compare only three paths (PyTorch on the
CPU, PyTorch on the GPU, OpenVINO on the NPU). The time between calls was not controlled: images were decoded between
the timed calls. The NPU slows down after such pauses, so **do not use the latencies in this folder to rank the devices**.

The revised paper uses this series only for its accuracy (Supplementary Fig. S5) and to explain the earlier numbers
(Supplementary Table S1). The current latency results are in `paper_tables/`.

`gpu_benchmark_results_converged_3datasets.csv` holds the results of the 36 training runs (epochs, validation and test
accuracy). The ONNX export script reads it. Its latencies were measured in batches of 64 and are not used in the paper.

The scripts in `benchmark/scripts/` also read the accuracies here, to check that new runs reproduce them.
