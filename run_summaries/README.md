# Summaries of the measurement runs

One folder per run, with the summary tables and the recorded system state (drivers, power scheme, NPU properties). They
are kept apart from `benchmark/results_new/`, where the scripts write, because the scripts never overwrite a result.

| Folder | Run |
|---|---|
| `t0_*_summary.csv` | Early test of the effect of pauses on the NPU and the GPU |
| `t1_full_dgpu_default_screenon` | Main latency result: 10 sessions, display on |
| `t1_full_dgpu_default` | First run of the same test. The display switched off after about 10 minutes, so it was repeated (row above). Used as a sensitivity check with the display off, without its first session. `summary.csv` covers all 10 sessions; the values of sessions 2 to 10 are in `paper_tables/E5` and follow from `session_medians.csv` |
| `t2_full_dgpu_screenon_r2` | Operator profiles of the NPU and the GPU |
| `t3_A_full_dgpu_screenon_r3` | Accuracy of the FP32 and INT8 files on the RGB test sets |
| `t3_B_full_dgpu_screenon_r3` | Latency of the FP32 and INT8 files |
| `t3_C_full_dgpu_screenon_r3` | Encoded image to class, RGB. The times are in `paper_tables/E10` |
| `t4_A_full_dgpu`, `t4_A_folds_dgpu` | HSRS-SC accuracy: fold 1 on all paths, folds 2 to 5 in PyTorch |
| `t4_learn48_gate` | Choice of the learning rate for the 45 extra bands |
| `t4_B_full_dgpu_screenon_highprio` | Latency with 48 and with 3 bands |
| `t4_C_full_dgpu_screenon_highprio_noirq` | Encoded image to class, 48 bands. The times are in `paper_tables/E17` |
| `t5_energy_full_ac_black` | Energy per image, three sessions |
| `t5_energy_probe_ac`, `t5_energy_probe_battery` | Tests of the power sensors |

Small tables behind single numbers in the text:

| File | Content | Used in |
|---|---|---|
| `t1_*/session_medians.csv` | Median latency of every session | Sections 3.5, 4.2, 4.3 |
| `t1_full_dgpu_default_screenon/gpu_copy_times.csv` | PyTorch on the GPU: copies to and from the GPU, median of the session medians. The ranges in Section 3.5 are medians over all calls | Section 3.5 |
| `t1_full_dgpu_default_screenon/gpu_telemetry.csv` | Clock, power and temperature of the GPU, one reading after each case | Note S3 |
| `t3_int8_recipe_selection.csv` | Choice of the INT8 recipe on training images: same class as the FP32 file, out of 300 | Note S1 |
| `t3_A_full_dgpu_screenon_r3/invalid_outputs.csv` | Invalid outputs and number of predicted classes for every network and path | Sections 4.1, 4.5 |
| `t3_C_full_dgpu_screenon_r3/torch_gpu_sessions.csv` | PyTorch on the GPU: times of each session, to find the slow ones (13 of 108 by inference time) | Section 4.5 |

Two identifiers of the NPU (`DEVICE_UUID`, `DEVICE_LUID`) were removed from the system files. The single timings of all
calls (several hundred MB) are not in the repository.
