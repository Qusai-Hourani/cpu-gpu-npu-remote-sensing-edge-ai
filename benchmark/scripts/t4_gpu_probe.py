"""Two-minute check: how often does PyTorch GPU inference drop to half speed? Run in ai_env.

Run once with the usual apps open and once with everything closed. Every 5 seconds it switches between
normal and high process priority, which separates CPU scheduling from a shared GPU. Not for the paper.
"""

import argparse
import ctypes as ct
import re
import sys
import time
from ctypes import wintypes

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t1_prepare import INPUTS
from t1_run_all import ac_status, stay_awake
from t1_worker import optional_command, timestamp, windows
from t3_common import RESULTS, atomic_output, save_csv


MODELS = ("mobilenet_v2", "shvit_s4")
ARMS = ("normal", "high")
BLOCK_SECONDS, CYCLES = 5, 6
FIELDS = ("label", "model", "arm", "block", "timestamp", "inference_ms")


def set_arm(arm):
    """high: high priority class and no Windows power throttling. normal: Windows decides."""
    class Throttling(ct.Structure):
        _fields_ = [("version", wintypes.ULONG), ("control", wintypes.ULONG), ("state", wintypes.ULONG)]

    kernel = windows()
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetProcessInformation.argtypes = (wintypes.HANDLE, ct.c_int, ct.c_void_p, wintypes.DWORD)
    process = kernel.GetCurrentProcess()
    state = Throttling(1, 1 if arm == "high" else 0, 0)
    if (not kernel.SetPriorityClass(process, 0x80 if arm == "high" else 0x20)
            or not kernel.SetProcessInformation(process, 4, ct.byref(state), ct.sizeof(state))):
        raise ct.WinError(ct.get_last_error())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, choices=("open1", "closed1", "open2", "closed2"))
    args = parser.parse_args()
    if ac_status() != "online":
        parser.error("The charger must be connected")
    folder = RESULTS / "t4_gpu_probe" / args.label
    if folder.exists():
        parser.error(f"{folder} already exists")

    images = [np.array(image[None]) for image in np.load(INPUTS, mmap_mode="r", allow_pickle=False)[:50]]
    rows = []
    with stay_awake(True), atomic_output(folder) as temporary:
        temporary.mkdir()
        smi = str(optional_command(["nvidia-smi"]))
        (temporary / "nvidia_smi.txt").write_text(smi, encoding="utf-8")
        for model in MODELS:
            runner = t3_inference.make_runner("torch_cuda", "EuroSAT", model)
            with runner.context:
                batches = [runner.to_device(image) for image in images]
                for index in range(300):
                    runner.infer(batches[index % 50])
                for block in range(2 * CYCLES):
                    arm = ARMS[block % 2]
                    set_arm(arm)
                    end_block = time.perf_counter() + BLOCK_SECONDS
                    index = 0
                    while time.perf_counter() < end_block:
                        start = time.perf_counter()
                        runner.infer(batches[index % 50])
                        elapsed = (time.perf_counter() - start) * 1000
                        rows.append(dict(label=args.label, model=model, arm=arm, block=block,
                                         timestamp=timestamp(), inference_ms=elapsed))
                        index += 1
            set_arm("normal")
            print(f"{model} done", flush=True)
        save_csv(temporary / "calls.csv", FIELDS, rows)

    apps = sorted(set(re.findall(r"([^\\/\s]+\.exe)", smi)))
    print(f"Programs on the NVIDIA GPU: {', '.join(apps) or 'none listed'}")
    for model in MODELS:
        for arm in ARMS:
            calls = np.array([row["inference_ms"] for row in rows if (row["model"], row["arm"]) == (model, arm)])
            fast = np.percentile(calls, 5)
            print(f"{args.label} | {model} | {arm} | fast {fast:.2f} ms | median {np.median(calls):.2f} ms | "
                  f"slow calls {100 * np.mean(calls > 1.6 * fast):.1f}%")
    print(f"Saved in {folder}")


if __name__ == "__main__":
    main()
