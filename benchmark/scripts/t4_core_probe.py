"""Five-minute check: does the slow PyTorch GPU state depend on the CPU core? Run in ai_env. Not for the paper.

Same priority settings as T4 stage B. It records the logical CPU of the main thread for every call.
Part 1, loads: a model is loaded again and again, as in stage B. The main thread is either free (Windows
chooses the core) or limited to the performance cores, in alternating order.
Part 2, cores: one loaded model, with the main thread fixed to each logical CPU in turn, two rounds.
Only the main thread is limited. All other threads stay free.
"""

import ctypes as ct
import random
import sys
import time
from ctypes import wintypes

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t1_prepare import INPUTS
from t1_run_all import ac_status, stay_awake
from t1_worker import cpu_clocks, timestamp, windows
from t3_common import RESULTS, atomic_output, save_csv
from t4_timing_worker import set_high_priority


MODELS = ("mobilenet_v2", "resnet18")
LOADS = 32  # per arm, half of them for each model
WARMUP, CALLS = 200, 200
CORE_ROUNDS, CORE_SETTLE, CORE_CALLS = 2, 50, 150
SLOW = 1.6  # times the 5th percentile of the model, as in the stage B review
FIELDS = ("part", "arm", "block", "model", "pinned_cpu", "call_index", "cpu_before", "cpu_after",
          "inference_ms", "timestamp")


def thread_tools():
    kernel = windows()
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.SetThreadAffinityMask.argtypes = (wintypes.HANDLE, ct.c_size_t)
    kernel.SetThreadAffinityMask.restype = ct.c_size_t
    kernel.GetCurrentProcessorNumber.restype = wintypes.DWORD

    def limit(cpus):
        mask = sum(1 << cpu for cpu in cpus)
        if not kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), mask):
            raise ct.WinError(ct.get_last_error())

    return limit, kernel.GetCurrentProcessorNumber


def performance_cpus():
    """Windows reports the base clock: 2700 MHz for performance and 2100 MHz for efficiency cores."""
    clocks = cpu_clocks()
    if len(set(clocks.values())) != 2:
        raise RuntimeError(f"Expected two base clocks, found {clocks}")
    fast = max(clocks.values())
    return sorted(clocks), sorted(cpu for cpu, clock in clocks.items() if clock == fast)


def timed_calls(runner, batches, current_cpu, settle, calls, **labels):
    rows = []
    for index in range(-settle, calls):
        batch = batches[index % len(batches)]
        before = current_cpu()
        start = time.perf_counter()
        runner.infer(batch)
        elapsed = (time.perf_counter() - start) * 1000
        after = current_cpu()
        if index >= 0:
            rows.append(dict(**labels, call_index=index + 1, cpu_before=before, cpu_after=after,
                             inference_ms=elapsed, timestamp=timestamp()))
    return rows


def report(rows, fast_cpus):
    limits = {model: SLOW * np.percentile([r["inference_ms"] for r in rows if r["model"] == model], 5)
              for model in MODELS}
    blocks = {}
    for row in rows:
        blocks.setdefault((row["part"], row["arm"], row["block"]), []).append(row)
    names = {cpu: "P" if cpu in fast_cpus else "E" for row in rows for cpu in (row["cpu_before"],)}

    print("\nPart 1: loads")
    for arm in ("free", "pcore"):
        slow_blocks, count = [], 0
        for (part, block_arm, block), calls in blocks.items():
            if (part, block_arm) != ("loads", arm):
                continue
            count += 1
            share = np.mean([r["inference_ms"] > limits[r["model"]] for r in calls])
            if share > 0.5:
                cpus, counts = np.unique([r["cpu_before"] for r in calls], return_counts=True)
                order = np.argsort(-counts)[:4]
                slow_blocks.append(f"{calls[0]['model']} on CPU " + ", ".join(
                    f"{cpus[i]}{names[cpus[i]]} ({100 * counts[i] / len(calls):.0f}%)" for i in order))
        print(f"{arm}: {len(slow_blocks)} of {count} loads slow")
        for line in slow_blocks:
            print(f"    {line}")

    print("\nPart 2: main thread fixed to one CPU, median ms in each round (* = slow)")
    fixed = {}
    for (part, _, _), calls in blocks.items():
        if part == "cores":
            fixed.setdefault(calls[0]["pinned_cpu"], []).append(np.median([r["inference_ms"] for r in calls]))
    for cpu, medians in sorted(fixed.items()):
        kind = "P" if cpu in fast_cpus else "E"
        print(f"    CPU {cpu:2}{kind}: " + "  ".join(
            f"{value:5.2f}{'*' if value > limits[MODELS[0]] else ' '}" for value in medians))


def main():
    if ac_status() != "online":
        sys.exit("The charger must be connected")
    output = RESULTS / "t4_core_probe" / "calls.csv"
    if output.exists():
        sys.exit(f"{output} already exists")

    set_high_priority()
    limit, current_cpu = thread_tools()
    all_cpus, fast_cpus = performance_cpus()
    print(f"Performance cores: {fast_cpus}", flush=True)
    images = [np.array(image[None]) for image in np.load(INPUTS, mmap_mode="r", allow_pickle=False)[:50]]
    rng = random.Random(0)
    rows = []
    with stay_awake(True):
        for pair in range(LOADS):
            arms = ["free", "pcore"]
            rng.shuffle(arms)
            model = MODELS[pair % len(MODELS)]
            for arm in arms:
                limit(all_cpus if arm == "free" else fast_cpus)
                runner = t3_inference.make_runner("torch_cuda", "EuroSAT", model)
                with runner.context:
                    batches = [runner.to_device(image) for image in images]
                    rows += timed_calls(runner, batches, current_cpu, WARMUP, CALLS, part="loads", arm=arm,
                                        block=pair, model=model, pinned_cpu="")
                del runner, batches
            print(f"loads {pair + 1}/{LOADS}", flush=True)

        limit(all_cpus)
        runner = t3_inference.make_runner("torch_cuda", "EuroSAT", MODELS[0])
        with runner.context:
            batches = [runner.to_device(image) for image in images]
            for index in range(300):
                runner.infer(batches[index % len(batches)])
            for core_round in range(CORE_ROUNDS):
                order = list(all_cpus)
                rng.shuffle(order)
                for cpu in order:
                    limit([cpu])
                    rows += timed_calls(runner, batches, current_cpu, CORE_SETTLE, CORE_CALLS, part="cores",
                                        arm="fixed", block=core_round * 100 + cpu, model=MODELS[0], pinned_cpu=cpu)
                print(f"cores {core_round + 1}/{CORE_ROUNDS}", flush=True)
        limit(all_cpus)
    save_csv(output, FIELDS, rows)
    report(rows, fast_cpus)
    print(f"\nSaved in {output}")


if __name__ == "__main__":
    main()
