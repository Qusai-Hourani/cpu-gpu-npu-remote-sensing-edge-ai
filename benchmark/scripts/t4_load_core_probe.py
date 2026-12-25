"""Two-minute check: is the slow core the one on which the model was loaded? Not for the paper.

--path torch_cuda runs in ai_env, --path ort_cuda in ort_cuda_env. Same priority settings as T4 stage B.
The main thread is fixed to one performance core while a model is loaded and warmed up. After that it is
timed on each of the performance cores in random order. Only the main thread is fixed.
"""

import argparse
import gc
import random
import sys

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t1_prepare import INPUTS
from t1_run_all import ac_status, stay_awake
from t3_common import RESULTS, save_csv
from t4_core_probe import FIELDS as PROBE_FIELDS, performance_cpus, thread_tools, timed_calls
from t4_timing_worker import set_high_priority


MODELS = ("mobilenet_v2", "shvit_s4")
ROUNDS = 2
WARMUP, SETTLE, CALLS = 100, 10, 50
SLOW = 1.6  # times the median of the performance cores for the same load
FIELDS = ("path", "load", "load_cpu", *PROBE_FIELDS)


def report(rows):
    loads = {}
    for row in rows:
        loads.setdefault((row["load"], row["model"], row["load_cpu"]), {}).setdefault(
            row["pinned_cpu"], []).append(row["inference_ms"])
    only_load_cpu = none = 0
    for (load, model, load_cpu), cpus in loads.items():
        medians = {cpu: np.median(values) for cpu, values in cpus.items()}
        middle = np.median(list(medians.values()))
        slow = {cpu: round(value / middle, 1) for cpu, value in sorted(medians.items()) if value > SLOW * middle}
        only_load_cpu += list(slow) == [load_cpu]
        none += not slow
        print(f"load {load:2} | {model:12} | loaded on CPU {load_cpu:2} | typical {middle:5.2f} ms | "
              f"slow CPUs: {slow or 'none'}")
    print(f"\nOnly the loading CPU slow: {only_load_cpu} of {len(loads)} loads. No slow CPU: {none}. "
          f"Other: {len(loads) - only_load_cpu - none}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True, choices=("torch_cuda", "ort_cuda"))
    args = parser.parse_args()
    if ac_status() != "online":
        parser.error("The charger must be connected")
    output = RESULTS / "t4_load_core_probe" / f"{args.path}.csv"
    if output.exists():
        parser.error(f"{output} already exists")

    set_high_priority()
    limit, current_cpu = thread_tools()
    all_cpus, fast_cpus = performance_cpus()
    images = [np.array(image[None]) for image in np.load(INPUTS, mmap_mode="r", allow_pickle=False)[:50]]
    rng = random.Random(0)
    plan = [(model, cpu) for model in MODELS for cpu in fast_cpus for _ in range(ROUNDS)]
    rng.shuffle(plan)
    rows = []
    with stay_awake(True):
        for load, (model, load_cpu) in enumerate(plan, start=1):
            limit([load_cpu])
            runner = t3_inference.make_runner(args.path, "EuroSAT", model)
            with runner.context:
                batches = [runner.to_device(image) for image in images] if runner.to_device else images
                for index in range(WARMUP):
                    runner.infer(batches[index % len(batches)])
                order = list(fast_cpus)
                rng.shuffle(order)
                for block, cpu in enumerate(order, start=1):
                    limit([cpu])
                    calls = timed_calls(runner, batches, current_cpu, SETTLE, CALLS, part="scan", arm="fixed",
                                        block=block, model=model, pinned_cpu=cpu)
                    rows += [dict(path=args.path, load=load, load_cpu=load_cpu, **row) for row in calls]
            del runner, batches
            gc.collect()
            print(f"{load}/{len(plan)}", end=" ", flush=True)
        limit(all_cpus)
    print("\n")
    save_csv(output, FIELDS, rows)
    report(rows)
    print(f"Saved in {output}")


if __name__ == "__main__":
    main()
