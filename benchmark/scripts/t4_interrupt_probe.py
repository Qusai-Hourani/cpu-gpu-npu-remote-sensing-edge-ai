"""Five-minute check: is the slow CPU the one that handles the GPU's interrupts? Run in ai_env. Results: Supplementary Fig. S2.

Each round loads MobileNetV2 three times, in random order, and times it with the main thread
  free   on any CPU (as in stage B),
  auto   on any CPU except the one that spent the most time on interrupts and DPCs during the warm-up,
  fixed  on any CPU except 0 and 11, the two that were slow in the earlier probes.
Then it times the model with the main thread fixed to each performance core in turn.
Windows' own counters of interrupts, DPCs and context switches are read for every CPU around each step, and
the CPU cycles of the main thread, to tell lost CPU time from waiting inside the driver.
Only the main thread is limited. Nothing in Windows or in the driver is changed.
"""

import ctypes as ct
import random
import sys
import time

sys.dont_write_bytecode = True

import numpy as np

import t3_inference
from t1_prepare import INPUTS
from t1_run_all import ac_status, stay_awake
from t1_worker import timestamp, windows
from t3_common import RESULTS, atomic_output, save_csv
from t4_core_probe import performance_cpus, thread_tools
from t4_timing_worker import set_high_priority


MODEL = "mobilenet_v2"
ROUNDS = 12
ARMS = ("free", "auto", "fixed")
AVOIDED = (0, 11)
WARMUP, DETECT, SEGMENTS, SEGMENT_CALLS = 100, 300, 8, 100
SETTLE, SCAN_CALLS = 10, 200  # Windows may count these times in ticks of 16 ms, so the steps must be long.
SLOW = 1.6  # times the 5th percentile of all calls
TIMES = ("idle_ms", "kernel_ms", "user_ms", "dpc_ms", "interrupt_ms")
COUNTS = ("interrupts", "context_switches", "dpcs")
CALL_FIELDS = ("round", "arm", "step", "pinned_cpu", "detected_cpu", "call_index", "cpu", "inference_ms", "timestamp")
CPU_FIELDS = ("round", "arm", "step", "pinned_cpu", "detected_cpu", "cpu", *TIMES, *COUNTS,
              "wall_ms", "thread_mcycles")


class CpuTimes(ct.Structure):  # SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION
    _fields_ = [(name, ct.c_int64) for name in ("idle", "kernel", "user", "dpc", "interrupt")] + [
        ("interrupts", ct.c_uint32)]


class CpuEvents(ct.Structure):  # SYSTEM_INTERRUPT_INFORMATION
    _fields_ = [(name, ct.c_uint32) for name in ("context_switches", "dpcs", "dpc_rate", "increment",
                                                "dpc_bypass", "apc_bypass")]


def counter_reader(cpu_count):
    query = ct.WinDLL("ntdll").NtQuerySystemInformation
    query.argtypes = (ct.c_int, ct.c_void_p, ct.c_uint32, ct.c_void_p)
    query.restype = ct.c_int32
    times, events = (CpuTimes * cpu_count)(), (CpuEvents * cpu_count)()

    def read():
        for kind, buffer in ((8, times), (23, events)):
            status = query(kind, ct.byref(buffer), ct.sizeof(buffer), None)
            if status:
                raise RuntimeError(f"NtQuerySystemInformation({kind}) returned 0x{status & 0xffffffff:08x}")
        return np.array([[t.idle, t.kernel, t.user, t.dpc, t.interrupt, t.interrupts, e.context_switches, e.dpcs]
                         for t, e in zip(times, events)], dtype=np.int64)

    return read


def cycle_reader():
    """CPU cycles used by the calling thread. Time taken by interrupts and by other threads is not included."""
    kernel = windows()
    kernel.GetCurrentThread.restype = ct.c_void_p
    kernel.QueryThreadCycleTime.argtypes = (ct.c_void_p, ct.POINTER(ct.c_uint64))
    kernel.QueryThreadCycleTime.restype = ct.c_int
    cycles = ct.c_uint64()

    def read():
        if not kernel.QueryThreadCycleTime(kernel.GetCurrentThread(), ct.byref(cycles)):
            raise ct.WinError(ct.get_last_error())
        return cycles.value

    return read


def change(before, after):
    """Per CPU: milliseconds for the times, plain numbers for the counts (32-bit counters can wrap)."""
    delta = (after - before).astype(float)
    delta[:, :len(TIMES)] /= 10_000
    delta[:, len(TIMES):] %= 2 ** 32
    return delta


def busiest(delta):
    return int(np.argmax(delta[:, TIMES.index("dpc_ms")] + delta[:, TIMES.index("interrupt_ms")]))


class Probe:
    def __init__(self, read, cycles, current_cpu):
        self.read, self.cycles, self.current_cpu = read, cycles, current_cpu
        self.calls, self.cpus = [], []

    def step(self, infer, batches, count, **labels):
        rows = []
        before, cycles, begin = self.read(), self.cycles(), time.perf_counter()
        for index in range(count):
            cpu = self.current_cpu()
            start = time.perf_counter()
            infer(batches[index % len(batches)])
            rows.append(dict(**labels, call_index=index + 1, cpu=cpu,
                             inference_ms=(time.perf_counter() - start) * 1000, timestamp=timestamp()))
        wall, used = (time.perf_counter() - begin) * 1000, (self.cycles() - cycles) / 1e6
        delta = change(before, self.read())
        self.calls += rows
        self.cpus += [dict(**labels, cpu=cpu, **dict(zip((*TIMES, *COUNTS), values)),
                           wall_ms=wall, thread_mcycles=used)
                      for cpu, values in enumerate(delta)]
        return delta


def describe(name, rows):
    """Medians over the steps, for one CPU per step."""
    def middle(value):
        return np.median([value(r) for r in rows])

    interrupt = middle(lambda r: 100 * (r["dpc_ms"] + r["interrupt_ms"]) / r["wall_ms"])
    kernel = middle(lambda r: 100 * (r["kernel_ms"] - r["idle_ms"] - r["dpc_ms"] - r["interrupt_ms"]) / r["wall_ms"])
    print(f"  {name}: interrupt work {interrupt:.0f}% | other kernel work {kernel:.0f}% | "
          f"idle {middle(lambda r: 100 * r['idle_ms'] / r['wall_ms']):.0f}% | per inference: "
          f"interrupts {middle(lambda r: r['interrupts'] / SCAN_CALLS):.0f}, "
          f"DPCs {middle(lambda r: r['dpcs'] / SCAN_CALLS):.0f}, "
          f"context switches {middle(lambda r: r['context_switches'] / SCAN_CALLS):.0f} | "
          f"main thread {middle(lambda r: r['thread_mcycles'] / r['wall_ms']):.2f} million cycles per ms")


def report(calls, cpus):
    limit = SLOW * np.percentile([row["inference_ms"] for row in calls], 5)
    slow_blocks = dict.fromkeys(ARMS, 0)
    matches = single = 0
    on_slow, beside_slow, on_fast = [], [], []
    for number in range(1, ROUNDS + 1):
        texts = []
        for arm in ARMS:
            rows = [r for r in calls if (r["round"], r["arm"]) == (number, arm) and r["step"] != "detect"]
            middle = np.median([r["inference_ms"] for r in rows])
            slow_blocks[arm] += middle > limit
            used, counts = np.unique([r["cpu"] for r in rows], return_counts=True)
            texts.append(f"{arm} {middle:.2f} ms{'*' if middle > limit else ' '} on CPU {used[np.argmax(counts)]}"
                         f" (busy: {rows[0]['detected_cpu']})")
        scan = [r for r in calls if (r["round"], r["arm"]) == (number, "scan")]
        slow = [cpu for cpu in sorted({r["pinned_cpu"] for r in scan})
                if np.median([r["inference_ms"] for r in scan if r["pinned_cpu"] == cpu]) > limit]
        # Leave out the step in which the main thread itself was on that CPU.
        load = {}
        for r in cpus:
            if (r["round"], r["arm"]) == (number, "scan") and r["cpu"] != r["pinned_cpu"]:
                load.setdefault(r["cpu"], []).append(r["dpc_ms"] + r["interrupt_ms"])
        top = max(load, key=lambda cpu: np.mean(load[cpu]))
        single += len(slow) == 1
        matches += slow == [top]
        if len(slow) == 1:
            steps = [r for r in cpus if (r["round"], r["arm"]) == (number, "scan")]
            on_slow += [r for r in steps if r["pinned_cpu"] == r["cpu"] == slow[0]]
            beside_slow += [r for r in steps if r["pinned_cpu"] != slow[0] and r["cpu"] == slow[0]]
            on_fast += [r for r in steps if r["pinned_cpu"] != slow[0] and r["cpu"] == r["pinned_cpu"]]
        print(f"round {number:2} | {' | '.join(texts)} | scan: slow CPU {slow or 'none'}, most interrupt work on {top}")
    print("\nSlow blocks (*): " + ", ".join(f"{arm} {slow_blocks[arm]} of {ROUNDS}" for arm in ARMS))
    print(f"Rounds with one slow CPU: {single}. It was also the CPU with the most interrupt work in {matches}.")
    if single:
        describe("Slow CPU, main thread on it       ", on_slow)
        describe("Slow CPU, main thread on another  ", beside_slow)
        describe("A fast CPU, main thread on it     ", on_fast)


def main():
    if ac_status() != "online":
        sys.exit("The charger must be connected")
    folder = RESULTS / "t4_interrupt_probe"
    if folder.exists():
        sys.exit(f"{folder} already exists")

    set_high_priority()
    limit, current_cpu = thread_tools()
    all_cpus, fast_cpus = performance_cpus()
    probe = Probe(counter_reader(len(all_cpus)), cycle_reader(), current_cpu)
    probe.read(), probe.cycles()  # Stop here if Windows does not give the counters.
    images = [np.array(image[None]) for image in np.load(INPUTS, mmap_mode="r", allow_pickle=False)[:50]]
    rng = random.Random(0)
    with stay_awake(True):
        for number in range(1, ROUNDS + 1):
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                limit(all_cpus)
                runner = t3_inference.make_runner("torch_cuda", "EuroSAT", MODEL)
                with runner.context:
                    batches = [runner.to_device(image) for image in images]
                    for index in range(WARMUP):
                        runner.infer(batches[index % len(batches)])
                    labels = dict(round=number, arm=arm, pinned_cpu="")
                    busy = busiest(probe.step(runner.infer, batches, DETECT, **labels, step="detect", detected_cpu=""))
                    avoid = {"free": (), "auto": (busy,), "fixed": AVOIDED}[arm]
                    limit([cpu for cpu in all_cpus if cpu not in avoid])
                    for segment in range(1, SEGMENTS + 1):
                        probe.step(runner.infer, batches, SEGMENT_CALLS, **labels, step=segment, detected_cpu=busy)
                    if arm == arms[-1]:
                        order = list(fast_cpus)
                        rng.shuffle(order)
                        for position, cpu in enumerate(order, start=1):
                            limit([cpu])
                            for index in range(SETTLE):
                                runner.infer(batches[index])
                            probe.step(runner.infer, batches, SCAN_CALLS, round=number, arm="scan", step=position,
                                       pinned_cpu=cpu, detected_cpu="")
                del runner, batches
            print(f"round {number}/{ROUNDS}", flush=True)
        limit(all_cpus)
    with atomic_output(folder) as temporary:
        temporary.mkdir()
        save_csv(temporary / "calls.csv", CALL_FIELDS, probe.calls)
        save_csv(temporary / "cpus.csv", CPU_FIELDS, probe.cpus)
    print()
    report(probe.calls, probe.cpus)
    print(f"Saved in {folder}")


if __name__ == "__main__":
    main()
