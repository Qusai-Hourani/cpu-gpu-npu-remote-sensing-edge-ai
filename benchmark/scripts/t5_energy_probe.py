"""Energy feasibility check: can this laptop's own sensors measure the energy per image? Run in npu_env. The battery test is shown in Supplementary Fig. S4.

  --power ac       charger connected: do the sensors work, settle and repeat? (about 35 minutes)
  --power battery  charger unplugged: does the processor sensor see the NPU? (about 30 minutes)

Sensors, all read-only and without administrator rights or new software:
  processor  Windows' Energy Metering Interface (EMI). It passes on Intel's own counters, in picowatt-hours.
  GPU        NVIDIA's driver library (nvml.dll): an energy counter in mJ, the power in mW, temperature and clock.
  battery    the power that Windows reports as leaving the battery, in mW. It covers the whole laptop.
Each block is a new process that runs one load without pauses, or only waits (idle). A second thread reads the
sensors, so that the load never waits for them. The settling time is saved too, but not used for the results.
Every load is compared with the idle blocks before and after it. Process priority and main-thread CPUs are those
of T4 stage C. Nothing in Windows or in a driver is changed.
"""

import argparse
import ctypes as ct
import json
import random
import struct
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from itertools import product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from uuid import UUID

sys.dont_write_bytecode = True

from t1_run_all import NPU_PYTHON, ac_status, stay_awake
from t1_worker import nvidia_smi, optional_command, timestamp, windows
from t3_common import RESULTS, atomic_output, save_csv, save_json
from t3_run_all import python_for


IDLE, ONE_CORE = ("idle", ""), ("one_core", "")
NPU_BATTERY = ("ort_ov_npu", "convnext_tiny")  # In T2 the NPU was busy for 94% of each call of this model.
GPU_PATHS = ("torch_cuda", "ort_cuda")
AC_LOADS = tuple(product(("ort_ov_npu", "ort_ov_cpu", *GPU_PATHS), ("mobilenet_v2", "convnext_tiny")))
ROUNDS = 3
SECONDS = {"ac": (30, 30), "battery": (45, 75)}  # settling, measuring
READ_EVERY = {"ac": 0.25, "battery": 1.0}
WARMUP_CALLS = 20
JOULES_PER_PICOWATT_HOUR = 3.6e-9

# Limits fixed on 21 December 2026, before the first run.
MAX_GAP_S = 1.0         # A1: longest time without a new processor value, in any block
MAX_GPU_GAP = 0.10      # A2: GPU energy counter against mean GPU power, in every GPU block
MAX_SPREAD = 0.15       # A3: (highest - lowest) / median over the rounds, for power and for energy per image
MAX_DRIFT = 0.10        # A4: power in the second half of the measuring time against the first half
MIN_NPU_SHARE = 0.50    # B1: share of the NPU's own battery power that the processor sensor sees outside the cores
NOISE_FACTOR = 2        # B1: the NPU's own battery power must be this many times the idle-to-idle change
MIN_UPDATES = 10        # B1: new battery values within one measuring time

SAMPLE_FIELDS = ("block", "round", "load", "model", "second", "measured", "inferences", "sensor", "value", "unit",
                 "sensor_second")
BLOCK_FIELDS = ("block", "round", "load", "model", "status", "seconds", "inferences", "images_per_s", "processor_w",
                "cores_w", "gpu_w", "gpu_w_from_power", "battery_w", "host_cores_busy", "gpu_temperature_c",
                "gpu_clock_mhz", "power_drift", "longest_gap_s", "battery_updates", "idle_processor_w", "idle_cores_w",
                "idle_sensed_w", "idle_battery_w", "sensed_w", "mj_per_image", "mj_per_image_above_idle", "started")


# --- Windows Energy Metering Interface (emi.h) ---------------------------------------------------------------

EMI_GUID = UUID("45bd8344-7ed6-49cf-a440-c276c933b053")
GET_VERSION, GET_METADATA_SIZE, GET_METADATA, GET_MEASUREMENT = (0x224000, 0x224004, 0x224008, 0x22400C)


def text(raw):
    return raw.decode("utf-16-le", errors="replace").split("\0")[0].strip()


def channel_names(version, metadata):
    """Names of the channels in an EMI_METADATA_V1 or EMI_METADATA_V2 record. Only picowatt-hours are accepted."""
    if version == 1:
        unit, = struct.unpack_from("<i", metadata, 0)
        size, = struct.unpack_from("<H", metadata, 70)
        found = [(unit, text(metadata[72:72 + size]))]
    elif version == 2:
        count, = struct.unpack_from("<H", metadata, 66)
        found, offset = [], 68
        for _ in range(count):
            unit, size = struct.unpack_from("<iH", metadata, offset)
            found.append((unit, text(metadata[offset + 6:offset + 6 + size])))
            offset += 6 + size
    else:
        raise RuntimeError(f"Unknown EMI version {version}")
    if any(unit != 0 or not name for unit, name in found):
        raise RuntimeError(f"Unexpected EMI channels: {found}; metadata {metadata.hex()}")
    return [name for _, name in found]


class InterfaceData(ct.Structure):  # SP_DEVICE_INTERFACE_DATA
    _fields_ = [("size", wintypes.DWORD), ("guid", ct.c_ubyte * 16), ("flags", wintypes.DWORD),
                ("reserved", ct.c_size_t)]


def emi_device_paths():
    setup = ct.WinDLL("setupapi", use_last_error=True)
    setup.SetupDiGetClassDevsW.argtypes = (ct.c_void_p, wintypes.LPCWSTR, wintypes.HWND, wintypes.DWORD)
    setup.SetupDiGetClassDevsW.restype = ct.c_void_p
    setup.SetupDiEnumDeviceInterfaces.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p, wintypes.DWORD, ct.c_void_p)
    setup.SetupDiGetDeviceInterfaceDetailW.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p, wintypes.DWORD,
                                                       ct.c_void_p, ct.c_void_p)
    setup.SetupDiDestroyDeviceInfoList.argtypes = (ct.c_void_p,)
    guid = (ct.c_ubyte * 16).from_buffer_copy(EMI_GUID.bytes_le)
    devices = setup.SetupDiGetClassDevsW(ct.byref(guid), None, None, 0x12)  # present, device interfaces
    if devices in (None, ct.c_void_p(-1).value):
        raise ct.WinError(ct.get_last_error())
    paths = []
    try:
        while True:
            data = InterfaceData(size=ct.sizeof(InterfaceData))
            if not setup.SetupDiEnumDeviceInterfaces(devices, None, ct.byref(guid), len(paths), ct.byref(data)):
                if ct.get_last_error() != 259:  # no more items
                    raise ct.WinError(ct.get_last_error())
                return paths
            size = wintypes.DWORD()
            setup.SetupDiGetDeviceInterfaceDetailW(devices, ct.byref(data), None, 0, ct.byref(size), None)
            detail = ct.create_string_buffer(max(size.value, 8))
            struct.pack_into("<I", detail, 0, 8)  # size of the fixed part of the record on 64-bit Windows
            if not setup.SetupDiGetDeviceInterfaceDetailW(devices, ct.byref(data), detail, size, None, None):
                raise ct.WinError(ct.get_last_error())
            paths.append(text(detail.raw[4:]))
    finally:
        setup.SetupDiDestroyDeviceInfoList(devices)


class EmiDevice:
    def __init__(self, path):
        self.kernel = windows()
        self.kernel.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ct.c_void_p,
                                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        self.kernel.CreateFileW.restype = ct.c_void_p
        self.kernel.DeviceIoControl.argtypes = (ct.c_void_p, wintypes.DWORD, ct.c_void_p, wintypes.DWORD, ct.c_void_p,
                                                wintypes.DWORD, ct.c_void_p, ct.c_void_p)
        self.handle = self.kernel.CreateFileW(path, 0x80000000, 3, None, 3, 0, None)  # read, shared, existing
        if self.handle in (None, ct.c_void_p(-1).value):
            raise ct.WinError(ct.get_last_error())
        version, = struct.unpack("<H", self.ask(GET_VERSION, 2))
        size, = struct.unpack("<I", self.ask(GET_METADATA_SIZE, 4))
        self.names = channel_names(version, self.ask(GET_METADATA, size))
        self.read()

    def ask(self, code, size):
        buffer, returned = ct.create_string_buffer(size), wintypes.DWORD()
        if not self.kernel.DeviceIoControl(self.handle, code, None, 0, buffer, size, ct.byref(returned), None):
            raise ct.WinError(ct.get_last_error())
        return buffer.raw

    def read(self):
        """{channel: (joules, seconds)}, both from an arbitrary zero point, with the sensor's own time."""
        values = struct.unpack(f"<{2 * len(self.names)}Q", self.ask(GET_MEASUREMENT, 16 * len(self.names)))
        return {name: (values[2 * i] * JOULES_PER_PICOWATT_HOUR, values[2 * i + 1] / 1e7)
                for i, name in enumerate(self.names)}


# --- NVIDIA and battery --------------------------------------------------------------------------------------

class Gpu:
    def __init__(self):
        self.nvml = ct.WinDLL("nvml.dll")
        self.handle = ct.c_void_p()
        self.check(self.nvml.nvmlInit_v2())
        self.check(self.nvml.nvmlDeviceGetHandleByIndex_v2(ct.c_uint(0), ct.byref(self.handle)))

    def check(self, status):
        if status:
            raise RuntimeError(f"NVML error {status}")

    def energy_j(self):
        value = ct.c_ulonglong()
        self.check(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle, ct.byref(value)))
        return value.value / 1000

    def power_w(self):
        value = ct.c_uint()
        self.check(self.nvml.nvmlDeviceGetPowerUsage(self.handle, ct.byref(value)))
        return value.value / 1000

    def temperature_c(self):
        value = ct.c_uint()
        self.check(self.nvml.nvmlDeviceGetTemperature(self.handle, 0, ct.byref(value)))
        return value.value

    def clock_mhz(self):
        value = ct.c_uint()
        self.check(self.nvml.nvmlDeviceGetClockInfo(self.handle, 0, ct.byref(value)))
        return value.value


class BatteryState(ct.Structure):  # SYSTEM_BATTERY_STATE
    _fields_ = [(name, ct.c_ubyte) for name in ("ac", "present", "charging", "discharging", "a", "b", "c", "tag")] + [
        ("full_mwh", ct.c_uint32), ("left_mwh", ct.c_uint32), ("rate_mw", ct.c_int32), ("seconds_left", ct.c_uint32),
        ("alert1", ct.c_uint32), ("alert2", ct.c_uint32)]


def battery():
    """Watts leaving the battery (negative: charging) and the charge left in percent."""
    state = BatteryState()
    status = ct.WinDLL("powrprof").CallNtPowerInformation(5, None, 0, ct.byref(state), ct.sizeof(state))
    if status or not state.present:
        raise RuntimeError(f"No battery state (status {status})")
    watts = None if state.rate_mw == -2 ** 31 else -state.rate_mw / 1000
    return watts, 100 * state.left_mwh / state.full_mwh


# --- All sensors ---------------------------------------------------------------------------------------------

def attempt(errors, name, function, *arguments):
    try:
        return function(*arguments)
    except (OSError, AttributeError, RuntimeError, struct.error) as error:
        errors[name] = f"{type(error).__name__}: {error}"
        return None


class Sensors:
    """Whatever can be read on this laptop. What cannot be read is listed in errors."""

    def __init__(self, power):
        self.errors, self.readers = {}, []
        for number, path in enumerate(attempt(self.errors, "emi", emi_device_paths) or ()):
            device = attempt(self.errors, f"emi{number} {path}", EmiDevice, path)
            if device:
                self.readers.append(lambda device=device, number=number: [
                    (f"emi{number}:{name}", joules, "J", second) for name, (joules, second) in device.read().items()])
        gpu = attempt(self.errors, "nvml", Gpu)
        for name, unit in (("energy_j", "J"), ("power_w", "W"), ("temperature_c", "C"), ("clock_mhz", "MHz")):
            if gpu and attempt(self.errors, f"nvml {name}", getattr(gpu, name)) is not None:
                self.readers.append(lambda read=getattr(gpu, name), name=name, unit=unit: [
                    (f"gpu:{name}", read(), unit, "")])
        self.readers.append(lambda: [("host:cpu_s", time.process_time(), "s", "")])
        if power == "battery" and attempt(self.errors, "battery", battery):
            self.readers.append(lambda: [(f"battery:{name}", value, unit, "") for name, value, unit in
                                         zip(("power_w", "percent"), battery(), ("W", "%"))])

    def read(self):
        return [reading for reader in self.readers for reading in reader()]


def is_processor(sensor):
    return sensor.startswith("emi") and sensor.upper().endswith("PKG")


def is_cores(sensor):
    return sensor.startswith("emi") and sensor.upper().endswith("PP0")


# --- Worker: one load in one process ---------------------------------------------------------------------------

def load_step(load, model):
    """A function that runs one inference, from a host array to a host array, and its context."""
    from contextlib import nullcontext

    if load == "idle":
        return None, nullcontext()
    import numpy as np

    if load == ONE_CORE[0]:  # Plain arithmetic in the main thread: processor power without the NPU.
        numbers = np.linspace(1, 2, 20_000)
        return (lambda _: np.sqrt(np.exp(numbers))), nullcontext()

    import t3_inference
    from t1_prepare import INPUTS

    images = [np.array(image[None]) for image in np.load(INPUTS, mmap_mode="r", allow_pickle=False)[:50]]
    t3_inference.setup_backend(load)
    runner = t3_inference.make_runner(load, "EuroSAT", model)
    return (lambda index: runner.logits(images[index % len(images)])), runner.context


def record(step, seconds, every, read):
    """Repeat step (or wait) for some seconds, while a second thread saves (second, inferences, readings)."""
    samples, errors, stop, now = [], [], threading.Event(), time.perf_counter
    count = 0
    begin = now()

    def sample():
        try:
            due = 0
            while True:
                last = stop.is_set()
                samples.append((now() - begin, count, read()))
                if last:
                    return
                due += every
                stop.wait(max(0, due - (now() - begin)))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        while now() - begin < seconds and not errors:
            if step:
                step(count)
                count += 1
            else:
                time.sleep(0.05)
    finally:
        stop.set()
        thread.join()
    if errors:
        raise errors[0]
    return samples


def worker(args):
    from t4_timing_worker import limit_main_thread, set_high_priority

    set_high_priority()
    sensors = Sensors(args.power)
    step, context = load_step(args.load, args.model)
    limit_main_thread()
    with context:
        for index in range(WARMUP_CALLS if step else 0):
            step(index)
        samples = record(step, sum(SECONDS[args.power]), READ_EVERY[args.power], sensors.read)
    args.output.write_text(json.dumps(samples), encoding="utf-8")


# --- One block ------------------------------------------------------------------------------------------------

def rate(samples, wanted):
    """Change per second of the one counter whose name matches, by the sensor's own time where it has one."""
    first, last = samples[0], samples[-1]
    for (name, start, _, start_s), (_, end, _, end_s) in zip(first[2], last[2]):
        if wanted(name):
            elapsed = last[0] - first[0] if start_s == "" else end_s - start_s
            return (end - start) / elapsed if elapsed > 0 else None
    return None


def series(samples, wanted):
    return [(second, value) for second, _, readings in samples for name, value, _, _ in readings
            if wanted(name) and value is not None]


def average(samples, sensor):
    values = [value for _, value in series(samples, lambda name: name == sensor)]
    return mean(values) if values else None


def longest_gap(samples):
    """Longest time without a new processor value, or None if the counter ever went down."""
    values = series(samples, is_processor)
    if not values or any(b < a for (_, a), (_, b) in zip(values, values[1:])):
        return None
    changed = [values[0][0]] + [t for (_, a), (t, b) in zip(values, values[1:]) if b > a] + [values[-1][0]]
    return max(b - a for a, b in zip(changed, changed[1:]))


def add(*values):
    return None if None in values else sum(values)


def gpu_watts(samples):
    counter = rate(samples, lambda name: name == "gpu:energy_j")
    return average(samples, "gpu:power_w") if counter is None else counter


def summarize(samples, settle):
    window = [sample for sample in samples if sample[0] >= settle]
    seconds, inferences = window[-1][0] - window[0][0], window[-1][1] - window[0][1]
    halves = [add(rate(half, is_processor), gpu_watts(half))
              for half in (window[:len(window) // 2 + 1], window[len(window) // 2:])]
    updates = [value for _, value in series(window, lambda name: name == "battery:power_w")]
    processor = rate(window, is_processor)
    return dict(seconds=seconds, inferences=inferences, images_per_s=inferences / seconds,
                processor_w=processor, cores_w=rate(window, is_cores),
                gpu_w=rate(window, lambda name: name == "gpu:energy_j"),  # Stays empty without a counter (A2).
                gpu_w_from_power=average(window, "gpu:power_w"), battery_w=average(window, "battery:power_w"),
                host_cores_busy=rate(window, lambda name: name == "host:cpu_s"),
                gpu_temperature_c=average(window, "gpu:temperature_c"), gpu_clock_mhz=average(window, "gpu:clock_mhz"),
                power_drift=halves[1] / halves[0] - 1 if None not in halves and halves[0] else None,
                longest_gap_s=longest_gap(window), sensed_w=add(processor, gpu_watts(window)),
                battery_updates=sum(a != b for a, b in zip(updates, updates[1:])))


def compare_with_idle(blocks):
    """Baseline of each load: the mean of the last idle block before it and the first one after it."""
    idle = [block for block in blocks if block["load"] == "idle" and block["status"] == "ok"]
    for block in blocks:
        if block["status"] != "ok" or block["load"] == "idle":
            continue
        around = [group[pick] for group, pick in (([i for i in idle if i["block"] < block["block"]], -1),
                                                  ([i for i in idle if i["block"] > block["block"]], 0)) if group]
        if len(around) == 2:
            for field in ("processor_w", "cores_w", "sensed_w", "battery_w"):
                total = add(*(i[field] for i in around))
                block[f"idle_{field}"] = None if total is None else total / 2
        if block["model"] and block["sensed_w"] is not None:
            block["mj_per_image"] = 1000 * block["sensed_w"] / block["images_per_s"]
            if block["idle_sensed_w"] is not None:
                block["mj_per_image_above_idle"] = (
                    1000 * (block["sensed_w"] - block["idle_sensed_w"]) / block["images_per_s"])


# --- Report ---------------------------------------------------------------------------------------------------

def show(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def verdict(name, passed, detail):
    print(f"{name}: {'NOT MEASURED' if passed is None else 'PASS' if passed else 'FAIL'} | {detail}")


def middle(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return median(values) if values else None


def spread(rows, field):
    values = [row[field] for row in rows]
    return None if len(values) < ROUNDS or None in values else (max(values) - min(values)) / median(values)


def grouped(blocks):
    found = {}
    for block in blocks:
        if block["status"] == "ok":
            found.setdefault((block["load"], block["model"]), []).append(block)
    return found


def idle_changes(found, field):
    values = [row[field] for row in found.get(IDLE, [])]
    return [abs(b - a) for a, b in zip(values, values[1:])] if None not in values else []


def report_ac(blocks, found):
    ok = [block for block in blocks if block["status"] == "ok"]
    gaps = [block["longest_gap_s"] for block in ok]
    verdict("A1 processor sensor", bool(gaps) and None not in gaps and max(gaps) <= MAX_GAP_S,
            f"longest time without a new value {show(max((g for g in gaps if g is not None), default=None), 2)} s "
            f"(limit {MAX_GAP_S}); it went down in {gaps.count(None)} blocks")
    gpu = [block for block in ok if block["load"] in GPU_PATHS]
    if any(block["gpu_w"] is None or not block["gpu_w_from_power"] for block in gpu):
        verdict("A2 GPU sensor", False, "the energy counter or the power reading is missing")
    else:
        worst = max((abs(block["gpu_w"] / block["gpu_w_from_power"] - 1) for block in gpu), default=None)
        verdict("A2 GPU sensor", None if worst is None else worst <= MAX_GPU_GAP,
                f"energy counter and mean power differ by at most {show(worst and 100 * worst)}% (limit 10)")
    spreads = {(*key, name): spread(found.get(key, []), field) for key in AC_LOADS
               for name, field in (("power", "sensed_w"), ("energy per image", "mj_per_image"))}
    complete = None not in spreads.values()
    worst = max((key for key in spreads if spreads[key] is not None), key=spreads.get, default=None)
    verdict("A3 repeatability", spreads[worst] <= MAX_SPREAD if complete else None,
            f"largest spread {100 * spreads[worst]:.0f}%: {' '.join(worst)} (limit 15)" if worst else "no data")
    drifts = [(abs(block["power_drift"]), block) for block in ok
              if block["load"] != "idle" and block["power_drift"] is not None]
    if drifts:
        value, block = max(drifts, key=lambda item: item[0])
        verdict("A4 steady power", value <= MAX_DRIFT, f"largest change within a block {100 * value:.0f}%: "
                f"{block['load']} {block['model']}, round {block['round']} (limit 10)")
    else:
        verdict("A4 steady power", None, "no data")
    print("Not a rule: largest change between neighbouring idle blocks "
          f"{show(max(idle_changes(found, 'sensed_w'), default=None))} W; spread of the energy above idle: "
          + "; ".join(f"{load} {model} {show(value and 100 * value, 0)}%" for (load, model), value in
                      ((key, spread(found.get(key, []), "mj_per_image_above_idle")) for key in AC_LOADS)))


def report_battery(found):
    """Take away what the processor cores explain, then ask where the rest of the NPU's battery power shows up."""
    def rises(key):
        """(cores, processor without cores, battery) above idle, for each round."""
        result = []
        for row in found.get(key, []):
            values = [row[f] for f in ("cores_w", "idle_cores_w", "processor_w", "idle_processor_w", "battery_w",
                                       "idle_battery_w")]
            if None not in values:
                cores, cores0, processor, processor0, battery_w, battery0 = values
                result.append((cores - cores0, processor - cores - processor0 + cores0, battery_w - battery0))
        return result

    control, npu = rises(ONE_CORE), rises(NPU_BATTERY)
    noise = max(idle_changes(found, "battery_w"), default=None)
    updates = min((row["battery_updates"] for rows in found.values() for row in rows), default=0)
    if len(control) < ROUNDS or len(npu) < ROUNDS or noise is None or min(c for c, _, _ in control) <= 0:
        verdict("B1 the processor sensor sees the NPU", None, "a sensor or a block is missing")
        return
    per_core_other = median(other / cores for cores, other, _ in control)
    per_core_battery = median(total / cores for cores, _, total in control)
    print(f"One busy core: +1 W in the cores comes with {per_core_other:+.2f} W in the rest of the processor and "
          f"{per_core_battery:+.2f} W from the battery")
    shares, own = [], []
    for number, (cores, other, total) in enumerate(npu, start=1):
        own.append(total - per_core_battery * cores)
        seen = other - per_core_other * cores
        shares.append(seen / own[-1] if own[-1] > 0 else 0)
        print(f"  NPU round {number}: battery {total:+.1f} W, cores {cores:+.1f} W, rest of the processor {other:+.1f} W"
              f" | not explained by the cores: battery {own[-1]:+.1f} W, processor {seen:+.1f} W, share {shares[-1]:.2f}")
    detail = (f"lowest share {min(shares):.2f} (limit {MIN_NPU_SHARE}); lowest NPU battery power {min(own):.1f} W, "
              f"largest idle-to-idle change {noise:.1f} W; at least {updates} battery updates per block")
    clear = min(own) > 0 and min(own) >= NOISE_FACTOR * noise and updates >= MIN_UPDATES
    verdict("B1 the processor sensor sees the NPU", min(shares) >= MIN_NPU_SHARE if clear else None,
            detail + ("" if clear else " -> too noisy to decide"))


def report(power, blocks):
    found = grouped(blocks)
    print("\nMedians over the rounds. Energy = processor + GPU, without memory modules, screen and fans.")
    for (load, model), rows in sorted(found.items()):
        print(f"  {load:11}{model:14} processor {show(middle(rows, 'processor_w'))} W (cores "
              f"{show(middle(rows, 'cores_w'))}) | GPU {show(middle(rows, 'gpu_w'))} W"
              + (f" | battery {show(middle(rows, 'battery_w'))} W" if power == "battery" else "")
              + f" | host cores busy {show(middle(rows, 'host_cores_busy'), 2)}"
              + (f" | {show(middle(rows, 'images_per_s'), 0)} images/s | {show(middle(rows, 'mj_per_image'))} mJ/image, "
                 f"{show(middle(rows, 'mj_per_image_above_idle'))} above idle" if model else ""))
    print(f"\nBlocks: {sum(block['status'] == 'ok' for block in blocks)} of {len(blocks)} finished")
    report_ac(blocks, found) if power == "ac" else report_battery(found)


# --- Runner ---------------------------------------------------------------------------------------------------

def make_plan(power):
    """(round, load, model). On AC one idle block before every four loads, on battery before every load."""
    plan, group = [], 4 if power == "ac" else 1
    for number in range(1, ROUNDS + 1):
        loads = list(AC_LOADS if power == "ac" else (NPU_BATTERY, ONE_CORE))
        random.Random(number).shuffle(loads)
        for start in range(0, len(loads), group):
            plan += [(number, *IDLE)] + [(number, *load) for load in loads[start:start + group]]
    return plan + [(ROUNDS, *IDLE)]


def run_block(args, folder, number, load, model):
    output = folder / f"block{number}.json"
    python = NPU_PYTHON if load in ("idle", ONE_CORE[0]) else python_for(load)
    command = [str(python), str(Path(__file__).resolve()), "--power", args.power, "--load", load, "--model", model,
               "--output", str(output)]
    try:
        result = subprocess.run(command, capture_output=True, encoding="utf-8", errors="replace", timeout=400)
    except subprocess.TimeoutExpired:
        return None, "timeout after 400 s"
    if result.returncode or not output.is_file():
        return None, f"exit code {result.returncode}\n{result.stdout}{result.stderr}"
    return json.loads(output.read_text(encoding="utf-8")), ""


def runner(args):
    expected = {"ac": "online", "battery": "offline"}[args.power]
    if ac_status() != expected:
        sys.exit(f"The charger is {ac_status()}, but --power {args.power} needs it {expected}")
    folder = RESULTS / f"t5_energy_probe_{args.power}"
    if folder.exists():
        sys.exit(f"{folder} already exists")
    sensors = Sensors(args.power)
    names = [name for name, *_ in sensors.read()]
    print("Sensors found: " + ", ".join(names))
    for name, error in sensors.errors.items():
        print(f"Not readable: {name}: {error}")
    problem = ("No single processor (PKG) sensor was found" if sum(map(is_processor, names)) != 1 else
               "More than one cores (PP0) sensor was found" if sum(map(is_cores, names)) > 1 else
               "The battery test needs the cores (PP0) and battery sensors" if args.power == "battery" and not (
                   any(map(is_cores, names)) and "battery:power_w" in names) else "")
    if problem:
        print("\nWindows' own list of its energy counters:")
        print(optional_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                                "(Get-Counter -ListSet 'Energy Meter').PathsWithInstances"]))
        sys.exit(f"\n{problem}. Nothing was run or saved.")

    plan, settle = make_plan(args.power), SECONDS[args.power][0]
    print(f"{len(plan)} blocks, about {len(plan) * (sum(SECONDS[args.power]) + 8) / 60:.0f} minutes. "
          "Do not use the laptop.", flush=True)
    blocks, rows, errors = [], [], []
    with stay_awake(True), TemporaryDirectory(prefix="t5_") as scratch:
        for number, (round_number, load, model) in enumerate(plan, start=1):
            labels = dict(block=number, round=round_number, load=load, model=model)
            block = dict.fromkeys(BLOCK_FIELDS) | labels | dict(status="failed", started=timestamp())
            samples, error = run_block(args, Path(scratch), number, load, model)
            if samples:
                block.update(summarize(samples, settle), status="ok")
                rows += [dict(**labels, second=second, measured=second >= settle, inferences=count, sensor=name,
                              value=value, unit=unit, sensor_second=own)
                         for second, count, readings in samples for name, value, unit, own in readings]
            else:
                errors.append(dict(**labels, error=error))
                print(f"FAILED block {number}: {error}", file=sys.stderr)
            blocks.append(block)
            print(f"{number}/{len(plan)} {load} {model}: processor {show(block['processor_w'])} W, "
                  f"GPU {show(block['gpu_w'])} W, battery {show(block['battery_w'])} W", flush=True)
            if ac_status() != expected:
                errors.append(dict(**labels, error="the charger state changed"))
                print("WARNING: the charger state changed", file=sys.stderr)
    compare_with_idle(blocks)
    system = dict(timestamp=timestamp(), power=args.power, sensors=names, sensor_errors=sensors.errors, errors=errors,
                  seconds=SECONDS[args.power], power_scheme=optional_command(["powercfg", "/getactivescheme"]),
                  nvidia=nvidia_smi("name,driver_version,pstate"))
    with atomic_output(folder) as temporary:
        temporary.mkdir()
        save_csv(temporary / "samples.csv", SAMPLE_FIELDS, rows)
        save_csv(temporary / "blocks.csv", BLOCK_FIELDS, blocks)
        save_json(temporary / "system.json", system)
    print(f"Saved in {folder}")
    report(args.power, blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--power", choices=tuple(SECONDS), required=True)
    parser.add_argument("--load", choices=("idle", ONE_CORE[0], "ort_ov_npu", "ort_ov_cpu", *GPU_PATHS),
                        help=argparse.SUPPRESS)
    parser.add_argument("--model", default="", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    worker(args) if args.load else runner(args)


if __name__ == "__main__":
    main()
