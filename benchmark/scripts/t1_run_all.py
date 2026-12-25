"""Orchestrate the T1 benchmark and summarize completed workers."""

import argparse
import csv
import ctypes as ct
import json
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from ctypes import wintypes
from io import StringIO
from pathlib import Path
from statistics import median
from uuid import UUID, uuid4

sys.dont_write_bytecode = True

from t0_idle_gap import RESULTS, ROOT
from t1_prepare import INPUTS
from t1_worker import (
    AFFINITIES, GPU_MODES, MODELS, PATHS, PAUSES, nvidia_smi, optional_command,
    run_command, timestamp, windows,
)


AI_PYTHON = ROOT / "ai_env" / "Scripts" / "python.exe"
NPU_PYTHON = ROOT / "npu_env" / "Scripts" / "python.exe"
ORT_PYTHON = RESULTS.parent / "ort_cuda_env" / "Scripts" / "python.exe"
WORKER = Path(__file__).with_name("t1_worker.py")
GROUP_FIELDS = ("path", "model", "pause_target_ms", "affinity", "gpu_mode")
SUMMARY_FIELDS = (
    *GROUP_FIELDS, "median_of_session_medians_ms", "min_session_median_ms",
    "max_session_median_ms", "p95_latency_ms",
)
DEVICE_NOTIFY_CALLBACK = 2
PBT_POWERSETTINGCHANGE = 0x8013
DISPLAY_STATES = {0: "off", 1: "on", 2: "dimmed"}


@contextmanager
def stay_awake(screen_on=False):
    set_state = windows().SetThreadExecutionState
    set_state.argtypes = (wintypes.DWORD,)
    set_state.restype = wintypes.DWORD
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, plus ES_DISPLAY_REQUIRED for screen-on runs.
    previous = set_state(0x80000003 if screen_on else 0x80000001)
    if not previous:
        raise RuntimeError("SetThreadExecutionState failed to keep Windows awake")
    try:
        yield
    finally:
        if not set_state(previous | 0x80000000):
            print("WARNING: SetThreadExecutionState failed to restore the previous state", file=sys.stderr)


def warn_display_events(events, when):
    changes = [f"{utc} ({DISPLAY_STATES[state]})" for utc, state in events if state in (0, 2)]
    if changes:
        print(f"WARNING: Display was off or dimmed ({when}): {', '.join(changes)}",
              file=sys.stderr, flush=True)


@contextmanager
def monitor_display(folder):
    started = timestamp().replace("+00:00", "Z").replace(":", "")
    events = []
    registration = wintypes.HANDLE()
    guid_type = ct.c_ubyte * 16
    display_guid = guid_type.from_buffer_copy(UUID("6fe69556-704a-47a0-8f24-c28d936fda47").bytes_le)
    callback_type = ct.WINFUNCTYPE(wintypes.ULONG, ct.c_void_p, wintypes.ULONG, ct.c_void_p)

    class PowerBroadcastSetting(ct.Structure):
        _fields_ = [
            ("power_setting", guid_type), ("data_length", wintypes.DWORD), ("state", wintypes.DWORD),
        ]

    class DeviceNotifySubscribeParameters(ct.Structure):
        _fields_ = [("callback", callback_type), ("context", ct.c_void_p)]

    @callback_type
    def receive(_context, event_type, data):
        if event_type == PBT_POWERSETTINGCHANGE and data:
            setting = ct.cast(data, ct.POINTER(PowerBroadcastSetting)).contents
            if setting.data_length == ct.sizeof(wintypes.DWORD):
                events.append((timestamp(), setting.state))
        return 0

    # Keep the callback and subscription alive through unregistration.
    subscription = DeviceNotifySubscribeParameters(receive, None)
    try:
        power = ct.WinDLL("powrprof.dll")
        register = power.PowerSettingRegisterNotification
        register.argtypes = (ct.POINTER(guid_type), wintypes.DWORD,
                             ct.c_void_p, ct.POINTER(wintypes.HANDLE))
        register.restype = wintypes.DWORD
        unregister = power.PowerSettingUnregisterNotification
        unregister.argtypes = (wintypes.HANDLE,)
        unregister.restype = wintypes.DWORD

        status = register(ct.byref(display_guid), DEVICE_NOTIFY_CALLBACK,
                          ct.byref(subscription), ct.byref(registration))
        if status:
            raise RuntimeError(f"PowerSettingRegisterNotification failed: {ct.WinError(status)}")
        if not events:
            # Windows sends the current state on registration. Allow one grace period.
            time.sleep(5)
        if not events:
            raise RuntimeError("No console display state notification within 5 seconds")
        first_state = events[0][1]
        if first_state != 1:
            raise RuntimeError(f"Initial console display state is {first_state} "
                               f"({DISPLAY_STATES.get(first_state, 'unknown')}); expected 1 (on)")
        yield events
    finally:
        if registration:
            status = unregister(registration)
            if status:
                print(f"WARNING: PowerSettingUnregisterNotification failed: {ct.WinError(status)}",
                      file=sys.stderr, flush=True)
        output = StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(("timestamp_utc", "state"))
        writer.writerows(events)
        save_text(folder / f"display_events_{started}.csv", output.getvalue())
        warn_display_events(events, "end of run")


def save_text(output, text):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    temporary = output.with_suffix(output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as destination:
        destination.write(text)
    temporary.rename(output)


def freeze_environments():
    folder = RESULTS / "t1_env"
    folder.mkdir(parents=True, exist_ok=True)
    for name, python in (("ai_env", AI_PYTHON), ("npu_env", NPU_PYTHON), ("ort_cuda_env", ORT_PYTHON)):
        output = folder / f"{name}.txt"
        if output.exists():
            continue
        result = run_command([str(python), "-B", "-m", "pip", "freeze"], timeout=120)
        if result.returncode:
            raise RuntimeError(f"{name} pip freeze failed (exit {result.returncode})\n"
                               f"{result.stdout}{result.stderr}")
        save_text(output, result.stdout)


def check_existing_environments(full):
    ai_imports = "import numpy, torch, torchvision"
    if full:
        ai_imports += ", timm"
    for python, checks in (
        (AI_PYTHON, ai_imports),
        (NPU_PYTHON, "import numpy, openvino; import importlib.util; "
                     "assert importlib.util.find_spec('onnxruntime'), 'Missing onnxruntime'"),
    ):
        result = run_command([str(python), "-B", "-c", checks], timeout=120)
        if result.returncode:
            raise RuntimeError(f"{python} environment check failed (exit {result.returncode})\n"
                               f"{result.stdout}{result.stderr}")


def ac_status():
    class PowerStatus(ct.Structure):
        _fields_ = [
            ("ac", wintypes.BYTE), ("battery_flags", wintypes.BYTE),
            ("battery_percent", wintypes.BYTE), ("system_status", wintypes.BYTE),
            ("battery_life", wintypes.DWORD), ("battery_full_life", wintypes.DWORD),
        ]

    status = PowerStatus()
    query = windows().GetSystemPowerStatus
    query.argtypes = (ct.POINTER(PowerStatus),)
    query.restype = wintypes.BOOL
    if not query(ct.byref(status)):
        return {"error": str(ct.WinError(ct.get_last_error()))}
    return {0: "offline", 1: "online", 255: "unknown"}.get(status.ac, status.ac)


def npu_properties():
    import openvino as ov

    try:
        core = ov.Core()
        supported = list(core.get_property("NPU", "SUPPORTED_PROPERTIES"))
    except Exception as error:
        return {"error": str(error)}
    properties = {}
    for name in dict.fromkeys([*supported, "FULL_DEVICE_NAME", "INFERENCE_PRECISION_HINT"]):
        try:
            value = core.get_property("NPU", name)
            # Some OpenVINO properties use non-string dictionary keys, which JSON rejects.
            properties[name] = {str(key): item for key, item in value.items()} if isinstance(value, dict) else value
        except Exception as error:
            properties[name] = {"error": str(error)}
    return properties


def cim_system():
    command = """
    $ErrorActionPreference = 'Stop'
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
    $system = Get-CimInstance Win32_ComputerSystem
    $os = Get-CimInstance Win32_OperatingSystem
    @{
        cpu = @(Get-CimInstance Win32_Processor | Select-Object Name, Manufacturer, NumberOfCores, NumberOfLogicalProcessors)
        ram_bytes = $system.TotalPhysicalMemory
        windows_build = $os.BuildNumber
        video_controllers = @(Get-CimInstance Win32_VideoController | Select-Object Name, Status, ConfigManagerErrorCode, DriverVersion, CurrentHorizontalResolution, CurrentVerticalResolution)
        npu_drivers = @(Get-CimInstance Win32_PnPSignedDriver | Where-Object {
            $_.DeviceClass -eq 'ComputeAccelerator' -or $_.DeviceName -match '\\bNPU\\b|Neural Processing|Intel.*(AI Boost|VPU)'
        } | Select-Object DeviceName, DriverVersion, DriverProviderName, DeviceClass)
    } | ConvertTo-Json -Depth 5 -Compress
    """
    result = optional_command(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command])
    return json.loads(result) if isinstance(result, str) else result


def check_display(system):
    display = system["nvidia_display"]
    controllers = system["windows_cim"].get("video_controllers", [])
    rows = list(csv.reader(StringIO(display))) if isinstance(display, str) else []
    active = [row[0].strip().lower() for row in rows[1:] if row]
    intel_driving = any(
        "intel" in (controller["Name"] or "").lower() and controller["Status"] == "OK"
        and controller["CurrentHorizontalResolution"] and controller["CurrentVerticalResolution"]
        for controller in controllers
    )
    mode = system["gpu_mode"]
    if mode == "optimus" and "enabled" in active and not intel_driving:
        print("WARNING: gpu-mode=optimus but NVIDIA reports an active display and Windows "
              "shows no active Intel resolution.", flush=True)
    if mode == "dgpu" and (intel_driving or (active and all(value == "disabled" for value in active))):
        print("WARNING: gpu-mode=dgpu but Windows shows an active Intel resolution "
              "or NVIDIA reports display_active=Disabled.", flush=True)


def record_system(output, mode, screen_on=False):
    if output.exists():
        system = json.loads(output.read_text(encoding="utf-8"))
    else:
        threads = optional_command([str(AI_PYTHON), "-B", "-c", "import torch; print(torch.get_num_threads())"])
        system = {
            "timestamp": timestamp(), "gpu_mode": mode,
            "windows_build": platform.win32_ver()[1],
            "windows_cim": cim_system(), "ac_status": ac_status(),
            "power_scheme": optional_command(["powercfg", "/getactivescheme"]),
            "nvidia_driver_power_limit": nvidia_smi("name,driver_version,power.limit"),
            "nvidia_display": nvidia_smi("display_active,display_mode,pstate"),
            "openvino_npu_properties": npu_properties(),
            "pytorch_threads": int(threads) if isinstance(threads, str) else threads,
        }
        if screen_on:
            system["screen"] = "on"
        save_text(output, json.dumps(system, indent=2, default=str) + "\n")
    check_display(system)


def run_worker(command):
    output = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as process:
        try:
            for line in process.stdout:
                output.append(line)
                print(line, end="", flush=True)
            return process.wait(), "".join(output)
        except BaseException:
            process.terminate()
            raise


def summary(folder, completed, failed):
    import numpy as np

    groups = defaultdict(lambda: defaultdict(list))
    for file in completed:
        with file.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                key = tuple(row[field] for field in GROUP_FIELDS)
                groups[key][row["session"]].append(float(row["latency_ms"]))

    result = StringIO(newline="")
    writer = csv.writer(result)
    writer.writerow(SUMMARY_FIELDS)
    for key, sessions in sorted(groups.items()):
        medians = [median(calls) for calls in sessions.values()]
        p95 = np.percentile([call for calls in sessions.values() for call in calls], 95)
        writer.writerow((*key, median(medians), min(medians), max(medians), p95))
    name = f"summary_partial_{uuid4().hex}.csv" if failed else "summary.csv"
    output = folder / name
    if not output.exists():
        save_text(output, result.getvalue())


def duration(seconds):
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def jobs(args):
    if args.quick:
        paths, models, pauses, sessions, calls = PATHS, ("mobilenet_v2",), PAUSES, 1, 20
    elif args.pilot:
        paths, models, pauses, sessions, calls = (
            ("torch_cuda", "ort_ov_npu"), ("mobilenet_v2", "resnet18"), (0, 20), 3, 200,
        )
    else:
        paths, models, pauses, sessions, calls = PATHS, MODELS, PAUSES, 10, 200
    for session in range(1, sessions + 1):
        order = list(paths)
        random.Random(session).shuffle(order)
        for path in order:
            affinities = AFFINITIES if args.pilot else (args.affinity or "default",)
            if path in ("torch_cpu", "ort_ov_cpu"):
                affinities = ("default",)
            for affinity in affinities:
                yield path, session, affinity, models, pauses, calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("quick", "pilot", "full"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--affinity", choices=AFFINITIES)
    parser.add_argument("--gpu-mode", choices=GPU_MODES, required=True)
    parser.add_argument("--screen", choices=("on", "uncontrolled"), default="uncontrolled",
                        help="keep the display on and log its state (default: uncontrolled)")
    args = parser.parse_args()
    if args.full != bool(args.affinity):
        parser.error("--affinity is required for --full and is only used in --full")
    if not INPUTS.is_file():
        raise FileNotFoundError(f"Run t1_prepare.py first to create {INPUTS}")

    if not args.quick and ac_status() != "online":
        parser.error("The charger is not connected. Plug it in before --pilot or --full")
    mode = "quick" if args.quick else "pilot" if args.pilot else "full"
    affinity_suffix = f"_{args.affinity}" if args.full else ""
    screen_on = args.screen == "on"
    screen_suffix = "_screenon" if screen_on else ""
    folder = RESULTS / f"t1_{mode}_{args.gpu_mode}{affinity_suffix}{screen_suffix}"
    folder.mkdir(parents=True, exist_ok=True)
    plan = list(jobs(args))
    completed, failed = [], []
    start = time.monotonic()
    attempted = 0
    reported_events = 0
    display_monitor = monitor_display(folder) if screen_on else nullcontext([])
    with display_monitor as display_events, stay_awake(screen_on):
        check_existing_environments(args.full)
        freeze_environments()
        record_system(folder / "t1_system.json", args.gpu_mode, screen_on)
        for count, (path, session, affinity, models, pauses, calls) in enumerate(plan, start=1):
            output = folder / f"{path}_s{session:02}_{affinity}.csv"
            if output.exists():
                completed.append(output)
            else:
                python = AI_PYTHON if path.startswith("torch_") else NPU_PYTHON
                if path in ("ort_cuda", "ort_cuda_iobind"):
                    python = ORT_PYTHON
                command = [
                    str(python), "-B", "-u", "-X", "utf8", str(WORKER), "--path", path,
                    "--session", str(session), "--affinity", affinity, "--gpu-mode", args.gpu_mode,
                    "--models", *models, "--pauses", *map(str, pauses), "--calls", str(calls),
                    "--output-csv", str(output),
                ]
                attempted += 1
                try:
                    code, log = run_worker(command)
                except OSError as error:
                    code, log = 1, repr(error) + "\n"
                finally:
                    event_count = len(display_events)
                    warn_display_events(display_events[reported_events:event_count], "after worker")
                    reported_events = event_count
                if not code and not output.is_file():
                    code, log = 1, log + f"Worker exited without creating {output}\n"
                if code:
                    failure = output.with_suffix(f".{uuid4().hex}.log")
                    save_text(failure, f"Worker exit code {code}\n{log}")
                    failed.append(failure)
                else:
                    completed.append(output)
            elapsed = time.monotonic() - start
            remaining = elapsed / max(attempted, 1) * (len(plan) - count)
            print(f"{count}/{len(plan)} workers done | {duration(elapsed)} elapsed | "
                  f"about {duration(remaining)} left", flush=True)
        summary(folder, completed, failed)

    if failed:
        print("Failed workers:", file=sys.stderr)
        for failure in failed:
            print(failure, file=sys.stderr)
        return 1
    print(f"Completed {len(completed)} workers. Summary: {folder / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
