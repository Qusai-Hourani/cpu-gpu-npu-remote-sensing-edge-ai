"""Energy per image on every path (T5, for the paper). Run in npu_env, with the charger connected and in Turbo mode.

  --all          the quick check and, if it passes, sessions 1, 2 and 3 without a break. About 4 hours.
  --quick        two models, about 15 minutes. Must agree with the first check (E19) before a session can start.
  --session N    12 models, seven paths, about 75 minutes. One of the sessions 1, 2 and 3.
  --window-test  only the black window, for 10 seconds.

Loads, sensors and calculations are those of t5_energy_probe.py, with 20 s settling and 20 s measuring.
A black window covers the screen during the blocks, because the laptop has an OLED screen. The display stays on.
Esc closes the window and stops the run after the current block. The same command continues where it stopped.
Four loads between two idle blocks form a group. A group that was not finished in one sitting is measured again.
"""

import argparse
import ctypes as ct
import json
import os
import random
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from ctypes import wintypes
from itertools import product
from pathlib import Path
from statistics import median
from types import SimpleNamespace

sys.dont_write_bytecode = True

import t5_energy_probe as probe
from t1_run_all import NPU_PYTHON, ac_status, monitor_display, record_system, stay_awake
from t1_worker import MODELS, timestamp
from t3_common import PIPELINE_PATHS, RESULTS, atomic_output, read_csv, save_csv, save_json
from t3_run_all import python_for


SCRIPT = Path(__file__).resolve()
SECONDS = (20, 20)  # settling, measuring
GROUP = 4           # loads between two idle blocks
SESSIONS = (1, 2, 3)
QUICK_MODELS = ("mobilenet_v2", "convnext_tiny")  # The two models of E19.
QUICK = RESULTS / "t5_energy_quick_ac_black"
FULL = RESULTS / "t5_energy_full_ac_black"
E19 = RESULTS.parents[1] / "paper_tables" / "E19_t5_energy_check.csv"
BLOCK_TIMEOUT_S = 400
WINDOW_TIMEOUT_S = 60

# Rules fixed on 21 December 2026, before this script was run.
MAX_E19_GAP = 0.10       # Quick check: energy per image against the median of E19, on its four paths
NPU_RISE_FACTOR = 1.26   # The NPU's rise above idle if the processor sensor misses a part of it (E19)
NPU = "ort_ov_npu"
RESAMPLES = 100_000

READINGS = {"counter": "", "power": "_gpu_power_reading"}  # the two GPU readings and their field endings
ENERGIES = ("mj_per_image", "mj_per_image_above_idle")
BLOCK_FIELDS = ("session", "sitting", "group", *(field for field in probe.BLOCK_FIELDS if field != "round"),
                *(energy + READINGS["power"] for energy in ENERGIES), "window")
SUMMARY_FIELDS = ("path", "model", "images_per_s", "processor_w", "gpu_w", "gpu_w_from_power", "mj_per_image",
                  "mj_per_image_min", "mj_per_image_max", "mj_per_image_above_idle",
                  *(energy + READINGS["power"] for energy in ENERGIES), "accuracy_failure")
COMPARISON_FIELDS = ("energy", "npu_divided_by", "models", "gpu_reading", "npu_rise_factor", "ratio", "low", "high",
                     "npu_lower_in", "firm")


# --- Black window ---------------------------------------------------------------------------------------------

def black_window():
    """Cover the screen until Esc is pressed or the program that opened this window ends."""
    import tkinter

    if sys.platform == "win32":
        ct.WinDLL("user32").SetProcessDPIAware()  # Real pixels, so that the window covers the scaled screen.
    root = tkinter.Tk()
    root.configure(background="black", cursor="none")
    root.attributes("-fullscreen", True, "-topmost", True)
    root.bind("<Escape>", lambda _: root.destroy())

    def close_with_parent():
        os.read(0, 1)  # Returns when the run closes the pipe or ends in any other way.
        os._exit(0)

    def ready():
        size, screen = ((root.winfo_width(), root.winfo_height()),
                        (root.winfo_screenwidth(), root.winfo_screenheight()))
        if size != screen:
            print(f"The black window has {size} pixels, the screen {screen}", file=sys.stderr)
            root.destroy()
            return
        root.focus_force()
        root.event_generate("<Motion>", warp=True, x=size[0] - 1, y=size[1] - 1)  # Pointer to the corner.
        print(os.getpid(), flush=True)
        threading.Thread(target=close_with_parent, daemon=True).start()

    root.after(1000, ready)
    root.mainloop()
    os._exit(0)  # Without waiting for the thread.


def foreground_pid():
    user = ct.WinDLL("user32")
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ct.POINTER(wintypes.DWORD))
    pid = wintypes.DWORD()
    user.GetWindowThreadProcessId(user.GetForegroundWindow(), ct.byref(pid))
    return pid.value


@contextmanager
def black_screen():
    """Open the window and yield a function that says whether it is in front, behind or closed."""
    process = subprocess.Popen([sys.executable, "-B", str(SCRIPT), "--black-window"], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, encoding="utf-8")
    timer = threading.Timer(WINDOW_TIMEOUT_S, process.kill)
    timer.start()
    try:
        first = process.stdout.readline().strip()
        timer.cancel()
        if not first:
            raise RuntimeError("The black window did not open. Nothing was measured.")

        def state():
            return "closed" if process.poll() is not None else "front" if foreground_pid() == int(first) else "behind"

        # Three seconds in front before anything is measured. A click on the window brings it to the front.
        in_front, deadline = 0, time.monotonic() + WINDOW_TIMEOUT_S
        while in_front < 3:
            time.sleep(1)
            now = state()
            in_front = in_front + 1 if now == "front" else 0
            if now == "closed" or time.monotonic() > deadline:
                raise RuntimeError(f"The black window did not stay in front ({now}). Nothing was measured.")
        yield state
    finally:
        timer.cancel()
        process.stdin.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


# --- Measuring ------------------------------------------------------------------------------------------------

def worker(args):
    probe.SECONDS["ac"] = SECONDS
    probe.worker(SimpleNamespace(power="ac", load=args.worker, model=args.model, output=args.output))


def run_worker(load, model, output, window):
    """Run one load in a new process. Returns its problem, if any, and every state of the window during it."""
    python = NPU_PYTHON if load == "idle" else python_for(load)
    command = [str(python), "-B", "-X", "utf8", str(SCRIPT), "--worker", load, "--model", model,
               "--output", str(output)]
    states, deadline = {window()}, time.monotonic() + BLOCK_TIMEOUT_S
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                               errors="replace")
    try:
        while True:
            try:
                log, _ = process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                states.add(window())
                if time.monotonic() > deadline:
                    return f"timeout after {BLOCK_TIMEOUT_S} s", states
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    states.add(window())
    if process.returncode or not output.is_file():
        return f"exit code {process.returncode}\n{log}", states
    return "", states


def make_groups(session, models):
    loads = list(product(PIPELINE_PATHS, models))
    random.Random(session).shuffle(loads)
    return [loads[start:start + GROUP] for start in range(0, len(loads), GROUP)]


def block_file(sitting, group, position):
    """Position 0 is the idle block before the group. The one before the next group also closes this group."""
    return sitting / f"group{group:02}_{position}.json"


def finished_group(folder, group, loads):
    """The blocks of this group, from the first sitting that measured all of it, or None."""
    positions = [(group, position) for position in range(len(loads) + 1)] + [(group + 1, 0)]
    for sitting in sorted(folder.glob("sitting*")):
        files = [block_file(sitting, *position) for position in positions]
        if all(file.is_file() for file in files):
            blocks = [json.loads(file.read_text(encoding="utf-8")) for file in files]
            if any((block["load"], block["model"]) != tuple(load)
                   for block, load in zip(blocks, [probe.IDLE, *loads, probe.IDLE])):
                raise ValueError(f"The blocks of group {group} in {sitting} do not fit the plan")
            if all(block["status"] == "ok" for block in blocks):
                return [block | dict(sitting=sitting.name, group=group, block=(GROUP + 1) * (group - 1) + place)
                        for place, block in enumerate(blocks, start=1)]
    return None


def measure_block(sitting, group, position, load, model, window, display):
    """Measure and save one block. Returns the reason to stop, if any."""
    file, started = block_file(sitting, group, position), timestamp()
    with atomic_output(file) as temporary:
        problem, states = run_worker(load, model, temporary, window)
        samples = [] if problem else json.loads(temporary.read_text(encoding="utf-8"))
        if "closed" in states:
            problem = problem or "the black window was closed"
        elif ac_status() != "online":
            problem = problem or "the charger was disconnected"
        elif any(state != 1 for _, state in display):
            problem = problem or "the display was off or dimmed"
        block = dict(load=load, model=model, status=problem or "ok", started=started,
                     window="closed" if "closed" in states else "behind" if "behind" in states else "front",
                     samples=samples)
        temporary.write_text(json.dumps(block), encoding="utf-8")
    print(f"{started[11:19]} UTC  group {group}  {load} {model}: {problem or 'ok'}", flush=True)
    return problem


def measure_groups(sitting, groups, remaining, window, display):
    previous = None
    for group in remaining:
        steps = [(group, position, *load) for position, load in enumerate(groups[group - 1], start=1)]
        steps.append((group + 1, 0, *probe.IDLE))
        if previous != group - 1:
            steps.insert(0, (group, 0, *probe.IDLE))
        for step in steps:
            problem = measure_block(sitting, *step, window, display)
            if problem:
                return problem
        previous = group
    return ""


def check_sensors():
    sensors = probe.Sensors("ac")
    names = [name for name, *_ in sensors.read()]
    if sum(map(probe.is_processor, names)) != 1 or not {"gpu:energy_j", "gpu:power_w"} <= set(names):
        sys.exit(f"A sensor is missing. Found: {names}. Errors: {sensors.errors}. Nothing was measured.")


def missing_groups(folder, groups):
    return [number for number, loads in enumerate(groups, start=1) if not finished_group(folder, number, loads)]


def measure_part(folder, groups, window):
    """Measure what is still missing of the quick check or of one session. Returns True when it is complete."""
    remaining = missing_groups(folder, groups)
    if remaining:
        sitting = folder / f"sitting{len(list(folder.glob('sitting*'))) + 1:02}"
        sitting.mkdir(parents=True)
        with monitor_display(sitting) as display:
            record_system(sitting / "system.json", "dgpu", screen_on=True)
            problem = measure_groups(sitting, groups, remaining, window, display)
    left = missing_groups(folder, groups)
    print(f"\n{len(groups) - len(left)} of {len(groups)} groups complete. Saved in {folder}")
    if left:
        print(f"STOPPED: {problem}\nRun the same command again to continue. If this was not your own stop, "
              "find the cause first.")
    return not left


def prepare(parts):
    """Check everything that can be checked before the screen turns black."""
    from t4_run_timing import check_environments

    if ac_status() != "online":
        sys.exit("The charger is not connected. Nothing was measured.")
    print("Checking the environments and sensors (about a minute) ...", flush=True)
    check_environments()
    check_sensors()
    blocks = sum(len(groups[number - 1]) + 1 for folder, groups in parts for number in missing_groups(folder, groups))
    print(f"About {(blocks + len(parts)) * (sum(SECONDS) + 3) / 60:.0f} minutes left. The screen now turns black. "
          "Click on it once, then leave the laptop alone. Esc stops the run.", flush=True)


# --- Results --------------------------------------------------------------------------------------------------

def group_rows(blocks):
    """One row per block, with the energy per image by both GPU readings. Idle: the two blocks around the group."""
    rows = []
    for block in blocks:
        row = dict.fromkeys(BLOCK_FIELDS) | {key: value for key, value in block.items() if key != "samples"}
        rows.append(row | probe.summarize(block["samples"], SECONDS[0]))
    second = [row | dict(sensed_w=probe.add(row["processor_w"], row["gpu_w_from_power"])) for row in rows]
    for version in (rows, second):
        probe.compare_with_idle(version)
    for row, other in zip(rows, second):
        row.update({energy + READINGS["power"]: other[energy] for energy in ENERGIES})
    return rows


def session_rows(folder, session, groups):
    rows = {}
    for number, loads in enumerate(groups, start=1):
        for row in group_rows(finished_group(folder, number, loads)):
            rows.setdefault((row["sitting"], row["block"]), row | dict(session=session))
    return list(rows.values())


def print_quality(rows):
    """The limits of the first check (A1, A2, A4) on these blocks. Information only, no block is left out."""
    gaps = [row["longest_gap_s"] for row in rows]
    gpu = [abs(row["gpu_w"] / row["gpu_w_from_power"] - 1) for row in rows if row["load"] in probe.GPU_PATHS]
    drift = max((row for row in rows if row["load"] != "idle"), key=lambda row: abs(row["power_drift"]))
    behind = sum(row["window"] != "front" for row in rows)
    longest = "a counter went down" if None in gaps else f"{max(gaps):.2f} s"
    print(f"Checks: longest time without a processor value {longest} (limit {probe.MAX_GAP_S}) | GPU counter against "
          f"power at most {100 * max(gpu):.1f}% (limit 10) | largest drift within a block "
          f"{100 * abs(drift['power_drift']):.0f}%, {drift['load']} {drift['model']} (limit 10) | "
          f"black window not in front in {behind} of {len(rows)} blocks")


def middle(rows, load, model, field):
    return median(float(row[field]) for row in rows if (row["load"], row["model"]) == (load, model))


def finish_quick(groups):
    output = QUICK / "quick_check.json"
    rows = session_rows(QUICK, 0, groups)
    first = [row | dict(load=row["path"]) for row in read_csv(E19)]
    checks = []
    print("\nEnergy per image, processor + GPU (above idle), one block each. Not for the paper.")
    for load, model in product(PIPELINE_PATHS, QUICK_MODELS):
        energy, above, speed = (middle(rows, load, model, field) for field in (*ENERGIES, "images_per_s"))
        line = f"  {load:16}{model:14}{energy:8.1f} ({above:.1f}) mJ, {speed:.0f} images/s"
        if (load, model) in probe.AC_LOADS:
            reference = middle(first, load, model, "mj_per_image")
            gap = energy / reference - 1
            checks.append(dict(load=load, model=model, mj_per_image=energy, e19_mj_per_image=reference, gap=gap,
                               passed=abs(gap) <= MAX_E19_GAP))
            line += f" | E19 {reference:.1f}, {100 * gap:+.1f}% {'ok' if checks[-1]['passed'] else 'TOO FAR'}"
        print(line)
    idle = median(row["sensed_w"] for row in rows if row["load"] == "idle")
    print(f"  Idle {idle:.1f} W")
    print_quality(rows)
    passed = all(check["passed"] for check in checks)
    if not output.is_file():
        save_csv(QUICK / "blocks.csv", BLOCK_FIELDS, rows)
        save_json(output, dict(passed=passed, limit=MAX_E19_GAP, checks=checks))
    print(f"\nQUICK CHECK: {'PASS. The sessions can start.' if passed else 'FAIL. Do not start the sessions.'}")


def compare_paths(rows):
    """NPU energy divided by each other path: geometric mean over the models, 95% bootstrap interval."""
    import numpy as np
    from t4_timing_worker import accuracy_failure

    def energy(load, model, field, reading, factor):
        values = []
        for row in rows:
            if (row["load"], row["model"]) == (load, model):
                total, above = (row[name + READINGS[reading]] for name in ENERGIES)
                extra = (factor - 1) * above if load.startswith(NPU) else 0
                values.append((total if field == "mj_per_image" else above) + extra)
        return median(values)

    results = []
    for field, other in product(ENERGIES, (path for path in PIPELINE_PATHS if path != NPU)):
        models = [model for model in MODELS if not accuracy_failure(other, model)]
        picks = np.random.default_rng(42).integers(0, len(models), (RESAMPLES, len(models)))
        found = []
        for reading, factor in product(READINGS, (1, NPU_RISE_FACTOR)):
            ratios = np.array([energy(NPU, model, field, reading, factor) / energy(other, model, field, reading, factor)
                               for model in models])
            low, high = np.exp(np.percentile(np.log(ratios)[picks].mean(axis=1), (2.5, 97.5)))
            found.append(dict(energy=field, npu_divided_by=other, models=len(models), gpu_reading=reading,
                              npu_rise_factor=factor, ratio=float(np.exp(np.log(ratios).mean())), low=float(low),
                              high=float(high), npu_lower_in=int((ratios < 1).sum())))
        firm = all(row["high"] < 1 for row in found) or all(row["low"] > 1 for row in found)
        results += [row | dict(firm=firm) for row in found]
    return results


def finish_full(plans):
    """Write the results once, when all three sessions are complete."""
    from t4_timing_worker import accuracy_failure

    if (FULL / "comparisons.csv").is_file():
        return
    rows = [row for session, groups in plans.items()
            for row in session_rows(FULL / f"session{session}", session, groups)]
    summary = []
    for load, model in product(PIPELINE_PATHS, MODELS):
        values = [row["mj_per_image"] for row in rows if (row["load"], row["model"]) == (load, model)]
        fields = {field: middle(rows, load, model, field) for field in SUMMARY_FIELDS if field in BLOCK_FIELDS
                  and field != "model"}
        summary.append(dict(path=load, model=model, **fields, mj_per_image_min=min(values),
                            mj_per_image_max=max(values), accuracy_failure=accuracy_failure(load, model)))
    comparisons = compare_paths(rows)
    for name, fields, table in (("blocks.csv", BLOCK_FIELDS, rows), ("summary.csv", SUMMARY_FIELDS, summary),
                                ("comparisons.csv", COMPARISON_FIELDS, comparisons)):
        if not (FULL / name).is_file():
            save_csv(FULL / name, fields, table)
    print("\nNPU energy per image divided by each other path (processor + GPU, median of 3 sessions, geometric mean).\n"
          "Firm: the interval stays on one side of 1 with both GPU readings, with and without the factor 1.26.")
    for row in comparisons:
        if (row["gpu_reading"], row["npu_rise_factor"]) == ("counter", 1):
            print(f"  {'above idle' if row['energy'] == ENERGIES[1] else 'total':11}{row['npu_divided_by']:17}"
                  f"{row['ratio']:.2f} [{row['low']:.2f}, {row['high']:.2f}], NPU lower in {row['npu_lower_in']} of "
                  f"{row['models']}, {'firm' if row['firm'] else 'NOT firm'}")


# --- Command line ---------------------------------------------------------------------------------------------

def quick_passed():
    check = QUICK / "quick_check.json"
    return check.is_file() and json.loads(check.read_text(encoding="utf-8"))["passed"]


def run(args):
    from t4_common import output_lock

    plans = {session: make_groups(session, MODELS) for session in SESSIONS}
    parts = {0: (QUICK, make_groups(0, QUICK_MODELS))}  # Part 0 is the quick check.
    parts |= {session: (FULL / f"session{session}", groups) for session, groups in plans.items()}
    if args.session and not quick_passed():
        sys.exit("The quick check has not passed yet. Run --quick first.")
    wanted = [0] if args.quick else [args.session] if args.session else [*([] if quick_passed() else [0]), *SESSIONS]
    with output_lock(RESULTS / ".t5_run_energy.lock"):
        unfinished = [parts[number] for number in wanted if missing_groups(*parts[number])]
        window = nullcontext()
        if unfinished:
            prepare(unfinished)
            window = black_screen()  # One window for all parts.
        with stay_awake(True) if unfinished else nullcontext(), window as state:
            for number in wanted:
                folder, groups = parts[number]
                if not measure_part(folder, groups, state):
                    return
                if number == 0:
                    finish_quick(groups)
                    if not quick_passed():
                        return
                else:
                    print_quality(session_rows(folder, number, groups))
                    print(f"SESSION {number} IS COMPLETE", flush=True)
            if not any(missing_groups(*parts[session]) for session in SESSIONS):
                finish_full(plans)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true")
    modes.add_argument("--quick", action="store_true")
    modes.add_argument("--session", type=int, choices=SESSIONS)
    modes.add_argument("--window-test", action="store_true")
    modes.add_argument("--black-window", action="store_true", help=argparse.SUPPRESS)
    modes.add_argument("--worker", choices=("idle", *PIPELINE_PATHS), help=argparse.SUPPRESS)
    parser.add_argument("--model", default="", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.black_window:
        black_window()
    elif args.worker:
        worker(args)
    elif args.window_test:
        with black_screen() as window:
            time.sleep(10)
            print(f"Window test: {'PASS' if window() == 'front' else 'FAIL, ' + window()}")
    else:
        run(args)


if __name__ == "__main__":
    main()
