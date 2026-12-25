"""Train all three HSRS-SC versions on folds 2 to 5, unattended. Run in ai_env."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

from t1_run_all import ac_status, duration, stay_awake
from t4_common import MODELS, RESULTS, TRAIN_FILES, model_folder


SCRIPTS = Path(__file__).resolve().parent
VERSIONS = {"all48": ("t4_train.py", "--inputs", "all48"), "rgb3": ("t4_train.py", "--inputs", "rgb3"),
            "learn48": ("t4_train_learn48.py",)}


def finished(fold, version):
    return sum(all((model_folder(fold, version, model) / name).is_file() for name in TRAIN_FILES)
               for model in MODELS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, choices=(2, 3, 4, 5), default=(2, 3, 4, 5))
    args = parser.parse_args()
    if ac_status() != "online":
        parser.error("The charger must be connected")
    if not (RESULTS / "t4_learn48_gate" / "choice.json").is_file():
        parser.error("Run t4_train_learn48.py --fold 1 first; choice.json is missing")

    steps = [(fold, version) for fold in args.folds for version in VERSIONS]
    started = time.monotonic()
    failed = []
    with stay_awake():  # The screen may be off; only sleep is blocked.
        for fold, version in steps:
            script, *options = VERSIONS[version]
            command = [sys.executable, "-B", "-u", "-X", "utf8", str(SCRIPTS / script), "--fold", str(fold), *options]
            code = subprocess.run(command).returncode
            if code or finished(fold, version) != len(MODELS):
                failed.append(f"fold {fold} {version}")
            print(f"=== fold {fold} {version}: {finished(fold, version)}/{len(MODELS)} models, exit code {code}, "
                  f"{duration(time.monotonic() - started)} so far ===", flush=True)

    done = sum(finished(*step) for step in steps)
    print(f"T4 folds {'complete' if not failed else 'INCOMPLETE'}: {done}/{len(steps) * len(MODELS)} trainings"
          + (f". Failed: {', '.join(failed)}" if failed else ""), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
