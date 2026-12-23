"""Parse CLI flags and route each command to a smoke test or pipeline phase."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .config import EXPERIMENTS, MODES, make_config
from .smoke import gpu_smoke

PHASES = (
    "local-smoke",
    "gpu-smoke",
    "prepare",
    "teacher1",
    "teacher2",
    "student",
    "evaluate",
    "int8",
    "all",
)


def parser():
    arguments = argparse.ArgumentParser(
        description="MiniBlackPearl sequential preference distillation"
    )
    arguments.add_argument("phase", choices=PHASES)
    arguments.add_argument("--profile", choices=["upgraded", "dev"], default="upgraded")
    arguments.add_argument("--experiment", choices=list(EXPERIMENTS))
    arguments.add_argument(
        "--work", type=Path, default=Path("/work") if Path("/work").is_dir() else Path(".")
    )
    arguments.add_argument("--run-id")
    arguments.add_argument("--mode", choices=MODES)
    for name in (
        "rows",
        "folds",
        "inner-folds",
        "seed",
        "max-len",
        "infer-len",
        "batch",
        "accum",
        "epochs",
        "teacher-rank",
        "student-rank",
        "checkpoint-steps",
    ):
        arguments.add_argument("--" + name, type=int)
    for name in ("temperature", "lr", "hourly-cost"):
        arguments.add_argument("--" + name, type=float)
    arguments.add_argument(
        "--loss-weights", type=float, nargs=5, metavar=("CE", "KL1", "KL2", "COS1", "COS2")
    )
    arguments.add_argument("--student-quant", type=int, choices=[4])
    arguments.add_argument("--use-external", action="store_true", default=None)
    arguments.add_argument("--warmup", action="store_true", default=None)
    return arguments


def main(argv=None, persist=None):
    args = parser().parse_args(argv)
    if args.phase == "local-smoke":
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True
        )
        return
    cfg = config_from_args(args)
    if args.phase == "gpu-smoke":
        result = gpu_smoke(cfg, args.work, persist)
    else:
        from .pipeline import Pipeline

        result = Pipeline(cfg, args.work, persist).run(args.phase)
    if result is None:
        result = {"phase": args.phase, "status": "complete"}
    print(json.dumps(result, indent=2))


def config_from_args(args):
    """Separate CLI routing options from training options."""
    values = vars(args).copy()
    for name in ("phase", "profile", "experiment", "work"):
        values.pop(name)
    if args.max_len is not None and args.infer_len is None:
        values["infer_len"] = args.max_len
    return make_config(args.profile, args.experiment, **values)


if __name__ == "__main__":
    main()
