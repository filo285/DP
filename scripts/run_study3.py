"""Study three: prepare, run (or resume) the full grid, then summarize.

    python scripts/run_study3.py                  # everything, resumes where it stopped
    python scripts/run_study3.py run --device cuda:0
    python scripts/run_study3.py summarize

There is no time limit. If the process stops, run the same command again:
completed stages are reused and only an unfinished model fit restarts.
For a long run in the background with a log file use scripts/start_study3.sh.
"""
import argparse
from datetime import datetime
import time

from study3_common import EXPERIMENT, STUDY, SUMMARY, add_common_arguments, load_experiment


def summarize(experiment):
    from dp2.active_learning.analysis import summarize_study
    output = SUMMARY
    if output.exists():
        output = SUMMARY.with_name(f"{SUMMARY.name}_{datetime.now():%Y%m%d_%H%M%S}")
        print(f"{SUMMARY.name} already exists; writing a new summary to {output.name}", flush=True)
    # A smoke-test configuration is labeled as such in every figure.
    summarize_study(experiment, STUDY, output, include_smoke=bool(experiment.config.get("smoke", False)))
    print(f"Summary: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="all", choices=["all", "prepare", "run", "summarize"])
    add_common_arguments(parser)
    args = parser.parse_args()
    started = time.monotonic()
    experiment = load_experiment(args.data_root)
    print(f"Experiment: {EXPERIMENT}", flush=True)
    if args.step in ("all", "run"):
        from dp2.active_learning.runner import run_study
        print(f"Running study on {args.device}: {STUDY}", flush=True)
        run_study(experiment, STUDY, device=args.device, resume=True)
        print(f"Study complete after {(time.monotonic() - started) / 3600:.2f} h", flush=True)
    if args.step in ("all", "summarize"):
        summarize(experiment)


if __name__ == "__main__":
    main()
