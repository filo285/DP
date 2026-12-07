"""Study-three pilot: one model on the 50-image initial set, scored on the pool.

    python scripts/pilot_study3.py                      # MC dropout, repetition 0
    python scripts/pilot_study3.py --method both

Checks whether the decoder-dropout fix keeps the optic disc and cup present
across MC passes before committing GPU time to the full study. Prepares
experiment_v3 if needed; results go to runs/active_learning/pilot_v3 and are
not used by the full study. Running it again reuses finished steps.
"""
import argparse
import json

import pandas as pd

from study3_common import PILOT, add_common_arguments, load_experiment

STUDY1_NOTE = ("Study 1 MC dropout for comparison (150 labels, head dropout only): on average ~8.5 % of "
               "vCDR scores invalid and ~3.5 % of passes without a cup; worst models ~20 % of passes "
               "without a cup and up to 99.9 % invalid vCDR scores.")


def run_method(experiment, method, repetition, device):
    from dp2.active_learning.artifacts import stage
    from dp2.active_learning.evaluation import evaluate_predictor
    from dp2.active_learning.runner import score_stage
    from dp2.active_learning.training import train_subset
    state = experiment.directory / f"repeat_{repetition:02d}" / "initial"
    folder = PILOT / f"repeat_{repetition:02d}" / method
    print(f"\n== {method}: training on {state}", flush=True)
    predictor = stage(folder / "training", lambda p: train_subset(experiment, state, method, p, device, resume=True),
                      resumable=True)
    print(f"== {method}: scoring the unlabeled pool", flush=True)
    scores = stage(folder / "scores", lambda p: score_stage(experiment, state, predictor, p, device, False))
    print(f"== {method}: validation (evaluation half)", flush=True)
    validation = stage(folder / "validation", lambda p: evaluate_predictor(experiment, state, predictor, p, "val", device))
    report = json.loads((scores / "report.json").read_text())
    pool = pd.read_csv(scores / "pool_scores.csv")
    metrics = json.loads((validation / "report.json").read_text())["metrics"]
    return {"method": method, "pool": len(pool),
            "invalid_bald": report["invalid_bald_count"], "invalid_vcdr": report["invalid_vcdr_count"],
            "invalid_vcdr_pct": 100 * report["invalid_vcdr_count"] / len(pool),
            "no_cup_passes_pct": 100 * pool.vcdr_missing_cup_fraction.mean(),
            "worst_no_cup_pct": 100 * pool.vcdr_missing_cup_fraction.max(),
            "val_dice_disc": metrics["valid_dice_disc"], "val_dice_cup": metrics["valid_dice_cup"],
            "val_vcdr_mae": metrics["valid_vcdr_absolute_error"], "val_images": metrics["images"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--method", default="mc_dropout", choices=["mc_dropout", "deep_ensembles", "both"])
    parser.add_argument("--repetition", type=int, default=0)
    args = parser.parse_args()
    experiment = load_experiment(args.data_root)
    methods = ["mc_dropout", "deep_ensembles"] if args.method == "both" else [args.method]
    rows = [run_method(experiment, method, args.repetition, args.device) for method in methods]
    table = pd.DataFrame(rows).set_index("method").T
    PILOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(PILOT / f"pilot_summary_repeat_{args.repetition:02d}.csv")
    print("\n=== Pilot result ===")
    print(table.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n" + STUDY1_NOTE)
    print(f"Saved: {PILOT / f'pilot_summary_repeat_{args.repetition:02d}.csv'}")


if __name__ == "__main__":
    main()
