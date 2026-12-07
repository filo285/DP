"""Study-three pilot: train on the 50-image initial set, score the pool, evaluate.

    python scripts/pilot_study3.py                    # MC dropout, both dropout variants
    python scripts/pilot_study3.py --variant config   # only the configured architecture
    python scripts/pilot_study3.py --method both      # also deep ensembles (5x slower)

Variants
  config        training settings from configs/active_learning_study3.json
                (dropout after the decoder blocks, as the full study uses)
  head-dropout  the original architecture: Dropout2d(0.2) only before the
                1x1 head, no decoder dropout; everything else identical

The pilot answers three questions before the full study is started:
  1. Does the model learn the cup at 50 labels (cup Dice on validation)?
  2. Does decoder dropout keep the disc and cup present across MC passes
     (invalid vCDR scores, share of passes without a cup)?
  3. Roughly how long will the full study take on this GPU?

Prepares experiment_v3 if needed (see study3_common.load_experiment). Results
go to runs/active_learning/pilot_v3/<experiment id>/ and are never used by the
full study. Running it again reuses finished steps.
"""
import argparse
import json

import pandas as pd

from study3_common import PILOT, add_common_arguments, load_experiment

VARIANTS = {"config": None, "head-dropout": {"dropout": 0.2, "decoder_dropout": 0.0}}
CUP_DICE_OK = 0.7
STUDY1_NOTE = ("Study 1 MC dropout for comparison (150 labels, 1 pass over the data per epoch, head dropout "
               "only): validation cup Dice ~0.86; ~8.5 % of vCDR scores invalid and ~3.5 % of passes without "
               "a cup on average; worst models ~20 % of passes without a cup.")


def run_one(experiment, folder, method, variant, repetition, device):
    from dp2.active_learning.artifacts import stage
    from dp2.active_learning.evaluation import evaluate_predictor
    from dp2.active_learning.runner import score_stage
    from dp2.active_learning.training import train_subset
    state = experiment.directory / f"repeat_{repetition:02d}" / "initial"
    folder = folder / f"{method}_{variant}"
    overrides = VARIANTS[variant]
    print(f"\n== {method} / {variant}: training on {state.parent.name}/{state.name}", flush=True)
    predictor = stage(folder / "training", lambda p: train_subset(
        experiment, state, method, p, device, resume=True, training_overrides=overrides), resumable=True)
    print(f"== {method} / {variant}: scoring the unlabeled pool", flush=True)
    scores = stage(folder / "scores", lambda p: score_stage(experiment, state, predictor, p, device, False))
    print(f"== {method} / {variant}: validation (reporting half)", flush=True)
    validation = stage(folder / "validation", lambda p: evaluate_predictor(experiment, state, predictor, p, "val", device))
    manifest = json.loads((predictor / ("model.json" if method == "mc_dropout" else "ensemble.json")).read_text())
    members = manifest["members"]
    score_report = json.loads((scores / "report.json").read_text())
    pool = pd.read_csv(scores / "pool_scores.csv")
    evaluation = json.loads((validation / "report.json").read_text())
    metrics = evaluation["metrics"]
    return {"run": f"{method}/{variant}", "method": method, "variant": variant,
            "dropout_head": manifest["config"]["dropout"], "dropout_decoder": manifest["config"]["decoder_dropout"],
            "steps_per_epoch": manifest["config"]["steps_per_epoch"],
            "best_epoch": max(m["best_epoch"] for m in members),
            "completed_epochs": max(m["completed_epochs"] for m in members),
            "optimizer_steps": max(m["optimizer_steps"] for m in members),
            "val_dice_disc": metrics["valid_dice_disc"], "val_dice_cup": metrics["valid_dice_cup"],
            "val_images_without_cup": metrics["missing_cup_count"], "val_images": metrics["images"],
            "val_vcdr_mae": metrics["valid_vcdr_absolute_error"],
            "pool_images": len(pool),
            "pool_invalid_vcdr_pct": 100 * score_report["invalid_vcdr_count"] / len(pool),
            "pool_invalid_bald_pct": 100 * score_report["invalid_bald_count"] / len(pool),
            "pool_passes_without_cup_pct": 100 * pool.vcdr_missing_cup_fraction.mean(),
            "pool_worst_image_without_cup_pct": 100 * pool.vcdr_missing_cup_fraction.max(),
            "train_minutes": sum(m["elapsed_seconds"] for m in members) / 60,
            "score_minutes": score_report["elapsed_seconds"] / 60,
            "eval_minutes": evaluation["elapsed_seconds"] / 60,
            "gpu": evaluation["gpu"]}


def estimate_hours(config, measured):
    """Rough full-study GPU time from pilot timings of the configured variant.

    With fixed-length epochs a fit takes about as long at 50 as at 250 labels
    (only the epoch of early stopping varies); scoring scales with pool size.
    Deep-ensemble times are taken from the pilot when measured, otherwise
    derived from MC dropout (members x training; members/passes x inference).
    """
    members, passes = config["ensemble_members"], config["mc_passes"]
    acquisitions, size = config["acquisitions"], config["acquisition_size"]
    reps = config["repetitions"]
    per_strategy = {s: config.get("strategy_repetitions", {}).get(s, reps) for s in config["strategies"]}
    mc = measured.get("mc_dropout")
    if mc is None:
        return None
    times = {"mc_dropout": mc}
    times["deep_ensembles"] = measured.get("deep_ensembles") or {
        "train": mc["train"] * members, "score": mc["score"] * members / passes, "eval": mc["eval"] * members / passes}
    pool0 = mc["pool"]
    total = 0.
    for method in config["methods"]:
        t = times[method]
        for r in range(reps):
            active = [s for s, n in per_strategy.items() if r < n]
            uncertain = [s for s in active if s != "random"]
            fits = 1 + len(active) * acquisitions + 1          # shared round 0 + rounds + full-pool reference
            total += fits * (t["train"] + t["eval"])
            pools = ([pool0] if uncertain else []) + [pool0 - k * size for k in range(1, acquisitions)
                                                     for _ in uncertain]
            total += sum(t["score"] * p / pool0 for p in pools)
    return total / 60


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--method", default="mc_dropout", choices=["mc_dropout", "deep_ensembles", "both"])
    parser.add_argument("--variant", default="both", choices=[*VARIANTS, "both"])
    parser.add_argument("--repetition", type=int, default=0)
    args = parser.parse_args()
    experiment = load_experiment(args.data_root)
    folder = PILOT / experiment.digest[:12] / f"repeat_{args.repetition:02d}"
    methods = ["mc_dropout", "deep_ensembles"] if args.method == "both" else [args.method]
    variants = list(VARIANTS) if args.variant == "both" else [args.variant]
    rows = [run_one(experiment, folder, method, variant, args.repetition, args.device)
            for method in methods for variant in variants]
    table = pd.DataFrame(rows).set_index("run")
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "pilot_summary.csv")

    print("\n=== Pilot result ===")
    shown = table.drop(columns=["method", "variant", "gpu"]).T
    print(shown.to_string(float_format=lambda v: f"{v:.0f}" if float(v).is_integer() else f"{v:.4f}"))
    print(f"GPU: {table.gpu.iloc[0]}")
    print("\n" + STUDY1_NOTE)

    print("\n=== Verdict ===")
    for run, row in table.iterrows():
        status = "OK" if row.val_dice_cup >= CUP_DICE_OK else "PROBLEM"
        print(f"{status:8s}{run}: validation cup Dice {row.val_dice_cup:.3f} (threshold {CUP_DICE_OK}), "
              f"{int(row.val_images_without_cup)}/{int(row.val_images)} validation images without a cup")
    configured = table[table.variant == "config"]
    if (configured.val_dice_cup < CUP_DICE_OK).any():
        print("The configured model does not segment the cup well enough at the initial budget. "
              "Do not start the full study; change the training settings and run the pilot again.")
    measured = {r.method: {"train": r.train_minutes, "score": r.score_minutes, "eval": r.eval_minutes,
                           "pool": r.pool_images} for r in configured.itertuples()}
    hours = estimate_hours(experiment.config, measured)
    if hours is not None:
        source = "measured" if "deep_ensembles" in measured else "derived from MC dropout"
        print(f"\nRough full-study estimate on this GPU: ~{hours:.0f} h "
              f"(deep-ensemble time {source}; varies with early stopping)")
    print(f"\nSaved: {folder / 'pilot_summary.csv'}")


if __name__ == "__main__":
    main()
