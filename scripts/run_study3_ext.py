"""Study three, extension: mixed BALD selection paired with the study-three arms.

    python scripts/run_study3_ext.py                 # copy round 0, run, summarize
    python scripts/run_study3_ext.py summarize
    python scripts/run_study3_ext.py --methods deep_ensembles mc_dropout

The new arm (`mixed_bald`: per batch of 25, the 13 highest-BALD images and 12
drawn at random from the rest of the pool) runs on the frozen experiment_v3,
so its initial sets, validation cohort and training seeds equal those of study
three. Round 0 (shared by every strategy) and the full-pool references are
copied from study_v3 instead of being trained again, which also makes the
round-0 model of the new arm exactly the one the old arms started from.

The summary joins study_v3 (random, bald, vcdr) with the new arm: curve area
of mean Dice over the strategy-comparable budgets, paired differences to random
per repetition (95 % CI, t-test, Holm across the uncertainty arms of a method),
fixed-budget differences and the make-up of acquired images (dataset, glaucoma).
No time limit; run the same command again to resume. Background run with a log:
scripts/start_study3_ext.sh.
"""
import argparse
from datetime import datetime
import json
import shutil
import time

import numpy as np
import pandas as pd

from study3_common import (STUDY, STUDY_EXT, SUMMARY_EXT, add_common_arguments, load_experiment,
                           load_metadata)

NEW_STRATEGIES = ["mixed_bald"]
METRICS = ("valid_mean_dice", "valid_dice_disc", "valid_dice_cup", "valid_vcdr_absolute_error")
FAILED_CUP_DICE = 0.5


def seed_from_study3(experiment, methods):
    """Copy study_v3's round-0 stages and references for `methods` into study_v3_ext."""
    from dp2.active_learning.artifacts import verify_stage
    from dp2.active_learning.runner import verify_completed_study
    verify_completed_study(STUDY, experiment)       # refuses an incomplete or foreign study_v3
    for repetition in range(experiment.config["repetitions"]):
        for method in methods:
            for part in ("shared", "references"):
                source = STUDY / part / f"repeat_{repetition:02d}" / method
                target = STUDY_EXT / part / f"repeat_{repetition:02d}" / method
                if target.exists():
                    continue
                pending = target.with_name(target.name + ".copying")
                if pending.exists():
                    shutil.rmtree(pending)
                shutil.copytree(source, pending)
                for sealed in pending.rglob("_complete.json"):
                    verify_stage(sealed.parent)
                pending.rename(target)
                print(f"Copied {part}/repeat_{repetition:02d}/{method} from {STUDY.name}", flush=True)


def records_of(root, experiment):
    from dp2.active_learning.artifacts import local_path, read_json
    from dp2.active_learning.runner import verify_completed_study
    _, records = verify_completed_study(root, experiment)
    rows, events = [], []
    for _, record in records:
        if record.get("role") == "full_pool_reference":
            continue
        metrics = read_json(local_path(root, record["validation"]) / "report.json")["metrics"]
        rows.append({"study": root.name, "method": record["method"], "strategy": record["strategy"],
                     "repetition": record["repetition"], "round": record["round"],
                     "labeled_count": record["labeled_count"], **{m: metrics[m] for m in METRICS}})
        if record.get("event"):
            event = read_json(local_path(root, record["event"]) / "acquisition_checkpoint.json")
            for item in event["selected"]:
                events.append({"method": record["method"], "strategy": record["strategy"],
                               "repetition": record["repetition"], "round": record["round"],
                               "image_id": item["image_id"], "selected_by": item.get("selected_by", "")})
    return rows, events


def paired_table(areas, holm_within="method"):
    from scipy import stats
    rows = []
    for method, part in areas.groupby("method"):
        wide = part.pivot(index="repetition", columns="strategy", values="auc")
        failed = part.groupby("repetition").failed_fit.any()
        for strategy in [s for s in wide.columns if s != "random"]:
            for label, keep in (("all", wide.index), ("without_failed_fit", failed[~failed].index)):
                diff = (100 * (wide.loc[keep, strategy] - wide.loc[keep, "random"])).dropna().to_numpy()
                if label == "without_failed_fit" and len(diff) == len(wide):
                    continue
                n = len(diff)
                mean = diff.mean() if n else np.nan
                half = stats.t.ppf(.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                rows.append({"method": method, "strategy": strategy, "repetitions": label, "n": n,
                             "auc_difference_pp": mean, "ci95_low": mean - half, "ci95_high": mean + half,
                             "worse_than_random": int((diff < 0).sum()),
                             "p_t": stats.ttest_1samp(diff, 0).pvalue if n > 1 else np.nan,
                             "per_repetition_pp": json.dumps(np.round(diff, 3).tolist())})
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for _, part in table[table.repetitions == "all"].groupby("method"):
        p = part.p_t.to_numpy()
        if np.isnan(p).any():
            continue
        order = np.argsort(p)
        adjusted = np.empty(len(p))
        adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
        table.loc[part.index, "p_holm"] = adjusted
    return table


def summarize(experiment, data_root, methods):
    from dp2.active_learning.analysis import curve_area
    rows, events = [], []
    for root in (STUDY, STUDY_EXT):
        r, e = records_of(root, experiment)
        rows += r
        events += e
    curves = pd.DataFrame(rows)
    curves = curves[curves.method.isin(methods)].sort_values(["method", "strategy", "repetition", "round"])
    if curves.duplicated(["method", "strategy", "repetition", "round"]).any():
        raise ValueError("A strategy appears in both studies")
    curves["failed_fit"] = curves.valid_dice_cup.fillna(0) < FAILED_CUP_DICE
    pool_size = len(experiment.splits["train"])
    comparable = curves[curves.labeled_count < pool_size]
    areas = []
    for (method, strategy, repetition), part in comparable.groupby(["method", "strategy", "repetition"]):
        areas.append({"method": method, "strategy": strategy, "repetition": repetition,
                      "auc": curve_area(part.labeled_count, part.valid_mean_dice),
                      "failed_fit": bool(part.failed_fit.any())})
    areas = pd.DataFrame(areas)
    paired = paired_table(areas)
    random_points = comparable[comparable.strategy == "random"][["method", "repetition", "labeled_count", *METRICS]]
    fixed = comparable[comparable.strategy != "random"].merge(
        random_points, on=["method", "repetition", "labeled_count"], suffixes=("", "_random"))
    for metric in METRICS:
        fixed[f"difference_{metric}"] = fixed[metric] - fixed[f"{metric}_random"]
    fixed_summary = fixed.groupby(["method", "strategy", "labeled_count"])[
        [f"difference_{m}" for m in METRICS]].mean().reset_index()

    picked = pd.DataFrame(events)
    picked = picked[picked.method.isin(methods)]
    picked["dataset"] = picked.image_id.str.split(":").str[0]
    try:
        meta = load_metadata(data_root)
        picked = picked.join(meta, on="image_id")
    except (OSError, KeyError) as error:
        print(f"Image metadata not loaded ({error}); composition without glaucoma", flush=True)
        picked["glaucoma"] = np.nan
    composition = (picked.assign(origa=picked.dataset.eq("origa"))
                   .groupby(["method", "strategy"])
                   .agg(images=("image_id", "size"), origa_pct=("origa", "mean"), glaucoma_pct=("glaucoma", "mean"))
                   .reset_index())
    composition[["origa_pct", "glaucoma_pct"]] *= 100

    output = SUMMARY_EXT
    if output.exists():
        output = SUMMARY_EXT.with_name(f"{SUMMARY_EXT.name}_{datetime.now():%Y%m%d_%H%M%S}")
    output.mkdir(parents=True)
    for name, frame in (("learning_curves", curves), ("curve_areas", areas), ("paired_comparisons", paired),
                        ("fixed_budget_differences", fixed_summary), ("acquired_images", picked),
                        ("composition", composition)):
        frame.to_csv(output / f"{name}.csv", index=False)

    pd.set_option("display.width", 200)
    budgets = sorted(comparable.labeled_count.unique())
    print(f"\n=== Curve area ({budgets[0]}-{budgets[-1]} labels), mean Dice: difference to random, percentage points ===")
    print(paired.drop(columns="per_repetition_pp").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n=== Acquired images (all rounds and repetitions) ===")
    print(composition.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nSaved: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="all", choices=["all", "run", "summarize"])
    parser.add_argument("--methods", nargs="+", default=["deep_ensembles"], choices=["deep_ensembles", "mc_dropout"])
    add_common_arguments(parser)
    args = parser.parse_args()
    started = time.monotonic()
    experiment = load_experiment(args.data_root)
    if args.step in ("all", "run"):
        from dp2.active_learning.runner import run_study
        STUDY_EXT.mkdir(parents=True, exist_ok=True)
        seed_from_study3(experiment, args.methods)
        print(f"Running {', '.join(NEW_STRATEGIES)} for {', '.join(args.methods)} on {args.device}: {STUDY_EXT}", flush=True)
        run_study(experiment, STUDY_EXT, methods=args.methods, strategies=NEW_STRATEGIES,
                  device=args.device, resume=True)
        print(f"Extension complete after {(time.monotonic() - started) / 3600:.2f} h", flush=True)
    if args.step in ("all", "summarize"):
        summarize(experiment, args.data_root, args.methods)


if __name__ == "__main__":
    main()
