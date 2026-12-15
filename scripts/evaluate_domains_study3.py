"""Study three, per-domain check: is random selection better because of domain shift?

    python scripts/evaluate_domains_study3.py              # evaluate (resumable), then summarize
    python scripts/evaluate_domains_study3.py --summarize-only

For each repetition and method, the "unseen" set is every training-pool image
that none of the three strategies acquired up to the last round (initial
images are labeled in all arms and therefore excluded). No model of that
repetition and method was trained on these images, and all strategies are
scored on exactly the same ones, so the comparison stays paired and fair.
Every round's predictor is evaluated on them, split by source:

    origa         ORIGA (pool)                      unseen images
    refuge_zeiss  REFUGE training camera (pool)     unseen images
    refuge_canon  REFUGE validation camera          existing reporting-half validation

Caveat printed with the results: the unseen set leaves out every image some
uncertainty strategy found worth acquiring, so it is easier than the pool as
a whole. It is the same for every strategy, which keeps the comparison fair,
but its absolute Dice is not representative of the pool.

Output: runs/active_learning/study3_domains/ (per-model evaluations, reusable
when the script is run again) with domain_curves.csv, domain_paired.csv and
unseen_sets.csv. Needs no training; it loads the predictors of study_v3.
"""
import argparse
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from study3_common import STUDY, add_common_arguments, load_experiment

OUTPUT = STUDY.parent / "study3_domains"
DOMAINS = {"origa": "origa", "refuge": "refuge_zeiss"}
METRICS = ("valid_mean_dice", "valid_dice_disc", "valid_dice_cup", "valid_vcdr_absolute_error")
MIN_IMAGES = 20


def arm_records(experiment):
    from dp2.active_learning.runner import verify_completed_study
    _, records = verify_completed_study(STUDY, experiment)
    return [r for _, r in records if r.get("role") != "full_pool_reference"]


def unseen_sets(experiment, records):
    """Training images no strategy of a repetition and method ever labeled."""
    from dp2.active_learning.artifacts import local_path
    from dp2.active_learning.state import load_state
    train = experiment.splits["train"].set_index("image_id")
    last = experiment.config["acquisitions"]
    labeled = defaultdict(set)
    for record in records:
        if record["round"] == last:
            _, frame, _, _ = load_state(experiment, local_path(STUDY, record["state"]))
            labeled[record["repetition"], record["method"]] |= set(frame.image_id)
    sets = {}
    for key, used in sorted(labeled.items()):
        ids = sorted(set(train.index) - used)
        sets[key] = ids
    return sets, train


def evaluate_all(experiment, records, sets, device):
    from dp2.active_learning.artifacts import local_path, stage
    from dp2.active_learning.evaluation import evaluate_unseen_training_images
    done = {}
    todo = sorted(records, key=lambda r: (r["repetition"], r["method"], r["strategy"], r["round"]))
    for number, record in enumerate(todo, 1):
        predictor = record["predictor"]
        if predictor in done:      # round 0 is shared by the three strategies
            continue
        key = (record["repetition"], record["method"])
        folder = OUTPUT / predictor.replace("/", "__")
        print(f"[{number}/{len(todo)}] repetition {key[0]} {key[1]} {record['strategy']} "
              f"{record['labeled_count']} labels on {len(sets[key])} unseen images", flush=True)
        done[predictor] = stage(folder, lambda p: evaluate_unseen_training_images(
            experiment, local_path(STUDY, record["state"]), local_path(STUDY, predictor), p,
            sets[key], device=device))
    return {p: json.loads((OUTPUT / p.replace("/", "__") / "report.json").read_text()) for p in done}


def curve_area(labels, values):
    labels, values = np.asarray(labels, float), np.asarray(values, float)
    return float(np.trapezoid(values, labels) / (labels[-1] - labels[0]))


def summarize(experiment, records, reports, sets, train):
    from dp2.active_learning.artifacts import local_path
    from scipy import stats
    rows = []
    for record in records:
        base = {k: record[k] for k in ("method", "strategy", "repetition", "round", "labeled_count")}
        report = reports[record["predictor"]]
        canon = json.loads((local_path(STUDY, record["validation"]) / "report.json").read_text())["metrics"]
        # A fit that never learned the cup (validation cup Dice < 0.5) is flagged in every domain.
        base["failed_fit"] = bool((canon["valid_dice_cup"] or 0) < 0.5)
        for name, metrics in report["by_dataset"].items():
            rows.append({**base, "domain": DOMAINS[name], "images": metrics["images"],
                         **{m: metrics[m] for m in METRICS}})
        rows.append({**base, "domain": "refuge_canon", "images": canon["images"], **{m: canon[m] for m in METRICS}})
    curves = pd.DataFrame(rows).sort_values(["method", "domain", "strategy", "repetition", "labeled_count"])
    curves.to_csv(OUTPUT / "domain_curves.csv", index=False)

    sizes = pd.DataFrame([{"repetition": r, "method": m, "unseen": len(ids),
                           **train.loc[ids].dataset.value_counts().rename(lambda d: f"unseen_{d}").to_dict()}
                          for (r, m), ids in sets.items()])
    sizes.to_csv(OUTPUT / "unseen_sets.csv", index=False)

    areas = []
    for (method, domain, strategy, repetition), part in curves.groupby(["method", "domain", "strategy", "repetition"]):
        areas.append({"method": method, "domain": domain, "strategy": strategy, "repetition": repetition,
                      "auc": curve_area(part.labeled_count, part.valid_mean_dice),
                      "contains_failed_fit": bool(part.failed_fit.any())})
    areas = pd.DataFrame(areas)
    paired = []
    for (method, domain), part in areas.groupby(["method", "domain"]):
        wide = part.pivot(index="repetition", columns="strategy", values="auc")
        failed = part.groupby("repetition").contains_failed_fit.any()
        for strategy in ("bald", "vcdr"):
            for label, keep in (("all", wide.index), ("without_failed_fit", failed[~failed].index)):
                diff = (100 * (wide.loc[keep, strategy] - wide.loc[keep, "random"])).dropna().to_numpy()
                if label == "without_failed_fit" and len(diff) == len(wide):
                    continue
                n = len(diff)
                mean = diff.mean() if n else np.nan
                half = stats.t.ppf(.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                paired.append({"method": method, "domain": domain, "strategy": strategy, "repetitions": label,
                               "n": n, "auc_difference_pp": mean, "ci95_low": mean - half, "ci95_high": mean + half,
                               "worse_than_random": int((diff < 0).sum()),
                               "p_t": stats.ttest_1samp(diff, 0).pvalue if n > 1 else np.nan,
                               "per_repetition_pp": json.dumps(np.round(diff, 3).tolist())})
    paired = pd.DataFrame(paired)
    paired.to_csv(OUTPUT / "domain_paired.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== Unseen images per repetition and method ===")
    print(sizes.to_string(index=False))
    small = sizes.filter(like="unseen_").min().min()
    if small < MIN_IMAGES:
        print(f"WARNING: a domain has only {int(small)} unseen images in some repetition; treat it with care.")
    budgets = sorted(curves.labeled_count.unique())
    print(f"\n=== Curve area ({budgets[0]}-{budgets[-1]} labels), mean Dice, difference to random in percentage points ===")
    print(paired.drop(columns=["per_repetition_pp"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nCaveat: the unseen set excludes every image some uncertainty strategy acquired, so it is easier "
          "than the pool; it is identical for all strategies of a repetition and method.")
    print(f"\nSaved: {OUTPUT / 'domain_paired.csv'}, {OUTPUT / 'domain_curves.csv'}, {OUTPUT / 'unseen_sets.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--summarize-only", action="store_true", help="Use finished evaluations only")
    args = parser.parse_args()
    experiment = load_experiment(args.data_root)
    records = arm_records(experiment)
    sets, train = unseen_sets(experiment, records)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        reports = {r["predictor"]: json.loads((OUTPUT / r["predictor"].replace("/", "__") / "report.json").read_text())
                   for r in records}
    else:
        reports = evaluate_all(experiment, records, sets, args.device)
    summarize(experiment, records, reports, sets, train)


if __name__ == "__main__":
    main()
