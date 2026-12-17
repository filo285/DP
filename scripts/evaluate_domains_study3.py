"""Study three, per-domain check: why does random selection beat uncertainty?

    python scripts/evaluate_domains_study3.py              # evaluate (resumable), then summarize
    python scripts/evaluate_domains_study3.py --summarize-only

Arms come from study_v3 and, once it is complete, from study_v3_ext (mixed
BALD). For each repetition and method, the "unseen" set is every training-pool
image that none of the compared arms acquired up to the last round (initial
images are labeled in all arms and therefore excluded). No compared model of
that repetition and method was trained on these images, and all strategies are
scored on exactly the same ones, so the comparison stays paired and fair.
Every round's predictor is evaluated on them and on the existing validation:

    origa         ORIGA (pool)                      unseen images
    refuge_zeiss  REFUGE training camera (pool)     unseen images
    pool          both of the above together        unseen images
    refuge_canon  REFUGE validation camera          reporting half of validation

each for all eyes and, from the image tables' glaucoma labels, for normal and
glaucoma eyes separately, plus the difference of the two (does a strategy lose
less on glaucoma eyes than on normal ones?).

Adding arms can only shrink an unseen set, so evaluations from an earlier run
are reused and filtered to the current set; only new predictors need the GPU.
Caveat printed with the results: the unseen set leaves out every image some
uncertainty strategy found worth acquiring, so it is easier than the pool as a
whole. It is the same for every strategy, which keeps the comparison fair.

Output: runs/active_learning/study3_domains/ with domain_curves.csv,
domain_paired.csv and unseen_sets.csv. Inference only.
"""
import argparse
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from study3_common import STUDY, STUDY_EXT, add_common_arguments, load_experiment, load_metadata

OUTPUT = STUDY.parent / "study3_domains"
DOMAINS = {"origa": "origa", "refuge": "refuge_zeiss"}
METRICS = ("valid_mean_dice", "valid_dice_disc", "valid_dice_cup", "valid_vcdr_absolute_error")
MIN_IMAGES = 20
FAILED_CUP_DICE = 0.5


def arm_records(experiment):
    """Records of study_v3 and, when complete, study_v3_ext, each tagged with its root."""
    from dp2.active_learning.runner import verify_completed_study
    roots = [STUDY] + ([STUDY_EXT] if (STUDY_EXT / "study_complete.json").exists() else [])
    records = []
    for root in roots:
        _, found = verify_completed_study(root, experiment)
        records += [{**r, "root": root} for _, r in found if r.get("role") != "full_pool_reference"]
    if pd.DataFrame(records).duplicated(["method", "strategy", "repetition", "round"]).any():
        raise ValueError("A strategy appears in both studies")
    return records, roots


def unseen_sets(experiment, records):
    """Training images no compared arm of a repetition and method ever labeled."""
    from dp2.active_learning.artifacts import local_path
    from dp2.active_learning.state import load_state
    train = experiment.splits["train"].set_index("image_id")
    last = experiment.config["acquisitions"]
    labeled = defaultdict(set)
    for record in records:
        if record["round"] == last:
            _, frame, _, _ = load_state(experiment, local_path(record["root"], record["state"]))
            labeled[record["repetition"], record["method"]] |= set(frame.image_id)
    return {key: sorted(set(train.index) - used) for key, used in sorted(labeled.items())}, train


def evaluation_folder(record):
    """Round 0 is the same copied model in both studies; other ext predictors get a prefix."""
    name = record["predictor"].replace("/", "__")
    if record["root"] != STUDY and not record["predictor"].startswith("shared/"):
        name = "ext__" + name
    return OUTPUT / name


def evaluate_all(experiment, records, sets, device):
    from dp2.active_learning.artifacts import local_path, stage
    from dp2.active_learning.evaluation import evaluate_unseen_training_images
    done = set()
    todo = sorted(records, key=lambda r: (r["repetition"], r["method"], r["strategy"], r["round"]))
    for number, record in enumerate(todo, 1):
        folder = evaluation_folder(record)
        if folder in done:      # round 0 is shared by every strategy
            continue
        done.add(folder)
        key = (record["repetition"], record["method"])
        reused = " (finished earlier)" if folder.exists() else ""
        print(f"[{number}/{len(todo)}] repetition {key[0]} {key[1]} {record['strategy']} "
              f"{record['labeled_count']} labels on {len(sets[key])} unseen images{reused}", flush=True)
        stage(folder, lambda p: evaluate_unseen_training_images(
            experiment, local_path(record["root"], record["state"]), local_path(record["root"], record["predictor"]),
            p, sets[key], device=device))


def curve_area(labels, values):
    labels, values = np.asarray(labels, float), np.asarray(values, float)
    return float(np.trapezoid(values, labels) / (labels[-1] - labels[0]))


def _means(frame):
    out = {"images": len(frame)}
    for metric in METRICS:
        values = pd.to_numeric(frame[metric], errors="coerce")
        out[metric] = float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan
    return out


def _paired(areas):
    from scipy import stats
    rows = []
    for (method, domain, group), part in areas.groupby(["method", "domain", "group"]):
        wide = part.pivot(index="repetition", columns="strategy", values="auc")
        failed = part.groupby("repetition").contains_failed_fit.any()
        for strategy in [s for s in wide.columns if s != "random"]:
            for label, keep in (("all", wide.index), ("without_failed_fit", failed[~failed].index)):
                diff = (100 * (wide.loc[keep, strategy] - wide.loc[keep, "random"])).dropna()
                if label == "without_failed_fit" and len(diff) == len(wide):
                    continue
                rows.append({"method": method, "domain": domain, "group": group, "strategy": strategy,
                             "repetitions": label, **_stats(diff.to_numpy(), stats),
                             "_diff": diff})
    paired = pd.DataFrame(rows)
    # Does a strategy lose less on glaucoma eyes than on normal ones (per repetition)?
    extra = []
    for (method, domain, strategy, label), part in paired.groupby(["method", "domain", "strategy", "repetitions"]):
        groups = part.set_index("group")
        if {"glaucoma", "normal"} <= set(groups.index):
            delta = (groups.loc["glaucoma", "_diff"] - groups.loc["normal", "_diff"]).dropna()
            extra.append({"method": method, "domain": domain, "group": "glaucoma_minus_normal",
                          "strategy": strategy, "repetitions": label, **_stats(delta.to_numpy(), stats)})
    paired = pd.concat([paired.drop(columns="_diff"), pd.DataFrame(extra)], ignore_index=True)
    return paired.sort_values(["method", "domain", "group", "strategy", "repetitions"]).reset_index(drop=True)


def _stats(diff, stats):
    n = len(diff)
    mean = diff.mean() if n else np.nan
    half = stats.t.ppf(.975, n - 1) * diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"n": n, "auc_difference_pp": mean, "ci95_low": mean - half, "ci95_high": mean + half,
            "worse_than_random": int((diff < 0).sum()),
            "p_t": stats.ttest_1samp(diff, 0).pvalue if n > 1 else np.nan,
            "per_repetition_pp": json.dumps(np.round(diff, 3).tolist())}


def summarize(experiment, records, sets, train, data_root):
    from dp2.active_learning.artifacts import local_path
    try:
        glaucoma = load_metadata(data_root).glaucoma
    except (OSError, KeyError) as error:
        print(f"Image metadata not loaded ({error}); results without the glaucoma split", flush=True)
        glaucoma = None

    def groups(frame):
        yield "all", frame
        if glaucoma is not None:
            flags = frame.image_id.map(glaucoma)
            if flags.isna().any():
                raise ValueError("Glaucoma label missing for an evaluated image")
            yield "normal", frame[~flags.astype(bool)]
            yield "glaucoma", frame[flags.astype(bool)]

    rows = []
    for record in records:
        key = (record["repetition"], record["method"])
        base = {k: record[k] for k in ("method", "strategy", "repetition", "round", "labeled_count")}
        canon = pd.read_csv(local_path(record["root"], record["validation"]) / "per_image.csv", dtype={"image_id": str})
        base["failed_fit"] = bool(np.nan_to_num(canon.valid_dice_cup.mean()) < FAILED_CUP_DICE)
        unseen = pd.read_csv(evaluation_folder(record) / "per_image.csv", dtype={"image_id": str})
        missing = set(sets[key]) - set(unseen.image_id)
        if missing:
            raise ValueError(f"{evaluation_folder(record)} lacks {len(missing)} unseen images; delete it and run again")
        unseen = unseen[unseen.image_id.isin(sets[key])]
        domains = [(DOMAINS[d], part) for d, part in unseen.groupby("dataset")] + [("pool", unseen), ("refuge_canon", canon)]
        for domain, frame in domains:
            for group, part in groups(frame):
                if len(part):
                    rows.append({**base, "domain": domain, "group": group, **_means(part)})
    curves = pd.DataFrame(rows).sort_values(["method", "domain", "group", "strategy", "repetition", "labeled_count"])
    curves.to_csv(OUTPUT / "domain_curves.csv", index=False)

    sizes = []
    for (r, m), ids in sets.items():
        row = {"repetition": r, "method": m, "unseen": len(ids),
               **train.loc[ids].dataset.value_counts().rename(lambda d: f"unseen_{d}").to_dict()}
        if glaucoma is not None:
            row["unseen_glaucoma"] = int(pd.Series(ids).map(glaucoma).sum())
        sizes.append(row)
    sizes = pd.DataFrame(sizes)
    sizes.to_csv(OUTPUT / "unseen_sets.csv", index=False)

    areas = []
    for (method, domain, group, strategy, repetition), part in curves.groupby(
            ["method", "domain", "group", "strategy", "repetition"]):
        areas.append({"method": method, "domain": domain, "group": group, "strategy": strategy,
                      "repetition": repetition, "auc": curve_area(part.labeled_count, part.valid_mean_dice),
                      "contains_failed_fit": bool(part.failed_fit.any())})
    paired = _paired(pd.DataFrame(areas))
    paired.to_csv(OUTPUT / "domain_paired.csv", index=False)

    pd.set_option("display.width", 220)
    shown = paired.drop(columns=["per_repetition_pp"])
    fmt = lambda v: f"{v:.3f}"
    print("\n=== Unseen images per repetition and method ===")
    print(sizes.to_string(index=False))
    small = sizes.filter(like="unseen_").min().min()
    if small < MIN_IMAGES:
        print(f"WARNING: a domain or group has only {int(small)} unseen images in some repetition; treat it with care.")
    budgets = sorted(curves.labeled_count.unique())
    print(f"\n=== Curve area ({budgets[0]}-{budgets[-1]} labels), mean Dice, difference to random in percentage points ===")
    print(shown[shown.group == "all"].to_string(index=False, float_format=fmt))
    if glaucoma is not None:
        print("\n=== Normal vs glaucoma eyes (pool = ORIGA + REFUGE-Zeiss unseen; refuge_canon = validation) ===")
        print(shown[(shown.group != "all") & shown.domain.isin(["pool", "refuge_canon"])].to_string(index=False, float_format=fmt))
    print("\nCaveat: the unseen set excludes every image some uncertainty strategy acquired, so it is easier "
          "than the pool; it is identical for all strategies of a repetition and method.")
    print(f"\nSaved: {OUTPUT / 'domain_paired.csv'}, {OUTPUT / 'domain_curves.csv'}, {OUTPUT / 'unseen_sets.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--summarize-only", action="store_true", help="Use finished evaluations only")
    args = parser.parse_args()
    experiment = load_experiment(args.data_root)
    records, roots = arm_records(experiment)
    print("Studies: " + ", ".join(root.name for root in roots), flush=True)
    sets, train = unseen_sets(experiment, records)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.summarize_only:
        evaluate_all(experiment, records, sets, args.device)
    summarize(experiment, records, sets, train, args.data_root)


if __name__ == "__main__":
    main()
