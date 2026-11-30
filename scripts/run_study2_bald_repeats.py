"""Compare two BALD rank intervals against matched random runs at 250 labels."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from dp2.active_learning.annotation import reveal_selection
from dp2.active_learning.artifacts import local_path, read_json, stage, study_lock, verify_stage
from dp2.active_learning.evaluation import evaluate_predictor
from dp2.active_learning.protocol import Experiment
from dp2.active_learning.runner import score_stage, selection_stage
from dp2.active_learning.state import load_state, sha256
from dp2.active_learning.training import state_provenance, train_subset

METHOD = "deep_ensembles"
METRICS = ("valid_dice_cup", "valid_dice_disc", "valid_mean_dice")
BASE = ROOT / "runs" / "active_learning"


def validation_report(exp, state, directory):
    verify_stage(directory)
    report = read_json(directory / "report.json")
    if (report["split"] != "val" or report["method"] != METHOD or report["smoke"]
            or report["provenance"] != state_provenance(exp, state)):
        raise ValueError(f"Validation report does not match the requested model: {directory}")
    return report


def prepare_interval(exp, initial, initial_ids, ranking, digest, first, arm):
    selected = ranking.iloc[first - 1:first + 99].image_id.tolist()
    acquisition = {"rank_first": first, "rank_last": first + 99, "ranking_sha256": digest}
    target = stage(arm / "state", lambda p: reveal_selection(
        exp, initial, selected, p, acquisition=acquisition))
    state, labels, _, _ = load_state(exp, target)
    if (state["acquisition"] != acquisition or len(labels) != 250
            or set(labels.image_id) != initial_ids.union(selected)):
        raise ValueError(f"Saved interval differs from requested ranks: {arm}")
    return target, state


def run_repeat(exp, repetition, device, prepare_only):
    name = f"repeat_{repetition:02d}"
    study = BASE / "study_v2"
    random_arm = study / name / METHOD / "random"
    record_dir = random_arm / "round_00" / "record"
    verify_stage(record_dir)
    record = read_json(record_dir / "round.json")
    initial = local_path(study, record["state"])
    predictor = local_path(study, record["predictor"])
    verify_stage(predictor)
    state, labeled, pool, _ = load_state(exp, initial)
    initial_ids = set(labeled.image_id)
    if (state["smoke"] or state["repetition"] != repetition or state["round"] != 0
            or len(initial_ids) != 150 or len(pool) != 900):
        raise ValueError(f"Unexpected initial population for {name}")

    baseline_dir = random_arm / "round_01"
    baseline_state, labels, _, _ = load_state(exp, baseline_dir / "state")
    if (baseline_state["repetition"] != repetition or baseline_state["round"] != 1
            or len(labels) != 250 or not initial_ids.issubset(labels.image_id)):
        raise ValueError(f"Unmatched random baseline for {name}")
    baseline = validation_report(exp, baseline_state, baseline_dir / "validation")
    reports = {"random": baseline}

    out = BASE / "study2_bald_repeats_250" / name
    with study_lock(out):
        print(f"{name}: computing or loading BALD ranks for {len(pool)} images", flush=True)
        scores = stage(out / "scores", lambda p: score_stage(exp, initial, predictor, p, device, True))
        selection = stage(out / "selection", lambda p: selection_stage(exp, initial, METHOD, "bald", scores, p))
        ranking_file = selection / "ranking.csv"
        ranking = pd.read_csv(ranking_file, dtype={"image_id": str}).sort_values("rank")
        if (ranking["rank"].tolist() != list(range(1, len(pool) + 1))
                or set(ranking.image_id) != set(pool.image_id)
                or not ranking.strategy.eq("bald").all() or not ranking.head(200).score_valid.eq(True).all()):
            raise ValueError(f"Incomplete pool ranking or invalid top-200 BALD scores for {name}")
        digest = sha256(ranking_file)
        for strategy, first in (("bald", 1), ("bald_101_200", 101)):
            arm = out / strategy
            target, target_state = prepare_interval(exp, initial, initial_ids, ranking, digest, first, arm)
            print(f"{name}/{strategy}: verified 150 + ranks {first}-{first + 99} = 250", flush=True)
            if prepare_only:
                continue
            trained = stage(arm / "training", lambda p: train_subset(
                exp, target, METHOD, p, device, resume=True), resumable=True)
            val = stage(arm / "validation", lambda p: evaluate_predictor(exp, target, trained, p, "val", device))
            report = validation_report(exp, target_state, val)
            if (report["evaluation_ids_sha256"] != baseline["evaluation_ids_sha256"]
                    or report["evaluation_protocol"] != baseline["evaluation_protocol"]
                    or [m["seed"] for m in report["members"]] != [m["seed"] for m in baseline["members"]]):
                raise ValueError(f"Validation cohort, protocol or training seeds differ for {arm}")
            reports[strategy] = report
        if not prepare_only:
            table = pd.DataFrame([{"strategy": strategy, "labels": 250,
                                   **{key: report["metrics"][key] for key in METRICS}}
                                  for strategy, report in reports.items()])
            temporary = out / "comparison.csv.tmp"
            table.to_csv(temporary, index=False)
            temporary.replace(out / "comparison.csv")
            print(table.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    exp = Experiment(BASE / "experiment_v2")
    if exp.config["uncertainty_region"] != "cup":
        raise ValueError("Expected cup-only BALD")
    for repetition in (1, 2):
        run_repeat(exp, repetition, args.device, args.prepare_only)


if __name__ == "__main__":
    main()
