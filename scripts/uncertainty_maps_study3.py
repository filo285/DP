"""Study three: per-pixel uncertainty maps of stored predictors (inference only).

    python scripts/uncertainty_maps_study3.py                    # random strategy, repetition 0, 250 labels
    python scripts/uncertainty_maps_study3.py --round 0          # the initial models (50 labels)
    python scripts/uncertainty_maps_study3.py --ids refuge:V0001 refuge:V0042

Both methods (deep ensembles, MC dropout) of the chosen repetition, strategy
and round are run on the reporting half of the validation set, with the same
inference seeds as the study's own evaluation, so predictions match the
reported metrics. Nothing is trained.

Output (runs/active_learning/study3_uncertainty_maps/<strategy>_rep<r>_round<k>/):
    per_image.csv            image BALD, entropy, Dice and vCDR error for both methods
    maps/<method>/<id>.npz   prediction, mutual information (BALD), predictive entropy, class std
    uncertainty_maps.pdf/png figure for the thesis: fundus crop with reference,
                             mutual-information map with the prediction, per method
Without --ids the figure shows four images chosen by the ensemble's image BALD:
the least and the most uncertain, the median, and the most uncertain
glaucomatous eye (if not already shown).
"""
import argparse
import json

import numpy as np
import pandas as pd

import study3_common
from study3_common import add_common_arguments, load_experiment, load_metadata

METHODS = (("deep_ensembles", "Deep ensembles"), ("mc_dropout", "MC dropout"))
MEAN, STD = np.array([.485, .456, .406]), np.array([.229, .224, .225])


def pick_records(experiment, repetition, strategy, round_index):
    import study3_common
    from dp2.active_learning.runner import verify_completed_study
    records = []
    for root in (study3_common.STUDY, study3_common.STUDY_EXT):
        if (root / "study_complete.json").exists():
            _, found = verify_completed_study(root, experiment)
            records += [{**r, "root": root} for _, r in found if r.get("role") != "full_pool_reference"]
    last = experiment.config["acquisitions"]
    round_index = last if round_index is None else round_index
    chosen = {}
    for method, _ in METHODS:
        found = [r for r in records if r["method"] == method and r["repetition"] == repetition
                 and r["round"] == round_index and (r["strategy"] == strategy or round_index == 0)]
        if not found:
            raise SystemExit(f"No completed {method} predictor for {strategy}, repetition {repetition}, round {round_index}")
        chosen[method] = found[0]   # round 0 is the same shared model for every strategy
    return chosen, round_index


def run_method(experiment, record, public, annotations, folder, device):
    from dp2.active_learning.artifacts import local_path
    from dp2.active_learning.data import ImagePoolDataset, supervised_frame
    from dp2.baseline import FundusSegDataset, build_transforms
    from dp2.active_learning.evaluation import image_metrics
    from dp2.active_learning.state import load_state, seed_for
    from dp2.active_learning.training import load_predictor, state_provenance
    from dp2.deep_ensembles.inference import ensemble_predict
    from dp2.mc_dropout.inference import mc_dropout_predict
    import torch

    state, _, _, _ = load_state(experiment, local_path(record["root"], record["state"]))
    models, cfg, manifest = load_predictor(local_path(record["root"], record["predictor"]),
                                           state_provenance(experiment, state), device)
    images = ImagePoolDataset(public, cfg, experiment.data_root)
    _, transform = build_transforms(cfg)
    targets = FundusSegDataset(supervised_frame(public, annotations, experiment.data_root), transform, cfg)
    postprocess = experiment.config.get("postprocess")
    region = experiment.config.get("uncertainty_region", "disc")
    folder.mkdir(parents=True, exist_ok=True)
    rows, pictures = [], {}
    for index in range(len(images)):
        image_id, image, valid = images[index]
        _, reference = targets[index]
        inputs, keep = image[None].to(device), valid[None].to(device)
        seed = seed_for(experiment.config["seed"], "evaluation", "val", state["repetition"], state["round"], image_id)
        with torch.no_grad():
            if manifest["method"] == "mc_dropout":
                result = mc_dropout_predict(models[0], inputs, experiment.config["mc_passes"], seed,
                                            valid_mask=keep, postprocess=postprocess)
            else:
                result = ensemble_predict(models, inputs, valid_mask=keep, postprocess=postprocess)
        prediction = result.prediction[0].cpu().numpy()
        scores = result.image_scores(region=region)
        metrics = image_metrics(prediction, reference.numpy(), valid.numpy())
        rows.append({"image_id": image_id, "method": manifest["method"],
                     "image_bald": scores["bald"][0].item(), "image_entropy": scores["entropy"][0].item(),
                     "dice_disc": metrics["valid_dice_disc"], "dice_cup": metrics["valid_dice_cup"],
                     "mean_dice": metrics["valid_mean_dice"],
                     "vcdr_absolute_error": metrics["valid_vcdr_absolute_error"]})
        arrays = {"prediction": prediction.astype(np.uint8),
                  "mutual_information": result.mutual_information[0].cpu().numpy().astype(np.float32),
                  "predictive_entropy": result.predictive_entropy[0].cpu().numpy().astype(np.float32),
                  "class_std": result.std_probabilities[0].mean(0).cpu().numpy().astype(np.float32),
                  "valid_mask": valid.numpy()}
        np.savez_compressed(folder / f"{image_id.replace(':', '_')}.npz", **arrays)
        pictures[image_id] = (image.permute(1, 2, 0).numpy(), reference.numpy(), arrays)
        if (index + 1) % 25 == 0:
            print(f"  {manifest['method']}: {index + 1}/{len(images)} images", flush=True)
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(rows), pictures


def choose(frame, glaucoma, count=4):
    de = frame[frame.method == "deep_ensembles"].dropna(subset=["image_bald"]).sort_values("image_bald", kind="stable")
    picks = [de.image_id.iloc[0], de.image_id.iloc[len(de) // 2], de.image_id.iloc[-1]]
    glaucomatous = de[de.image_id.map(glaucoma).fillna(False).astype(bool) & ~de.image_id.isin(picks)]
    if len(glaucomatous):
        picks.append(glaucomatous.image_id.iloc[-1])
    elif len(de) > 3:
        picks.append(de.image_id.iloc[-2])
    order = de.set_index("image_id").image_bald
    return sorted(dict.fromkeys(picks), key=lambda i: order[i])[:count]


def crop_box(reference, shape, scale=2.4):
    ys, xs = np.nonzero(reference > 0)
    if not len(ys):
        return 0, shape[0], 0, shape[1]
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min(), 16) * scale / 2
    y0, x0 = int(max(0, cy - half)), int(max(0, cx - half))
    return y0, int(min(shape[0], cy + half)), x0, int(min(shape[1], cx + half))


def draw(pictures, frame, ids, glaucoma, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 9})
    scores = frame.set_index(["method", "image_id"])
    crops = {i: crop_box(pictures["deep_ensembles"][i][1], pictures["deep_ensembles"][i][1].shape) for i in ids}
    vmax = max(np.percentile(pictures[m][i][2]["mutual_information"][slice(*crops[i][:2]), slice(*crops[i][2:])], 99.5)
               for m, _ in METHODS for i in ids) or 1e-6
    fig, axes = plt.subplots(len(ids), 3, figsize=(5.86, 1.95 * len(ids)), squeeze=False)
    for row, image_id in enumerate(ids):
        y0, y1, x0, x1 = crops[image_id]
        rgb, reference, _ = pictures["deep_ensembles"][image_id]
        rgb = (rgb * STD + MEAN).clip(0, 1)[y0:y1, x0:x1]
        ref = reference[y0:y1, x0:x1]
        ax = axes[row, 0]
        ax.imshow(rgb)
        ax.contour(ref > 0, [.5], colors="#00e5ff", linewidths=.9)
        ax.contour(ref == 2, [.5], colors="#ff2bd6", linewidths=.9)
        state = "glaucoma" if bool(glaucoma.get(image_id, False)) else "no glaucoma"
        ax.set_ylabel(f"{image_id.split(':')[0].upper()}, {state}", fontsize=8)
        for col, (method, name) in enumerate(METHODS, start=1):
            _, _, arrays = pictures[method][image_id]
            pred = arrays["prediction"][y0:y1, x0:x1]
            ax = axes[row, col]
            shown = np.where(arrays["valid_mask"], arrays["mutual_information"], np.nan)[y0:y1, x0:x1]
            cmap = plt.get_cmap("magma").copy()
            cmap.set_bad("#808080")
            im = ax.imshow(shown, cmap=cmap, vmin=0, vmax=vmax)
            ax.contour(pred > 0, [.5], colors="#00e5ff", linewidths=.7, linestyles="--")
            ax.contour(pred == 2, [.5], colors="#ff2bd6", linewidths=.7, linestyles="--")
            s = scores.loc[(method, image_id)]
            ax.set_xlabel(f"BALD {s.image_bald:.4f}, cup Dice {s.dice_cup:.3f}", fontsize=7)
            if row == 0:
                ax.set_title(f"{name}")
        if row == 0:
            axes[0, 0].set_title("Image, reference")
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=(0, .03, .9, 1))
    cax = fig.add_axes([.91, .2, .015, .65])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("Mutual information (BALD), nats", fontsize=7)
    bar.ax.tick_params(labelsize=6)
    bar.formatter.set_powerlimits((-2, 2))
    fig.text(.01, .005, label + ". Solid: reference, dashed: prediction; cyan disc, magenta cup; grey: padding.",
             fontsize=6, color="#555555")
    for suffix in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(parser)
    parser.add_argument("--repetition", type=int, default=0)
    parser.add_argument("--strategy", default="random", help="random, bald or vcdr (default: random)")
    parser.add_argument("--round", type=int, default=None, help="Default: the last round (250 labels)")
    parser.add_argument("--ids", nargs="*", help="Validation image IDs to show (default: chosen automatically)")
    args = parser.parse_args()

    experiment = load_experiment(args.data_root)
    records, round_index = pick_records(experiment, args.repetition, args.strategy, args.round)
    labels = records["deep_ensembles"]["labeled_count"]
    folder = study3_common.STUDY.parent / "study3_uncertainty_maps" / f"{args.strategy if round_index else 'initial'}_rep{args.repetition}_round{round_index}"
    public = experiment.validation_subset("evaluation")
    annotations = experiment.private_annotations("val")
    annotations = annotations[annotations.image_id.isin(public.image_id)]
    frames, pictures = [], {}
    for method, _ in METHODS:
        record = records[method]
        print(f"{method}: {record['predictor']} ({record['labeled_count']} labels) on {len(public)} images", flush=True)
        frame, pics = run_method(experiment, record, public, annotations, folder / "maps" / method, args.device)
        frames.append(frame)
        pictures[method] = pics
    frame = pd.concat(frames, ignore_index=True)
    try:
        glaucoma = load_metadata(args.data_root).glaucoma.to_dict()
    except (OSError, KeyError) as error:
        print(f"Image metadata not loaded ({error}); glaucoma labels missing in the figure", flush=True)
        glaucoma = {}
    frame["glaucoma"] = frame.image_id.map(glaucoma)
    frame.to_csv(folder / "per_image.csv", index=False)
    ids = args.ids or choose(frame, glaucoma)
    missing = set(ids) - set(public.image_id)
    if missing:
        raise SystemExit(f"Not in the reporting validation half: {sorted(missing)}")
    label = (f"Study 3, repetition {args.repetition}, {args.strategy if round_index else 'initial model'}, "
             f"{labels} labels; validation (reporting half)")
    draw(pictures, frame, ids, glaucoma, folder / "uncertainty_maps", label)
    summary = frame.groupby("method")[["image_bald", "mean_dice", "dice_cup"]].mean()
    corr = {m: float(g[["image_bald", "mean_dice"]].corr(method="spearman").iloc[0, 1])
            for m, g in frame.groupby("method")}
    print("\nMeans over the reporting validation half:")
    print(summary.round(4).to_string())
    print("Spearman correlation of image BALD with mean Dice: " +
          ", ".join(f"{m} {c:+.3f}" for m, c in corr.items()))
    print(f"Images in the figure: {', '.join(ids)}")
    print(f"Saved: {folder}")


if __name__ == "__main__":
    main()
