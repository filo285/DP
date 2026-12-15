"""Method-specific evaluation, including padding-aware metrics and failure coverage."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from dp2.baseline import (FundusSegDataset, build_transforms, dice_binary,
                          hausdorff_binary, vcdr)
from dp2.common.training import save_json
from dp2.deep_ensembles.inference import ensemble_predict
from dp2.mc_dropout.inference import mc_dropout_predict
from .data import ImagePoolDataset, supervised_frame
from .state import ids_hash, load_state, seed_for, sha256
from .training import load_predictor, state_provenance

EVALUATION_PROTOCOL = {
    "version": 1, "prediction": "argmax(mean softmax probabilities)",
    "primary": "valid_mean_dice", "vcdr": "ratio of final mean-probability segmentation",
    "geometry": "letterboxed input coordinates; Hausdorff in resized-image pixels",
    "invalid_vcdr": "conditional MAE plus valid count and missing-disc counts; no imputation",
    "curve_area": "trapezoidal mean disc/cup Dice over common label interval, divided by interval width",
    "target": None,
}


def evaluation_protocol(config):
    """Default config reproduces EVALUATION_PROTOCOL exactly, so older studies still verify."""
    protocol = dict(EVALUATION_PROTOCOL)
    if config.get("postprocess") is not None:
        protocol["postprocess"] = ("largest connected full-disc component, then largest cup component "
                                   "inside it, applied to the final prediction before all metrics")
    if config.get("selection_validation_fraction") is not None:
        protocol["validation_cohort"] = ("seeded disjoint partition of the validation split: the selection part "
                                         "chooses checkpoints, only the evaluation part is reported")
    return protocol


def image_metrics(prediction, reference, valid):
    result = {}
    for prefix, keep in (("legacy", np.ones_like(valid, dtype=bool)), ("valid", valid)):
        pd_disc, pd_cup = (prediction > 0) & keep, (prediction == 2) & keep
        gt_disc, gt_cup = (reference > 0) & keep, (reference == 2) & keep
        result.update({f"{prefix}_dice_disc": float(dice_binary(pd_disc, gt_disc)),
                       f"{prefix}_dice_cup": float(dice_binary(pd_cup, gt_cup)),
                       f"{prefix}_hd_disc": float(hausdorff_binary(pd_disc, gt_disc)),
                       f"{prefix}_hd_cup": float(hausdorff_binary(pd_cup, gt_cup))})
        pred_ratio, gt_ratio = vcdr(pd_disc, pd_cup), vcdr(gt_disc, gt_cup)
        result[f"{prefix}_vcdr_absolute_error"] = float(abs(pred_ratio - gt_ratio))
        result[f"{prefix}_mean_dice"] = (result[f"{prefix}_dice_disc"] + result[f"{prefix}_dice_cup"]) / 2
        if prefix == "valid":
            result.update(vcdr_prediction=float(pred_ratio), vcdr_reference=float(gt_ratio),
                          missing_disc=not bool(pd_disc.any()), missing_cup=not bool(pd_cup.any()),
                          missing_reference_disc=not bool(gt_disc.any()))
    return result


def aggregate_metrics(frame):
    result = {"images": len(frame)}
    for name in frame.columns:
        if name.startswith(("legacy_", "valid_")):
            values = frame[name].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            result[name] = float(finite.mean()) if len(finite) else None
            result[name + "_count"] = len(finite)
    for name in ("missing_disc", "missing_cup", "missing_reference_disc"):
        result[name + "_count"] = int(frame[name].sum())
    result["vcdr_valid_count"] = int(np.isfinite(frame.valid_vcdr_absolute_error).sum())
    result["vcdr_coverage"] = result["vcdr_valid_count"] / len(frame)
    return result


def _predict_rows(experiment, state, models, cfg, manifest, public, annotations, seed_label,
                  device, sequential):
    """Per-image metrics for one predictor on an explicit image list (shared core)."""
    supervised = supervised_frame(public, annotations, experiment.data_root)
    _, transform = build_transforms(cfg)
    targets = FundusSegDataset(supervised, transform, cfg)
    images = ImagePoolDataset(public, cfg, experiment.data_root)
    rows = []
    for index in range(len(images)):
        image_id, image, valid = images[index]
        _, reference = targets[index]
        inputs, keep = image[None].to(device), valid[None].to(device)
        seed = seed_for(experiment.config["seed"], "evaluation", seed_label, state["repetition"], state["round"], image_id)
        if manifest["method"] == "mc_dropout":
            result = mc_dropout_predict(models[0], inputs, experiment.config["mc_passes"], seed, valid_mask=keep,
                                        postprocess=experiment.config.get("postprocess"))
        else:
            result = ensemble_predict(models, inputs, valid_mask=keep, sequential=sequential,
                                      postprocess=experiment.config.get("postprocess"))
        prediction = result.prediction[0].cpu().numpy()
        rows.append({"image_id": image_id, "inference_seed": seed,
                     **image_metrics(prediction, reference.numpy(), valid.numpy())})
    return pd.DataFrame(rows)


def _report(experiment, manifest, models, public, frame, output, started, device, **fields):
    report = {"status": "complete", **fields, "method": manifest["method"],
              "smoke": manifest["smoke"], "provenance": manifest["provenance"],
              "predictor_manifest_sha256": manifest["manifest_sha256"],
              "members": manifest["members"], "evaluation_protocol": evaluation_protocol(experiment.config),
              "evaluation_ids_sha256": ids_hash(public.image_id),
              "mc_passes": experiment.config["mc_passes"], "member_count": len(models),
              "metrics": aggregate_metrics(frame), "per_image_sha256": sha256(output / "per_image.csv"),
              "elapsed_seconds": time.monotonic() - started, "device": device,
              "gpu": torch.cuda.get_device_name(torch.device(device)) if torch.device(device).type == "cuda" else None}
    return report


def evaluate_predictor(experiment, state_directory, predictor, output, split="val",
                       device="cpu", sequential=False, test_authorized=False):
    if split not in ("val", "test") or (split == "test" and not test_authorized):
        raise ValueError("Test evaluation requires the separate frozen-study evaluation job")
    state, _, _, _ = load_state(experiment, state_directory)
    models, cfg, manifest = load_predictor(predictor, state_provenance(experiment, state), device, sequential)
    public = experiment.validation_subset("evaluation") if split == "val" else experiment.splits[split]
    if manifest["smoke"]:
        public = public.head(4)
    annotations = experiment.private_annotations(split)
    annotations = annotations[annotations.image_id.isin(public.image_id)]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    frame = _predict_rows(experiment, state, models, cfg, manifest, public, annotations, split, device, sequential)
    frame.to_csv(output / "per_image.csv", index=False)
    report = _report(experiment, manifest, models, public, frame, output, started, device, split=split)
    save_json(output / "report.json", report)
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def evaluate_unseen_training_images(experiment, state_directory, predictor, output, image_ids,
                                    label="unseen_pool", device="cpu", sequential=False):
    """Evaluate a predictor on training-population images it was not trained on.

    Every image must be outside the labeled set of the predictor's state, so the
    model never saw its mask. Used for per-domain analysis (ORIGA, REFUGE
    training camera) on pool images that no compared strategy acquired.
    Metrics are reported overall and per source dataset.
    """
    state, labeled, _, _ = load_state(experiment, state_directory)
    ids = list(image_ids)
    train = experiment.splits["train"]
    if not ids or len(ids) != len(set(ids)) or not set(ids).issubset(set(train.image_id)):
        raise ValueError("Unseen-image evaluation needs unique training-population image IDs")
    if set(ids) & set(labeled.image_id):
        raise ValueError("Unseen-image evaluation received images from the predictor's own labeled set")
    models, cfg, manifest = load_predictor(predictor, state_provenance(experiment, state), device, sequential)
    public = train.set_index("image_id").loc[ids].reset_index()
    annotations = experiment.annotations.reveal(public.image_id)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    frame = _predict_rows(experiment, state, models, cfg, manifest, public, annotations, label, device, sequential)
    frame.insert(1, "dataset", public.dataset.to_numpy())
    frame.to_csv(output / "per_image.csv", index=False)
    report = _report(experiment, manifest, models, public, frame, output, started, device, split=label,
                     by_dataset={name: aggregate_metrics(part) for name, part in frame.groupby("dataset")})
    save_json(output / "report.json", report)
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report
