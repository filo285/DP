# Study three (proposal, December 2026)

Run separately from studies one and two using `scripts/run_study3.py`
(`configs/active_learning_study3.json`). It turns on the fixes added in
December 2026; studies one and two are unaffected because every new option
defaults to the original behaviour.

## What changed in the code

| Option | Where | Why |
|---|---|---|
| `training.decoder_dropout` | `baseline.build_model` | The only dropout was `Dropout2d(0.2)` right before the 1x1 head. In study one, some MC models lost the whole cup in about 20 % of passes (= the dropout rate) and some passes lost the disc, which made 699 of 700 vCDR scores invalid in one round (`repeat_02/mc_dropout/vcdr/round_02`), so that round was effectively random. Dropout now also follows every decoder block except the last. Study three sets the head dropout to 0. |
| `postprocess: "largest_component"` | `common/vcdr.clean_segmentation`, used in inference, pool scoring and evaluation | Masks were not cleaned. One distant false-positive blob stretches the vertical extent: `repeat_01/mc_dropout/random/round_02` had disc Dice ~0.93 but mean disc Hausdorff 233 px and vCDR MAE 0.27. Now the largest disc component is kept, then the largest cup component inside it. |
| `selection_validation_fraction: 0.5` | `Experiment.validation_subset` | The same 400 REFUGE validation images chose the checkpoint and compared strategies. Now a seeded half chooses checkpoints and only the other half is reported. |
| `training.steps_per_epoch: 100` | `common/training.train_model` | One epoch was one pass over the labeled set: at 50 labels and batch 8 that is 6 optimizer steps, so the first pilot stopped after ~250 steps with disc Dice 0.92 but cup Dice 0.00 on every validation image. Epochs now have a fixed number of steps, sampled with replacement, so every labeled-set size gets the same steps per epoch and early stopping/learning-rate schedule mean the same thing at 50 and 1050 labels. |
| full-pool budget excluded | `analysis.summarize_study` | When the last round labels the whole pool, every strategy trains on the same images, so differences there are training noise. That budget is now left out of the curve area and fixed-budget differences (`strategy_comparable` column, `excluded_budgets` in `summary.json`). This also changes a re-summary of study two (area over 150–950 instead of 150–1050). |

## Design

- 50 initial labels, 8 batches of 25, up to 250 labels. Study one started at
  150 labels, where the ensemble already had Dice 0.900 against 0.919 with all
  1050, which left almost nothing for acquisition to improve.
- 5 repetitions for every strategy, a separate initial set per repetition
  (`shared_initial` off), 20 MC passes, 3 ensemble members, 512 px.
- 100 optimizer steps per epoch, at most 60 epochs, early stopping after 5
  epochs without improvement. The pilot (RTX 4090) reached its best MC
  dropout model at epoch 20 of 30 with patience 10; 5 ensemble members and
  patience 10 gave a rough estimate of ~130 h for the full study, 3 members
  and patience 5 about ~73 h, on one GPU.
- BALD averaged over the predicted disc (`uncertainty_region: "disc"`).
  Switch to `"cup"` only as a separate, declared comparison.

These are proposals: check the GPU time first. Edit
`configs/active_learning_study3.json` before the first run; once
`runs/active_learning/experiment_v3` is prepared its configuration is frozen
(delete `experiment_v3` and `study_v3` to start over with a changed one).

## Commands (activated environment, repository directory)

The dataset root defaults to `/home/marekfilo/datasets/diplomovka` and the
device to `cuda:1`; override with `--data-root` and `--device`.

```bash
python scripts/pilot_study3.py                 # pilot: MC dropout, both dropout variants
python scripts/pilot_study3.py --method both   # also deep ensembles (slower)
bash scripts/start_study3.sh                   # full study in the background, log in logs/
tail -f logs/study3_*.log                      # follow progress
```

The pilot trains on the initial set of repetition 0, scores the unlabeled pool
and evaluates on the reporting half of validation, for two variants: `config`
(the configured decoder dropout) and `head-dropout` (the original
Dropout2d(0.2) before the head only). It prints cup and disc Dice, validation
images without a cup, invalid vCDR scores, the share of MC passes without a
cup, training/scoring times, a verdict (cup Dice >= 0.7) and a rough GPU-time
estimate for the full study. Results go to
`runs/active_learning/pilot_v3/<experiment id>/repeat_00/pilot_summary.csv` and
are not used by the full study.

If the config file changes before `study_v3` exists, the scripts keep the old
experiment as `experiment_v3_old_<time>` and prepare a new one; once the study
exists a changed config is refused.

`scripts/run_study3.py` prepares the experiment if needed, runs or resumes the
whole grid and writes the summary to `runs/active_learning/summary_val_v3`
(a timestamped folder if that exists). There is no time limit. After an
interruption run the same command again: finished stages are reused and only
an unfinished model fit restarts. Single steps: `python scripts/run_study3.py
prepare|run|summarize`. `start_study3.sh` runs the same script with `nohup`,
passes its arguments through and stores the PID in `logs/study3.pid`.

## Per-domain evaluation (why does random win?)

```bash
bash scripts/start_domains_study3.sh           # background, log in logs/domains3_*.log
python scripts/evaluate_domains_study3.py --summarize-only   # tables again from finished evaluations
```

Study 3 found uncertainty selection worse than random for deep ensembles,
while BALD picked 81 % ORIGA images against 62 % for random and only REFUGE
validation (Canon camera) is scored. This script tests the domain-shift
explanation without new training. For each repetition and method it takes the
training-pool images that none of the three strategies acquired by the last
round, so no compared model saw their masks and all strategies are scored on
the same images, and evaluates every round's predictor on them, split into
ORIGA and REFUGE training camera (Zeiss), next to the existing validation
(Canon). It reports curve-area differences to random per domain, with and
without repetitions that contain a failed fit (validation cup Dice < 0.5).

The unseen set leaves out every image some uncertainty strategy acquired, so
it is easier than the pool; it is identical for all strategies, which keeps
the comparison paired. Results: `runs/active_learning/study3_domains/`
(`domain_paired.csv`, `domain_curves.csv`, `unseen_sets.csv`). Inference only,
roughly a few GPU hours for the 250 predictors.

The script also includes the mixed-BALD extension (below) once
`study_v3_ext` is complete: the unseen set then excludes images acquired by
any of the four strategies, earlier evaluations are reused and filtered to the
smaller set, and only the new predictors are evaluated. Every domain (plus
`pool` = ORIGA and Zeiss together) is reported for all eyes and separately
for normal and glaucoma eyes (labels from the EDA master tables), with
`glaucoma_minus_normal`: whether a strategy loses less on glaucoma eyes than
on normal ones, per repetition.

## Extension: mixed BALD (half uncertainty, half random)

```bash
bash scripts/start_study3_ext.sh              # deep ensembles, cuda:1, log in logs/study3ext_*.log
python scripts/run_study3_ext.py summarize    # tables again
bash scripts/start_domains_study3.sh          # afterwards: domains and glaucoma groups with all four arms
```

Strategy `mixed_bald`: each batch of 25 takes the 13 images with the highest
BALD and 12 drawn uniformly from the rest of the pool (seeded, independent of
the scores); `selected_by` in the acquisition tables records which half chose
each image. The frozen experiment of study 3 is unchanged: new arms go to
`runs/active_learning/study_v3_ext`, which first copies the finished round 0
(`shared/`) and the full-pool references of study 3 and verifies their seals,
so round 0 is not retrained and the training seeds pair exactly with the
study-3 arms. Only deep ensembles by default (`--methods` to change), about
2.2 h per repetition, about 11 h for five. The summary
(`runs/active_learning/summary_val_v3_ext`) compares random, BALD, vCDR and
mixed BALD from both studies with the same paired curve-area statistics
(Holm per method) plus the composition of the acquired images (ORIGA and
glaucoma share).

## Uncertainty maps (inference only)

```bash
python scripts/uncertainty_maps_study3.py --device cuda:1        # random, repetition 0, 250 labels
python scripts/uncertainty_maps_study3.py --device cuda:1 --round 0   # initial models (50 labels)
```

Runs the stored ensemble and MC-dropout predictors of one repetition on the
reporting half of the validation set, with the study's own evaluation seeds
(per-image Dice equals the reported one). Writes per-pixel maps (`maps/`,
mutual information, predictive entropy, class std, prediction), a per-image
table (`per_image.csv`) and a thesis figure (`uncertainty_maps.pdf`) to
`runs/active_learning/study3_uncertainty_maps/`. Without `--ids` the figure
shows the least, median and most uncertain image by the ensemble's BALD and
the most uncertain glaucomatous eye.
