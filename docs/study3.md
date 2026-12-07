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
| full-pool budget excluded | `analysis.summarize_study` | When the last round labels the whole pool, every strategy trains on the same images, so differences there are training noise. That budget is now left out of the curve area and fixed-budget differences (`strategy_comparable` column, `excluded_budgets` in `summary.json`). This also changes a re-summary of study two (area over 150–950 instead of 150–1050). |

## Design

- 50 initial labels, 8 batches of 25, up to 250 labels. Study one started at
  150 labels, where the ensemble already had Dice 0.900 against 0.919 with all
  1050, which left almost nothing for acquisition to improve.
- 5 repetitions for every strategy, a separate initial set per repetition
  (`shared_initial` off), 20 MC passes, 5 ensemble members, 512 px.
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
python scripts/pilot_study3.py                 # pilot: MC dropout on the 50-image set
python scripts/pilot_study3.py --method both   # pilot for both methods
bash scripts/start_study3.sh                   # full study in the background, log in logs/
tail -f logs/study3_*.log                      # follow progress
```

The pilot trains one predictor on the initial set of repetition 0, scores the
unlabeled pool and evaluates on the reporting half of validation. It prints
the share of invalid vCDR scores and of MC passes without a cup, next to the
study-one values, and saves `runs/active_learning/pilot_v3/pilot_summary_repeat_00.csv`.
It is not used by the full study.

`scripts/run_study3.py` prepares the experiment if needed, runs or resumes the
whole grid and writes the summary to `runs/active_learning/summary_val_v3`
(a timestamped folder if that exists). There is no time limit. After an
interruption run the same command again: finished stages are reused and only
an unfinished model fit restarts. Single steps: `python scripts/run_study3.py
prepare|run|summarize`. `start_study3.sh` runs the same script with `nohup`,
passes its arguments through and stores the PID in `logs/study3.pid`.
