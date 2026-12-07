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

These are proposals: check the GPU time first. Before the full study, run a
pilot: train one MC dropout model on the 50-image initial set with the new
architecture and compare `vcdr_missing_cup_fraction` and the invalid vCDR count
in `scores/report.json` with study one.

## HPC commands

```bash
python scripts/run_study3.py prepare --data-root /home/marekfilo/datasets/diplomovka
python -u scripts/run_study3.py run --device cuda:1
python scripts/run_study3.py summarize
```

The five-hour cap per invocation is kept; resume with `--resume`.
