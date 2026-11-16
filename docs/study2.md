# Study two

Run separately from study one using `scripts/run_study2.py`.

- New seed 20261116; one dataset-stratified initial set of 150 shared across methods and repetitions.
- Three random trajectories per method, one BALD and one vCDR trajectory per method. Training seeds also vary between repetitions, so random variability includes both training and acquisition randomness.
- Two batches of 100: 150, 250, 350 labels. Both MC dropout and deep ensembles remain separate.
- BALD averages multiclass mutual information over predicted cup pixels only. No mask labels enter scoring. Empty cup regions are invalid, following the existing invalid-score/fallback policy.
- vCDR remains standard deviation of the cup-to-disc ratio across samples; it requires both structures.
- Disc and cup Dice have separate reports and plots. Training early stopping still uses mean Dice; it has not been changed to optimize cup alone.
- Selected-image previews, rankings and acquisition checkpoints are retained for inspection, without excluding difficult images.
- Three ensemble members, ten MC passes, 256 px, maximum 15 epochs, patience 5, zero loader workers. Six full-label references are included. The full study has 64 individual model fits.

The configuration is smaller, but completion within five hours is not yet established by a real GPU benchmark. The launcher caps each run invocation at five hours and stops the process if necessary. It does not mark an incomplete study complete. A partial fit restarts on resume; completed stages remain reusable. Preparation and summary time are outside this cap. Resuming is a new time allowance.

HPC commands (activated environment, repository directory):

```bash
python scripts/run_study2.py prepare --data-root /home/marekfilo/datasets/diplomovka
python -u scripts/run_study2.py run --device cuda:1
python scripts/run_study2.py summarize
```

Do not interpret variability bands as five independent paired trials: BALD and vCDR each have one trajectory. Compare their matched repetition 0 to random repetition 0; additional random runs describe variability. Lower resolution, fewer epochs and altered acquisition budgets prevent attributing differences against study one solely to cup localization. Final held-out test evaluation remains a separate freeze/evaluate step.
