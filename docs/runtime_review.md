# Active-learning runtime review — 2 November 2026

## Findings and implemented changes

1. **Repeated deterministic U-Net computation during MC inference.** The project's
   ResNet U-Net places dropout in its segmentation head. Previously each of 30 passes
   repeated the encoder and decoder. Inference now captures the head input during
   the first ordinary forward and reuses it for the remaining passes. The cache exists
   only within one inference call. Unknown architectures and models with dropout
   outside the head retain full forwards. Dropout sampling order, image seeds, FP32
   probability accumulation, BALD, and vCDR definitions are unchanged. The temporary
   hook and model modes are restored even on failure. `cache_features=False` provides
   the reference implementation for comparison.

2. **Unnecessary Hausdorff calculations every training epoch.** Checkpoint selection
   and early stopping depend on mean disc/cup Dice. Shared training now retains Dice
   and vCDR validation each epoch but omits Hausdorff there. Epoch history encodes its
   omitted Hausdorff fields as null, and training summaries explicitly mark that it
   was not computed. Full round validation and final test reports retain Hausdorff.
   Exact KD-tree nearest-neighbor queries replace pairwise boundary scans for those
   reports, preserving symmetric Euclidean Hausdorff and empty-mask behavior.

3. **Configured data-loader workers were ignored.** Training now honors
   `training.num_workers`, keeps workers alive between epochs, pins GPU input memory,
   and requests nonblocking transfers. Workers receive distinct, seeded Python,
   NumPy, and Albumentations streams; OpenCV uses one thread per worker to avoid
   CPU oversubscription. The original configuration still defaults to zero workers.
   The new `configs/active_learning_hpc.json` selects four workers. Changing worker
   count changes augmentation streams, so use a newly prepared experiment for that
   configuration rather than editing a frozen experiment or mixing runs.

4. **Training versus validation time was not separated.** New epoch histories
   record `training_seconds` and `validation_seconds` alongside total elapsed time.
   This makes subsequent server tuning measurable.

## Evidence and limits

The interrupted local `study_v1` contained 23 completed training summaries totaling
46,426.7 seconds (12.90 hours), with 658 completed epochs. Its 11 completed pool-score
reports totaled 2,666.5 seconds and 20 evaluation reports totaled 2,987.2 seconds.
These are sums of retained stage reports, not the duration of a single uninterrupted
session; incomplete stages and other overhead are excluded. Training dominates these
records. The requested full grid has 600 individual fits after sharing initial models.

A synthetic, random-weight ResNet34 U-Net benchmark on the local RTX 4070 Laptop GPU,
PyTorch 2.10.0+cu128, used 512x512 input, 30 passes, warm-up and three timed repeats:

| MC inference | Seconds per image |
| --- | ---: |
| Original full forwards | 0.3110 |
| Cached deterministic features | 0.0534 |

This is **5.82x faster MC inference**, not a whole-study speedup or an HPC measurement.
Mean probabilities, probability standard deviations, BALD maps and sampled vCDR
were bitwise equal in this check. The JSON result is saved under
`runs/active_learning/runtime_benchmark_20261102.json` (ignored experiment output).
A separate noisy 512x512 binary-mask check measured Hausdorff at 2.89 seconds with
the original algorithm versus 0.176 seconds with KD-trees, with equal distance.
Contour complexity determines that benefit; it is not an average dataset benchmark.

All 35 tests passed, including the complete small study, resume/test-isolation checks,
exact cached-versus-full MC results, metric equivalence, temporary-hook cleanup,
and reproducible independent augmentation streams with two worker processes.
No full training study was launched for this review.

## Using the HPC configuration

After transferring the code and datasets and activating the project environment,
prepare a **new** experiment. Replace `/absolute/path/to/datasets` with the directory
containing `Data-ORIGA`, `Data-REFUGE`, and `eda_outputs`:

```bash
python scripts/run_active_learning.py prepare --config configs/active_learning_hpc.json --data-root /absolute/path/to/datasets
python scripts/run_active_learning.py run --device cuda
```

Preparation stores the server data root, so subsequent commands need no path variables.
Default output folders must be unused for a new preparation/run. If they already
contain another experiment, choose new explicit `--output` and `--experiment` paths.
For an existing matching study, use `run --device cuda --resume` instead of preparing
again. Completed stages are reused; an incomplete model fit still restarts from its
seed. This update does not add epoch-level optimizer recovery.

Run the bounded benchmark on the allocated GPU before a long job:

```bash
python scripts/benchmark_active_learning.py --device cuda
```

One study still runs sequentially on one GPU. The second server GPU is not used
automatically. Once allocation rules are known, independent method studies can run
on separate assigned devices with distinct outputs, for example `--methods mc_dropout
--device cuda:0 --output runs/active_learning/mc_study` and `--methods deep_ensembles
--device cuda:1 --output runs/active_learning/ensemble_study`. Each has its own
freeze/evaluation/summary workflow; automatic merging of separate studies is not
implemented. Use device IDs supplied by the administrator or scheduler.

Avoid `--sequential` ensemble inference unless GPU memory requires it: it transfers
members between CPU and GPU for each image. The resident-model default avoids that
cost. The four-worker setting should be measured on the server; reduce it if the
allocated CPU or memory budget is insufficient.

Lowering image size, passes, ensemble size, rounds, epochs, or repetitions would
reduce work but alter the experiment. None of those were changed in this review.
