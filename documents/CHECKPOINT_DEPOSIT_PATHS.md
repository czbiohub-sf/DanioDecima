# Checkpoint deposit: corrected source paths

Status: DRAFT, not yet acted on. Prepared for the Zenodo correction.

## Why this file exists

The Zenodo revision has to fix three things. The wrong files were deposited, and the
MANIFEST describes the runs wrongly in two further ways. The file selection is covered
here; the two description errors are in [MANIFEST.md correction](#manifestmd-correction).

The Zenodo deposit shipped each run's `last.ckpt`. Figure 2 was computed from each run's
best-validation checkpoint. The two differ, and for the Random arm they differ a lot.

The prediction run records which file it used. Job 20632801 (19 June 2025), sixteen array
tasks, logs under
`/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/logs/decima_predict_20632801_<task>.out`.
Each task prints `Found checkpoint files:` followed by the path it loaded. All sixteen name an
`epoch=*.ckpt`; none names `last.ckpt`. In all sixteen the logged file also equals the
`best_model_path` recorded in that run's own `last.ckpt` callback state.

These sixteen files are what should be deposited.

## The sixteen files

| # | release name (deposit) | best-val checkpoint | best val_loss | best epoch | last epoch | size (bytes) |
|---|---|---|---|---|---|---|
| 1 | `DanioDecima-Human_Decima_rep0.ckpt` | `epoch=5-step=5514.ckpt` | 6.7791 | 5 | 14 | 2,062,750,524 |
| 2 | `DanioDecima-Human_Decima_rep1.ckpt` | `epoch=3-step=3676.ckpt` | 6.7783 | 3 | 13 | 2,062,750,524 |
| 3 | `DanioDecima-Human_Decima_rep2.ckpt` | `epoch=2-step=2757.ckpt` | 6.7782 | 2 | 12 | 2,062,750,524 |
| 4 | `DanioDecima-Human_Decima_rep3.ckpt` | `epoch=2-step=2757.ckpt` | 6.7813 | 2 | 12 | 2,062,750,524 |
| 5 | `DanioDecima-Human_Borzoi_rep0.ckpt` | `epoch=4-step=4595.ckpt` | 6.7829 | 4 | 14 | 2,062,750,524 |
| 6 | `DanioDecima-Human_Borzoi_rep1.ckpt` | `epoch=6-step=6433.ckpt` | 6.7836 | 6 | 16 | 2,062,750,524 |
| 7 | `DanioDecima-Human_Borzoi_rep2.ckpt` | `epoch=7-step=7352.ckpt` | 6.7832 | 7 | 17 | 2,062,750,524 |
| 8 | `DanioDecima-Human_Borzoi_rep3.ckpt` | `epoch=7-step=7352.ckpt` | 6.7868 | 7 | 17 | 2,062,750,524 |
| 9 | `DanioDecima-Mouse_Borzoi_rep0.ckpt` | `epoch=7-step=7352.ckpt` | 6.7923 | 7 | 17 | 2,062,750,524 |
| 10 | `DanioDecima-Mouse_Borzoi_rep1.ckpt` | `epoch=6-step=6433.ckpt` | 6.7845 | 6 | 15 | 2,062,750,524 |
| 11 | `DanioDecima-Mouse_Borzoi_rep2.ckpt` | `epoch=6-step=6433.ckpt` | 6.7876 | 6 | 16 | 2,062,750,524 |
| 12 | `DanioDecima-Mouse_Borzoi_rep3.ckpt` | `epoch=7-step=7352.ckpt` | 6.7870 | 7 | 16 | 2,062,750,524 |
| 13 | `DanioDecima-Random_seed42.ckpt` | `epoch=9-step=9190.ckpt` | 6.8216 | 9 | 19 | 2,062,750,268 |
| 14 | `DanioDecima-Random_seed43.ckpt` | `epoch=7-step=7352.ckpt` | 6.8223 | 7 | 17 | 2,062,750,268 |
| 15 | `DanioDecima-Random_seed44.ckpt` | `epoch=9-step=9190.ckpt` | 6.8207 | 9 | 19 | 2,062,750,268 |
| 16 | `DanioDecima-Random_seed45.ckpt` | `epoch=11-step=11028.ckpt` | 6.8204 | 11 | 20 | 2,062,750,268 |

Total: 33,004,007,360 bytes (30.7 GiB).

## Full source paths

Copy these, do not re-derive them.

```
# DanioDecima-Human_Decima_rep0.ckpt   (job 20632801 task 0)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250618_111138/pretrained_decima-human_rep0_lr3e-05_seed42/version_0/checkpoints/epoch=5-step=5514.ckpt
# DanioDecima-Human_Decima_rep1.ckpt   (job 20632801 task 1)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250618_111138/pretrained_decima-human_rep1_lr3e-05_seed42/version_0/checkpoints/epoch=3-step=3676.ckpt
# DanioDecima-Human_Decima_rep2.ckpt   (job 20632801 task 2)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250618_111138/pretrained_decima-human_rep2_lr3e-05_seed42/version_0/checkpoints/epoch=2-step=2757.ckpt
# DanioDecima-Human_Decima_rep3.ckpt   (job 20632801 task 3)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250618_111138/pretrained_decima-human_rep3_lr3e-05_seed42/version_0/checkpoints/epoch=2-step=2757.ckpt
# DanioDecima-Human_Borzoi_rep0.ckpt   (job 20632801 task 4)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-human_rep0_lr3e-05_seed42/version_0/checkpoints/epoch=4-step=4595.ckpt
# DanioDecima-Human_Borzoi_rep1.ckpt   (job 20632801 task 5)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-human_rep1_lr3e-05_seed42/version_0/checkpoints/epoch=6-step=6433.ckpt
# DanioDecima-Human_Borzoi_rep2.ckpt   (job 20632801 task 6)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-human_rep2_lr3e-05_seed42/version_0/checkpoints/epoch=7-step=7352.ckpt
# DanioDecima-Human_Borzoi_rep3.ckpt   (job 20632801 task 7)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-human_rep3_lr3e-05_seed42/version_0/checkpoints/epoch=7-step=7352.ckpt
# DanioDecima-Mouse_Borzoi_rep0.ckpt   (job 20632801 task 8)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-mouse_rep0_lr3e-05_seed42/version_0/checkpoints/epoch=7-step=7352.ckpt
# DanioDecima-Mouse_Borzoi_rep1.ckpt   (job 20632801 task 9)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-mouse_rep1_lr3e-05_seed42/version_0/checkpoints/epoch=6-step=6433.ckpt
# DanioDecima-Mouse_Borzoi_rep2.ckpt   (job 20632801 task 10)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-mouse_rep2_lr3e-05_seed42/version_0/checkpoints/epoch=6-step=6433.ckpt
# DanioDecima-Mouse_Borzoi_rep3.ckpt   (job 20632801 task 11)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/pretrained_wandb-mouse_rep3_lr3e-05_seed42/version_0/checkpoints/epoch=7-step=7352.ckpt
# DanioDecima-Random_seed42.ckpt   (job 20632801 task 12)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/random_lr3e-06_seed42/version_0/checkpoints/epoch=9-step=9190.ckpt
# DanioDecima-Random_seed43.ckpt   (job 20632801 task 13)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/random_lr3e-06_seed43/version_0/checkpoints/epoch=7-step=7352.ckpt
# DanioDecima-Random_seed44.ckpt   (job 20632801 task 14)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/random_lr3e-06_seed44/version_0/checkpoints/epoch=9-step=9190.ckpt
# DanioDecima-Random_seed45.ckpt   (job 20632801 task 15)
/hpc/scratch/group.data.science/mathias.voges/zebrahub-decima/experiments/decima_experiments_20250617_225114/random_lr3e-06_seed45/version_0/checkpoints/epoch=11-step=11028.ckpt
```

## MANIFEST.md correction

Three separate errors, all in the published `MANIFEST.md`.

**1. Wrong checkpoint described.** The current text describes each release as "the last
training epoch (PyTorch Lightning's `last.ckpt`)". That sentence accurately describes what was
uploaded and inaccurately describes what produced the published results. Replace it with a
statement that each release is the best-validation checkpoint selected by
`ModelCheckpoint(monitor="val_loss", mode="min")`, and record the best `val_loss` and epoch per
release from the table above.

If both sets are kept, name them distinctly (for example `-best` and `-last` suffixes) and say
which one reproduces the paper.

**2. Replicate and seed conflated.** The table gives one combined "Replicate / Seed" column and
lists the pretrained rows as `rep0 (seed42)` through `rep3 (seed42)`. The seed is right: all
twelve pretrained runs used 42, confirmed in `decima_finetune.py:196,208,220`, in the
`experiment_info.json` of all 16 run directories, and in the `hyper_parameters` of the deposited
checkpoints. The presentation is wrong. For the pretrained arms the replicate index selects
which upstream checkpoint the run loaded, not a training seed:

| `pretrained_source` | file the replicate selects | code |
|---|---|---|
| `decima-human` | `rep{N}.ckpt` from the original Decima human checkpoints | `decima_model.py:183` |
| `wandb-human` | `human_state_dict_rep{N}.h5`, HF `Genentech/borzoi-model` | `decima_model.py:122` |
| `wandb-mouse` | `mouse_state_dict_rep{N}.h5` | `decima_model.py:243` |

A reader who takes "four replicates" to mean four seeds will misread the pretrained error bars.
Because the seed is fixed, the spread across rep0-rep3 measures sensitivity to the upstream
checkpoint and excludes fine-tuning run-to-run noise. Nothing in the 16 runs measures that noise
for the pretrained arms. Split the column into separate initialisation, upstream checkpoint,
seed, and lr columns, and state what the replicate index varies.

**3. Wrong initialiser named.** The manifest calls the random arm "Random init (Xavier)". The
runs used `init_mode: "random"`, and that branch applies no initialiser: weights keep the
PyTorch default and biases are zeroed (`decima_model.py:326`). Xavier is a separate
`init_mode="xavier"` that the experiment matrix never selects.

`scripts/prepare_checkpoint_deposit.py` now writes a MANIFEST carrying all three corrections. It
reads the initialisation, upstream source, replicate, seed, and lr from each checkpoint's own
recorded `hyper_parameters` rather than from a hand-kept table, and it refuses to run if a
release name contradicts the seed or replicate the run recorded.

## Verification before upload

Predicted values for `DanioDecima-Random_seed42.ckpt` (the deposit's worst-case arm, and the
one whose numbers moved): per-gene Pearson mean/median 0.2395 / 0.2220, per-pseudobulk
0.6231 / 0.6296. Running `decima_predictions.py` on the deposited file and reproducing those
four numbers is the check that closes this out. It is the one link in the argument that does
not depend on our filesystem.


## Draft metadata applied, 29 October 2026

Zenodo draft 23699899, the new version of record 20348536. The files were staged first; the
metadata was corrected afterwards because it still described the old contents.

`version` was unset on the draft and is now `v0.1.1-preprint`. The published version is
`v0.1.0-preprint`.

The description carried one sentence from v0.1.0-preprint that is false for this version:

> 16 fine-tuned PyTorch Lightning checkpoints (`last.ckpt`) covering the four
> initialization strategies (Human-Decima, Human-Borzoi, Mouse-Borzoi, Random) x 4
> replicates each

Three errors in one sentence, the same three the MANIFEST had. It names `last.ckpt`, it
counts four initialisation strategies where three are pretrained and one is random, and
"x 4 replicates each" repeats the replicate-seed conflation. The replacement reads:

> 16 fine-tuned PyTorch Lightning checkpoints, one per run: the best-validation
> checkpoint selected by `ModelCheckpoint(monitor="val_loss", mode="min")`, which is the
> checkpoint the published figures were computed from. Three pretrained initializations
> (Human-Decima, Human-Borzoi, Mouse-Borzoi) x 4 replicates at a fixed fine-tuning seed
> of 42, plus 4 randomly initialized runs at seeds 42-45. The replicate index selects
> which upstream pretrained checkpoint the run started from; it is not a training seed.

A note at the top of the description states that v0.1.1-preprint replaces v0.1.0-preprint,
that v0.1.0-preprint shipped each run's `last.ckpt` by mistake, and that those files do not
reproduce the published per-gene correlations for the randomly initialised arm. The code
archive bullet now says the tar.gz is unchanged from v0.1.0-preprint, because the tag inside
it stays `v0.1.0-preprint` while the record version moves on.

State after the update, read back from the API:

- draft 18 files, 33,004,933,752 bytes, `state: unsubmitted`, `submitted: false`
- `publication_date` 2026-11-07, the day of publication. Zenodo had set it to the day
  the draft was created, 2026-10-27, and does not update it at publish.
- all 16 checkpoint md5s match the table above, 0 mismatches
- `MANIFEST.md` md5 `46abfc3464c62faf093e188083b6f58f`, the generated file
- `DanioDecima-v0.1.0-preprint.tar.gz` md5 `c170946185f8d4a6e6749822cccf1964`, carried over
- record 20348536 unchanged, still `v0.1.0-preprint`, last updated 2026-05-26

The deposited `MANIFEST.md` keeps the paragraph that states what the earlier manifest got
wrong, decided 7 November 2026. A reader who compares the two versions needs to know which
one to trust, and the manifest is where they will look.

Not published. The concept DOI `10.5281/zenodo.20348535` resolves to the newest published
version, so the preprint citation needs no change.
