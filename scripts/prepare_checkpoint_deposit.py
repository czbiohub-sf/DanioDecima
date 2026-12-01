#!/usr/bin/env python3
"""Stage the DanioDecima checkpoint deposit and write its MANIFEST.

The first deposit shipped each run's `last.ckpt`, but the published figures were
computed from each run's best-validation checkpoint. This script removes the
manual step that caused that: it selects checkpoints by the SAME rule the
prediction pipeline uses, and refuses to run if the two disagree.

Selection rule (must match 4_evaluation/00_submit_predict_decima.sh):
    the single file matching 'epoch*.ckpt' under <run_dir>/checkpoints/

Each selected file is cross-checked against `best_model_path` recorded in the
sibling `last.ckpt`. Any mismatch is a hard error.

Usage
-----
    # report what would be deposited, verify everything, write MANIFEST.md
    python scripts/prepare_checkpoint_deposit.py --out deposit/

    # also copy the files and checksum them (slow: ~31 GiB)
    python scripts/prepare_checkpoint_deposit.py --out deposit/ --copy --checksum

Uploading is deliberately not automated here. Publishing is irreversible and
should be a decision, not a side effect of running a script.
"""
import argparse
import hashlib
import os
import re
import shutil
import sys

MANIFEST = "daniodecima-applications-main/notebooks/4_evaluation/ckpt_dirs_celltypes.txt"

RELEASE_NAME = {
    "Human_Decima": "DanioDecima-Human_Decima_rep{i}.ckpt",
    "Human_Borzoi": "DanioDecima-Human_Borzoi_rep{i}.ckpt",
    "Mouse_Borzoi": "DanioDecima-Mouse_Borzoi_rep{i}.ckpt",
    "Random": "DanioDecima-Random_seed{seed}.ckpt",
}


def select_checkpoint(run_dir):
    """Apply the prediction pipeline's rule: exactly one epoch*.ckpt."""
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f"no checkpoints/ under {run_dir}")
    hits = sorted(
        f for f in os.listdir(ckpt_dir)
        if f.startswith("epoch") and f.endswith(".ckpt")
    )
    if len(hits) != 1:
        raise RuntimeError(
            f"expected exactly one 'epoch*.ckpt' in {ckpt_dir}, found {len(hits)}: {hits}. "
            "The prediction pipeline uses `find ... | head -1`, which is only "
            "well defined when there is one match. Resolve this before depositing."
        )
    return os.path.join(ckpt_dir, hits[0])


def read_run_metadata(run_dir):
    """Read the checkpoint bookkeeping and the recorded hyper-parameters.

    Every value comes from the run's own `last.ckpt`, so the MANIFEST reports
    what the deposited files record instead of a hand-kept table.
    """
    import torch

    last = os.path.join(run_dir, "checkpoints", "last.ckpt")
    ckpt = torch.load(last, map_location="cpu", weights_only=False, mmap=True)

    best = None
    for key, state in ckpt.get("callbacks", {}).items():
        if "ModelCheckpoint" in key and isinstance(state, dict):
            best = (os.path.basename(str(state.get("best_model_path"))),
                    float(state["best_model_score"]))
            break
    if best is None:
        raise RuntimeError(f"no ModelCheckpoint state in {last}")

    hparams = ckpt.get("hyper_parameters", {})
    model_params = hparams.get("model_params", {})
    train_params = hparams.get("train_params", {})
    if "seed" not in model_params:
        raise RuntimeError(
            f"{last} records no seed. Early runs predate the seed plumbing and "
            "must not be documented as if their seed were known."
        )

    return dict(
        recorded=best[0],
        score=best[1],
        last_epoch=ckpt.get("epoch"),
        init_mode=model_params["init_mode"],
        pretrained_source=model_params.get("pretrained_source"),
        replicate=model_params.get("replicate"),
        seed=model_params["seed"],
        lr=train_params.get("lr"),
    )


# Which upstream file each pretrained source loads. The replicate index selects
# one file from that set; see decima_model.py.
UPSTREAM = {
    "decima-human": "Decima human `rep{i}.ckpt`",
    "wandb-human": "Borzoi human `human_state_dict_rep{i}.h5`",
    "wandb-mouse": "Borzoi mouse `mouse_state_dict_rep{i}.h5`",
}


def provenance(meta):
    """Return the initialisation and upstream-checkpoint cells for one run."""
    if meta["init_mode"] != "pretrained":
        # decima_model.py applies no initialiser for init_mode="random": the
        # weights keep the PyTorch default and the biases are zeroed.
        return "PyTorch default weights, zeroed biases", "none"
    source = meta["pretrained_source"]
    if source not in UPSTREAM:
        raise RuntimeError(f"unknown pretrained_source={source!r}")
    return f"pretrained `{source}`", UPSTREAM[source].format(i=meta["replicate"])


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=MANIFEST, help="run-directory list")
    ap.add_argument("--out", required=True, help="staging directory")
    ap.add_argument("--copy", action="store_true", help="copy checkpoints into --out")
    ap.add_argument("--checksum", action="store_true", help="sha256 each file (slow)")
    args = ap.parse_args()

    rows, problems = [], []
    for task, line in enumerate(open(args.manifest)):
        line = line.strip()
        if not line:
            continue
        model_id, run_dir = line.split("|", 1)
        arm, idx = model_id.rsplit("_", 1)
        idx = int(idx)
        try:
            best = select_checkpoint(run_dir)
            meta = read_run_metadata(run_dir)
            init, upstream = provenance(meta)
        except Exception as exc:                       # noqa: BLE001
            problems.append(f"{model_id}: {exc}")
            continue
        recorded, score = meta["recorded"], meta["score"]
        last_epoch = meta["last_epoch"]

        # The release name asserts a seed and a replicate. Check both against
        # what the run recorded, so the MANIFEST cannot claim either wrongly.
        expected_seed = 42 + idx if arm == "Random" else 42
        if meta["seed"] != expected_seed:
            problems.append(
                f"{model_id}: run recorded seed={meta['seed']}, release name implies "
                f"{expected_seed}. Refusing to document a seed the run contradicts."
            )
            continue
        if meta["init_mode"] == "pretrained" and meta["replicate"] != idx:
            problems.append(
                f"{model_id}: run recorded replicate={meta['replicate']}, release name "
                f"implies {idx}. Refusing to mislabel the upstream checkpoint."
            )
            continue

        if os.path.basename(best) != recorded:
            problems.append(
                f"{model_id}: selected {os.path.basename(best)} but the run recorded "
                f"best_model_path={recorded}. Refusing to deposit a file the run "
                "does not agree is its best checkpoint."
            )
            continue

        release = RELEASE_NAME[arm].format(i=idx, seed=42 + idx)
        rows.append(dict(task=task, model_id=model_id, release=release, source=best,
                         score=score, last_epoch=last_epoch,
                         best_epoch=int(re.search(r"epoch=(\d+)", best).group(1)),
                         size=os.path.getsize(best),
                         init=init, upstream=upstream,
                         seed=meta["seed"], lr=meta["lr"]))

    if problems:
        print("REFUSING TO PROCEED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    if len(rows) != 16:
        print(f"REFUSING TO PROCEED: expected 16 checkpoints, resolved {len(rows)}",
              file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    for row in rows:
        if args.copy:
            dest = os.path.join(args.out, row["release"])
            print(f"copy {row['release']} ({row['size'] / 2**30:.2f} GiB)")
            shutil.copy2(row["source"], dest)
            row["staged"] = dest
        if args.checksum:
            target = row.get("staged", row["source"])
            row["sha256"] = sha256(target)
            print(f"  sha256 {row['release']} {row['sha256'][:16]}...")

    total = sum(r["size"] for r in rows)
    lines = [
        "# DanioDecima model checkpoints",
        "",
        "Sixteen fine-tuned models: three pretrained initialisations x four",
        "replicates, plus four randomly initialised runs.",
        "",
        "Each file is the **best-validation checkpoint** of its run, selected by",
        "`ModelCheckpoint(monitor=\"val_loss\", mode=\"min\")`. This is the checkpoint the",
        "published figures were computed from. An earlier version of this deposit shipped",
        "each run's final-epoch `last.ckpt` instead; those files do not reproduce the",
        "published per-gene correlations for the randomly initialised arm.",
        "",
        "## Replicates and seeds",
        "",
        "For the three pretrained arms, the replicate index selects which upstream",
        "checkpoint the run started from. The fine-tuning seed is 42 in all twelve of",
        "those runs. The spread across rep0-rep3 therefore measures sensitivity to the",
        "upstream checkpoint, and it excludes fine-tuning run-to-run noise.",
        "",
        "The randomly initialised arm has no upstream checkpoint. Its four runs",
        "differ by seed (42, 43, 44, 45) and train at a lower learning rate.",
        "",
        "Two corrections to the earlier version of this manifest. It gave a single",
        "combined \"Replicate / Seed\" column, which read as though the replicate",
        "index and the seed varied together. It also described the random arm as",
        "Xavier initialisation; `init_mode=\"random\"` applies no initialiser, so the",
        "weights keep the PyTorch default and the biases are zeroed.",
        "",
        "Every value in the table below is read from the checkpoint's own recorded",
        "hyper-parameters.",
        "",
        "## Files",
        "",
        "Load with `LightningModel.load_from_checkpoint(<file>)`. No network access or",
        "shared filesystem is required.",
        "",
        "| release | initialisation | upstream checkpoint | seed | lr | best epoch |"
        " last epoch | best val_loss | bytes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(f"| `{r['release']}` | {r['init']} | {r['upstream']} | "
                     f"{r['seed']} | {r['lr']:.0e} | {r['best_epoch']} | "
                     f"{r['last_epoch']} | {r['score']:.4f} | {r['size']:,} |")
    lines += ["", f"Total {total:,} bytes ({total / 2**30:.1f} GiB).", ""]
    if any("sha256" in r for r in rows):
        lines += ["## Checksums", "", "```"]
        lines += [f"{r['sha256']}  {r['release']}" for r in rows]
        lines += ["```", ""]

    path = os.path.join(args.out, "MANIFEST.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nwrote {path}")
    print(f"{len(rows)} checkpoints, {total / 2**30:.1f} GiB"
          f"{'' if args.copy else '  (not copied; pass --copy)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
