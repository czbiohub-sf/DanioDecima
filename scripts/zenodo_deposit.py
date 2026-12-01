#!/usr/bin/env python3
"""Deposit the best-validation checkpoints as a new version of a Zenodo record.

Dry run by default. Nothing is written to Zenodo unless --execute is passed, and
even then the script stops before publishing. Publishing is irreversible and is
left to a person.

The guard that matters
----------------------
For every run, `last.ckpt` and the best-validation checkpoint have the SAME byte
size. The first deposit shipped `last.ckpt` by mistake, and size did not reveal
it. So this script refuses to upload any file whose md5 equals a checksum already
published on the record: that md5 is proof the file is one of the old ones.

Usage
-----
    # verify sources, hash them, compare against the published record
    python scripts/zenodo_deposit.py --record 20348536 --dry-run

    # create the draft and upload, then stop for human review
    ZENODO_TOKEN=... python scripts/zenodo_deposit.py --record 20348536 --execute
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

API = "https://zenodo.org/api"
HERE = os.path.dirname(os.path.abspath(__file__))
# Zenodo's standard per-record allowance. The real figure comes from the draft.
STANDARD_QUOTA_BYTES = 50 * 10**9


def _load_prepare_module():
    """Reuse the selection and verification logic already written and tested."""
    path = os.path.join(HERE, "prepare_checkpoint_deposit.py")
    spec = importlib.util.spec_from_file_location("prepare_checkpoint_deposit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hash_file(path, chunk=1 << 24):
    """Return (md5, sha256) in one read pass."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def api_get(url, token=None):
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def resolve_sources(prep, manifest_path):
    """Return the 16 (release_name, source_path) pairs, fully cross-checked."""
    rows, problems = [], []
    for line in open(manifest_path):
        line = line.strip()
        if not line:
            continue
        model_id, run_dir = line.split("|", 1)
        arm, idx = model_id.rsplit("_", 1)
        idx = int(idx)
        try:
            best = prep.select_checkpoint(run_dir)
            meta = prep.read_run_metadata(run_dir)
        except Exception as exc:                       # noqa: BLE001
            problems.append(f"{model_id}: {exc}")
            continue

        if os.path.basename(best) != meta["recorded"]:
            problems.append(
                f"{model_id}: selected {os.path.basename(best)} but the run recorded "
                f"best_model_path={meta['recorded']}."
            )
            continue
        expected_seed = 42 + idx if arm == "Random" else 42
        if meta["seed"] != expected_seed:
            problems.append(
                f"{model_id}: run recorded seed={meta['seed']}, expected {expected_seed}."
            )
            continue

        rows.append(dict(
            release=prep.RELEASE_NAME[arm].format(i=idx, seed=42 + idx),
            source=best,
            size=os.path.getsize(best),
            best_epoch=meta["last_epoch"],
            seed=meta["seed"],
        ))
    return rows, problems


def _curl(args, token, timeout=7200):
    """Run curl with the bearer token sent on stdin as a config file.

    curl reads the auth header from that config file, so the token never
    appears in the process arguments, where `ps` would expose it.
    """
    cmd = ["curl", "-sS", "--max-time", str(timeout), "-K", "-"] + args
    config = 'header = "Authorization: Bearer %s"\n' % token
    proc = subprocess.run(cmd, input=config, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def draft_checksum(draft, key, token):
    """Return the md5 Zenodo currently holds for this key, or None."""
    url = f"{API}/records/{draft}/draft/files/{key}"
    rc, out, _ = _curl([url], token, timeout=120)
    if rc != 0:
        return None
    try:
        body = json.loads(out)
    except ValueError:
        return None
    chk = body.get("checksum")
    return chk.split(":", 1)[1] if chk else None


def replace_draft_file(draft, key, path, token):
    """Delete the key if present, upload `path` under it, commit, return md5."""
    base = f"{API}/records/{draft}/draft/files"
    _curl(["-X", "DELETE", f"{base}/{key}"], token, timeout=300)
    _curl(["-X", "POST", "-H", "Content-Type: application/json",
           "-d", json.dumps([{"key": key}]), base], token, timeout=300)
    rc, _, err = _curl(["-X", "PUT", "-H", "Content-Type: application/octet-stream",
                        "--data-binary", f"@{path}", f"{base}/{key}/content"],
                       token)
    if rc != 0:
        raise RuntimeError(f"upload of {key} failed: {err[:300]}")
    rc, out, err = _curl(["-X", "POST", f"{base}/{key}/commit"], token, timeout=600)
    if rc != 0:
        raise RuntimeError(f"commit of {key} failed: {err[:300]}")
    try:
        chk = json.loads(out).get("checksum", "")
    except ValueError:
        raise RuntimeError(f"commit of {key} returned non-JSON: {out[:200]}")
    return chk.split(":", 1)[1] if chk else None


def write_log(path, record_id, published, rows, total):
    """Write the provenance record: release name, source path, hashes, sizes.

    This is the audit trail for the deposit. It pairs every release filename
    with the exact file on disk it came from, so a later reader can check the
    deposit against the runs without re-deriving the mapping.
    """
    pub = {f["key"]: f["checksum"].split(":", 1)[1] for f in published["files"]}
    version = published.get("metadata", {}).get("version")
    out = [
        "# Zenodo deposit: best-validation checkpoint provenance",
        "",
        f"Generated by `scripts/zenodo_deposit.py --record {record_id} --log`.",
        "Every value below was read from the file on disk or from the Zenodo API,",
        "not copied from another document.",
        "",
        f"Target record: {record_id} (currently version `{version}`).",
        "",
        "## Why these files",
        "",
        "The published version shipped each run's `last.ckpt`. The figures were",
        "computed from each run's best-validation checkpoint, selected by",
        "`ModelCheckpoint(monitor=\"val_loss\", mode=\"min\")`. These sixteen files are",
        "those best-validation checkpoints.",
        "",
        "`last.ckpt` and the best checkpoint have the SAME byte size in every run,",
        "so size cannot tell them apart. The `published md5` column is the file",
        "currently on Zenodo; the `new md5` column is the file that replaces it.",
        "The two differ in all sixteen rows, which is the check that the right",
        "files were selected.",
        "",
        "## The sixteen files",
        "",
    ]
    for r in rows:
        out += [
            f"### `{r['release']}`",
            "",
            "```",
            r["source"],
            "```",
            "",
            f"- bytes: {r['size']:,}",
            f"- new md5: `{r['md5']}`",
            f"- new sha256: `{r['sha256']}`",
            f"- published md5 (the `last.ckpt` this replaces): "
            f"`{pub.get(r['release'], 'NOT PUBLISHED')}`",
            "",
        ]
    out += [
        "## Totals",
        "",
        f"- files: {len(rows)}",
        f"- bytes: {total:,} ({total / 2**30:.1f} GiB, {total / 10**9:.1f} GB)",
        f"- standard Zenodo per-record quota: "
        f"{STANDARD_QUOTA_BYTES / 10**9:.0f} GB",
        "",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True, help="published record id, e.g. 20348536")
    ap.add_argument("--manifest", default=None, help="run-directory list")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", default=True,
                       help="default: verify everything, write nothing")
    group.add_argument("--execute", action="store_true",
                       help="create the draft and upload; still stops before publish")
    ap.add_argument("--draft", default=None,
                    help="draft record id to upload into (with --execute)")
    ap.add_argument("--log", default=None,
                    help="write a provenance log of what was resolved and hashed")
    args = ap.parse_args()

    prep = _load_prepare_module()
    manifest = args.manifest or os.path.join(HERE, "..", prep.MANIFEST)
    manifest = os.path.normpath(manifest)
    token = os.environ.get("ZENODO_TOKEN")

    print(f"record   {args.record}")
    print(f"manifest {manifest}")
    print(f"mode     {'EXECUTE (stops before publish)' if args.execute else 'DRY RUN'}")
    print()

    # 1. Resolve and cross-check the 16 source files.
    rows, problems = resolve_sources(prep, manifest)
    if problems:
        print("REFUSING TO PROCEED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    if len(rows) != 16:
        print(f"REFUSING TO PROCEED: resolved {len(rows)} files, expected 16",
              file=sys.stderr)
        return 1
    print(f"[1/4] resolved {len(rows)} source files, all cross-checked against "
          "each run's recorded best_model_path and seed")

    # 2. Read what is published now, so we can refuse to re-upload it.
    published = api_get(f"{API}/records/{args.record}")
    pub_md5 = {f["key"]: f["checksum"].split(":", 1)[1] for f in published["files"]}
    print(f"[2/4] published record has {len(pub_md5)} files "
          f"(version {published.get('metadata', {}).get('version')})")

    # 3. Hash every source and compare against the published checksums.
    print(f"[3/4] hashing {sum(r['size'] for r in rows) / 2**30:.1f} GiB "
          "(md5 + sha256, one pass each)...")
    collisions = []
    for r in rows:
        r["md5"], r["sha256"] = hash_file(r["source"])
        if r["md5"] in pub_md5.values():
            same = [k for k, v in pub_md5.items() if v == r["md5"]]
            collisions.append(f"{r['release']}: md5 equals published {', '.join(same)}")

    print()
    print(f"{'release':<40}{'md5':<34}{'bytes':>16}")
    for r in rows:
        print(f"{r['release']:<40}{r['md5']:<34}{r['size']:>16,}")

    total = sum(r["size"] for r in rows)
    print(f"\ntotal {total:,} bytes ({total / 2**30:.1f} GiB, {total / 10**9:.1f} GB)")

    if collisions:
        print("\nREFUSING TO PROCEED: these sources are files already published, "
              "which means a last.ckpt was selected:\n  " + "\n  ".join(collisions),
              file=sys.stderr)
        return 1
    print("[4/4] no source md5 matches any published checksum: none of these "
          "is one of the deposited last.ckpt files")

    if args.log:
        write_log(args.log, args.record, published, rows, total)
        print(f"\nprovenance log written to {args.log}")

    if total > STANDARD_QUOTA_BYTES:
        print(f"\nWARNING: {total / 10**9:.1f} GB exceeds the "
              f"{STANDARD_QUOTA_BYTES / 10**9:.0f} GB standard per-record quota. "
              "A quota increase must be requested before upload.")

    if not args.execute:
        print("\n--- calls this would make with --execute ---")
        print(f"  POST   {API}/records/{args.record}/versions")
        print("           -> new draft, returns its id and files link")
        for r in rows[:2]:
            print(f"  POST   {API}/records/<draft>/draft/files   "
                  f"[{{'key': '{r['release']}'}}]")
            print(f"  PUT    {API}/records/<draft>/draft/files/{r['release']}/content")
            print(f"  POST   {API}/records/<draft>/draft/files/{r['release']}/commit")
        print(f"  ... and the same three calls for the remaining {len(rows) - 2} files")
        print(f"  PUT    {API}/records/<draft>/draft        (metadata: version, "
              "description)")
        print(f"  GET    {API}/records/<draft>/draft/files  (verify every md5)")
        print("  STOP. Publishing is left to a person.")
        print("\nDry run complete. Nothing was written to Zenodo.")
        return 0

    if not token:
        print("\nZENODO_TOKEN is not set; --execute needs it.", file=sys.stderr)
        return 1
    if not args.draft:
        print("\n--execute needs --draft <id>. Create the draft first with "
              "POST /api/records/<record>/versions, then import its files.",
              file=sys.stderr)
        return 1

    draft = args.draft
    print(f"\n--- uploading into draft {draft} ---")
    print("Resumable: a file whose draft checksum already matches is skipped.\n")

    uploaded = skipped = 0
    for i, r in enumerate(rows, 1):
        key, want = r["release"], r["md5"]
        have = draft_checksum(draft, key, token)
        if have == want:
            print(f"[{i:2}/16] {key:<40} already correct, skipped")
            skipped += 1
            continue
        print(f"[{i:2}/16] {key:<40} uploading {r['size'] / 2**30:.2f} GiB ...",
              flush=True)
        got = replace_draft_file(draft, key, r["source"], token)
        if got != want:
            print(f"\nREFUSING TO CONTINUE: {key} uploaded as {got}, expected "
                  f"{want}. The draft is left in place for inspection.",
                  file=sys.stderr)
            return 1
        print(f"         -> md5 {got} verified")
        uploaded += 1

    print(f"\nuploaded {uploaded}, skipped {skipped}")

    # Final pass: re-read every checksum from Zenodo and compare.
    print("\n--- verifying all 16 against Zenodo ---")
    bad = []
    for r in rows:
        have = draft_checksum(draft, r["release"], token)
        state = "OK" if have == r["md5"] else "MISMATCH"
        if have != r["md5"]:
            bad.append(r["release"])
        print(f"  {state:<9}{r['release']:<40}{have}")
    if bad:
        print(f"\n{len(bad)} file(s) wrong: {', '.join(bad)}", file=sys.stderr)
        return 1

    print("\nAll 16 verified. The draft is staged and NOT published.")
    print(f"  review:  https://zenodo.org/uploads/{draft}")
    print(f"  publish: POST {API}/records/{draft}/draft/actions/publish")
    print("Publishing is irreversible and is left to a person.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
