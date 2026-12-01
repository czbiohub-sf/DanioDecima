#!/usr/bin/env python3
"""Verify four trusted DanioCell checkpoints and stage an unpublished Zenodo draft.

Dry run is the default and is entirely offline. Size cannot distinguish a best
checkpoint from last.ckpt: G1-G9 cross-check its contents, metrics and hashes.
Only load trusted training outputs: torch.load(weights_only=False) uses pickle.
"""

import argparse
import csv
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import unicodedata
from urllib.parse import urlencode

import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("zenodo_deposit", HERE / "zenodo_deposit.py")
_legacy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_legacy)
hash_file = _legacy.hash_file
API = _legacy.API
ACCEPT = "application/vnd.inveniordm.v1+json"
DENIED_DRAFTS = {"23699899", "20348536", "20348535"}
UPLOADS_URL = "https://zenodo.org/me/uploads"
NODRAFT_HINT = " If that page shows no draft with this title, delete OUTDIR/create_attempted and rerun."
CHECKPOINT = re.compile(r"epoch=(\d+)-step=(\d+)\.ckpt")
MD5 = re.compile(r"[0-9a-f]{32}")
TASK_KEYS = {"name", "identity.super", "stage.group", "n_cells", "total_counts", "n_genes"}


def number(value):
    value = float(value)  # Also handles scalar tensors stored by Lightning.
    if not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def integer(value):
    result = number(value)
    if not result.is_integer():
        raise ValueError("expected an integer")
    return int(result)


def mapping(value):
    return value if isinstance(value, dict) else {}


def fingerprint(path):
    return stat_fingerprint(path.stat())


def stat_fingerprint(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def guard(root, manifest):
    """Return (verified facts, all G1-G9 failures); never access the network.

    Independent checks continue after a failure. Checks requiring unavailable
    contents report that failure too, rather than silently passing.
    """
    problems, rows = [], []
    try:
        with Path(manifest).open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(
                (line for line in fh if line.strip() and not line.lstrip().startswith("#")),
                delimiter="\t",
            )
            if reader.fieldnames != ["rep", "run_dir", "checkpoint", "md5", "last_ckpt_md5"]:
                problems.append("G8 manifest: expected header rep, run_dir, checkpoint, md5, last_ckpt_md5")
            entries = list(reader)
    except (OSError, csv.Error, UnicodeError) as exc:
        return [], [f"G8 manifest: cannot read manifest: {exc}"]

    if len(entries) != 4:
        problems.append(f"G8 manifest: expected exactly 4 rows, found {len(entries)}")
    reps, run_dirs, hashes, releases = [], [], [], []
    forbidden = {entry.get("last_ckpt_md5") for entry in entries}
    root = Path(root).resolve()
    for index, entry in enumerate(entries, 1):
        label = f"row {index} (rep={entry.get('rep')})"

        def check(group, detail, predicate):
            try:
                if predicate():
                    return True
            except Exception as exc:
                detail += f" ({type(exc).__name__}: {exc})"
            problems.append(f"{group} {label}: {detail}")
            return False

        rep_text = entry.get("rep") or ""
        rep = int(rep_text) if re.fullmatch(r"[0-3]", rep_text) else None
        reps.append(rep)
        run_dir = entry.get("run_dir") or ""
        run_dirs.append(run_dir)
        check("G8", "rep must be one of 0, 1, 2, 3", lambda: rep is not None)
        check("G8", "row must contain exactly five fields", lambda: None not in entry and None not in entry.values())
        relative = bool(run_dir) and not Path(run_dir).is_absolute() and ".." not in Path(run_dir).parts
        check("G8", "run_dir must be a relative path without '..'", lambda: relative)
        for key in ("md5", "last_ckpt_md5"):
            check("G8", f"{key} must be 32 lowercase hex characters",
                  lambda key=key: MD5.fullmatch(entry.get(key) or "") is not None)

        name = entry.get("checkpoint") or ""
        match = CHECKPOINT.fullmatch(name)
        check("G1", "checkpoint must match epoch=E-step=S.ckpt and cannot be last.ckpt", lambda: match is not None)
        epoch, step = map(int, match.groups()) if match else (None, None)
        # Do not follow manifest paths outside the specified layout.
        safe_name = bool(name) and Path(name).name == name and name not in (".", "..")
        run = root / run_dir if relative else None
        source = run / "checkpoints" / name if run is not None and safe_name else None
        check("G2", "checkpoint must exist and be a regular file",
              lambda: source is not None and source.is_file())
        check("G2", "checkpoint must not be a symlink",
              lambda: source is not None and not source.is_symlink())
        check("G2", "realpath basename must equal checkpoint",
              lambda: source is not None and source.resolve().name == name)

        def single_epoch_file():
            files = [p.name for p in (run / "checkpoints").glob("epoch*.ckpt") if p.is_file()]
            return files == [name]

        check("G3", "checkpoints/ must contain exactly one epoch*.ckpt file, the selected checkpoint", single_epoch_file)
        ckpt, before = {}, None
        try:
            if source is None or not source.is_file():
                raise ValueError("checkpoint unavailable")
            before = fingerprint(source)
            ckpt = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
            if not isinstance(ckpt, dict):
                raise ValueError("checkpoint must be a dict")
        except Exception as exc:
            problems.append(f"G4 {label}: cannot load checkpoint: {exc}")
        ckpt = mapping(ckpt)
        check("G4", f"in-file epoch must equal filename epoch {epoch}",
              lambda: epoch is not None and integer(ckpt.get("epoch")) == epoch)
        check("G4", f"in-file global_step must equal filename step {step}",
              lambda: step is not None and integer(ckpt.get("global_step")) == step)
        callbacks = mapping(ckpt.get("callbacks"))
        states = [mapping(v) for k, v in callbacks.items() if "ModelCheckpoint" in str(k)]
        check("G4", "expected exactly one ModelCheckpoint state", lambda: len(states) == 1)
        state = states[0] if len(states) == 1 else {}
        check("G4", "ModelCheckpoint monitor must be val_loss", lambda: state.get("monitor") == "val_loss")
        check("G4", "best_model_path basename must equal checkpoint",
              lambda: Path(state.get("best_model_path", "")).name == name)
        check("G4", "current_score must equal best_model_score",
              lambda: math.isclose(number(state.get("current_score")), number(state.get("best_model_score")), rel_tol=1e-9))
        stopping = [mapping(v) for k, v in callbacks.items() if "EarlyStopping" in str(k)]
        check("G4", "expected exactly one EarlyStopping state", lambda: len(stopping) == 1)
        check("G4", "EarlyStopping wait_count must be 0",
              lambda: len(stopping) == 1 and integer(stopping[0].get("wait_count")) == 0)

        validation = []
        try:
            with (run / "metrics.csv").open(newline="", encoding="utf-8") as fh:
                metrics = csv.DictReader(fh)
                for line, metric in enumerate(metrics, 2):
                    if (metric.get("val_loss") or "").strip():
                        try:
                            validation.append(dict(
                                epoch=integer(metric["epoch"]), step=integer(metric["step"]),
                                loss=number(metric["val_loss"]),
                                pearson=number(metric["val_pearson"]),
                            ))
                        except (ValueError, TypeError, KeyError) as exc:
                            problems.append(f"G5 {label}: invalid validation row {line}: {exc}")
            if not validation:
                raise ValueError("no valid validation rows")
        except Exception as exc:
            problems.append(f"G5 {label}: cannot read validation metrics: {exc}")
        best = min(validation, key=lambda v: v["loss"]) if validation else {}
        last_epoch = max((v["epoch"] for v in validation), default=None)
        check("G5", "minimum validation epoch must equal in-file epoch",
              lambda: best.get("epoch") == integer(ckpt.get("epoch")))
        check("G5", "minimum validation step must equal in-file global_step - 1",
              lambda: best.get("step") == integer(ckpt.get("global_step")) - 1)
        check("G5", "minimum val_loss must match best_model_score within 1e-6",
              lambda: math.isclose(number(best.get("loss")), number(state.get("best_model_score")), rel_tol=0, abs_tol=1e-6))
        check("G5", "in-file epoch must be lower than the last validation epoch",
              lambda: integer(ckpt.get("epoch")) < last_epoch)

        hp = mapping(ckpt.get("hyper_parameters"))
        model = mapping(hp.get("model_params"))
        train = mapping(hp.get("train_params"))
        for key, expected in (("init_mode", "pretrained"), ("pretrained_source", "decima-human"),
                              ("replicate", rep), ("seed", 42), ("n_tasks", 1047)):
            check("G6", f"model_params.{key} must equal {expected!r}",
                  lambda key=key, expected=expected: expected is not None and model.get(key) == expected)
        tasks = mapping(mapping(hp.get("data_params")).get("tasks"))
        check("G6", "tasks must contain the six expected columns", lambda: set(tasks) == TASK_KEYS)
        for key, value in tasks.items():
            check("G6", f"tasks.{key} must be a list of length 1047",
                  lambda value=value: isinstance(value, list) and len(value) == 1047)
        check("G6", "train_params.lr must be close to 3e-05",
              lambda: math.isclose(number(train.get("lr")), 3e-5, rel_tol=1e-9))

        md5, sha256, size = None, None, None
        try:
            if source is None or not source.is_file():
                raise ValueError("regular checkpoint file unavailable")
            md5, sha256 = hash_file(source)
            size = source.stat().st_size
            hashes.append(md5)
            check("G7", "file changed while being verified", lambda: before == fingerprint(source))
        except Exception as exc:
            problems.append(f"G7 {label}: cannot hash checkpoint: {exc}")
        check("G7", "file md5 must equal manifest md5", lambda: md5 is not None and md5 == entry.get("md5"))
        check("G7", "file md5 must not equal ANY last_ckpt_md5",
              lambda: md5 is not None and md5 not in forbidden)
        last_path = run / "checkpoints" / "last.ckpt" if run is not None else None
        if last_path is not None and (last_path.exists() or last_path.is_symlink()):
            check("G7", "adjacent last.ckpt md5 must equal manifest last_ckpt_md5",
                  lambda: last_path.is_file() and hash_file(last_path)[0] == entry.get("last_ckpt_md5"))
        release = f"DanioDecima-DanioCell-Human_Decima_rep{rep}_epoch{epoch}.ckpt"
        check("G9", "release epoch must equal in-file epoch and minimum validation epoch",
              lambda: int(re.search(r"_epoch(\d+)\.ckpt$", release)[1])
              == integer(ckpt.get("epoch")) == best.get("epoch"))
        releases.append(release)
        rows.append(dict(rep=rep, run_dir=run_dir, checkpoint=name, source=source,
                         epoch=epoch, step=step, release=release, md5=md5, sha256=sha256,
                         size=size, seed=model.get("seed"), lr=train.get("lr"),
                         best_loss=best.get("loss"), pearson=best.get("pearson"),
                         last_epoch=last_epoch,
                         upstream=f"Decima human rep{model.get('replicate')}.ckpt",
                         last_ckpt_md5=entry.get("last_ckpt_md5"), fingerprint=before))
    if len(reps) != 4 or set(reps) != {0, 1, 2, 3}:
        problems.append("G8 manifest: rep values must be exactly {0, 1, 2, 3}")
    if len(set(run_dirs)) != len(run_dirs):
        problems.append("G8 manifest: run_dirs must be distinct")
    if len(hashes) != 4 or len(set(hashes)) != 4:
        problems.append("G7 manifest: the four file md5s must be distinct and available")
    if len(releases) != 4 or len(set(releases)) != 4:
        problems.append("G9 manifest: the four release names must be distinct")
    return rows, problems


def markdown_table(headers, values):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers))] + [line(v) for v in values])


def write_reports(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    text = '\n\n'.join([
        "# DanioCell best-validation checkpoints",
        'Each file is the best-validation checkpoint of its run, selected by '
        '`ModelCheckpoint(monitor="val_loss", mode="min")`. '
        "Each run's final-epoch `last.ckpt` is not included.",
        "The AgenticCRE manuscript uses rep0.",
        markdown_table(
            ["Release name", "run_dir (relative)", "Upstream checkpoint", "Seed", "lr",
             "Best epoch", "Global step", "Last validation epoch", "Best val_loss",
             "val_pearson at best epoch", "Bytes", "md5"],
            [[r["release"], r["run_dir"], r["upstream"], r["seed"], r["lr"],
              r["epoch"], r["step"], r["last_epoch"], r["best_loss"], r["pearson"],
              r["size"], r["md5"]] for r in rows]),
        "## sha256\n\n```text\n" + "\n".join(f"{r['sha256']}  {r['release']}" for r in rows) + "\n```",
    ]) + "\n"
    manifest = out / "MANIFEST.md"
    content = text.encode("utf-8")
    with manifest.open("wb") as fh:
        fh.write(content)
        fh.flush()
        verified = stat_fingerprint(os.fstat(fh.fileno()))
    provenance = text + "\n## Local source paths\n\n" + markdown_table(
        ["Release name", "Source checkpoint", "Absolute source path"],
        [[r["release"], r["checkpoint"], r["source"].resolve()] for r in rows]) + "\n"
    (out / "provenance.md").write_text(provenance, encoding="utf-8")
    return manifest, hashlib.md5(content).hexdigest(), verified


def read_token(path):
    if path is not None:
        # Check the descriptor we actually read, rather than stat then reopen.
        with Path(path).open(encoding="utf-8") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise ValueError("token file must be a regular file owned by the current user with no group or other permission bits (use mode 0600)")
            token = fh.read().strip()
    else:
        token = os.environ.get("ZENODO_TOKEN", "").strip()
    # _curl writes a quoted curl config header on stdin.
    if not token or any(ord(c) < 33 or ord(c) > 126 or c in '\\"' for c in token):
        raise ValueError("a nonempty, valid token is required via --token-file or ZENODO_TOKEN")
    return token


def _curl(args, token, timeout, pass_fds=()):
    """Ignore curlrc and send credentials only via curl's stdin config."""
    cmd = ["curl", "-q", "-sS", "--max-time", str(timeout), "-K", "-"] + args
    config = 'header = "Authorization: Bearer %s"\n' % token
    proc = subprocess.run(cmd, input=config, capture_output=True, text=True,
                          pass_fds=pass_fds)
    return proc.returncode, proc.stdout, proc.stderr


def safe_text(value, token):
    # Redact before truncation, including tokens obscured by control characters.
    text = str(value).replace(token, "[redacted]") if token else str(value)
    text = "".join(c for c in text if not unicodedata.category(c).startswith("C"))
    return (text.replace(token, "[redacted]") if token else text)[:200]


def validation_errors(body, token):
    errors = body.get("errors", [])
    if not errors:
        return []
    if not isinstance(errors, list):
        return ["validation errors: malformed errors list"]
    return [f"validation error {safe_text(mapping(e).get('field', 'unknown'), token)}: "
            f"{safe_text(mapping(e).get('messages', mapping(e).get('message', 'unspecified')), token)}"
            for e in errors]


def api_request(method, url, token, body=None, *, missing_ok=False,
                before_check=None, allow_errors=False, upload_fd=None, timeout=120):
    # Compatible with curl 7.61: append the HTTP status on EVERY request.
    args = ["-X", method, "-w", "\\n%{http_code}", "-H", f"Accept: {ACCEPT}"]
    if upload_fd is not None:
        args += ["-H", "Content-Type: application/octet-stream", "-T", f"/proc/self/fd/{upload_fd}"]
    elif body is not None:
        args += ["-H", "Content-Type: application/json", "--data-binary", body]
    rc, output, _ = _curl(args + [url], token, timeout=timeout,
                          pass_fds=() if upload_fd is None else (upload_fd,))
    payload, _, code = output.rpartition("\n")
    status = int(code) if re.fullmatch(r"[0-9]{3}", code) else None
    try:
        result = json.loads(payload) if payload else {}
        valid_json = isinstance(result, dict)
    except ValueError:
        result, valid_json = {}, False
    result = mapping(result)
    # Creation MUST save any returned id before HTTP or validation checks.
    if before_check is not None:
        before_check(result)
    allowed = status in (204, 404) if method == "DELETE" else status is not None and 200 <= status < 300
    allowed = allowed or (missing_ok and status == 404)
    context = f"{method} {url} returned HTTP {status if status is not None else 'missing'}"
    if rc or not allowed:
        message = safe_text(result.get("message", ""), token)
        raise RuntimeError(context + (f" (curl status {rc})" if rc else "") + (f": {message}" if message else ""))
    if status == 404 and missing_ok:
        return None
    if method == "DELETE":
        return result
    if not valid_json:
        raise RuntimeError(context + ": invalid JSON response")
    errors = validation_errors(result, token)
    if errors and not allow_errors:
        raise RuntimeError(context + ": " + "\n".join(errors))
    return result


def metadata_problems(actual, expected, token):
    problems = validation_errors(actual, token)
    got, want = mapping(actual.get("metadata")), expected["metadata"]
    for field in ("title", "version", "subjects"):
        if got.get(field) != want.get(field):
            problems.append(f"metadata readback differs: {field}")
    for field in ("creators", "contributors", "related_identifiers"):
        value, target = got.get(field, []), want.get(field, [])
        if not isinstance(value, list) or not isinstance(target, list) or len(value) != len(target):
            problems.append(f"metadata readback differs: number of {field}")
    def rights_ids(md):
        rights = md.get("rights", [])
        if not isinstance(rights, list):
            return None
        return sorted(str(mapping(r).get("id")) for r in rights)
    if rights_ids(got) != rights_ids(want):
        problems.append("metadata readback differs: rights ids")
    return problems


def check_draft(draft, token, out, title_rule):
    if draft in DENIED_DRAFTS:
        raise ValueError(f"draft check: deny-listed Zebrahub record {draft}")
    id_file = out / "draft_id"
    if (id_file.exists() or id_file.is_symlink()) and id_file.read_text().strip() != draft:
        raise ValueError("draft check: --draft differs from OUTDIR/draft_id")
    body = api_request("GET", f"{API}/records/{draft}/draft", token)
    failures = []
    if str(body.get("id")) != draft:
        failures.append("response id must equal --draft")
    if body.get("is_published") is not False:
        failures.append("is_published must be explicitly false")
    if "is_draft" in body and body["is_draft"] is not True:
        failures.append("is_draft must be true")
    if body.get("status") != "draft":
        failures.append("status must be draft")
    if type(mapping(body.get("versions")).get("index")) is not int or body["versions"]["index"] != 1:
        failures.append("versions.index must be 1")
    title = mapping(body.get("metadata")).get("title")
    if not isinstance(title, str) or not title_rule(title):
        failures.append("metadata.title does not satisfy the DanioCell title rule")
    if failures:
        raise ValueError("draft check: " + "; ".join(failures))
    return body


def doi_of(body):
    return (mapping(mapping(body.get("pids")).get("doi")).get("identifier")
            or body.get("doi") or mapping(body.get("metadata")).get("doi"))


def reserve_doi(draft, token):
    reserved = api_request("POST", f"{API}/records/{draft}/draft/pids/doi", token)
    doi = doi_of(reserved)
    if doi:
        print(f"Reserved DOI: {safe_text(doi, token)}")
    else:
        print("Warning: reservation returned no DOI; Zenodo can mint it at publish.")


def write_exclusive(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    # Make the directory entry durable as well as its contents.
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def duplicate_query(title, page=1):
    params = {"q": f'"{title}"', "size": 50}
    if page != 1:
        params["page"] = page
    return f"{API}/user/records?{urlencode(params)}"


def check_duplicates(title, token, skip_failure):
    page, seen = 1, 0
    while True:
        try:
            found = api_request("GET", duplicate_query(title, page), token)
            hits = found["hits"]["hits"]
            total = found["hits"]["total"]
            total = total.get("value") if isinstance(total, dict) else total
            if not isinstance(hits, list) or not isinstance(total, int) or any(not isinstance(h, dict) for h in hits):
                raise ValueError("invalid user-record search response")
            if not hits and seen < total:
                raise ValueError("incomplete user-record search response")
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            if not skip_failure:
                raise RuntimeError(f"duplicate search failed: {exc}; use --skip-duplicate-check only after checking {UPLOADS_URL}") from None
            print(f"Warning: duplicate search failed; --skip-duplicate-check permits creation: {exc}")
            return
        duplicates = [str(h.get("id")) for h in hits
                      if h.get("is_published") is not True and mapping(h.get("metadata")).get("title") == title]
        if duplicates:
            raise ValueError(f"unpublished drafts with the same title: {', '.join(duplicates)}; check {UPLOADS_URL} and pass --draft ID")
        seen += len(hits)
        if seen >= total:
            return
        page += 1


def create_draft(args, metadata, body, token):
    for name in ("draft_id", "create_attempted"):
        if os.path.lexists(args.out / name):
            hint = NODRAFT_HINT if name == "create_attempted" else ""
            raise ValueError(f"OUTDIR/{name} already exists; look at {UPLOADS_URL} and pass --draft ID.{hint}")
    title = metadata["metadata"]["title"]
    check_duplicates(title, token, args.skip_duplicate_check)
    write_exclusive(args.out / "create_attempted", "A create was attempted. Check " + UPLOADS_URL + " before retrying.\n")
    response, draft = {}, None

    def remember(result):
        nonlocal response, draft
        response = result
        candidate = str(result.get("id", ""))
        if re.fullmatch(r"[0-9]+", candidate):
            draft = candidate
            write_exclusive(args.out / "draft_id", draft + "\n")

    try:
        created = api_request("POST", f"{API}/records", token, body,
                              before_check=remember, allow_errors=True)
    except (OSError, RuntimeError, ValueError) as exc:
        errors = validation_errors(response, token)
        if draft and errors:
            raise RuntimeError("\n".join(errors) + f"\ndraft {draft} created with validation errors; fix the metadata and run --update-metadata --draft {draft}") from None
        if draft:
            raise RuntimeError(f"{exc}; draft {draft} may exist; check {UPLOADS_URL} and pass --draft {draft}") from None
        raise RuntimeError(f"{exc}; a draft may exist; check {UPLOADS_URL} and pass --draft ID.{NODRAFT_HINT}") from None
    if draft is None:
        raise RuntimeError(f"create returned no numeric id; a draft may exist; check {UPLOADS_URL} and pass --draft ID.{NODRAFT_HINT}")
    problems = metadata_problems(created, metadata, token)
    if problems:
        reason = "validation errors" if created.get("errors") else "metadata differences"
        raise ValueError("\n".join(problems) + f"\ndraft {draft} created with {reason}; fix the metadata and run --update-metadata --draft {draft}")
    checked = check_draft(draft, token, args.out, lambda t: t == title)
    problems = metadata_problems(checked, metadata, token)
    if problems:
        raise ValueError("\n".join(problems) + f"\ndraft {draft} retained; fix metadata with --update-metadata --draft {draft}")
    return draft


@contextmanager
def verified_file(path, expected_fingerprint):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or stat_fingerprint(st) != expected_fingerprint:
            raise ValueError(f"G2/G7 source changed since guard: {path.name}")
        yield fd
    finally:
        os.close(fd)


def replace_draft_file(draft, key, fd, token):
    base = f"{API}/records/{draft}/draft/files"
    api_request("DELETE", f"{base}/{key}", token)
    api_request("POST", base, token, json.dumps([{"key": key}]))
    api_request("PUT", f"{base}/{key}/content", token, upload_fd=fd, timeout=7200)
    committed = api_request("POST", f"{base}/{key}/commit", token, timeout=600)
    return committed.get("checksum")


def remove_bad_upload(draft, key, token):
    url = f"{API}/records/{draft}/draft/files/{key}"
    api_request("DELETE", url, token)
    if api_request("GET", url, token, missing_ok=True) is not None:
        raise RuntimeError(f"checksum mismatch for {key}; could not confirm removal from draft")


def print_plan(rows, draft, title):
    if draft:
        print(f"GET {API}/records/{draft}/draft (check identity, first version and DanioCell title)")
    else:
        print(f"GET {duplicate_query(title)} (refuse duplicate unpublished drafts)")
        print("Write OUTDIR/create_attempted before creating; persist returned draft_id immediately.")
        print(f"POST {API}/records (metadata JSON as given)")
        draft = "<new-id>"
        print(f"GET {API}/records/{draft}/draft (verify metadata readback)")
    print(f"POST {API}/records/{draft}/draft/pids/doi (reserve if needed)")
    base = f"{API}/records/{draft}/draft/files"
    for key in [r["release"] for r in rows] + ["MANIFEST.md"]:
        print(f"GET {base}/{key} (skip if md5 matches)")
        print(f"DELETE {base}/{key} (if upload needed)")
        print(f'POST {base} [{{"key": "{key}"}}] (if upload needed)')
        print(f"PUT {base}/{key}/content (stream verified descriptor if upload needed)")
        print(f"POST {base}/{key}/commit (verify md5; delete and confirm absence on mismatch)")
    print(f"GET {base} (verify exact file set and every md5)")


def execute(args, rows, report, metadata, body, token):
    manifest, manifest_md5, manifest_fingerprint = report
    # Compare against the bytes write_reports generated, not a fresh baseline.
    with verified_file(manifest, manifest_fingerprint) as fd:
        if hash_file(f"/proc/self/fd/{fd}")[0] != manifest_md5:
            raise ValueError("G7 MANIFEST.md changed since write_reports")
    if args.draft:
        draft = args.draft
        checked = check_draft(draft, token, args.out, lambda t: t == metadata["metadata"]["title"])
        if not mapping(checked.get("pids")).get("doi"):
            reserve_doi(draft, token)
    else:
        draft = create_draft(args, metadata, body, token)
    try:
        if not args.draft:
            reserve_doi(draft, token)
        upload_and_verify(draft, rows, manifest, manifest_md5, manifest_fingerprint, token)
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(f"{exc}\ndraft {draft} retained; rerun with --execute --draft {draft} "
                           f"--out {args.out}") from None
    print("All 5 files verified. The draft is staged and NOT published.")
    print(f"Review: https://zenodo.org/uploads/{draft}")
    print("Before publishing, set publication_date to the publish day.")
    print("Add the czbiohub-sf community in the Zenodo UI if wanted.")


def upload_and_verify(draft, rows, manifest, manifest_md5, manifest_fingerprint, token):
    forbidden = {r["last_ckpt_md5"] for r in rows}
    uploads = [(r["release"], r["source"], r["md5"], r["fingerprint"]) for r in rows]
    uploads.append(("MANIFEST.md", manifest, manifest_md5, manifest_fingerprint))
    expected = {key: md5 for key, _, md5, _ in uploads}
    for key, path, want, verified in uploads:
        if want in forbidden:
            raise ValueError(f"G7 {key}: md5 equals a last_ckpt_md5")
        with verified_file(path, verified) as fd:
            if key == "MANIFEST.md" and hash_file(f"/proc/self/fd/{fd}")[0] != want:
                raise ValueError("G7 MANIFEST.md changed since write_reports")
            have = api_request("GET", f"{API}/records/{draft}/draft/files/{key}", token, missing_ok=True)
            if have is not None and have.get("checksum") == "md5:" + want:
                print(f"Skipped {key}: md5 already correct")
                continue
            print(f"Uploading {key}", flush=True)
            try:
                got = replace_draft_file(draft, key, fd, token)
            except Exception as exc:
                # HTTP errors expose only sanitized JSON messages, not raw bodies
                # or curl stderr; main() also redacts the token as a backstop.
                raise RuntimeError(f"upload failed for {key}: {str(exc)[:300]}; "
                                   "draft retained for inspection") from None
            if got != "md5:" + want or got in {"md5:" + v for v in forbidden}:
                remove_bad_upload(draft, key, token)
                raise ValueError(f"G7 uploaded checksum mismatch or last_ckpt_md5 for {key}; it was removed from the draft")
            print(f"Verified {key}: {want}")

    listing = api_request("GET", f"{API}/records/{draft}/draft/files", token)
    entries = listing.get("entries")
    if not isinstance(entries, list) or any(not isinstance(e, dict) for e in entries):
        raise ValueError("final verification: missing or invalid files entries")
    keys = [e.get("key") for e in entries]
    if len(keys) != len(expected) or set(keys) != set(expected):
        extra = sorted(str(k) for k in set(keys) - set(expected))
        missing = sorted(set(expected) - set(keys))
        raise ValueError("final verification: draft file set must be exactly the four release "
                         f"names plus MANIFEST.md; unexpected {extra}, missing {missing}")
    for entry in entries:
        if entry.get("checksum") != "md5:" + expected[entry["key"]]:
            raise ValueError(f"final verification: checksum mismatch for {entry['key']}")


def update_metadata(args, metadata, token):
    checked = check_draft(args.draft, token, args.out, lambda t: t.startswith("DanioDecima-DanioCell"))
    body = dict(metadata)
    if "pids" in checked:
        body["pids"] = checked["pids"]
    old_doi = doi_of(checked)
    updated = api_request("PUT", f"{API}/records/{args.draft}/draft", token,
                          json.dumps(body), allow_errors=True)
    problems = metadata_problems(updated, metadata, token)
    if doi_of(updated) != old_doi:
        problems.append("DOI changed or vanished after metadata update")
    try:
        readback = api_request("GET", f"{API}/records/{args.draft}/draft", token, allow_errors=True)
    except (OSError, RuntimeError, ValueError) as exc:
        # Preserve PUT validation details even if the subsequent read fails.
        problems.append(f"metadata readback failed: {exc}")
    else:
        problems += metadata_problems(readback, metadata, token)
        if doi_of(readback) != old_doi:
            problems.append("DOI changed or vanished in metadata readback")
    if problems:
        raise ValueError("\n".join(dict.fromkeys(problems)) + f"\ndraft {args.draft} retained for correction")
    print(f"Title: {safe_text(updated['metadata']['title'], token)}")
    print(f"Version: {safe_text(updated['metadata']['version'], token)}")
    print("Draft metadata updated. NOT published.")
    print(f"Next, if the draft has no files yet: --execute --draft {args.draft} --out {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("DANIOCELL_CKPT_ROOT"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "daniocell_deposit_manifest.tsv")
    parser.add_argument("--metadata", type=Path, default=HERE / "daniocell_zenodo_metadata.json")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--execute", action="store_true")
    modes.add_argument("--update-metadata", action="store_true")
    parser.add_argument("--draft")
    parser.add_argument("--token-file", type=Path)
    parser.add_argument("--skip-duplicate-check", action="store_true",
                        help="allow creation if the duplicate search fails")
    args = parser.parse_args(argv)
    if not args.root:
        parser.error("--root or DANIOCELL_CKPT_ROOT is required")
    if args.update_metadata and not args.draft:
        parser.error("--update-metadata requires --draft ID")
    if args.draft and not re.fullmatch(r"[0-9]+", args.draft):
        parser.error("--draft must be a numeric record id")

    if args.draft in DENIED_DRAFTS:
        print(f"REFUSING TO PROCEED: deny-listed Zebrahub record {args.draft}", file=sys.stderr)
        return 1

    print("Checking G1-G9, including md5 and sha256 in one pass per file...", flush=True)
    rows, problems = guard(args.root, args.manifest)
    if problems:
        print("REFUSING TO PROCEED:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    try:
        body = args.metadata.read_text(encoding="utf-8")
        metadata = json.loads(body)
        if not isinstance(metadata["metadata"]["title"], str) or not metadata["metadata"]["title"]:
            raise ValueError("metadata must contain a nonempty title")
        report = write_reports(args.out, rows)
        manifest = report[0]
        print(markdown_table(
            ["Rep", "Release name", "Source checkpoint", "E", "S", "Best val_loss", "val_pearson", "md5", "Bytes"],
            [[r["rep"], r["release"], r["checkpoint"], r["epoch"], r["step"],
              r["best_loss"], r["pearson"], r["md5"], r["size"]] for r in rows]))
        print(f"Wrote {manifest} and {args.out / 'provenance.md'}")
        if not (args.execute or args.update_metadata):
            print("\nAPI calls --execute would make:")
            print_plan(rows, args.draft, metadata["metadata"]["title"])
            print("Dry run complete. No network requests made. NOT published.")
            return 0
        token = read_token(args.token_file)
        if args.update_metadata:
            update_metadata(args, metadata, token)
        else:
            execute(args, rows, report, metadata, body, token)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        # HTTP details are sanitized at the boundary; redact tokens once more here.
        message = str(exc)
        if "token" in locals():
            message = message.replace(token, "[redacted]")
        print(f"REFUSING TO PROCEED: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
