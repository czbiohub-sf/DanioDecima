"""Offline regression tests using small, synthetic Lightning checkpoints only."""

import csv
import copy
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import urllib.request
from urllib.parse import parse_qs, urlparse

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "zenodo_deposit_daniocell", Path(__file__).with_name("zenodo_deposit_daniocell.py")
)
deposit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(deposit)
REAL_CURL = deposit._curl


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        pytest.fail("unexpected network or subprocess call")

    monkeypatch.setattr(deposit, "_curl", refuse)
    monkeypatch.setattr(deposit._legacy, "_curl", refuse)
    monkeypatch.setattr(deposit._legacy, "api_get", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.delenv("ZENODO_TOKEN", raising=False)
    monkeypatch.delenv("DANIOCELL_CKPT_ROOT", raising=False)


class FakeRuns:
    def __init__(self, tmp):
        self.root = tmp / "runs"
        self.manifest = tmp / "manifest.tsv"
        self.metadata = tmp / "metadata.json"
        self.out = tmp / "out"
        self.rows = []
        self.body = json.dumps({
            "metadata": {"title": "DanioDecima-DanioCell test", "version": "v0.1.0",
                         "creators": [{"person_or_org": {"name": "Creator"}}],
                         "contributors": [{"person_or_org": {"name": "Contributor"}}],
                         "rights": [{"id": "other-nc"}],
                         "related_identifiers": [{"identifier": "10.123/example"}],
                         "subjects": [{"subject": "DanioCell"}]},
            "access": {"record": "public", "files": "public"}, "files": {"enabled": True},
        }, indent=2) + "\n"
        self.metadata.write_text(self.body)
        for rep in range(4):
            run = self.root / f"rep{rep}" / "version_0"
            (run / "checkpoints").mkdir(parents=True)
            (run / "hparams.yaml").write_text("model_params:\n  seed: 42\n")
            # The same epoch/step offset as the measured rep0 run; train-only
            # rows and a later validation row must not affect minimum selection.
            (run / "metrics.csv").write_text(
                "epoch,step,train_loss_epoch,val_loss,val_pearson\n"
                "0,806,,0.8,0.1\n8,7262,0.4,,\n8,7262,,0.25,0.75\n"
                "18,15332,,0.5,0.6\n18,15332,0.2,,\n"
            )
            name = "epoch=8-step=7263.ckpt"
            state = self.checkpoint(rep)
            torch.save(state, run / "checkpoints" / name)
            last = self.checkpoint(rep, last=True)
            torch.save(last, run / "checkpoints" / "last.ckpt")
            self.rows.append(dict(
                rep=str(rep), run_dir=str(run.relative_to(self.root)), checkpoint=name,
                md5=deposit.hash_file(run / "checkpoints" / name)[0],
                last_ckpt_md5=deposit.hash_file(run / "checkpoints" / "last.ckpt")[0],
            ))
        self.write_manifest()

    @staticmethod
    def checkpoint(rep, last=False):
        return {
            "epoch": 18 if last else 8,
            "global_step": 15333 if last else 7263,
            "callbacks": {
                "ModelCheckpoint{'monitor': 'val_loss', 'mode': 'min'}": {
                    "monitor": "val_loss", "best_model_path": "/old/training/checkpoints/epoch=8-step=7263.ckpt",
                    "best_model_score": torch.tensor(0.25),
                    "current_score": torch.tensor(0.25),
                    "last_model_path": "/old/training/checkpoints/last.ckpt",
                },
                "EarlyStopping{'monitor': 'val_loss'}": {"wait_count": 10 if last else 0},
            },
            "hyper_parameters": {
                "model_params": {"init_mode": "pretrained", "pretrained_source": "decima-human",
                                 "replicate": rep, "seed": 42, "n_tasks": 1047},
                "train_params": {"lr": 3e-5},
                "data_params": {"tasks": {k: [0] * 1047 for k in sorted(deposit.TASK_KEYS)}},
            },
            "state_dict": {"weight": torch.tensor([float(rep)])},
        }

    def source(self, rep=0):
        r = self.rows[rep]
        return self.root / r["run_dir"] / "checkpoints" / r["checkpoint"]

    def write_manifest(self):
        with self.manifest.open("w", newline="") as fh:
            fh.write("# Synthetic fixtures, never the real checkpoints.\n\n")
            writer = csv.DictWriter(fh, fieldnames=["rep", "run_dir", "checkpoint", "md5", "last_ckpt_md5"], delimiter="\t")
            writer.writeheader()
            writer.writerows(self.rows)

    def rehash(self, rep=0):
        self.rows[rep]["md5"] = deposit.hash_file(self.source(rep))[0]
        self.write_manifest()

    def edit(self, change, rep=0):
        path = self.source(rep)
        state = torch.load(path, weights_only=False)
        change(state)
        torch.save(state, path)
        self.rehash(rep)

    def args(self, *extra):
        return ["--root", str(self.root), "--out", str(self.out),
                "--manifest", str(self.manifest), "--metadata", str(self.metadata), *extra]


@pytest.fixture
def runs(tmp_path):
    return FakeRuns(tmp_path)


def failures(runs):
    return "\n".join(deposit.guard(runs.root, runs.manifest)[1])


def test_correct_runs_pass(runs):
    rows, errors = deposit.guard(runs.root, runs.manifest)
    assert errors == []
    assert len(rows) == 4
    assert rows[0]["epoch"] == 8 and rows[0]["step"] == 7263
    assert rows[0]["last_epoch"] == 18
    assert rows[0]["best_loss"] == 0.25 and rows[0]["pearson"] == 0.75
    assert len({r["md5"] for r in rows}) == 4
    assert all(r["release"].endswith("_epoch8.ckpt") for r in rows)


@pytest.mark.parametrize("fix_manifest", [False, True])
def test_renamed_last_refused_even_with_matching_manifest(runs, fix_manifest):
    # Rename the actual synthetic last file, retaining the best path and score.
    path = runs.source()
    path.with_name("last.ckpt").replace(path)
    if fix_manifest:
        runs.rows[0]["last_ckpt_md5"] = "0" * 32
        runs.rehash()
    errors = failures(runs)
    for detail in ("in-file epoch", "in-file global_step", "wait_count"):
        assert any(line.startswith("G4") and detail in line for line in errors.splitlines())
    assert "current_score" not in errors
    for detail in ("minimum validation epoch", "minimum validation step", "lower than the last"):
        assert any(line.startswith("G5") and detail in line for line in errors.splitlines())
    assert "G9 row 1" in errors
    assert "minimum val_loss must match best_model_score" not in errors
    if fix_manifest:
        assert "G7 row 1" not in errors
    else:
        assert "G7" in errors and "ANY last_ckpt_md5" in errors


def test_last_hash_of_different_rep_is_also_forbidden(runs):
    runs.rows[3]["last_ckpt_md5"] = runs.rows[0]["md5"]
    runs.write_manifest()
    assert "G7 row 1 (rep=0): file md5 must not equal ANY last_ckpt_md5" in failures(runs)


def test_symlink_refused(runs):
    path = runs.source()
    target = path.parent.parent / path.name
    path.rename(target)
    path.symlink_to(target)
    assert "G2 row 1 (rep=0): checkpoint must not be a symlink" in failures(runs)


def test_nonregular_checkpoint_refused_without_opening_fifo(runs):
    path = runs.source()
    path.unlink()
    os.mkfifo(path)
    assert "G2 row 1 (rep=0): checkpoint must exist and be a regular file" in failures(runs)


def test_multiple_epoch_files_refused(runs):
    runs.source().with_name("epoch=9-step=8070.ckpt").write_bytes(b"extra")
    assert "G3 row 1 (rep=0)" in failures(runs)


def test_last_name_refused(runs):
    runs.rows[0]["checkpoint"] = "last.ckpt"
    runs.write_manifest()
    assert "G1 row 1 (rep=0)" in failures(runs)


@pytest.mark.parametrize("key,value", [("replicate", 3), ("seed", 43), ("n_tasks", 1000),
                                       ("init_mode", "random"), ("pretrained_source", "other")])
def test_wrong_model_parameters_refused(runs, key, value):
    runs.edit(lambda c: c["hyper_parameters"]["model_params"].update({key: value}))
    assert f"G6 row 1 (rep=0): model_params.{key}" in failures(runs)


def test_task_lengths_and_lr_refused(runs):
    def change(c):
        c["hyper_parameters"]["data_params"]["tasks"]["name"].pop()
        c["hyper_parameters"]["train_params"]["lr"] = 1e-3
    runs.edit(change)
    errors = failures(runs)
    assert "G6 row 1 (rep=0): tasks.name" in errors
    assert "G6 row 1 (rep=0): train_params.lr" in errors


def test_missing_callbacks_and_tasks_refused(runs):
    def change(c):
        c["callbacks"] = {}
        c["hyper_parameters"]["data_params"]["tasks"] = {}
    runs.edit(change)
    errors = failures(runs)
    assert "G4" in errors and "ModelCheckpoint" in errors
    assert "G5" in errors and "best_model_score" in errors
    assert "G6" in errors and "six expected columns" in errors


def test_early_stopping_is_mandatory(runs):
    runs.edit(lambda c: c["callbacks"].pop("EarlyStopping{'monitor': 'val_loss'}"))
    assert "G4 row 1 (rep=0): expected exactly one EarlyStopping state" in failures(runs)


def test_missing_file_reports_all_independent_checks(runs):
    runs.source().unlink()
    runs.edit(lambda c: c["hyper_parameters"]["model_params"].update(seed=7), rep=2)
    errors = failures(runs)
    for group in ("G2", "G3", "G4", "G5", "G6", "G7"):
        assert f"{group} row 1" in errors
    assert "G6 row 3 (rep=2): model_params.seed" in errors


@pytest.mark.parametrize("column,value", [("epoch", "9"), ("step", "7263"), ("val_loss", "0.2"), ("val_loss", "nan")])
def test_metrics_mismatch_refused(runs, column, value):
    path = runs.source().parent.parent / "metrics.csv"
    values = dict(epoch="8", step="7262", val_loss="0.25", val_pearson="0.75")
    values[column] = value
    path.write_text(",".join(values) + "\n" + ",".join(values.values()) + "\n")
    assert "G5 row 1 (rep=0)" in failures(runs)


def test_manifest_shape_and_release_duplicates_refused(runs):
    runs.rows[1] = dict(runs.rows[0])
    runs.rows[2]["md5"] = "BAD"
    runs.rows[3]["last_ckpt_md5"] = "A" * 32
    runs.write_manifest()
    errors = failures(runs)
    for detail in ("rep values", "run_dirs", "md5 must be", "last_ckpt_md5 must be"):
        assert any(line.startswith("G8") and detail in line for line in errors.splitlines())
    assert "G7 manifest: the four file md5s must be distinct" in errors
    assert "G9 manifest: the four release names must be distinct" in errors
    runs.rows.pop()
    runs.write_manifest()
    assert "G8 manifest: expected exactly 4 rows" in failures(runs)


@pytest.mark.parametrize("mode", [[], ["--execute"], ["--update-metadata", "--draft", "123"]])
def test_guard_runs_before_any_network_in_every_mode(runs, mode, capsys):
    runs.source().with_name("last.ckpt").replace(runs.source())
    assert deposit.main(runs.args(*mode)) == 1
    errors = capsys.readouterr().err
    assert "G4" in errors and "G5" in errors and "G7" in errors
    assert not runs.out.exists()


def test_dry_run_is_offline_and_writes_reports(runs, capsys):
    assert deposit.main(runs.args()) == 0
    manifest = (runs.out / "MANIFEST.md").read_text()
    provenance = (runs.out / "provenance.md").read_text()
    assert str(runs.root) not in manifest
    assert "\u2014" not in manifest
    assert str(runs.source().resolve()) in provenance
    assert 'ModelCheckpoint(monitor="val_loss", mode="min")' in manifest
    assert "AgenticCRE manuscript uses rep0" in manifest
    assert "last.ckpt" in manifest
    for row in runs.rows:
        assert row["md5"] in manifest
    assert deposit.hash_file(runs.source())[1] in manifest
    assert "POST https://zenodo.org/api/records (" in capsys.readouterr().out


def test_root_environment_and_required_root(runs, monkeypatch):
    args = runs.args()[2:]
    with pytest.raises(SystemExit) as exc:
        deposit.main(args)
    assert exc.value.code == 2
    monkeypatch.setenv("DANIOCELL_CKPT_ROOT", str(runs.root))
    assert deposit.main(args) == 0


class MockZenodo:
    """Exercise the real runner and HTTP parsing without executing curl."""
    def __init__(self, runs, monkeypatch):
        self.runs = runs
        self.calls, self.commands = [], []
        self.files = {}
        self.draft = {"id": "123", "is_published": False, "is_draft": True, "status": "draft",
                      "versions": {"index": 1}, "parent": {"id": "122"},
                      "metadata": json.loads(runs.body)["metadata"], "pids": {}}
        self.bad_commit = self.extra_file = self.bad_final = self.fail_doi = False
        self.create_errors = self.create_no_id = self.search_error = False
        self.update_errors = False
        self.no_doi = self.lose_doi = False
        self.doi_shape = "pids"
        self.duplicates = []
        self.drop_field = None
        self.fail_at = None
        self.on_file_get = None
        self.on_create = None
        monkeypatch.setenv("ZENODO_TOKEN", "secret-test-token")
        monkeypatch.setattr(deposit, "_curl", REAL_CURL)
        monkeypatch.setattr(subprocess, "run", self.run)

    def run(self, cmd, *, input, capture_output, text, pass_fds):
        assert cmd[:4] == ["curl", "-q", "-sS", "--max-time"]
        assert cmd[5:7] == ["-K", "-"]
        assert input == 'header = "Authorization: Bearer secret-test-token"\n'
        assert all("secret-test-token" not in arg for arg in cmd)
        assert capture_output and text
        self.commands.append((cmd, pass_fds))
        rc, output, error = self.curl(cmd[7:], pass_fds)
        return subprocess.CompletedProcess(cmd, rc, output, error)

    def curl(self, args, pass_fds=()):
        method = args[args.index("-X") + 1]
        url = args[-1]
        assert not any(fragment in url for fragment in ("publish", "submit-review", "/review"))
        self.calls.append((method, url, args))
        assert "--fail-with-body" not in args
        assert args[args.index("-w") + 1] == "\\n%{http_code}"
        has_accept = f"Accept: {deposit.ACCEPT}" in args
        base = f"{deposit.API}/records/123/draft"
        status, body = 200, {}
        if self.fail_at and self.fail_at(method, url):
            status, body = 500, {"message": "server failure\n\x1bsecret-test-token" + "x" * 400,
                                 "raw": "RAW-BODY-MUST-NOT-APPEAR"}
        elif url.startswith(deposit.API + "/user/records?"):
            query = parse_qs(urlparse(url).query)
            assert query["q"] == ['"DanioDecima-DanioCell test"']
            assert query["size"] == ["50"]
            status = 503 if self.search_error else 200
            body = {"hits": {"hits": self.duplicates, "total": len(self.duplicates)}}
        elif method == "POST" and url == f"{deposit.API}/records":
            assert args[args.index("--data-binary") + 1] == self.runs.body
            assert (self.runs.out / "create_attempted").exists()
            if self.on_create:
                self.on_create()
            if self.create_no_id:
                status, body = 500, {"message": "create uncertain"}
            else:
                status = 201
                body = copy.deepcopy(self.draft)
                if self.create_errors:
                    body["errors"] = [{"field": "metadata.rights", "messages": ["Invalid licence"]}]
                    body["metadata"].pop("rights", None)
                if self.drop_field:
                    body["metadata"].pop(self.drop_field, None)
        elif url == base + "/pids/doi":
            if self.fail_doi:
                status, body = 500, {"message": "error secret-test-token"}
            elif not self.no_doi:
                doi = "10.5281/zenodo.123"
                self.draft["pids"] = {"doi": {"identifier": doi, "provider": "datacite"}}
                body = {"pids": self.draft["pids"]}
                if self.doi_shape == "top":
                    body = {"doi": doi}
                elif self.doi_shape == "metadata":
                    body = {"metadata": {"doi": doi}}
        elif url == base:
            if method == "PUT":
                submitted = json.loads(args[args.index("--data-binary") + 1])
                assert submitted.get("pids") == self.draft.get("pids")
                self.draft.update(submitted)
                if self.lose_doi:
                    self.draft["pids"] = {}
                if self.drop_field:
                    self.draft["metadata"].pop(self.drop_field, None)
            body = copy.deepcopy(self.draft)
            if method == "PUT" and self.update_errors:
                body["errors"] = [{"field": "metadata.subjects", "messages": ["Invalid subject"]}]
        elif url == base + "/files" and method == "GET":
            entries = [{"key": k, "checksum": "md5:" + v} for k, v in self.files.items()]
            if self.extra_file:
                entries.append({"key": "stray.ckpt", "checksum": "md5:" + "0" * 32})
            if self.bad_final:
                entries[0]["checksum"] = "md5:" + "0" * 32
            body = {"entries": entries}
        elif url == base + "/files" and method == "POST":
            body = {}
        elif url.startswith(base + "/files/"):
            suffix = url[len(base + "/files/"):]
            key = suffix.split("/")[0]
            if method == "DELETE":
                status = 204 if key in self.files else 404
                self.files.pop(key, None)
            elif method == "PUT" and suffix.endswith("/content"):
                path = args[args.index("-T") + 1]
                assert path.startswith("/proc/self/fd/")
                fd = int(path.rsplit("/", 1)[1])
                assert pass_fds == (fd,)
                assert "--data-binary" not in args
                self.files[key] = deposit.hash_file(path)[0]
            elif method == "POST" and suffix.endswith("/commit"):
                checksum = self.runs.rows[0]["last_ckpt_md5"] if self.bad_commit else self.files[key]
                body = {"checksum": "md5:" + checksum}
            elif method == "GET":
                if self.on_file_get:
                    self.on_file_get(key)
                status = 200 if key in self.files else 404
                body = {"checksum": "md5:" + self.files[key]} if key in self.files else {}
            else:
                pytest.fail(f"unexpected method: {method} {url}")
        else:
            pytest.fail(f"unexpected URL: {method} {url}")
        if not has_accept and "id" in body:
            body = {"id": int(body["id"]), "doi": "10.5281/zenodo.123",
                    "status": "draft", "state": "inprogress", "submitted": False,
                    "metadata": body.get("metadata", {})}
        return 0, (json.dumps(body) if status != 204 else "") + f"\n{status}", ""


@pytest.fixture
def api(runs, monkeypatch):
    return MockZenodo(runs, monkeypatch)


def test_full_execute_creates_one_draft_and_five_files(runs, api, capsys):
    assert deposit.main(runs.args("--execute")) == 0
    assert sum(m == "POST" and u == deposit.API + "/records" for m, u, _ in api.calls) == 1
    assert sum(u.endswith("/pids/doi") for _, u, _ in api.calls) == 1
    assert sum(m == "PUT" and u.endswith("/content") for m, u, _ in api.calls) == 5
    assert len(api.files) == 5 and "MANIFEST.md" in api.files
    output = capsys.readouterr()
    assert "10.5281/zenodo.123" in output.out
    assert "https://zenodo.org/uploads/123" in output.out
    assert "NOT published" in output.out
    assert "publication_date to the publish day" in output.out
    assert "czbiohub-sf community" in output.out
    assert "secret-test-token" not in output.out + output.err
    assert all(f"Accept: {deposit.ACCEPT}" in args for _, _, args in api.calls)
    assert all(cmd[1] == "-q" for cmd, _ in api.commands)
    for cmd, fds in api.commands:
        if "-T" in cmd:
            assert fds and cmd[cmd.index("-T") + 1] == f"/proc/self/fd/{fds[0]}"
        assert not any(arg.startswith("@") for arg in cmd)


def test_resume_skips_matching_files(runs, api, capsys):
    assert deposit.main(runs.args("--execute")) == 0
    api.calls.clear()
    assert deposit.main(runs.args("--execute", "--draft", "123")) == 0
    assert all(method == "GET" for method, _, _ in api.calls)
    assert capsys.readouterr().out.count("Skipped ") == 5


@pytest.mark.parametrize("alteration", [{"is_published": True}, {"status": "published"},
                                       {"metadata": {"title": "Zebrahub"}}])
def test_wrong_draft_refused(runs, api, alteration, capsys):
    api.draft.update(alteration)
    assert deposit.main(runs.args("--execute", "--draft", "123")) == 1
    assert "draft check:" in capsys.readouterr().err
    assert len(api.calls) == 1 and api.calls[0][0] == "GET"


def test_metadata_update_allows_new_title_and_sends_exact_body(runs, api, capsys):
    api.draft["metadata"] = {"title": "DanioDecima-DanioCell old title", "version": "old"}
    api.draft["pids"] = {"doi": {"identifier": "10.5281/zenodo.123"}}
    assert deposit.main(runs.args("--update-metadata", "--draft", "123")) == 0
    assert [m for m, _, _ in api.calls] == ["GET", "PUT", "GET"]
    output = capsys.readouterr().out
    assert "Title: DanioDecima-DanioCell test" in output and "Version: v0.1.0" in output


def test_metadata_update_refuses_published(runs, api, capsys):
    api.draft["is_published"] = True
    assert deposit.main(runs.args("--update-metadata", "--draft", "123")) == 1
    assert "is_published must be explicitly false" in capsys.readouterr().err
    assert len(api.calls) == 1


def test_existing_draft_id_prevents_new_creation(runs, api, capsys):
    runs.out.mkdir()
    (runs.out / "draft_id").write_text("123\n")
    assert deposit.main(runs.args("--execute")) == 1
    assert "pass --draft" in capsys.readouterr().err
    assert api.calls == []


def test_failed_doi_retains_id_and_does_not_leak_token(runs, api, capsys):
    api.fail_doi = True
    assert deposit.main(runs.args("--execute")) == 1
    assert (runs.out / "draft_id").read_text() == "123\n"
    assert len(api.calls) == 4
    output = capsys.readouterr()
    assert "secret-test-token" not in output.out + output.err


def test_bad_upload_checksum_stops_immediately(runs, api, capsys):
    api.bad_commit = True
    assert deposit.main(runs.args("--execute")) == 1
    error = capsys.readouterr().err
    assert "G7 uploaded checksum mismatch or last_ckpt_md5" in error
    assert "removed from the draft" in error
    assert len(api.files) == 0
    assert api.calls[-2][0] == "DELETE" and api.calls[-1][0] == "GET"


@pytest.mark.parametrize("issue", ["extra_file", "bad_final"])
def test_final_verification_refuses_incorrect_draft(runs, api, issue, capsys):
    setattr(api, issue, True)
    assert deposit.main(runs.args("--execute")) == 1
    assert "final verification:" in capsys.readouterr().err


def test_token_mode_0644_refused_before_network(runs, monkeypatch, capsys):
    token = runs.root / "token"
    token.write_text("must-never-be-printed")
    token.chmod(0o644)
    monkeypatch.setenv("ZENODO_TOKEN", "otherwise-valid")
    assert deposit.main(runs.args("--execute", "--token-file", str(token))) == 1
    output = capsys.readouterr()
    assert "no group or other permission bits" in output.err
    assert "must-never-be-printed" not in output.out + output.err


def test_token_ownership_and_safe_config(runs, monkeypatch):
    token = runs.root / "token"
    token.write_text("secret-test-token\n")
    token.chmod(0o600)
    assert deposit.read_token(token) == "secret-test-token"
    monkeypatch.setattr(deposit.os, "getuid", lambda: token.stat().st_uid + 1)
    with pytest.raises(ValueError, match="owned by the current user"):
        deposit.read_token(token)
    monkeypatch.setenv("ZENODO_TOKEN", 'bad"\nurl=leak')
    with pytest.raises(ValueError, match="valid token"):
        deposit.read_token(None)


def test_secure_token_file_takes_precedence(runs, api, monkeypatch):
    token = runs.root / "token"
    token.write_text("secret-test-token\n")
    token.chmod(0o600)
    monkeypatch.setenv("ZENODO_TOKEN", "wrong-env-token")
    assert deposit.main(runs.args("--execute", "--token-file", str(token))) == 0


def test_no_publish_path_in_script():
    source = Path(deposit.__file__).read_text()
    for fragment in ("/actions/publish", "/actions/submit-review", "/draft/review"):
        assert fragment not in source


def test_adjacent_last_hash_is_checked(runs):
    runs.rows[0]["last_ckpt_md5"] = "0" * 32
    runs.write_manifest()
    assert "G7 row 1 (rep=0): adjacent last.ckpt md5" in failures(runs)


def test_multiple_early_stopping_states_refused(runs):
    runs.edit(lambda c: c["callbacks"].update(EarlyStopping2={"wait_count": 0}))
    assert "G4 row 1 (rep=0): expected exactly one EarlyStopping state" in failures(runs)


def test_create_validation_errors_save_id_and_block_retry(runs, api, capsys):
    api.create_errors = True
    assert deposit.main(runs.args("--execute")) == 1
    assert (runs.out / "draft_id").read_text() == "123\n"
    assert (runs.out / "create_attempted").exists()
    error = capsys.readouterr().err
    assert "metadata.rights" in error and "Invalid licence" in error
    assert "draft 123 created with validation errors" in error
    assert "--update-metadata --draft 123" in error
    api.calls.clear()
    assert deposit.main(runs.args("--execute")) == 1
    assert not api.calls
    assert deposit.UPLOADS_URL in capsys.readouterr().err


def test_uncertain_create_blocks_retry(runs, api, capsys):
    api.create_no_id = True
    assert deposit.main(runs.args("--execute")) == 1
    assert (runs.out / "create_attempted").exists()
    assert not (runs.out / "draft_id").exists()
    error = capsys.readouterr().err
    assert "a draft may exist" in error and deposit.UPLOADS_URL in error
    api.calls.clear()
    assert deposit.main(runs.args("--execute")) == 1
    assert not api.calls


def test_create_marker_uses_exclusive_creation(runs, api, monkeypatch):
    original = deposit.write_exclusive

    def race(path, text):
        if path.name == "create_attempted":
            path.write_text("another process got here first")
        original(path, text)

    monkeypatch.setattr(deposit, "write_exclusive", race)
    assert deposit.main(runs.args("--execute")) == 1
    assert all(method == "GET" for method, _, _ in api.calls)


@pytest.mark.parametrize("skip", [False, True])
def test_duplicate_draft_refused_even_with_skip_flag(runs, api, skip, capsys):
    api.duplicates = [{"id": "456", "is_published": False,
                       "metadata": {"title": "DanioDecima-DanioCell test"}}]
    flags = ["--skip-duplicate-check"] if skip else []
    assert deposit.main(runs.args("--execute", *flags)) == 1
    assert "same title: 456" in capsys.readouterr().err
    assert len(api.calls) == 1 and api.calls[0][0] == "GET"
    assert not (runs.out / "create_attempted").exists()


@pytest.mark.parametrize("skip", [False, True])
def test_duplicate_search_failure_requires_explicit_override(runs, api, skip):
    api.search_error = True
    flags = ["--skip-duplicate-check"] if skip else []
    assert deposit.main(runs.args("--execute", *flags)) == (0 if skip else 1)
    assert (runs.out / "create_attempted").exists() is skip


@pytest.mark.parametrize("draft", sorted(deposit.DENIED_DRAFTS))
@pytest.mark.parametrize("mode", ["--execute", "--update-metadata"])
def test_deny_list_refused_before_any_curl(runs, api, draft, mode, capsys):
    api.draft["id"] = draft
    assert deposit.main(runs.args(mode, "--draft", draft)) == 1
    assert "deny-listed" in capsys.readouterr().err
    assert not api.commands


@pytest.mark.parametrize("change", ["second_version", "missing_published", "wrong_id", "not_draft", "missing_version"])
def test_draft_check_fails_closed(runs, api, change, capsys):
    if change == "second_version":
        api.draft["versions"]["index"] = 2
    elif change == "missing_published":
        api.draft.pop("is_published")
    elif change == "wrong_id":
        api.draft["id"] = "124"
    elif change == "not_draft":
        api.draft["is_draft"] = False
    else:
        api.draft.pop("versions")
    assert deposit.main(runs.args("--execute", "--draft", "123")) == 1
    assert "draft check:" in capsys.readouterr().err
    assert len(api.calls) == 1


@pytest.mark.parametrize("mode", ["--execute", "--update-metadata"])
def test_outdir_draft_id_must_match(runs, api, mode, capsys):
    runs.out.mkdir()
    (runs.out / "draft_id").write_text("456\n")
    assert deposit.main(runs.args(mode, "--draft", "123")) == 1
    assert "differs from OUTDIR/draft_id" in capsys.readouterr().err
    assert not api.calls


def test_update_refuses_unrelated_title(runs, api, capsys):
    api.draft["metadata"]["title"] = "Zebrahub"
    assert deposit.main(runs.args("--update-metadata", "--draft", "123")) == 1
    assert "title rule" in capsys.readouterr().err
    assert len(api.calls) == 1


@pytest.mark.parametrize("mode", ["--execute", "--update-metadata"])
@pytest.mark.parametrize("field", ["title", "version", "creators", "contributors", "rights", "related_identifiers", "subjects"])
def test_dropped_metadata_refused(runs, api, mode, field, capsys):
    api.drop_field = field
    flags = ["--draft", "123"] if mode == "--update-metadata" else []
    assert deposit.main(runs.args(mode, *flags)) == 1
    error = capsys.readouterr().err
    assert "metadata readback differs:" in error and field in error
    assert not api.files
    if mode == "--execute":
        assert (runs.out / "draft_id").read_text() == "123\n"


@pytest.mark.parametrize("shape", ["pids", "top", "metadata"])
def test_doi_response_fallbacks(runs, api, shape, capsys):
    api.doi_shape = shape
    assert deposit.main(runs.args("--execute", "--draft", "123")) == 0
    assert "Reserved DOI: 10.5281/zenodo.123" in capsys.readouterr().out


def test_no_doi_is_warning(runs, api, capsys):
    api.no_doi = True
    assert deposit.main(runs.args("--execute")) == 0
    assert "Warning: reservation returned no DOI" in capsys.readouterr().out


def test_update_copies_pids_and_refuses_lost_doi(runs, api, capsys):
    api.draft["pids"] = {"doi": {"identifier": "10.5281/zenodo.123", "provider": "datacite"}}
    original_pids = copy.deepcopy(api.draft["pids"])
    api.lose_doi = True
    assert deposit.main(runs.args("--update-metadata", "--draft", "123")) == 1
    assert "DOI changed or vanished" in capsys.readouterr().err
    put = next(args for method, _, args in api.calls if method == "PUT")
    assert json.loads(put[put.index("--data-binary") + 1])["pids"] == original_pids


@pytest.mark.parametrize("operation", ["delete", "init", "content", "commit"])
def test_every_upload_http_status_checked_and_error_sanitized(runs, api, operation, capsys):
    def matches(method, url):
        return ((operation == "delete" and method == "DELETE")
                or (operation == "init" and method == "POST" and url.endswith("/files"))
                or (operation == "content" and url.endswith("/content"))
                or (operation == "commit" and url.endswith("/commit")))
    api.fail_at = matches
    assert deposit.main(runs.args("--execute")) == 1
    error = capsys.readouterr().err
    assert "upload failed for" in error and "draft retained for inspection" in error
    assert "HTTP 500" in error and "server failure" in error
    assert "secret-test-token" not in error and "RAW-BODY" not in error
    assert "\x1b" not in error and "x" * 201 not in error
    assert matches(*api.calls[-1][:2])


def test_fake_api_defaults_to_legacy_without_accept_header(runs, api):
    _, output, _ = api.curl(["-X", "GET", "-w", "\\n%{http_code}",
                             f"{deposit.API}/records/123/draft"])
    legacy = json.loads(output.rpartition("\n")[0])
    assert isinstance(legacy["id"], int) and "is_published" not in legacy and "pids" not in legacy


def test_manifest_bytes_cannot_be_rebaselined(runs, api, monkeypatch, capsys):
    original = deposit.write_reports

    def tamper(out, rows):
        path, md5, _ = original(out, rows)
        path.write_text("tampered manifest")
        # Even if a later stat were used, the hash must come from generated bytes.
        return path, md5, deposit.fingerprint(path)

    monkeypatch.setattr(deposit, "write_reports", tamper)
    assert deposit.main(runs.args("--execute")) == 1
    assert "MANIFEST.md changed since write_reports" in capsys.readouterr().err
    assert not api.calls


def test_upload_uses_verified_inode_after_path_replacement(runs, api):
    want = runs.rows[0]["md5"]

    def swap(key):
        if "rep0" in key:
            path = runs.source()
            path.rename(path.with_suffix(".original"))
            path.write_bytes(path.with_name("last.ckpt").read_bytes())
            api.on_file_get = None

    api.on_file_get = swap
    assert deposit.main(runs.args("--execute")) == 0
    key = next(k for k in api.files if "rep0" in k)
    assert api.files[key] == want
    assert deposit.hash_file(runs.source())[0] != want
    for _, fds in api.commands:
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)


def test_replacement_before_open_is_refused(runs, api, capsys):
    def swap():
        path = runs.source()
        path.with_name("last.ckpt").replace(path)

    api.on_create = swap
    assert deposit.main(runs.args("--execute")) == 1
    assert "source changed since guard" in capsys.readouterr().err
    assert not api.files


def test_update_reports_validation_errors_even_if_readback_fails(runs, api, capsys):
    api.update_errors = True
    api.drop_field = "subjects"

    def fail_readback(method, url):
        return method == "GET" and url.endswith("/draft") and any(m == "PUT" for m, _, _ in api.calls)

    api.fail_at = fail_readback
    assert deposit.main(runs.args("--update-metadata", "--draft", "123")) == 1
    error = capsys.readouterr().err
    assert "metadata.subjects" in error and "Invalid subject" in error
    assert "metadata readback differs: subjects" in error
    assert "metadata readback failed:" in error and "HTTP 500" in error


def test_cleanup_failure_does_not_claim_removal(runs, api, capsys):
    api.bad_commit = True
    api.fail_at = lambda method, url: method == "DELETE" and any(u.endswith("/commit") for _, u, _ in api.calls)
    assert deposit.main(runs.args("--execute")) == 1
    error = capsys.readouterr().err
    assert "HTTP 500" in error
    assert "was removed from the draft" not in error
    assert len(api.files) == 1
