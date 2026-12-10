import hashlib
import json
import platform
import re
import subprocess
from dataclasses import asdict
from datetime import datetime

import pytest
from conftest import needs_checkout, needs_git

from dvx import record
from dvx.record import (
    PROVENANCE_KEYS,
    SCHEMA_VERSION,
    RunRecord,
    append_to_corpus,
    engine_source,
    env_info,
    new_run_id,
    read_corpus,
    save_record,
    step_provenance,
)


def make_record(run_id="20261030-210509-abcdef01"):
    return RunRecord(
        schema_version=SCHEMA_VERSION,
        run_id=run_id,
        created_at="2026-10-30T21:05:09",
        status="complete",
        engine_version="0.1.0",
        profile="quick",
        domain="general",
        suite_version="1",
        env={"python": "3"},
        dataset={"path": "d.jsonl"},
        model={"id": "m"},
        seeds=[0, 1],
        config={"lr": 1e-4},
        results={"duplicates": {"n": 1}},
        compute={"steps": {}},
    )


def test_schema_3_and_older_records_still_load():
    assert SCHEMA_VERSION == 3
    v1 = asdict(make_record())
    del v1["evaluation"]  # schema 1 records predate the field
    v1["schema_version"] = 1
    assert RunRecord(**v1).evaluation is None


def test_run_id():
    assert (
        new_run_id(datetime(2026, 10, 30, 21, 5, 9), "abcdef0123" + "0" * 54)
        == "20261030-210509-abcdef01"
    )


def test_roundtrip(tmp_path):
    rec = make_record()
    path = save_record(rec, tmp_path / "run")
    assert path.name == "record.json"
    assert json.loads(path.read_text()) == asdict(rec)
    assert not (tmp_path / "run" / "record.json.tmp").exists()

    corpus = tmp_path / "sub" / "corpus.jsonl"
    assert read_corpus(corpus) == []
    append_to_corpus(rec, corpus)
    with pytest.raises(ValueError):
        append_to_corpus(rec, corpus)
    append_to_corpus(make_record("other"), corpus)
    rows = read_corpus(corpus)
    assert len(rows) == 2 and rows[0] == asdict(rec)
    assert len(corpus.read_text().splitlines()) == 2


def test_nan_rejected(tmp_path):
    rec = make_record()
    rec.results = {"x": float("nan")}
    with pytest.raises(ValueError):
        save_record(rec, tmp_path)
    assert not (tmp_path / "record.json").exists()
    with pytest.raises(ValueError):
        append_to_corpus(rec, tmp_path / "c.jsonl")
    assert read_corpus(tmp_path / "c.jsonl") == []


def _line(run_id):
    return json.dumps(asdict(make_record(run_id)), sort_keys=True)


def test_read_corpus_skips_torn_final_line(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(_line("a") + "\n" + _line("b")[:40])
    assert [row["run_id"] for row in read_corpus(corpus)] == ["a"]


def test_read_corpus_raises_on_malformed_earlier_line(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(_line("a") + "\n" + _line("b")[:40] + "\n" + _line("c") + "\n")
    with pytest.raises(ValueError, match="line 2"):
        read_corpus(corpus)


def test_append_after_torn_line_starts_fresh(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(_line("a") + "\n" + _line("b")[:40])
    append_to_corpus(make_record("b"), corpus)
    append_to_corpus(make_record("c"), corpus)
    assert [row["run_id"] for row in read_corpus(corpus)] == ["a", "b", "c"]
    assert corpus.read_text() == "".join(_line(r) + "\n" for r in ("a", "b", "c"))


def test_append_after_unterminated_complete_line(tmp_path):
    corpus = tmp_path / "c.jsonl"
    corpus.write_text(_line("a"))
    append_to_corpus(make_record("b"), corpus)
    assert [row["run_id"] for row in read_corpus(corpus)] == ["a", "b"]


def test_env_info():
    env = env_info("cpu")
    assert set(env) == {
        "python", "platform", "torch", "transformers", "peft", "datasets", "device", "dvx",
        "dvx_commit", "dvx_dirty", "dvx_diff_sha256", "machine", "processor", "device_name", "ram_bytes",
    }  # fmt: skip
    assert env["device"] == "cpu" and env["ram_bytes"] > 0
    assert env["machine"] == platform.machine()
    assert env["device_name"] == env["processor"]  # cpu (and mps): the chip


@needs_checkout
def test_engine_source_in_this_checkout():
    src = engine_source()
    assert re.fullmatch(r"[0-9a-f]{40}", src["commit"]) and isinstance(src["dirty"], bool)


def test_engine_source_without_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(record.subprocess, "run", no_git)
    assert engine_source() == {"commit": None, "dirty": None, "diff_sha256": None}


@needs_git
def test_engine_source_ignores_an_enclosing_repository(monkeypatch, tmp_path):
    # An installed dvx inside some other git repo must not report that repo's commit. The repo
    # gets a commit, so without the check dvx would find one to report.
    pkg = tmp_path / "site-packages" / "dvx"
    pkg.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    ident = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    commit = ["commit", "-q", "--allow-empty", "-m", "init"]
    subprocess.run(["git", "-C", str(tmp_path), *ident, *commit], check=True)
    monkeypatch.setattr(record, "_PACKAGE_DIR", pkg)
    calls, real = [], record._git

    def spy(*args):
        out = real(*args)
        calls.append((args, out))
        return out

    monkeypatch.setattr(record, "_git", spy)
    assert engine_source() == {"commit": None, "dirty": None, "diff_sha256": None}
    # git found the enclosing repo (one call, which returned its root), and dvx stopped there
    assert calls == [(("rev-parse", "--show-toplevel"), str(tmp_path.resolve()))]


def test_step_provenance_is_the_hardware_code_and_library_part_of_env():
    prov = step_provenance("cpu")
    assert tuple(prov) == PROVENANCE_KEYS and prov["device"] == "cpu"
    env = env_info("cpu")
    assert prov == {k: env[k] for k in PROVENANCE_KEYS}


@needs_git
def test_diff_sha256_hashes_the_uncommitted_diff(monkeypatch, tmp_path):
    pkg = tmp_path / "src" / "dvx"
    pkg.mkdir(parents=True)
    (pkg / "a.py").write_text("x = 1\n")
    git = [
        "git",
        "-C",
        str(tmp_path),
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
    ]
    for args in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "init"]):
        subprocess.run([*git, *args], check=True)
    monkeypatch.setattr(record, "_PACKAGE_DIR", pkg.resolve())
    assert engine_source()["diff_sha256"] is None  # clean
    (tmp_path / "notes.txt").write_text("untracked\n")
    src = engine_source()
    assert src["dirty"] is True and src["diff_sha256"] == hashlib.sha256(b"").hexdigest()
    (pkg / "a.py").write_text("x = 2\n")
    diff = subprocess.run(
        [*git, "diff", "HEAD", "--binary"], capture_output=True, check=True
    ).stdout
    assert engine_source()["diff_sha256"] == hashlib.sha256(diff).hexdigest()
