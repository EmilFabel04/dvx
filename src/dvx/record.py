"""Run record: one JSON document per run, plus an append-only corpus of runs."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import dvx
from dvx.errors import DvxUserError

SCHEMA_VERSION = 3
_PACKAGE_DIR = Path(dvx.__file__).resolve().parent


# everything saved about one run: dataset, model, config, results and environment; written to
# record.json
@dataclass
class RunRecord:
    """One run's saved record. Schema 3 adds dataset.control, model.pretrain_tokens, per-step
    provenance in compute.steps and env.dvx_diff_sha256. Check results.novelty.status
    before using its fractions."""

    schema_version: int
    run_id: str
    created_at: str
    status: Literal["complete", "stopped_baseline", "scan_only"]
    engine_version: str
    profile: str
    domain: str
    suite_version: str
    env: dict
    dataset: dict
    model: dict
    seeds: list[int]
    config: dict
    results: dict
    compute: dict
    evaluation: dict | None = None  # added in schema 2; None for a scan


# builds the run's id: the start time plus the first 8 characters of the dataset fingerprint
def new_run_id(now: datetime, fingerprint: str) -> str:
    return f"{now:%Y%m%d-%H%M%S}-{fingerprint[:8]}"


# runs a git command inside the dvx source folder and returns its output, stripped
def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(_PACKAGE_DIR), *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout.strip()


# like _git, but returns the output as raw bytes, unstripped, so it can be hashed exactly
def _git_bytes(*args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(_PACKAGE_DIR), *args],
        capture_output=True,
        check=True,
        timeout=10,
    ).stdout


# finds which dvx code produced a run (git commit, whether it had uncommitted changes, and a hash
# of those changes), for the record
def engine_source() -> dict:
    """The git commit of the dvx source tree, whether it has uncommitted changes, and their hash.

    `diff_sha256` is the SHA-256 hex of the raw `git diff HEAD --binary` when the tree is
    dirty, so two runs on the same edited code share it, if git's diff settings match (for
    example diff.noprefix, diff.algorithm or an external diff tool). Untracked files are not
    covered by the hash, though they still make the tree dirty. It is None when the tree is clean.

    All three are None when dvx does not run from a git checkout of itself (for example,
    an installed wheel, possibly inside some other repository) or git is unavailable.
    """
    nothing = {"commit": None, "dirty": None, "diff_sha256": None}
    try:
        top = Path(_git("rev-parse", "--show-toplevel"))
        if (top / "src" / "dvx").resolve() != _PACKAGE_DIR:
            return nothing
        commit = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain"))
        diff_sha256 = None
        if dirty:
            diff_sha256 = hashlib.sha256(_git_bytes("diff", "HEAD", "--binary")).hexdigest()
        return {"commit": commit, "dirty": dirty, "diff_sha256": diff_sha256}
    except (OSError, subprocess.SubprocessError):
        return nothing


# reads the processor name for the record: sysctl on a Mac, /proc/cpuinfo on Linux
def _chip() -> str | None:
    """The CPU or SoC name, e.g. "Apple M5"; None if it can't be read."""
    try:
        if sys.platform == "darwin":
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
            return out.stdout.strip() or None
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor() or None


# total memory of the machine in bytes (page size times page count); None if the system won't say
def _ram_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


# names the device the run used for the record: the GPU for CUDA, otherwise the chip
def _device_name(device: str, chip: str | None) -> str | None:
    """The CUDA device name; for MPS and CPU, the chip (torch names no MPS device)."""
    if device == "cuda":
        import torch

        return torch.cuda.get_device_name(0)
    return chip


# the keys that say which hardware, dvx code and libraries produced a step; step files save them
# under _provenance, and the record copies them into each compute.steps entry
PROVENANCE_KEYS = (
    "device",
    "device_name",
    "dvx_commit",
    "dvx_dirty",
    "dvx_diff_sha256",
    "torch",
    "transformers",
    "peft",
)


# gathers the hardware, dvx code and library versions that produced a step (PROVENANCE_KEYS)
def step_provenance(device: str) -> dict:
    """The part of `env` that can differ from one step of a run to the next."""
    return _provenance(device, _chip())


# builds step_provenance with a chip the caller already read, so env_info reads it only once
def _provenance(device: str, chip: str | None) -> dict:
    source = engine_source()
    return {
        "device": device,
        "device_name": _device_name(device, chip),
        "dvx_commit": source["commit"],
        "dvx_dirty": source["dirty"],
        "dvx_diff_sha256": source["diff_sha256"],
        "torch": version("torch"),
        "transformers": version("transformers"),
        "peft": version("peft"),
    }


# gathers step_provenance plus the python, platform, dataset library and machine details into
# the `env` section of the record
def env_info(device: str) -> dict:
    """Library versions, the dvx source commit and diff hash, and the hardware the run used."""
    chip = _chip()
    return {
        **_provenance(device, chip),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "datasets": version("datasets"),
        "dvx": dvx.__version__,
        "machine": platform.machine(),
        "processor": chip,
        "ram_bytes": _ram_bytes(),
    }


# writes record.json for a run via a temp file and a swap, so it only appears once complete
def save_record(record: RunRecord, run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    text = json.dumps(asdict(record), indent=2, sort_keys=True, allow_nan=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "record.json"
    tmp = run_dir / "record.json.tmp"
    tmp.write_text(text + "\n")
    os.replace(tmp, path)
    return path


# adds a run as one line to the shared corpus file; refuses a run_id that is already there
def append_to_corpus(record: RunRecord, corpus_path: Path) -> None:
    corpus_path = Path(corpus_path)
    line = json.dumps(asdict(record), sort_keys=True, allow_nan=False)
    if any(row.get("run_id") == record.run_id for row in read_corpus(corpus_path)):
        raise ValueError(f"run_id already in corpus: {record.run_id}")
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    _end_after_last_record(corpus_path)
    with corpus_path.open("a") as f:
        f.write(line + "\n")


# true if these bytes are valid JSON; used to spot a half-written last line in the corpus
def _parses(raw: bytes) -> bool:
    try:
        json.loads(raw)
    except ValueError:
        return False
    return True


# readies the corpus file for an append: cuts a half-written last line, or adds a missing newline
def _end_after_last_record(corpus_path: Path) -> None:
    """Make the next append start on a fresh line after the last complete record.

    A malformed final line is an append torn by a crash (read_corpus skips it). It is
    truncated away, so it can never end up between two records.
    """
    if not corpus_path.exists():
        return
    data = corpus_path.read_bytes()
    body = data.rstrip()
    start = body.rfind(b"\n") + 1  # start of the last non-blank line
    if body and not _parses(body[start:]):
        with corpus_path.open("r+b") as f:
            f.truncate(start)
    elif data and not data.endswith(b"\n"):
        with corpus_path.open("ab") as f:
            f.write(b"\n")


# reads every run in the corpus file as a list of dicts; an empty list if the file doesn't exist
def read_corpus(corpus_path: Path) -> list[dict]:
    """All records in the corpus, in order.

    A malformed final line (an append torn by a crash) is skipped; a malformed line
    anywhere else raises ValueError.
    """
    corpus_path = Path(corpus_path)
    if not corpus_path.exists():
        return []
    with corpus_path.open() as f:
        lines = [(n, line) for n, line in enumerate(f, start=1) if line.strip()]
    rows = []
    for i, (n, line) in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1:
                break
            raise DvxUserError(f"{corpus_path}: line {n} is not valid JSON ({exc.msg})") from exc
    return rows
